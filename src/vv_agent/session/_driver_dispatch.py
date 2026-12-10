"""Concrete SDK observations and effects for core dispatch and finalization."""

from __future__ import annotations

import base64
import math
import posixpath
from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from vv_agent.constants import FILE_INFO_TOOL_NAME, READ_FILE_TOOL_NAME, SEARCH_FILES_TOOL_NAME
from vv_agent.kernel import _child_delegation as delegation
from vv_agent.kernel import _child_summary as summary
from vv_agent.kernel import _driver_dispatch as core
from vv_agent.kernel import _driver_planning as planning
from vv_agent.kernel import _tool_admission as admission
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import join_content_labels
from vv_agent.kernel._content_trust import (
    UNKNOWN_LABELS,
    effective_context_labels,
    retained_request_labels,
    session_memory_prompt_section,
)
from vv_agent.kernel._drive import _ReleaseDrive
from vv_agent.kernel._records import copy_json
from vv_agent.kernel._token_count import TokenCount
from vv_agent.llm.errors import ModelEndpointDenied
from vv_agent.memory.manager import MemoryManager
from vv_agent.runtime.remote_environment import SandboxHostCommandProvider
from vv_agent.tools.base import ToolContext
from vv_agent.tools.handlers.common import builtin_error
from vv_agent.tools.orchestrator import ToolOrchestrator
from vv_agent.types import Message, ToolArtifactRef, ToolCall, ToolExecutionResult
from vv_agent.workspace.artifacts import is_artifact_namespace_path
from vv_agent.workspace.resources import ToolResultResourceRef

from ._artifact_metadata import ArtifactMetadataProvider, invoke_artifact_metadata, prepare_artifact_metadata
from ._dispatch_background import (
    OriginalBackgroundCommand,
    background_denied,
    manage_background_execution,
    original_background_command,
)
from ._dispatch_context import begin_context, finish_context, frozen_workspace_environment, requires_workspace_attachment
from ._dispatch_delegation import ChildCompilationHost
from ._dispatch_model import invoke_model, model_context_labels
from ._dispatch_tools import PreflightHost
from ._driver_scope import _invoke
from .children import ChildTool, SummaryChildTool
from .compaction import manager_for, tokens
from .delegation import admitted_result
from .environments import CommandSpec, EnvironmentCapabilities, InvalidCommandSpec, StdinMode
from .providers import Definitive, FunctionProvider, Outcome, Provider, Unknown
from .records import Record
from .reducer import Attempt
from .runtime import (
    AttachedEnvironment,
    EndpointUnavailable,
    EnvironmentProvider,
    InvalidTrustedEnvironmentBinding,
    RuntimeNotReady,
    TrustedEnvironmentBinding,
)
from .tool_results import resource_entries, result_owner

if TYPE_CHECKING:
    from .kernel import _Driver


def _retained_artifact_for_call(driver: _Driver, plan: Record) -> tuple[ToolArtifactRef, str | None] | None:
    request = plan._payload["request"]
    if request["name"] not in (READ_FILE_TOOL_NAME, SEARCH_FILES_TOOL_NAME, FILE_INFO_TOOL_NAME):
        return None
    path = request["arguments"].get("path")
    if not isinstance(path, str) or not is_artifact_namespace_path(path):
        return None

    for operation in reversed(driver.state.operations.values()):
        if operation.turn_id != plan.turn_id or operation.kind != "tool":
            continue
        for attempt in reversed(operation.attempts.values()):
            receipt = attempt.result
            if receipt is None or receipt._payload["context"] not in ("normal", "correction"):
                continue
            # Dispatch already runs over the authenticated logical fold for this turn.
            raw = receipt._payload["result"]
            artifact_value = raw.get("artifact")
            if not isinstance(artifact_value, dict) or artifact_value.get("path") != path:
                continue
            result = ToolExecutionResult.from_dict(raw)
            artifact = result.artifact
            assert artifact is not None
            for entry in resource_entries(result):
                if entry.get("artifact") is True and entry["status"] == "retained" and "ref" in entry:
                    try:
                        ref = ToolResultResourceRef.from_dict(entry["ref"])
                    except (TypeError, ValueError):
                        return artifact, None
                    if (ref.owner, ref.size_bytes, ref.sha256) != (result_owner(receipt), artifact.size_bytes, artifact.sha256):
                        return artifact, None
                    return artifact, ref.workspace_id
            return artifact, None
    return None


def _select_w3_command_provider(driver: _Driver, binding: object, request: object) -> Provider:
    runtime = getattr(driver, "runtime", None)
    if runtime is None:
        raise planning.InvalidW3CommandProvider("level-3 bash requires an SDK runtime with a trusted command provider")
    if binding != planning.W3_COMMAND_TOOL:
        raise planning.InvalidW3CommandProvider("level-3 bash cannot switch provider or tool name")
    if type(request) is not dict:
        raise planning.InvalidW3CommandProvider("level-3 bash cannot switch provider or tool name")
    request_payload = cast(dict[str, Any], request)
    if request_payload.get("name") != planning.W3_COMMAND_TOOL:
        raise planning.InvalidW3CommandProvider("level-3 bash cannot switch provider or tool name")
    provider = runtime.providers.get(planning.W3_COMMAND_TOOL)
    if provider is None or isinstance(provider, FunctionProvider):
        raise planning.InvalidW3CommandProvider("level-3 bash requires a registered trusted command provider")
    if any(not callable(getattr(provider, method, None)) for method in ("submit", "query", "cancel", "authenticate", "lookup")):
        raise planning.InvalidW3CommandProvider("trusted command provider does not implement the provider contract")
    return provider


def _normalize_w3_command_spec(driver: _Driver, request: dict[str, Any]) -> dict[str, Any]:
    call = ToolCall.from_dict({key: value for key, value in request.items() if key != planning.W3_COMMAND_BINDING}).to_dict()
    if call.get("extra_content") is not None:
        raise planning.InvalidW3Command("level-3 bash does not support extra_content routing context")
    arguments = call.get("arguments")
    if type(arguments) is not dict:
        raise planning.InvalidW3Command("level-3 bash arguments must be an object")
    unknown = set(arguments).difference(planning.W3_BASH_ARGUMENT_KEYS)
    if unknown:
        raise planning.InvalidW3Command(f"level-3 bash does not support argument context: {sorted(unknown)}")
    assert driver.state.active_turn_id is not None
    task = driver.hydrated_definition(driver.state.turns[driver.state.active_turn_id].start).task
    unsupported = sorted(
        key for key in planning.W3_UNSUPPORTED_CONTEXT_KEYS if key in task.metadata and task.metadata[key] is not None
    )
    if unsupported:
        raise planning.InvalidW3Command(f"level-3 bash does not support hidden shell context: {unsupported}")
    command = arguments.get("command")
    if not isinstance(command, str) or not command.strip():
        raise planning.InvalidW3Command("level-3 bash requires a non-empty command string")
    command = command.strip()
    if "auto_confirm" in arguments and type(arguments["auto_confirm"]) is not bool:
        raise planning.InvalidW3Command("level-3 bash auto_confirm must be boolean")
    if arguments.get("auto_confirm", False):
        command = f"yes | ({command})"
    workspace = str(driver.runtime.config.workspace or ".")
    raw_cwd = arguments.get("exec_dir", workspace)
    if not isinstance(raw_cwd, str) or not raw_cwd:
        raise planning.InvalidW3Command("level-3 bash exec_dir must be a non-empty string")
    cwd = raw_cwd if posixpath.isabs(raw_cwd) else posixpath.normpath(posixpath.join(workspace, raw_cwd))
    stdin = arguments.get("stdin")
    if stdin is not None and not isinstance(stdin, str):
        raise planning.InvalidW3Command("level-3 bash stdin must be a string")
    stdin_base64 = None if stdin is None else base64.b64encode(stdin.encode("utf-8")).decode("ascii")
    timeout_seconds = arguments.get("timeout_seconds")
    if timeout_seconds is None:
        wall_time_ms = max(1, math.ceil(float(driver.runtime.tool_timeout) * 1000))
    elif type(timeout_seconds) is int and 1 <= timeout_seconds <= 86_400:
        wall_time_ms = timeout_seconds * 1000
    else:
        raise planning.InvalidW3Command("level-3 bash timeout_seconds must be an integer from 1 through 86400")
    try:
        spec = CommandSpec(
            command_text=command,
            argv=(),
            cwd=cwd,
            stdin_base64=stdin_base64,
            stdin_mode=StdinMode.PROVIDED if stdin_base64 is not None else StdinMode.NONE,
            secret_ref_names=(),
            wall_time_ms=wall_time_ms,
            output_bytes=planning.W3_DEFAULT_OUTPUT_BYTES,
        )
    except InvalidCommandSpec as exc:
        raise planning.InvalidW3Command("level-3 bash command is invalid") from exc
    return spec.to_dict()


@dataclass(frozen=True, slots=True)
class _PreparedAttachment:
    result: AttachedEnvironment | Definitive | Unknown
    provider: EnvironmentProvider | None
    deadline: float


class _DispatchHost:
    def __init__(self, driver: _Driver, *, context=None, binding=None):
        self.driver = driver
        self.context = cast(ToolContext, context)
        self.binding = binding
        self.provider: Provider | None = None
        self.prepared_attachment: _PreparedAttachment | None = None
        self.background: OriginalBackgroundCommand | None = None
        self.prepared_client = None
        self.model_message_labels = None
        self.model_memory_labels = None
        self.preflight = None
        self.manager: MemoryManager | None = None
        self.child_compiler: ChildCompilationHost | None = None
        self.after_tool: Callable[..., ToolExecutionResult]
        self.after_tool_arguments: dict[str, Any] = {}

    def run[T](self, steps: Generator[object, Any, T]) -> T:
        from ._recovery_phase import run

        return run(self.driver, steps, dispatch_host=self)

    def _prepare_attachment(self, frozen: TrustedEnvironmentBinding, plan: Record) -> _PreparedAttachment:
        driver = self.driver
        runtime, principal, token = driver.runtime, self.context.principal, driver.scope.token
        provider = runtime.environment_provider
        deadline = runtime.clock.monotonic() + runtime.tool_timeout

        def attach() -> AttachedEnvironment | Definitive | RuntimeNotReady | Unknown:
            if token.cancelled or runtime.clock.monotonic() >= deadline:
                return Unknown("environment authorization expired before dispatch")
            try:
                return runtime.attach_turn_environment(frozen, principal=principal, session_id=driver.sid)
            except RuntimeNotReady as exc:
                return exc
            except InvalidTrustedEnvironmentBinding as exc:
                return self._attachment_denied(plan, str(exc))

        result = cast(
            AttachedEnvironment | Definitive | Unknown | RuntimeNotReady,
            _invoke(driver.scope, cast(Callable[[], Outcome], attach), runtime.tool_timeout),
        )
        if isinstance(result, RuntimeNotReady):
            if token.cancelled or runtime.clock.monotonic() >= deadline:
                result = Unknown("environment authorization expired before dispatch")
            else:
                with driver.scope.committing() as lease:
                    driver.store.defer_drive(lease, retry_after_ms=result.retry_after_ms)
                raise _ReleaseDrive
        return _PreparedAttachment(result, provider, deadline)

    @staticmethod
    def _attachment_denied(plan: Record, message: str) -> Definitive:
        denied = builtin_error(message, InvalidTrustedEnvironmentBinding.code)
        denied.tool_call_id = plan._payload["request"]["id"]
        return Definitive(denied.to_dict(), ("host:environment-attachment-rejected",))

    def _handle(self, request):
        driver = self.driver
        if isinstance(request, core.PrepareContext):
            self.context_task, self.context_plan = request.task, request.plan
            self.context_shared = driver.shared_state()
            self.prepared_context = begin_context(
                driver.runtime,
                request.task,
                request.plan,
                driver.scope.token,
                approved=request.approved,
                shared_state=self.context_shared,
            )
            return None
        if isinstance(request, core.FinishContext):
            self.context = finish_context(
                driver.runtime,
                self.prepared_context,
                self.context_task,
                self.context_plan,
                request.facts,
                shared_state=self.context_shared,
                store=driver.store,
                session_id=driver.sid,
                workspace_attachment_required=requires_workspace_attachment(driver, self.context_plan),
            )
            return self.context.metadata
        if request is core.DispatchRead.HAS_HOOKS:
            return driver.runtime.hooks.has_hooks()
        if request is core.DispatchRead.CONTEXT_CYCLE:
            return self.context.cycle_index
        if isinstance(request, core.SetContextCycle):
            self.context.cycle_index = request.cycle
        elif request is core.DispatchRead.CONTEXT_SHARED:
            return self.context.shared_state
        elif request is core.DispatchRead.DURABLE_CONTEXT:
            return driver.runtime.durable_state(self.context.shared_state)
        elif request is core.DispatchRead.HANDLER_VERSION:
            return driver.runtime.handler_version
        elif request is core.DispatchRead.POLL_LEASE:
            return driver.scope.confirmed_poll()
        elif request is core.DispatchRead.CANCELLED:
            return driver.scope.token.cancelled
        elif isinstance(request, core.BeforeTool):
            return driver.runtime.hooks.apply_before_tool_call(
                task=request.task,
                cycle_index=self.context.cycle_index,
                call=request.call,
                context=self.context,
            )
        elif isinstance(request, core.BindPreparedState):
            return driver.runtime.bind_state(request.shared, request.task)
        elif isinstance(request, core.ApprovalDenied):
            executor = driver.runtime.functions.orchestrator._resolve_executor(request.plan._payload["request"]["name"])
            assert executor is not None
            return ToolOrchestrator._approval_error_result(
                executor=executor,
                call=ToolCall.from_dict(request.plan.payload["request"]),
                request_id=request.answer["request_id"],
                error_code="tool_approval_timeout" if request.action == "timeout" else "tool_approval_denied",
                action=request.action,
                message=request.answer.get("reason")
                or (
                    "Approval request timed out." if request.action == "timeout" else f"Approval denied for tool {executor.name}."
                ),
            )
        elif isinstance(request, core.ApproveSessionCall):
            assert self.context.ctx is not None
            self.context.ctx._approved_tool_approval = SimpleNamespace(call=request.call)
        elif isinstance(request, core.PrepareModel):
            plan = request.plan
            labels = regions = None
            if driver.state.strict_policy:
                start = driver.state.turns[plan.turn_id or ""].start
                definition = driver.hydrated_definition(start)
                authority = definition.policy_authority
                level6_policy = driver.state.policy_feature_level == 6
                if not level6_policy and (start._payload.get("policy_digest") != BASELINE_DIGEST or authority is None):
                    return core.MODEL_ENDPOINT_DENIED
                if authority is not None:
                    stored = driver.stored_record(plan).record
                    self.model_message_labels = model_context_labels(driver, plan)
                    labels = join_content_labels(
                        retained_request_labels(stored), effective_context_labels(driver), *self.model_message_labels
                    )
                    if plan._payload["purpose"] == "primary" and any(
                        session_memory_prompt_section(section) for section in definition.task.prompt_bundle.sections
                    ):
                        from .memory import session_memory_labels

                        self.model_memory_labels = session_memory_labels(driver, definition.task) or UNKNOWN_LABELS
                        labels = join_content_labels(labels, self.model_memory_labels)
                    regions = authority["model_endpoints"]["allowed_regions"]
                elif level6_policy:
                    return core.MODEL_ENDPOINT_DENIED
            try:
                self.prepared_client = driver.runtime.prepare_model(
                    plan._payload["request"], plan._payload["purpose"], plan.attempt or 1, labels=labels, regions=regions
                )
            except ModelEndpointDenied:
                return core.MODEL_ENDPOINT_DENIED
            except EndpointUnavailable:
                return False
            return True
        elif isinstance(request, core.SelectProvider):
            self.provider = driver.provider(request.plan)
            if isinstance(self.provider, ArtifactMetadataProvider):
                prepared = prepare_artifact_metadata(driver, request.plan, session_principal=self.context.principal)
                if isinstance(prepared, RuntimeNotReady):
                    with driver.scope.committing() as lease:
                        driver.store.defer_drive(lease, retry_after_ms=prepared.retry_after_ms)
                    raise _ReleaseDrive
                self.prepared_artifact_metadata = prepared
            elif self.provider is not None:
                runtime = driver.runtime
                if planning.is_w3_command_plan(driver, request.plan) and not callable(
                    getattr(runtime.environment_provider, "_attach_w3_command", None)
                ):
                    descriptor, capabilities, policy = planning._frozen_environment(driver, request.plan.turn_id)
                    frozen = TrustedEnvironmentBinding(EnvironmentCapabilities.from_dict(capabilities), descriptor, policy)
                    self.prepared_attachment = self._prepare_attachment(frozen, request.plan)
                elif (workspace := frozen_workspace_environment(driver, request.plan)) is not None:
                    if request.plan._payload["request"]["name"] in planning.W3_BACKGROUND_TOOLS:
                        self.background = original_background_command(driver, request.plan, workspace)
                        if self.background is None or isinstance(
                            runtime.providers.get(planning.W3_COMMAND_TOOL), SandboxHostCommandProvider
                        ):
                            return True
                        workspace = self.background.environment
                    self.prepared_attachment = self._prepare_attachment(workspace, request.plan)
            return self.provider is not None
        elif isinstance(request, planning.ResolveW3Command):
            self.provider = _select_w3_command_provider(driver, planning.W3_COMMAND_TOOL, request.request)
            return _normalize_w3_command_spec(driver, request.request)
        elif isinstance(request, core.UsesFrozenToolEnvironment):
            return requires_workspace_attachment(driver, request.plan)
        elif isinstance(request, core.ValidateW3CommandProvider):
            self.provider = _select_w3_command_provider(
                driver,
                request.plan._payload.get("provider_binding"),
                request.plan._payload.get("request"),
            )
            return self.provider
        elif isinstance(request, core.SubmitInteraction):
            return driver.runtime.functions.submit(request.plan, context=self.context)
        elif isinstance(request, core.InteractionFailure):
            return builtin_error(request.message, request.code)
        elif isinstance(request, core.ChildBinding):
            self.binding = driver.runtime.children.get(request.name)
            return isinstance(self.binding, SummaryChildTool)
        elif isinstance(request, core.HasChild):
            return request.name in driver.runtime.children
        elif isinstance(request, core.HasDelegation):
            return request.name in driver.runtime.delegated_tools
        elif isinstance(request, core.AdmitChildren):
            driver.commit(
                request.records,
                guarded=True,
                child_admission=True,
                prepare=lambda tx: self.run(core.admit_children(driver, tx, request)),
            )
        elif isinstance(request, core.CallChildAdmission):
            binding = self.binding
            if isinstance(binding, SummaryChildTool):
                return binding.admit(request.plan, request.summary)
            if isinstance(binding, ChildTool):
                return binding.admit(request.plan)
            return binding(request.plan) if binding is not None else request.child_specs
        elif isinstance(request, core.BackgroundAdmissionResult):
            return admitted_result(request.plan, request.handles, request.delegation)
        elif isinstance(request, core.InvokeOperation):
            provider = cast(Provider, self.provider)
            submission_plan = request.plan
            if request.has_provider and isinstance(provider, ArtifactMetadataProvider):
                return invoke_artifact_metadata(driver, provider, request.plan, request.started, self.prepared_artifact_metadata)
            if request.has_provider and planning.is_w3_command_plan(driver, request.plan):
                committed = planning.committed_command_plan(driver, request.started)
                command_spec = _normalize_w3_command_spec(driver, committed._payload["request"])
                envelope = planning.validate_command_submit(driver, request.plan, request.started, command_spec)
                try:
                    frozen = driver.runtime.turn_environment_binding()
                    if frozen is None and driver.runtime.measure_turn_environment is not None:
                        # A successor may only know the committed turn until it attaches.
                        frozen = TrustedEnvironmentBinding(
                            EnvironmentCapabilities.from_dict(envelope["environment"]),
                            envelope["descriptor"],
                            envelope["operational_policy"],
                        )
                except InvalidTrustedEnvironmentBinding:
                    frozen = None
                if (
                    frozen is None
                    or frozen.capabilities.to_dict() != envelope["environment"]
                    or frozen.operational_policy != envelope["operational_policy"]
                    or canonical_json_bytes(frozen.descriptor) != canonical_json_bytes(envelope["descriptor"])
                ):
                    denied = builtin_error("The execution environment differs from the frozen turn binding.", "binding_mismatch")
                    denied.tool_call_id = committed._payload["request"]["id"]
                    return Definitive(denied.to_dict(), ("host:environment-binding-mismatch",))
                selected = _select_w3_command_provider(
                    driver,
                    request.plan._payload.get("provider_binding"),
                    request.plan._payload.get("request"),
                )
                if selected is not provider:
                    raise planning.InvalidW3CommandProvider("level-3 command provider changed after preparation")
                submission_plan = replace(request.plan, payload=copy_json(request.plan._payload))
                runtime, context, session_id = driver.runtime, self.context, driver.sid
                token = driver.scope.token
                prepared = self.prepared_attachment
                deadline = prepared.deadline if prepared is not None else runtime.clock.monotonic() + runtime.tool_timeout

                def submit_command() -> Outcome | RuntimeNotReady:
                    if token.cancelled or runtime.clock.monotonic() >= deadline:
                        return core._CommandNotSubmitted("command authorization expired before dispatch")
                    if prepared is not None and prepared.provider is not runtime.environment_provider:
                        return self._attachment_denied(committed, "The authorized environment changed before dispatch.")
                    try:
                        attached = (
                            prepared.result
                            if prepared is not None
                            else runtime._attach_turn_environment_with_readiness(
                                frozen, principal=context.principal, session_id=session_id
                            )
                        )
                    except InvalidTrustedEnvironmentBinding as exc:
                        return self._attachment_denied(committed, str(exc))
                    if token.cancelled or runtime.clock.monotonic() >= deadline:
                        return core._CommandNotSubmitted("command authorization expired before dispatch")
                    if isinstance(attached, (Definitive, Unknown)):
                        return attached
                    if isinstance(attached, RuntimeNotReady):
                        return attached
                    context.workspace_backend = attached.files
                    return provider.submit(submission_plan, context=context)

                outcome = cast(
                    Outcome | RuntimeNotReady,
                    _invoke(driver.scope, cast(Callable[[], Outcome], submit_command), runtime.tool_timeout),
                )
                if isinstance(outcome, RuntimeNotReady):
                    # Leave the started record for authenticated lookup on the next drive.
                    with driver.scope.committing() as lease:
                        driver.store.defer_drive(lease, retry_after_ms=outcome.retry_after_ms)
                    raise _ReleaseDrive
                return outcome
            if request.has_provider and requires_workspace_attachment(driver, request.plan):
                runtime, context = driver.runtime, self.context
                token = driver.scope.token
                prepared, background = self.prepared_attachment, self.background
                deadline = prepared.deadline if prepared is not None else runtime.clock.monotonic() + runtime.tool_timeout
                if background is None and submission_plan._payload["request"]["name"] in planning.W3_BACKGROUND_TOOLS:
                    return background_denied(submission_plan, "No authorized original background execution matches this handle.")
                artifact = (
                    _retained_artifact_for_call(driver, submission_plan) if isinstance(provider, FunctionProvider) else None
                )

                def authorized() -> bool:
                    return not token.cancelled and runtime.clock.monotonic() < deadline

                def submit_workspace_operation():
                    commands = runtime.providers.get(planning.W3_COMMAND_TOOL)
                    if background is not None and isinstance(commands, SandboxHostCommandProvider):
                        return manage_background_execution(commands, background, submission_plan, authorized=authorized)
                    if prepared is None or prepared.provider is not runtime.environment_provider:
                        return self._attachment_denied(submission_plan, "The authorized environment changed before dispatch.")
                    attached = prepared.result
                    if isinstance(attached, (Definitive, Unknown)):
                        return attached
                    if not authorized():
                        return Unknown("workspace authorization expired before dispatch")
                    context.workspace_backend = attached.files
                    if background is not None:
                        return manage_background_execution(attached, background, submission_plan, authorized=authorized)
                    if artifact is not None:
                        expected, workspace_id = artifact
                        backend = runtime.workspace_backend
                        if workspace_id is None or workspace_id != getattr(backend, "retained_workspace_id", None):
                            result = builtin_error("The original artifact workspace is unavailable.", "artifact_unavailable")
                            result.tool_call_id = submission_plan._payload["request"]["id"]
                            return Definitive(result.to_dict(), ("host:artifact-workspace-mismatch",))
                        context._retained_tool_artifact = (backend, expected)
                    return provider.submit(submission_plan, context=context)

                return _invoke(driver.scope, submit_workspace_operation, runtime.tool_timeout)
            return _invoke(
                driver.scope,
                (lambda: provider.submit(submission_plan, context=self.context))
                if request.has_provider
                else (
                    lambda: invoke_model(
                        driver,
                        request.plan,
                        request.task,
                        self.context,
                        request.started,
                        self.prepared_client,
                        message_labels=self.model_message_labels,
                        memory_labels=self.model_memory_labels,
                    )
                ),
                driver.runtime.model_timeout if request.plan._payload["op_kind"] == "model" else driver.runtime.tool_timeout,
            )
        elif isinstance(request, core.DispatchHook):
            driver.runtime.hook(request.point, request.plan)
        elif isinstance(request, core.CommitDispatch):
            driver.commit(request.records, guarded=request.guarded)
        elif request is core.DispatchRead.PREPARE_AFTER_TOOL:
            self.after_tool = driver.runtime.hooks.apply_after_tool_call
        elif isinstance(request, core.PrepareAfterTool):
            call = request.call
            self.after_tool_arguments = dict(
                task=request.task,
                cycle_index=self.context.cycle_index,
                call=call,
                context=replace(self.context, tool_call_id=call.id, tool_name=call.name, arguments=dict(call.arguments)),
            )
        elif isinstance(request, core.AfterTool):
            return self.after_tool(**self.after_tool_arguments, result=request.result)
        elif isinstance(request, core.PreflightHandler):
            self.preflight = PreflightHost(driver.runtime.functions.orchestrator, self.context)
            return self.preflight.handle(request)
        elif isinstance(
            request,
            (
                core.BeginPreflight,
                core.PrepareAdmission,
                core.AdmissionException,
                core.FormatAdmissionException,
                core.InvokePreflight,
                core.FinishPreflight,
                core.EndPreflight,
                admission.Read,
                admission.ApprovedCall,
                admission.PolicyPredicate,
                admission.RequiresApproval,
                admission.RequestApproval,
                admission.SchemaCheck,
            ),
        ):
            assert self.preflight is not None
            return self.preflight.handle(request)
        elif isinstance(request, delegation.ChildBindingMode):
            self.child_compiler = ChildCompilationHost(
                driver.runtime,
                self.context,
                session_attributes=driver.session_attributes(),
            )
            return self.child_compiler.handle(request)
        elif isinstance(request, delegation.ChildRequest):
            assert self.child_compiler is not None
            return self.child_compiler.handle(request)
        elif isinstance(request, summary.RequiresSummary):
            return cast(SummaryChildTool, self.binding).requires_summary(request.plan)
        elif request is summary.SummaryRead.PREPARE_MEMORY:
            self.manager = manager_for(driver)
            self.manager.protected_start = None
        elif request is summary.SummaryRead.PLAN_SETTINGS:
            manager = cast(MemoryManager, self.manager)
            return {
                "protected_start": manager.protected_start,
                "language": manager.language,
                "event_limit": manager.summary_event_limit,
            }
        elif request is summary.SummaryRead.ACCEPT_SETTINGS:
            manager = cast(MemoryManager, self.manager)
            return {
                "protected_start": manager.protected_start,
                "recovery_tool_available": manager.recovery_tool_available,
                "effective_context_window": manager.effective_context_window,
                "model": manager.model,
            }
        elif request is summary.SummaryRead.MODEL_CONTEXT_WINDOW:
            return cast(MemoryManager, self.manager).model_context_window
        elif request is summary.SummaryRead.MODEL_ROUTE:
            _, resolved = driver.runtime.model_route("compaction")
            return resolved.model_id
        elif isinstance(request, summary.CountSummaryPrompt):
            return tokens(cast(MemoryManager, self.manager), request.messages)
        elif isinstance(request, summary.CountPrefix):
            messages = request.request.messages
            messages = [messages] if isinstance(messages, Message) else messages
            return request.count_messages([m.to_openai_message() for m in messages], model=request.request.model)
        elif isinstance(request, TokenCount):
            return (
                cast(MemoryManager, self.manager)._estimate_message_tokens(request.messages)
                if isinstance(request.messages, Message)
                else cast(MemoryManager, self.manager)._calculate_message_length(request.messages)
            )
        else:
            raise TypeError(f"unsupported dispatch request: {type(request).__name__}")
        return None


def dispatch(self: _Driver, attempt: Attempt) -> None:
    return _DispatchHost(self).run(core.dispatch(self, attempt))


def finalize_tool(self: _Driver, plan: Record, context, outcome: Definitive) -> Definitive:
    return _DispatchHost(self, context=context).run(core.finalize_tool(self, plan, outcome))
