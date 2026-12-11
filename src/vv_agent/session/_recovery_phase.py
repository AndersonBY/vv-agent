"""Concrete SDK leaves for the shared recovery/close generator composition."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any, TypeVar, cast

from vv_agent.approval import ApprovalDecision, ApprovalRequest
from vv_agent.kernel import _after_cycle as cycle
from vv_agent.kernel import _compaction_phase as compaction_core
from vv_agent.kernel import _driver_inputs as inputs
from vv_agent.kernel import _driver_outcomes as outcomes
from vv_agent.kernel import _driver_planning as planning
from vv_agent.kernel import _driver_recovery as core
from vv_agent.kernel import _output_phase as output_core
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST
from vv_agent.kernel._boundary_hydration import SessionHydration
from vv_agent.kernel._budget import BudgetObservation
from vv_agent.kernel._child_store import cancel_children
from vv_agent.kernel._content_publication import (
    declare_input_content,
    link_declared_input_content,
    publish_turn_started,
)
from vv_agent.kernel._cycles import project_cycles, turn_result_prefix
from vv_agent.kernel._drive import _ReleaseDrive
from vv_agent.kernel._driver_requests import CommitRecords
from vv_agent.kernel._microcompaction_apply import ArchiveToolMessage, ToolMarkerInput
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.kernel._store import _supports_required_level
from vv_agent.kernel._token_count import TokenCount, _StopIterationTransport
from vv_agent.kernel._usage import project_model_usage
from vv_agent.runtime.lifecycle import AfterCycleHookManager
from vv_agent.types import AgentResult, AgentStatus, CompletionReason, Message

from . import compaction, memory
from . import output as output_host
from ._driver_scope import _invoke
from .delegation import result_for_children
from .projection import project_records
from .runtime import InvalidTrustedEnvironmentBinding, RuntimeNotReady, _is_vv_endpoint_client
from .store import Conflict
from .tool_results import prepare_tool_resources, project_tool_content

if TYPE_CHECKING:
    from .kernel import _Driver

_CallResult = TypeVar("_CallResult")
# Match the Sandbox Host's command management allowance outside the native command timeout.
_HOST_COMMAND_MANAGEMENT_ALLOWANCE_MS = 10_000
_HOST_ADMISSION_PENDING_EVIDENCE = ("host_original_admission_pending",)


def _session_policy_principal(driver: _Driver) -> dict[str, Any]:
    """Return the creation Principal with its durable attributes hydrated."""

    principal: dict[str, Any] = {
        "tenant_id": driver.state.principal_tenant_id,
        "subject_id": driver.state.principal_subject_id,
    }
    records = getattr(driver, "records", ())
    if not records:
        return principal
    created = records[0].record
    payload = created._payload.get("principal")
    if not isinstance(payload, dict):
        return principal
    for field in ("subject_kind",):
        value = payload.get(field)
        if isinstance(value, str) and value:
            principal[field] = value
    attributes_ref = payload.get("attributes")
    if attributes_ref is not None:
        try:
            attributes = driver.read_content_json("record:1", "principal.attributes", attributes_ref)
        except Exception:
            attributes = None
        if isinstance(attributes, dict):
            principal["attributes"] = attributes
    return principal


@dataclass(frozen=True, slots=True)
class _ProviderCallFailure:
    """A provider-scoped failure that invokers pass through unchanged."""

    error: Exception


class _Host:
    def __init__(self, driver, dispatch_host=None, *, manager=None, after_cycle=None, output_agent=None):
        self.driver = driver
        self.dispatch_host = dispatch_host
        self.manager = manager
        self.memory = None
        self.route = None
        self.before_llm = None
        self.after_cycle = after_cycle
        self.output_agent = output_agent
        self.provider = None
        self.approval_provider = None
        self.broker = None
        self.approval_handle = None
        self.approval_request = None

    def dispatch(self):
        if self.dispatch_host is None:
            from ._driver_dispatch import _DispatchHost

            self.dispatch_host = _DispatchHost(self.driver)
        return self.dispatch_host

    def steps[T](self, steps: Generator[object, Any, T]) -> Generator[object, Any, T]:
        response = None
        error = None
        try:
            while True:
                try:
                    request = steps.throw(error) if error is not None else steps.send(response)
                except StopIteration as done:
                    return done.value
                except (core._RecoveryStopIteration, _StopIterationTransport) as transport:
                    raise outcomes._OutcomeStopIteration(transport.original) from transport.original
                response, error = None, None
                try:
                    if isinstance(
                        request,
                        (
                            outcomes.OutcomeRead,
                            outcomes.PrepareToolResources,
                            outcomes.LookupYieldCallback,
                            outcomes.InvokeYieldCallback,
                            BudgetObservation,
                        ),
                    ):
                        response = yield request
                    else:
                        response = self.handle(request)
                except Exception as exc:
                    error = _StopIterationTransport(exc) if isinstance(exc, StopIteration) else exc
        finally:
            if self.dispatch_host is not None and self.dispatch_host.preflight is not None:
                self.dispatch_host.preflight.close()
            steps.close()

    def handle(self, request):
        driver = self.driver
        if request is core.Read.REFRESH:
            return driver.refresh()
        if request in (core.Read.CANCELLED, inputs.InputSetting.CANCELLED):
            return driver.scope.token.cancelled
        if request in (core.Read.RESET_TOKEN, inputs.InputSetting.RESET_TOKEN):
            driver.scope.reset_token()
            return None
        if request in (core.Read.HANDLER_VERSION, inputs.InputSetting.HANDLER_VERSION):
            return driver.runtime.handler_version
        if request is core.Read.AFTER_CYCLE_CONFIGURED:
            return bool(driver.runtime.config.after_cycle_hooks)
        if request is core.Read.START_AFTER_CYCLE:
            self.after_cycle = AfterCycleHookManager(driver.runtime.config.after_cycle_hooks)
            return self.after_cycle.has_hooks()
        if request is core.Read.START_OUTPUT:
            self.output_agent = driver.runtime.agent
            return None
        if request is core.Read.MEMORY_HOOKS:
            return driver.runtime.hooks.has_hooks()
        if request is core.Read.MAX_PTL_RETRIES:
            return compaction.MAX_PTL_RETRIES
        if request is core.Read.NEXT_DRIVE_DELAY:
            with driver.scope.committing() as lease:
                return driver.store.next_drive_delay_ms(driver.sid, lease=lease)
        if isinstance(request, (core.Definition, inputs.CurrentDefinition)):
            task = request.start if isinstance(request, core.Definition) else request.task
            return inputs.DefinitionFacts(
                driver.runtime._definitions, driver.runtime._definition_bindings(task), driver.runtime.registry
            )
        if isinstance(request, core.BindHostState):
            return driver.runtime.bind_state({}, request.task)
        if isinstance(request, core.BeforeMemory):
            return driver.runtime.hooks.apply_before_memory_compact(
                task=request.task, cycle_index=request.cycle_index, messages=request.messages, shared_state=request.shared_state
            )
        if isinstance(request, core.Hook):
            return driver.runtime.hook(request.point, request.record)
        if isinstance(request, core.SelectProvider):
            self.provider = driver.provider(request.plan)
            return None
        if isinstance(request, core.ProviderCall):
            from .environments import InvalidProviderLookupResult, LookupBinding, LookupStatus, ProviderLookupResult
            from .providers import Outcome, ProviderResultInvalid, Unknown, lookup_provider

            provider, handle = self.provider, request.handle
            assert provider is not None
            if request.method == "lookup":
                if not _supports_required_level(getattr(driver.store, "worker_level", 1), 3):
                    raise UnsupportedFeatureLevel("execution-environment lookup requires worker feature level 3")
                if not isinstance(handle, LookupBinding):
                    raise InvalidProviderLookupResult("lookup requires the committed execution binding")
                callback = partial(lookup_provider, provider, handle.execution_id, handle, feature_level=3)
            else:
                callback = partial(provider.query if request.method == "query" else provider.cancel, handle)
            provider_callback = cast(Callable[[], Outcome], self._provider_callback(callback))
            result = cast(
                Outcome | ProviderLookupResult | _ProviderCallFailure, _invoke(driver.scope, provider_callback, request.timeout)
            )
            if request.method == "lookup" and request.dispatch_wall_deadline_ms is not None:
                from vv_agent.runtime.remote_environment import SandboxHostCommandProvider

                if type(provider) is SandboxHostCommandProvider:
                    scope = driver.scope
                    scope.confirmed_poll()
                    if scope.token.cancelled and not (
                        isinstance(result, ProviderLookupResult) and result.status in {LookupStatus.RUNNING, LookupStatus.EXITED}
                    ):
                        return Unknown("Sandbox Host lookup was cancelled")
                    if (
                        isinstance(result, ProviderLookupResult)
                        and result.status is LookupStatus.UNKNOWN
                        and result.evidence == _HOST_ADMISSION_PENDING_EVIDENCE
                    ):
                        deadline = scope._monotonic_database_deadline(
                            request.dispatch_wall_deadline_ms + _HOST_COMMAND_MANAGEMENT_ALLOWANCE_MS
                        )
                        remaining_ms = int((deadline - scope.clock.monotonic()) * 1000)
                        if remaining_ms > 0:
                            with scope.committing() as lease:
                                if scope.token.cancelled:
                                    return Unknown("Sandbox Host lookup was cancelled")
                                driver.store.defer_drive(lease, retry_after_ms=min(driver.runtime.poll_ms, remaining_ms))
                            raise _ReleaseDrive
            if isinstance(result, _ProviderCallFailure):
                if request.method == "lookup":
                    raise result.error
                if isinstance(result.error, TimeoutError):
                    return Unknown(f"{type(result.error).__name__}: external outcome unavailable")
                raise ProviderResultInvalid() from result.error
            return result
        if isinstance(request, core.CommitStopping):
            return driver.commit(
                request.records,
                guarded=True,
                prepare=(lambda tx: cancel_children(driver.store, tx, driver.state, driver.sid, request.turn_id))
                if request.stopping
                else None,
            )
        if isinstance(request, CommitRecords):
            return driver.commit(request.records, guarded=True)
        if isinstance(request, inputs.DraftCountingBinding):
            from vv_agent._token_counting import _draft_message_counting_binding

            return _draft_message_counting_binding(request.model_binding)
        if isinstance(request, inputs.PublishTurnStarted):
            strict_policy = driver.state.strict_policy
            policy_digest = request.policy_digest
            if strict_policy and driver.state.policy_feature_level == 6:
                if policy_digest is None:
                    raise Conflict("level-6 turn requires the admitted policy digest")
            elif policy_digest is not None:
                raise Conflict("policy digest requires a level-6 session")
            if strict_policy and strict_policy != (request.definition.get("policy_authority") is not None):
                raise Conflict("turn definition policy authority does not match retained session activation")
            requires_environment = request.requirements is not None and request.requirements["level"] == 3
            try:
                environment = driver.runtime.turn_environment_binding(measure=requires_environment)
            except RuntimeNotReady as exc:
                with driver.scope.committing() as lease:
                    driver.store.defer_drive(lease, retry_after_ms=exc.retry_after_ms)
                raise _ReleaseDrive from None
            if requires_environment != (environment is not None):
                raise InvalidTrustedEnvironmentBinding("level-3 turn requirements and trusted environment binding must agree")

            def prepare_turn_started(tx):
                writer = driver.content_writer(tx)
                content = publish_turn_started(
                    writer,
                    request.definition,
                    request.budget,
                    admission_definition_digest=request.admission_definition_digest,
                )
                payload = {
                    "input_ids": [request.input_id],
                    "definition": content.definition.to_dict(),
                    "definition_digest": content.definition_digest,
                    "handler_version": request.handler_version,
                    "budget": content.budget.to_dict(),
                    "binding": None,
                    "generation": request.generation,
                    "tokenizer_binding": request.tokenizer_binding,
                    "policy_digest": (
                        policy_digest if driver.state.policy_feature_level == 6 else BASELINE_DIGEST if strict_policy else None
                    ),
                }
                if request.requirements is not None:
                    payload["requirements"] = request.requirements
                if environment is not None:
                    payload["environment"] = environment.capabilities.to_dict() | {
                        "descriptor": writer.put_json(environment.descriptor).to_dict(),
                        "operational_policy": writer.put_json(environment.operational_policy).to_dict(),
                    }
                    return [
                        driver.record(
                            "turn_started",
                            payload,
                            tid=request.tid,
                            feature_level=3,
                        )
                    ]
                return [
                    driver.record(
                        "turn_started",
                        payload,
                        tid=request.tid,
                        feature_level=1,
                    )
                ]

            return driver.commit([], guarded=True, prepare=prepare_turn_started)
        if isinstance(request, inputs.CommitInput):
            return driver.commit(request.records, request.input_ids, guarded=True)
        if isinstance(request, inputs.CompileTurn):
            accept = driver.runtime._accept_app_server_turn
            if accept is not None and not accept(request.turn_id):
                raise _ReleaseDrive
            task = driver.runtime.compile(request.content, request.turn_id, seed=request.seed, control=request.control)
            if not request.control:
                memory.freeze_retained_memory(driver, task)
            return task
        if isinstance(request, inputs.ResolveModelSelection):
            client, resolved = driver.runtime.resolve_model(request.selection)
            return driver.runtime.model_binding(client, resolved)
        if isinstance(request, inputs.AuthenticateProvider):
            return driver.provider(request.plan).authenticate(
                inputs.ProviderAuthentication(request.item, request.retained_item),
                request.plan,
            )
        if isinstance(request, inputs.ProjectProviderResult):
            return project_tool_content(
                request.plan,
                outcomes.compaction_intent(driver, request.plan, request.result),
                driver.runtime.workspace_backend,
                selected_artifact=request.selected_artifact,
            )
        if isinstance(request, inputs.PrepareToolContext):
            if request.include_store:
                context = driver.runtime.context(
                    driver.task(),
                    request.plan,
                    driver.scope.token,
                    shared_state=driver.shared_state(),
                    store=driver.store,
                    session_id=driver.sid,
                )
            else:
                context = driver.runtime.context(
                    driver.task(), request.plan, driver.scope.token, shared_state=driver.shared_state()
                )
            self.dispatch().context = context
            return None
        if isinstance(request, inputs.ChildResult):
            plan = driver.hydrate_plan(request.plan)
            return result_for_children(driver.store, plan, request.handles, driver.runtime)
        if request is inputs.InputSetting.POLL_NOW:
            return driver.scope.confirmed_poll().db_now_ms
        if request is inputs.InputSetting.POLL_MS:
            return driver.runtime.poll_ms
        if request is inputs.InputSetting.BUDGET_LIMITS:
            return driver.runtime.config.budget_limits
        if isinstance(request, planning.ResolveModel):
            client, resolved = (
                driver.runtime.resolve_model(request.request)
                if request.purpose == "primary"
                else driver.runtime.model_route(request.purpose)
            )
            self.route = client, resolved
            return None
        if request is planning.PlanningRead.MODEL_BINDING:
            assert self.route is not None
            client, resolved = self.route
            return driver.runtime.model_binding(client, resolved)
        if request is planning.PlanningRead.ENDPOINT_SUPPORT:
            assert self.route is not None
            client, _ = self.route
            return _is_vv_endpoint_client(client)
        if isinstance(request, planning.OrderedEndpoints):
            assert self.route is not None
            client, _ = self.route
            if not _is_vv_endpoint_client(client):
                return ["default"]
            preferred = request.preferred
            if preferred not in {t.endpoint_id for t in client.endpoint_targets}:
                preferred = None
            return [t.endpoint_id for t in client.ordered_targets(preferred)]
        if isinstance(request, planning.GovernedEndpoints):
            assert self.route is not None
            client, resolved = self.route
            return driver.runtime.eligible_model_endpoints(
                client, resolved.model_id, request.preferred, request.labels, request.regions
            )
        if isinstance(request, planning.ProviderAvailable):
            return request.name in driver.runtime.providers
        if isinstance(request, planning.EvaluateToolPolicy):
            return driver.runtime.evaluate_tool_policy(
                request.request,
                request.capability,
                context_labels=request.context_labels,
                environment=request.environment,
                principal=_session_policy_principal(driver),
            )
        if request is planning.PlanningRead.HAS_HOOKS:
            return driver.runtime.hooks.has_hooks()
        if request is planning.PlanningRead.SHARED_STATE or isinstance(request, cycle.ReadSharedState):
            return driver.shared_state()
        if request is planning.PlanningRead.INTERRUPTION_MESSAGES:
            return (
                (True, driver.runtime.config.interruption_messages())
                if driver.runtime.config.interruption_messages
                else (False, None)
            )
        if isinstance(request, planning.BeforeCycle):
            return (
                (True, driver.runtime.config.before_cycle_messages(request.cycle, list(request.messages), request.shared))
                if driver.runtime.config.before_cycle_messages
                else (False, None)
            )
        if request is planning.PlanningRead.PREPARE_BEFORE_LLM:
            self.before_llm = driver.runtime.hooks.apply_before_llm
            return driver.runtime.hooks.has_hooks()
        if isinstance(request, planning.BeforeLLM):
            assert self.before_llm is not None
            return self.before_llm(
                task=request.task,
                cycle_index=request.cycle,
                messages=request.messages,
                tool_schemas=request.schemas,
                shared_state=request.shared,
            )
        if request is planning.PlanningRead.DEFAULT_MODEL_BINDING:
            return driver.runtime.model_binding(driver.runtime.llm, driver.runtime.resolved)
        if request is planning.PlanningRead.SESSION_MEMORY_LABELS:
            return memory.session_memory_labels(driver, driver._task())
        if isinstance(request, planning.DurableState):
            return driver.runtime.durable_state(request.shared)
        if isinstance(request, cycle.ReadTranscript) or request is compaction_core.CompactionRequest.TRANSCRIPT:
            return driver.transcript()
        if isinstance(request, cycle.ReadCycleProjection):
            state = driver._logical_state()
            records = driver.records
            _, records = turn_result_prefix(records, request.turn_id)
            plans = []
            try:
                for operation in state.operations.values():
                    for attempt in operation.attempts.values():
                        plans.append((attempt, attempt.plan))
                        attempt.plan = driver.hydrate_plan(attempt.plan)
                usage, _ = project_model_usage(state, request.turn_id)
                cycles = project_cycles(state, records, request.turn_id, usage)
                reader, tenant_id = driver._content_reader_binding()
                # Keep retained event validation ahead of hook execution.
                project_records(records, hydration=SessionHydration(reader, tenant_id, driver.sid))
                return cycles, usage
            finally:
                for attempt, plan in plans:
                    attempt.plan = plan
        if isinstance(request, cycle.ApplyAfterCycleHooks):
            assert self.after_cycle is not None
            return self.after_cycle.apply(request.snapshot)
        if request is compaction_core.CompactionRequest.INBOX:
            return driver.store.peek_inbox(driver.sid, through_input_seq=driver.watermark)
        if request is compaction_core.CompactionRequest.MEMORY:
            self.manager = compaction.manager_for(driver)
            return compaction._settings(self.manager)
        if request is compaction_core.CompactionRequest.RESTORE_SESSION_MEMORY:
            self.memory = memory.restore_memory(driver)
            return None
        if request is compaction_core.CompactionRequest.SAVE_MEMORY_PROJECTION:
            return memory.save_projection(driver)
        if isinstance(request, compaction_core.ModelRoute):
            _, resolved = driver.runtime.model_route(request.purpose)
            return resolved.model_id
        if isinstance(request, compaction_core.MicroArtifacts):
            return driver.runtime.hook("after_microcompact_artifacts", request.record)
        if isinstance(request, compaction_core.SessionMemoryCompacted):
            return memory.session_memory_compacted(driver, request.current_tokens)
        if isinstance(request, compaction_core.SelectExtractionMessages):
            assert self.memory is not None
            return memory.select_extraction_messages(self.memory, request.source, request.current_tokens)
        if isinstance(request, compaction_core.ExtractionPrompt):
            assert self.memory is not None
            return self.memory.extraction_prompt(request.messages)
        if isinstance(request, compaction_core.ApplyExtractionReceipt):
            assert self.memory is not None
            return memory.apply_extraction_receipt(
                self.memory, request.source, request.current_tokens, request.cycle, request.content
            )
        if isinstance(request, compaction_core.CountContext):
            assert self.manager is not None
            messages = memory.model_counting_context(
                driver, request.messages, request.model, include_session_memory=request.include_session_memory
            )
            return compaction.tokens(self.manager, messages)
        if isinstance(request, TokenCount) and (self.dispatch_host is None or self.dispatch_host.manager is None):
            assert self.manager is not None
            return (
                self.manager._estimate_message_tokens(request.messages)
                if isinstance(request.messages, Message)
                else self.manager._calculate_message_length(
                    memory.model_counting_context(driver, request.messages, request.model)
                )
            )
        if isinstance(request, ArchiveToolMessage):
            assert self.manager is not None
            return self.manager._archive_tool_message(request.message, request.candidate)
        if isinstance(request, ToolMarkerInput):
            assert self.manager is not None
            return (
                self.manager._compaction_excerpt(request.message),
                self.manager.tool_result_excerpt_head,
                self.manager.tool_result_excerpt_tail,
            )
        if isinstance(request, compaction_core.BeforeCompaction):
            return memory.before_compaction_event(
                driver,
                self.manager,
                request.source,
                key=request.key,
                cycle=request.cycle,
                trigger=request.trigger,
                prune=request.prune,
            )
        if isinstance(request, compaction_core.AfterCompaction):
            return memory.after_compaction_event(
                driver,
                self.manager,
                request.source,
                key=request.key,
                start=request.start,
                mode=request.mode,
                changed=request.changed,
                archived_count=request.archived_count,
                reclaimed_tokens=request.reclaimed_tokens,
                artifact_failure_count=request.artifact_failure_count,
            )
        if isinstance(request, core.BeginApproval):
            self.approval_provider, self.broker = driver.runtime.config.approval_provider, driver.runtime.approval_broker
            self.approval_handle = request.handle
            self.approval_request = None
            return self.approval_provider is not None, self.broker is not None
        if request is core.ApprovalRead.DRAIN:
            assert self.broker is not None and self.approval_handle is not None
            with self.broker._condition:
                request_id = self.approval_handle["request_id"]
                return self.broker.wait(request_id, timeout=0) if request_id in self.broker._decisions else None
        if request is core.ApprovalRead.DISCARD:
            assert self.broker is not None and self.approval_handle is not None
            return self.broker.discard(self.approval_handle["request_id"])
        if request is core.ApprovalRead.PENDING:
            assert self.broker is not None and self.approval_handle is not None
            return self.broker.pending_request(self.approval_handle["request_id"]) is not None
        if request is core.ApprovalRead.HAS_ANSWER:
            assert self.approval_handle is not None
            request_id = self.approval_handle["request_id"]
            return any(
                item.item.kind in {"approval_answer", "approval_vote"} and item.item.payload["request_id"] == request_id
                for item in driver.store.peek_inbox(driver.sid)
            )
        if request is core.ApprovalRead.TIMEOUT:
            return ApprovalDecision.timeout("Approval request timed out.")
        if request is core.ApprovalRead.ALLOW:
            return ApprovalDecision.allow()
        if isinstance(request, core.ApprovalRequest):
            plan, handle, deadline = request.plan, request.handle, request.deadline
            executor = driver.runtime.functions.orchestrator._resolve_executor(plan._payload["request"]["name"])
            assert executor is not None
            now_ms = driver.scope.confirmed_poll().db_now_ms if deadline is not None else None
            self.approval_request = ApprovalRequest(
                request_id=handle["request_id"],
                tool_name=plan._payload["request"]["name"],
                tool_call_id=plan._payload["request"]["id"],
                arguments=plan.payload["request"]["arguments"],
                run_id=plan.turn_id or "",
                trace_id=plan.turn_id or "",
                agent_name=driver.runtime.agent.name,
                cycle_index=int(plan._payload["dependencies"][0].rsplit("/", 1)[1]),
                metadata={
                    "tool_metadata": dict(executor.metadata),
                    "session_id": driver.sid,
                    "timeout_seconds": max(0, (deadline - now_ms) / 1000)
                    if deadline is not None and now_ms is not None
                    else None,
                },
            )
            return None
        if request is core.ApprovalRead.SHOULD_REQUEST:
            assert self.approval_provider is not None and self.approval_request is not None
            return self.approval_provider.should_request(self.approval_request)
        if request is core.ApprovalRead.REGISTER:
            assert self.broker is not None and self.approval_request is not None
            return self.broker.register(self.approval_request)
        if request is core.ApprovalRead.DECIDE:
            assert self.approval_provider is not None and self.approval_request is not None
            return self.approval_provider.decide(self.approval_request)
        if isinstance(request, core.ResolveApproval):
            assert self.broker is not None and self.approval_request is not None
            return self.broker.resolve(self.approval_request.request_id, request.decision)
        if isinstance(request, core.PushApprovalAnswer):
            with driver.store.atomic() as tx:
                writer = driver.content_writer(tx)
                actor, _ = writer.service_principal("approval-provider")
                publication = declare_input_content(
                    writer,
                    replace(request.item, actor=actor),
                )
                receipt = tx.push(driver.sid, publication.item)
                link_declared_input_content(writer, publication.item)
                return receipt
        if isinstance(request, core.PushProviderEvidence):
            try:
                with driver.store.atomic() as tx:
                    writer = driver.content_writer(tx)
                    actor, _ = writer.service_principal("provider-recovery")
                    publication = declare_input_content(writer, replace(request.item, actor=actor))
                    receipt = tx.push(driver.sid, publication.item)
                    link_declared_input_content(writer, publication.item)
            except Conflict as exc:
                if type(exc) is not Conflict or exc.args != ("input identity has different bytes",):
                    raise
                return core.ProviderEvidencePushResult(request.item.input_id, status="conflict")
            return core.ProviderEvidencePushResult(
                receipt.input_id,
                status="replayed" if receipt.replayed else "admitted",
            )
        if isinstance(request, output_core.OutputSetting):
            agent = self.output_agent
            assert agent is not None
            if request is output_core.OutputSetting.HAS_GUARDRAILS:
                return bool(agent.output_guardrails)
            if request is output_core.OutputSetting.HAS_OUTPUT_TYPE:
                return agent.output_type is not None
            if request is output_core.OutputSetting.VALIDATION_ENABLED:
                return agent.output_validation_enabled
            if request is output_core.OutputSetting.HAS_VALIDATOR:
                return agent.output_validator is not None
            if request is output_core.OutputSetting.HAS_REPAIR:
                return agent.output_repair is not None
            if request is output_core.OutputSetting.MAX_REPAIRS:
                return agent.output_validation_max_repairs
            return agent.output_repair_model
        if isinstance(request, output_core.PostprocessOutput):
            assert self.output_agent is not None
            raw = AgentResult(
                status=AgentStatus.COMPLETED,
                messages=driver.transcript(),
                cycles=[],
                final_answer=request.value,
                completion_reason=CompletionReason.NO_TOOL_FINISH,
            )
            checked, error = output_host.postprocess_output(
                agent=self.output_agent,
                run_context=driver.runtime.run_context(request.turn_id),
                raw_result=raw,
                final_output=request.value,
                cancellation_token=driver.scope.token,
            )
            return output_core.PostprocessedOutput(checked, error, raw.status == AgentStatus.FAILED)
        if isinstance(request, output_core.ValidateOutput):
            agent = self.output_agent
            assert agent is not None
            return output_host.run_output_validator(
                agent=agent,
                validator=agent.output_validator,
                validation_context=output_host.OutputValidationContext(request.turn_id, agent.name, agent.output_type),
                candidate=request.value,
                output_coercion_error=request.coercion_error,
                coerce=request.coerce,
            )
        if isinstance(request, output_core.ValidationError):
            return output_host.output_validation_error(request.validation)
        if isinstance(request, output_core.SerializeOutput):
            return output_host.serializable_output(request.value)
        return self.dispatch()._handle(request)

    @staticmethod
    def _provider_callback(
        callback: Callable[[], _CallResult],
    ) -> Callable[[], _CallResult | _ProviderCallFailure]:
        from .environments import InvalidProviderLookupResult
        from .providers import ProviderResultInvalid

        def invoke() -> _CallResult | _ProviderCallFailure:
            try:
                return callback()
            except (
                InvalidProviderLookupResult,
                ProviderResultInvalid,
                TimeoutError,
            ) as exc:
                return _ProviderCallFailure(exc)

        return invoke


def run[T](
    driver: _Driver,
    steps: Generator[object, Any, T],
    *,
    dispatch_host=None,
    manager=None,
    after_cycle=None,
    output_agent=None,
) -> T:
    host = _Host(
        driver,
        dispatch_host,
        manager=manager,
        after_cycle=after_cycle,
        output_agent=output_agent,
    )
    composed = cast(Generator[outcomes.OutcomeRequest, Any, T], host.steps(core._compose(driver, steps)))
    return driver._run_outcome_steps(composed, prepare_resources=prepare_tool_resources)


def step(driver: _Driver) -> bool:
    return run(driver, core.step(driver, one_turn=driver.one_turn))


def close(driver: _Driver, status: str, reason: str | None, result: Any = None, *, transferred: bool = False) -> None:
    return run(driver, core.close(driver, status, reason, result, transferred=transferred))
