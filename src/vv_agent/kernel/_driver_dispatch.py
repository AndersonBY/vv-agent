"""Dispatch and tool finalization decisions over the shared driver ledger."""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any

from . import _child_delegation as delegation
from . import _driver_outcomes as outcomes
from . import _driver_planning as planning
from . import _tool_admission as admission
from ._baseline_policy import BASELINE_DIGEST, decision, requires_approval, tool_decision, tool_denial_code
from ._boundary_hydration import hydrate_input
from ._call_context import CompiledCallFacts
from ._child_store import ChildSession, InvalidChildBatch, create_child
from ._child_summary import child_summary
from ._content import join_content_labels
from ._content_trust import retained_request_labels
from ._driver import CoreDriver
from ._driver_planning import (
    InvalidW3Command,
    assert_prepared_command_identity,
    committed_command_plan,
    is_w3_command_plan,
)
from ._driver_planning import (
    plan as plan_steps,
)
from ._execution_values import AgentTask
from ._interactions import InteractionError, user_interaction
from ._provider_outcomes import Accepted, Definitive, ProviderResultInvalid, Unknown, validate_acceptance
from ._records import InboxItem, Record, RecordError, copy_json, inherited_seed_policies
from ._reducer import normalize_approval_decision
from ._requirements import normalize_requirements
from ._state import Attempt
from ._store import SequenceConflict, SessionTx
from ._token_count import _StopIterationTransport
from ._tool_behavior import apply_tool_use_behavior, build_skipped_result
from ._tool_values import ToolCall, ToolExecutionResult


def _plan_context_labels(plan: Record) -> Any:
    try:
        return retained_request_labels(plan)
    except (TypeError, ValueError):
        return None


class DispatchRead(Enum):
    HAS_HOOKS = auto()
    PREPARE_AFTER_TOOL = auto()
    CONTEXT_CYCLE = auto()
    CONTEXT_SHARED = auto()
    DURABLE_CONTEXT = auto()
    HANDLER_VERSION = auto()
    POLL_LEASE = auto()
    CANCELLED = auto()


class _CommandNotSubmitted(Unknown):
    """The SDK observed authorization expire before it invoked the command provider."""


@dataclass(frozen=True, slots=True)
class PrepareContext:
    task: AgentTask
    plan: Record
    approved: bool


@dataclass(frozen=True, slots=True)
class FinishContext:
    facts: CompiledCallFacts


@dataclass(frozen=True, slots=True)
class SetContextCycle:
    cycle: int


@dataclass(frozen=True, slots=True)
class BeforeTool:
    task: AgentTask
    call: ToolCall


@dataclass(frozen=True, slots=True)
class UsesFrozenToolEnvironment:
    plan: Record


@dataclass(frozen=True, slots=True)
class BindPreparedState:
    shared: dict[str, Any]
    task: AgentTask


@dataclass(frozen=True, slots=True)
class ApprovalDenied:
    plan: Record
    answer: dict[str, Any]
    action: str


@dataclass(frozen=True, slots=True)
class ApproveSessionCall:
    call: ToolCall


@dataclass(frozen=True, slots=True)
class PrepareModel:
    plan: Record


MODEL_ENDPOINT_DENIED = "model_endpoint_denied"


@dataclass(frozen=True, slots=True)
class SelectProvider:
    plan: Record


@dataclass(frozen=True, slots=True)
class ValidateW3CommandProvider:
    plan: Record


@dataclass(frozen=True, slots=True)
class SubmitInteraction:
    plan: Record


@dataclass(frozen=True, slots=True)
class InteractionFailure:
    message: str
    code: str


@dataclass(frozen=True, slots=True)
class ChildBinding:
    name: str | None


@dataclass(frozen=True, slots=True)
class HasChild:
    name: str | None


@dataclass(frozen=True, slots=True)
class HasDelegation:
    name: str | None


@dataclass(frozen=True, slots=True)
class AdmitChildren:
    records: list[Record]
    plan: Record
    summary: str | None
    child_specs: Any
    stored_plan: Record | None = None


@dataclass(frozen=True, slots=True)
class CallChildAdmission:
    plan: Record
    summary: str | None
    child_specs: Any


@dataclass(frozen=True, slots=True)
class BackgroundAdmissionResult:
    plan: Record
    handles: list[dict[str, Any]]
    delegation: dict[str, Any] | None


@dataclass(frozen=True, slots=True)
class InvokeOperation:
    plan: Record
    started: Record
    task: AgentTask
    has_provider: bool


@dataclass(frozen=True, slots=True)
class DispatchHook:
    point: str
    plan: Record


@dataclass(frozen=True, slots=True)
class CommitDispatch:
    records: list[Record]
    guarded: bool = False


@dataclass(frozen=True, slots=True)
class PrepareAfterTool:
    task: AgentTask
    call: ToolCall


@dataclass(frozen=True, slots=True)
class AfterTool:
    result: ToolExecutionResult


@dataclass(frozen=True, slots=True)
class PreflightHandler:
    plan: Record


@dataclass(frozen=True, slots=True)
class BeginPreflight:
    plan: Record


@dataclass(frozen=True, slots=True)
class PrepareAdmission:
    call: ToolCall
    arguments: dict[str, Any]
    allowed_tool_names: Any


@dataclass(frozen=True, slots=True)
class AdmissionException:
    error: Exception


@dataclass(frozen=True, slots=True)
class FormatAdmissionException:
    call: ToolCall
    error: Exception


@dataclass(frozen=True, slots=True)
class InvokePreflight:
    call: ToolCall
    mark_started: bool


@dataclass(frozen=True, slots=True)
class FinishPreflight:
    call: ToolCall
    result: Any


class EndPreflight(Enum):
    CLEANUP = auto()


def _approval_answer_payload(driver: CoreDriver, record: Record) -> dict[str, Any]:
    """Hydrate one applied approval response through input-owned content slots."""
    if record.kind != "input_applied" or record._payload["input"]["kind"] not in {"approval_answer", "approval_vote"}:
        raise TypeError("approval response hydration requires an input_applied approval record")
    return hydrate_input(driver, InboxItem(**record._payload["input"])).payload


def _task(driver: CoreDriver, *, copy: bool = False) -> AgentTask:
    assert driver.state.active_turn_id is not None
    start = driver.state.turns[driver.state.active_turn_id].start
    task = driver.hydrated_definition(start).task
    return task if not copy else deepcopy(task)


def preflight(plan: Record, *, require_durable_approval: bool = False) -> Generator[object, Any, ToolExecutionResult | None]:
    try:
        blocked = admission.session_preflight_result(plan, handler_managed=(yield PreflightHandler(plan)))
        if blocked is not None:
            return blocked
        names = yield BeginPreflight(plan)
        result = yield from _preflight_admission(plan, names, require_durable_approval=require_durable_approval)
        yield EndPreflight.CLEANUP
        return result
    except StopIteration as error:
        raise _StopIterationTransport(error) from error


def _preflight_admission(
    plan: Record, names: Any, *, require_durable_approval: bool
) -> Generator[object, Any, ToolExecutionResult | None]:
    try:
        call = ToolCall.from_dict(plan.payload["request"])
        arguments, parse_error = admission._parse_arguments(call.id, call.arguments)
        if parse_error is not None:
            return parse_error
        normalized_call = ToolCall(id=call.id, name=call.name, arguments=arguments, extra_content=call.extra_content)
        executor_present = yield PrepareAdmission(normalized_call, arguments, names)
        if not executor_present:
            result = yield from admission.admit_steps(
                normalized_call, original_call=call, executor_present=False, allowed_tool_names=names
            )
        else:
            try:
                decision = yield from admission.admit_steps(
                    normalized_call,
                    original_call=call,
                    executor_present=True,
                    allowed_tool_names=names,
                    require_durable_approval=require_durable_approval,
                )
                if isinstance(decision, admission.Dispatch):
                    ready, result = yield InvokePreflight(normalized_call, decision.mark_started)
                    if ready:
                        return None
                else:
                    result = decision
            except Exception as error:
                if isinstance(error, (admission._AdmissionStopIteration, _StopIterationTransport)):
                    error = error.original
                if (yield AdmissionException(error)):
                    raise
                result = yield FormatAdmissionException(normalized_call, error)
        return (yield FinishPreflight(normalized_call, result))
    except StopIteration as error:
        raise _StopIterationTransport(error) from error


def finalize_tool(driver: CoreDriver, plan: Record, outcome: Definitive) -> Generator[object, Any, Definitive]:
    try:
        call = ToolCall.from_dict(plan.payload["request"])
        yield DispatchRead.PREPARE_AFTER_TOOL
        yield PrepareAfterTool(_task(driver, copy=bool((yield DispatchRead.HAS_HOOKS))), call)
        initial_result = ToolExecutionResult.from_dict(outcome.result)
        initial_result.output_labels = outcome.output_labels
        result = yield AfterTool(initial_result)
        if not result.tool_call_id.strip():
            result.tool_call_id = call.id
        stop = apply_tool_use_behavior(task=_task(driver), call=call, result=result)
        if stop is not None:
            result.metadata["completion_reason"] = stop.value
        labels = [label for label in (outcome.output_labels, result.output_labels) if label is not None]
        return replace(
            outcome,
            result=result.to_dict(),
            shared_state=(yield DispatchRead.DURABLE_CONTEXT),
            output_labels=join_content_labels(*labels) if labels else None,
        )
    except StopIteration as error:
        raise _StopIterationTransport(error) from error


def admit_children(driver: CoreDriver, tx: SessionTx, request: AdmitChildren) -> Generator[object, Any, list[Record]]:
    try:
        plan = request.plan
        specs = yield CallChildAdmission(plan, request.summary, request.child_specs)
        if isinstance(specs, ChildSession):
            specs = [specs]
        if not isinstance(specs, Sequence) or not specs or any(not isinstance(c, ChildSession) for c in specs):
            raise InvalidChildBatch("Expected one ChildSession or a nonempty sequence of ChildSession")
        if any(c.background != specs[0].background for c in specs):
            raise InvalidChildBatch("All children in a batch must have the same background flag")
        if any(type(c.yield_on_steer) is not bool or (c.background and c.yield_on_steer) for c in specs):
            raise InvalidChildBatch("Only foreground children may declare yield_on_steer=True")
        assert specs is not None
        parent_turn = driver.state.turns[plan.turn_id or ""].start
        minimum_requirements = delegation.child_environment_requirements(parent_turn)
        allowed_creation_levels = {2, 5, 6} if driver.state.strict_policy else {2}
        if minimum_requirements is not None and any(
            child.spec.feature_level not in allowed_creation_levels
            or child.spec.bootstrap is None
            or not delegation.supports_parent_environment(normalize_requirements(child.spec.bootstrap), minimum_requirements)
            for child in specs
        ):
            raise InvalidChildBatch("A W3 child must declare the parent turn's handler and environment requirements")
        generation = parent_turn._payload["generation"]
        inherited = inherited_seed_policies(driver.session_attributes())
        inherited_specs = []
        for child in specs:
            attributes = copy_json(child.spec.attributes or {})
            attributes.setdefault("seed", {}).update(inherited)
            inherited_specs.append(replace(child, spec=replace(child.spec, attributes=attributes)))
        authorize = getattr(tx, "_authorizing_child_admission", None)
        input_labels = (
            retained_request_labels(driver.stored_record(request.stored_plan or plan).record)
            if driver.state.strict_policy
            else None
        )
        with authorize(driver.scope.lease) if callable(authorize) else nullcontext():
            handles = [create_child(tx, child, plan, generation, input_labels=input_labels) for child in inherited_specs]
        handle = handles[0]
        if len(handles) > 1:
            handle = handle | {"siblings": [{k: h[k] for k in ("session_id", "turn_id", "generation")} for h in handles[1:]]}
        parked = yield from outcomes.parked_steps(driver, plan, handle, after=True)
        yieldable = [c.spec.session_id for c in specs if c.yield_on_steer]
        if yieldable:
            parked = replace(parked, payload=parked._payload | {"yield_on_steer": True, "yieldable_children": yieldable})
        child_admission = specs[0].spec.attributes.get("child_admission") if specs[0].spec.attributes else None
        if child_admission:
            marker = {key: child_admission[key] for key in ("mode", "handoff_count", "max_handoffs")}
            marker["agent_name"] = child_admission["definition"]["agent_name"]
            marker["metadata"] = child_admission["handoff_metadata"]
            parked = replace(parked, payload=parked._payload | {"delegation": marker})
        records = [parked]
        if specs[0].background:
            result = yield BackgroundAdmissionResult(plan, handles, parked._payload.get("delegation"))
            finalized = yield from finalize_tool(
                driver,
                plan,
                Definitive(
                    result.to_dict(),
                    tuple(f"session/{h['session_id']}/created" for h in handles),
                    output_labels=result.output_labels,
                ),
            )
            records.extend((yield from outcomes.completed_steps(driver, request.stored_plan or plan, finalized)))
            completed = records[-1]
            records[-1] = replace(completed, payload=completed._payload | {"execution_started": True})
            if finalized.output_labels is not None:
                object.__setattr__(records[-1], "_w7_result_labels", finalized.output_labels)
        return records
    except StopIteration as error:
        raise _StopIterationTransport(error) from error


def dispatch(driver: CoreDriver, attempt: Attempt) -> Generator[object, Any, None]:
    try:
        stored_plan = attempt.execution_plan
        plan = driver.hydrate_plan(stored_plan)
        kind = plan._payload["op_kind"]
        approval = normalize_approval_decision(attempt.approval) if attempt.approval is not None else None
        w3_command = kind != "model" and is_w3_command_plan(driver, plan)
        assert driver.state.active_turn_id is not None
        start = driver.state.turns[driver.state.active_turn_id].start
        w6b_session = driver.state.policy_feature_level == 6
        strict_tool = kind != "model" and driver.state.strict_policy and not w6b_session
        runtime = getattr(driver, "runtime", None)
        policy_bound = kind != "model" and (
            w6b_session or (runtime is not None and getattr(runtime.config, "policy_document", None) is not None)
        )
        if strict_tool and start._payload.get("policy_digest") != BASELINE_DIGEST:
            raise RecordError("Unsupported tool baseline policy digest")
        if w6b_session and not isinstance(start._payload.get("policy_digest"), str):
            raise RecordError("Level-6 dispatch has no retained policy digest")
        task = _task(driver) if kind == "model" and not (yield DispatchRead.HAS_HOOKS) else _task(driver, copy=True)
        retained_approval_required = strict_tool and requires_approval(plan._payload.get("policy_decision"))
        approved = approval == "approve" or (not retained_approval_required and approval == "allow_session")
        yield PrepareContext(task, plan, approved)
        metadata = yield FinishContext(CompiledCallFacts(task, plan))
        metadata["fence_epoch"] = driver.scope.lease.epoch
        if kind != "model":
            parent = driver.state.operations[plan._payload["dependencies"][0]]
            source = driver.hydrate_plan(parent.attempts[parent.selected_attempt or max(parent.attempts)].plan)
            metadata["session_tool_names"] = [s["function"]["name"] for s in source._payload["request"]["tools"]]
            yield SetContextCycle(
                source._payload["request"]
                .get("metadata", {})
                .get("vv_session", {})
                .get("cycle_index", (yield DispatchRead.CONTEXT_CYCLE))
            )
        if w3_command:
            yield ValidateW3CommandProvider(plan)
        needs_preparation = kind != "model" and attempt.prepared is None
        runtime = getattr(driver, "runtime", None)
        policy_bound = policy_bound or (
            kind != "model" and runtime is not None and getattr(runtime.config, "policy_document", None) is not None
        )
        has_tool_hooks = needs_preparation and (w3_command or (yield DispatchRead.HAS_HOOKS))
        if needs_preparation and (strict_tool or policy_bound or has_tool_hooks):
            call = ToolCall.from_dict(plan.payload["request"])
            patched, short = (yield BeforeTool(task, call)) if has_tool_hooks else (call, None)
            if w3_command:
                assert_prepared_command_identity(driver, plan, patched)
            definition = driver.hydrated_definition(start)
            capabilities = definition.capabilities
            prepared = yield from plan_steps(
                driver,
                plan.operation_id or "",
                patched.to_dict(),
                "interaction" if patched.name == "ask_user" else "tool",
                dependencies=plan._payload["dependencies"],
                capability=capabilities.get(patched.name, {}),
                context_labels=_plan_context_labels(attempt.plan),
            )
            if w3_command and prepared._payload["provider_binding"] != plan._payload["provider_binding"]:
                raise InvalidW3Command("level-3 command changed provider during preparation")
            prepared_tool = capabilities.get(patched.name, {})
            policy = plan._payload.get("policy_decision") if policy_bound else None
            if policy_bound and not strict_tool and prepared._payload["request_digest"] != plan._payload["request_digest"]:
                policy = yield planning.EvaluateToolPolicy(
                    prepared._payload["request"],
                    prepared_tool,
                    _plan_context_labels(attempt.plan),
                    start._payload.get("environment"),
                )
            if strict_tool:
                if definition.policy_authority is None:
                    raise RecordError("Strict turn did not retain its policy authority")
                uses_environment = w3_command or (yield UsesFrozenToolEnvironment(prepared))
                policy = tool_decision(
                    patched.name,
                    capabilities.get(patched.name),
                    _plan_context_labels(attempt.plan),
                    start._payload.get("environment") if uses_environment else None,
                    definition.policy_authority["allow_tools"],
                )
            prepared_record = driver.record(
                "op_prepared",
                {
                    "request": prepared._payload["request"],
                    "request_digest": prepared._payload["request_digest"],
                    "tool": prepared_tool,
                    "op_kind": prepared._payload["op_kind"],
                    "provider_binding": prepared._payload["provider_binding"],
                    "idempotency_key": prepared._payload["idempotency_key"],
                    "hook_result": short.to_dict() if short else None,
                    "shared_state": (yield DispatchRead.DURABLE_CONTEXT),
                    "policy_decision": policy,
                    **({"command_digest": None} if w3_command else {}),
                },
                plan,
                feature_level=3 if w3_command else 1,
            )
            if short is not None and short.output_labels is not None:
                object.__setattr__(prepared_record, "_w7_result_labels", short.output_labels)
            yield CommitDispatch([prepared_record], guarded=True)
            return
        policy = plan._payload.get("policy_decision") if (strict_tool or policy_bound) else None
        if strict_tool and (policy is None or policy["policy_digest"] != BASELINE_DIGEST):
            raise RecordError("Strict tool dispatch has no retained baseline decision")
        if policy is not None and policy["effect"] == "deny":
            error_code = tool_denial_code(policy)
            call_id = plan._payload["request"]["id"]
            denied = admission._error_result(call_id, f"Tool rejected by {policy['rule_id']}.", error_code=error_code)
            yield CommitDispatch(
                (yield from outcomes.completed_steps(driver, stored_plan, Definitive(denied.to_dict(), ()))), guarded=True
            )
            return
        mandatory = requires_approval(policy)
        approval_quorum = 1
        if mandatory and w6b_session and policy is not None:
            configured_policy = getattr(getattr(driver, "runtime", None), "config", None)
            document = getattr(configured_policy, "policy_document", None)
            if document is None or getattr(document, "digest", None) != policy.get("policy_digest"):
                policy = {
                    "policy_digest": policy.get("policy_digest", ""),
                    "rule_id": "approval_policy_invalid",
                    "effect": "deny",
                }
            else:
                rule = next((rule for rule in document.rules if rule.id == policy["rule_id"]), None)
                approvers = getattr(rule, "approvers", None)
                if not isinstance(approvers, dict) or type(approvers.get("count")) is not int or approvers["count"] < 1:
                    policy = {
                        "policy_digest": policy.get("policy_digest", ""),
                        "rule_id": "approval_configuration_invalid",
                        "effect": "deny",
                    }
                else:
                    approval_quorum = approvers["count"]
        if attempt.prepared is not None:
            shared = yield DispatchRead.CONTEXT_SHARED
            shared.clear()
            bound = yield BindPreparedState(copy_json(plan._payload["budget_admission"]["shared_state"]), task)
            shared.update(bound)
        hook_result = plan._payload["budget_admission"].get("hook_result")
        if hook_result is not None and not mandatory:
            final = yield from finalize_tool(driver, plan, Definitive(hook_result))
            yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
            return
        if approval in {"deny", "timeout"}:
            assert attempt.approval_answer is not None
            answer = _approval_answer_payload(driver, attempt.approval_answer)
            result = yield ApprovalDenied(plan, answer, approval)
            final = yield from finalize_tool(driver, plan, Definitive(result.to_dict(), ()))
            yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)))
            return
        if kind != "model":
            name = plan._payload["request"]["name"]
            if not strict_tool and any(
                r._payload["disposition"] == "applied"
                and r._payload["input"]["kind"] == "approval_answer"
                and normalize_approval_decision((answer := _approval_answer_payload(driver, r))["decision"]) == "allow_session"
                and isinstance(answer.get("scope"), list)
                and name in answer["scope"]
                for r in driver.state.applied_inputs.values()
            ):
                yield ApproveSessionCall(ToolCall.from_dict(plan.payload["request"]))
            result = yield from preflight(plan, require_durable_approval=mandatory)
            if result is not None:
                if result.error_code == "tool_approval_required":
                    handle = {
                        "kind": "approval",
                        "request_id": f"approval/{plan.operation_id}/{plan.attempt}",
                        "request_digest": plan._payload["request_digest"],
                        "scope": [plan._payload["request"]["name"]],
                    }
                    if approval_quorum > 1:
                        handle["quorum"] = approval_quorum
                    yield CommitDispatch([(yield from outcomes.parked_steps(driver, plan, handle, after=False))], guarded=True)
                else:
                    final = yield from finalize_tool(
                        driver, plan, Definitive(result.to_dict(), (), output_labels=result.output_labels)
                    )
                    yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
                return
        if kind == "model":
            readiness = (
                MODEL_ENDPOINT_DENIED
                if driver.state.strict_policy
                and (
                    (w6b_session and plan._payload.get("policy_decision", {}).get("effect") != "allow")
                    or (not w6b_session and plan._payload.get("policy_decision") != decision("W6A-07", "allow"))
                )
                else (yield PrepareModel(plan))
            )
            if readiness is not True:
                denied = readiness == MODEL_ENDPOINT_DENIED
                error_code = MODEL_ENDPOINT_DENIED if denied else "endpoint_unavailable"
                result = {"content": "", "tool_calls": [], "error_code": error_code}
                if w6b_session:
                    records = yield from outcomes.completed_steps(
                        driver,
                        stored_plan,
                        Definitive(result, ()),
                        policy_decision={
                            "policy_digest": plan._payload.get("policy_decision", {}).get("policy_digest"),
                            "rule_id": "model_endpoint",
                            "effect": "deny",
                        },
                    )
                else:
                    records = yield from outcomes.completed_steps(driver, stored_plan, Definitive(result, ()))
                yield CommitDispatch(records, guarded=True)
                return
        evaluator = yield from outcomes.live_budget_steps(driver)
        exhaustion = None
        budget_records = []
        if evaluator:
            exhaustion = (
                (
                    yield from (
                        evaluator.cycle_start_steps()
                        if plan._payload["purpose"] == "primary"
                        else evaluator.model_call_start_steps()
                    )
                )
                if kind == "model"
                else (yield from evaluator.run_start_steps())
            )
            if driver.boundary("budget", f"{plan.operation_id}/start/{plan.attempt}") is None:
                budget_records = [
                    outcomes.budget_record(
                        driver, f"{plan.operation_id}/start/{plan.attempt}", evaluator, exhaustion, source=plan.operation_id
                    )
                ]
        if exhaustion:
            yield CommitDispatch(budget_records, guarded=True)
            from ._driver_recovery import close

            yield from close(driver, "failed", "budget_exhausted")
            return
        has_provider = (yield SelectProvider(plan)) if kind != "model" else False
        poll = yield DispatchRead.POLL_LEASE
        if poll.inbox_seq != driver.watermark or (yield DispatchRead.CANCELLED):
            raise SequenceConflict("input arrived before dispatch")
        if mandatory:
            allowed = {"approve", "allow_session"} if w6b_session else {"approve"}
            if approval not in allowed or attempt.wait is None or attempt.wait["deadline_ms"] is None:
                raise RecordError("Strict tool dispatch lacks a bounded, operation-specific approval")
            if (yield outcomes.OutcomeRead.APPROVAL_DB_NOW) >= attempt.wait["deadline_ms"]:
                denied = admission._error_result(
                    plan._payload["request"]["id"], "Tool approval expired before dispatch.", error_code="tool_approval_timeout"
                )
                yield CommitDispatch(
                    (yield from outcomes.completed_steps(driver, stored_plan, Definitive(denied.to_dict(), ()))), guarded=True
                )
                return
            if hook_result is not None:
                final = yield from finalize_tool(driver, plan, Definitive(hook_result))
                yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
                return
        if kind == "interaction" or plan._payload["request"].get("name") == "ask_user":
            outcome = yield SubmitInteraction(plan)
            if not isinstance(outcome, Definitive):
                raise ValueError("ask_user must be a synchronous interaction")
            if outcome.result.get("directive") != "wait_user":
                final = yield from finalize_tool(driver, plan, outcome)
                yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
                return
            question = outcome.result.get("metadata", {}).get("question", outcome.result["content"])
            parked = yield from outcomes.parked_steps(
                driver,
                plan,
                {"kind": "user", "interaction_id": f"interaction/{plan.operation_id}", "question": question},
                after=False,
            )
            parked = replace(parked, payload=parked._payload | {"interaction_result": outcome.result})
            if outcome.output_labels is not None:
                object.__setattr__(parked, "_w7_result_labels", outcome.output_labels)
            assert plan.turn_id is not None
            try:
                user_interaction(
                    driver.sid,
                    plan.turn_id,
                    driver.state.turns[plan.turn_id].start._payload["generation"],
                    parked._payload,
                    operation_id=plan.operation_id,
                    attempt=plan.attempt,
                )
            except InteractionError:
                invalid = yield InteractionFailure(
                    "Interaction form exceeds the UTF-8 size or option limit.", "interaction_form_too_large"
                )
                invalid.tool_call_id = plan._payload["request"]["id"]
                final = yield from finalize_tool(driver, plan, Definitive(invalid.to_dict(), ()))
                yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
                return
            skipped = []
            for oid, op in driver.state.operations.items():
                pending = op.attempts[max(op.attempts)]
                if (
                    oid != plan.operation_id
                    and op.turn_id == plan.turn_id
                    and op.kind != "model"
                    and pending.state == "planned"
                    and pending.plan._payload["dependencies"] == plan._payload["dependencies"]
                ):
                    pending_plan = driver.hydrate_plan(pending.execution_plan)
                    result = build_skipped_result(
                        ToolCall.from_dict(pending_plan.payload["request"]),
                        error_code="skipped_due_to_wait_user",
                        message="Tool skipped because a previous tool requested user input.",
                    )
                    skipped.extend(
                        (yield from outcomes.completed_steps(driver, pending.execution_plan, Definitive(result.to_dict(), ())))
                    )
            yield CommitDispatch([parked, *skipped], guarded=True)
            return
        started = driver.record(
            "op_started",
            {
                "dispatch_id": f"{plan.operation_id}/{plan.attempt}",
                "authorization_version": (yield DispatchRead.HANDLER_VERSION),
                "epoch": driver.scope.lease.epoch,
                "mode": "sync" if kind == "model" else "provider",
            },
            plan,
        )
        if kind == "model" and plan._payload["request"]["metadata"].get("vv_session", {}).get("endpoint_order"):
            order = plan._payload["request"]["metadata"]["vv_session"]["endpoint_order"]
            started = replace(started, payload=started._payload | {"endpoint_id": order[((plan.attempt or 1) - 1) % len(order)]})
        name = plan._payload["request"].get("name")
        summary = None
        is_summary = yield ChildBinding(name)
        if kind != "model" and is_summary:
            ready, summary = yield from child_summary(driver, plan)
            if not ready:
                return
        if kind != "model" and ((yield HasChild(name)) or (yield HasDelegation(name))):
            minimum_requirements = delegation.child_environment_requirements(driver.state.turns[plan.turn_id or ""].start)
            child_specs = (
                None
                if (yield HasChild(name))
                else (yield from delegation.assemble(driver.store, plan, task, minimum_requirements=minimum_requirements))
            )
            if isinstance(child_specs, ToolExecutionResult):
                child_specs.tool_call_id = plan._payload["request"]["id"]
                final = yield from finalize_tool(driver, plan, Definitive(child_specs.to_dict()))
                yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, final)), guarded=True)
                return
            if child_specs is not None or (yield HasChild(name)):
                assert plan.turn_id is not None
                yield AdmitChildren([*budget_records, started], plan, summary, child_specs, stored_plan)
                return
        yield CommitDispatch([*budget_records, started], guarded=True)
        hook_plan = plan
        if w3_command:
            plan = committed_command_plan(driver, started)
            hook_plan = replace(plan, payload=copy_json(plan._payload))
        elif kind == "model" and driver.state.strict_policy:
            hook_plan = replace(plan, payload=copy_json(plan._payload))
        yield DispatchHook("before_external_call", hook_plan)
        outcome = yield InvokeOperation(plan, started, task, has_provider)
        if w3_command:
            hook_plan = replace(plan, payload=copy_json(plan._payload))
        yield DispatchHook("after_external_call", hook_plan)
        if has_provider and plan._payload["provider_binding"] != "function":
            try:
                if isinstance(outcome, Definitive):
                    outcomes.check_provider_result(driver, stored_plan, outcome)
                elif isinstance(outcome, Accepted):
                    validate_acceptance(plan, outcome)
            except ProviderResultInvalid:
                outcome = Unknown("provider_result_invalid")
        if isinstance(outcome, Definitive):
            if kind != "model":
                outcome = yield from finalize_tool(driver, plan, outcome)
                if plan._payload["provider_binding"] != "function":
                    try:
                        outcomes.check_provider_result(driver, stored_plan, outcome)
                    except ProviderResultInvalid:
                        unknown = yield from outcomes.unknown_steps(driver, stored_plan, "provider_result_invalid")
                        if w3_command:
                            from ._driver_recovery import stop_unknown

                            unknown = stop_unknown(unknown)
                        yield CommitDispatch([unknown])
                        return
            outcome = replace(outcome, shared_state=(yield DispatchRead.DURABLE_CONTEXT))
            if w6b_session:
                yield CommitDispatch(
                    (
                        yield from outcomes.completed_steps(
                            driver,
                            stored_plan,
                            outcome,
                            policy_decision=plan._payload.get("policy_decision"),
                        )
                    )
                )
            else:
                yield CommitDispatch((yield from outcomes.completed_steps(driver, stored_plan, outcome)))
        elif isinstance(outcome, Accepted):
            yield CommitDispatch([(yield from outcomes.accepted_steps(driver, stored_plan, outcome))])
        elif w3_command and not isinstance(outcome, _CommandNotSubmitted):
            # Recover the still-started attempt through its original execution binding.
            return
        else:
            unknown = yield from outcomes.unknown_steps(driver, stored_plan, outcome.reason)
            yield CommitDispatch([unknown])
    except StopIteration as error:
        raise _StopIterationTransport(error) from error
