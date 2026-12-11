"""Receipt, unknown and parking decisions over the actual shared driver ledger."""

from __future__ import annotations

from collections.abc import Callable, Generator
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from vv_agent.kernel._baseline_policy import DEFAULT_APPROVAL_TIMEOUT_SECONDS, requires_approval
from vv_agent.kernel._boundary_hydration import hydrate_input, hydrate_record
from vv_agent.kernel._budget import BudgetObservation, CoreBudgetEvaluator
from vv_agent.kernel._budget_values import BudgetExhaustion, BudgetUsageSnapshot, RunBudgetLimits
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ContentRef
from vv_agent.kernel._content_publication import make_record_before_publication
from vv_agent.kernel._content_trust import retained_request_labels
from vv_agent.kernel._driver import CoreDriver
from vv_agent.kernel._driver_planning import W3_COMMAND_TOOL, PlanningRequest
from vv_agent.kernel._driver_planning import plan as plan_steps
from vv_agent.kernel._provider_outcomes import (
    Accepted,
    Definitive,
    _provider_evidence,
    validate_acceptance,
    validate_provider_result,
)
from vv_agent.kernel._record_codec import RecordError
from vv_agent.kernel._records import InboxItem, Record, copy_json, digest
from vv_agent.kernel._retained_budget import retained_budget_inputs, retained_evaluator
from vv_agent.kernel._state import Attempt, child_handles
from vv_agent.kernel._tool_result_checks import validate_definitive_result, validate_output_body
from vv_agent.kernel._tool_values import ToolDirective, ToolExecutionResult
from vv_agent.kernel._usage import model_usage


class OutcomeRead(Enum):
    CANCELLATION_REASON = "cancellation_reason"
    SCOPE_CANCELLED = "scope_cancelled"
    HOST_CANCELLED = "host_cancelled"
    ACTIVE_INTERVAL_NS = "active_interval_ns"
    BIND_BUDGET_METER = "bind_budget_meter"
    APPROVAL_TIMEOUT = "approval_timeout"
    APPROVAL_DB_NOW = "approval_db_now"
    POLL_LEASE = "poll_lease"
    POLL_INTERVAL = "poll_interval"


def _plan_context_labels(plan: Record) -> Any:
    try:
        return retained_request_labels(plan)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True, slots=True)
class PrepareToolResources:
    plan: Record
    result: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LookupYieldCallback:
    plan: Record
    child: bool


@dataclass(frozen=True, slots=True)
class InvokeYieldCallback:
    callback: Callable[[Record, Any, str], Any]
    plan: Record
    handles: Any


@dataclass(frozen=True, slots=True)
class YieldCallbackError:
    error: Exception


class _OutcomeStopIteration(Exception):
    def __init__(self, original: StopIteration):
        self.original = original


OutcomeRequest = (
    OutcomeRead | PrepareToolResources | LookupYieldCallback | InvokeYieldCallback | BudgetObservation | PlanningRequest
)
MODEL_REJECTION_BACKOFF_SECONDS = 2


def compaction_intent(self: CoreDriver, plan: Record, result: dict[str, Any]) -> dict[str, Any]:
    if plan._payload["op_kind"] == "model" or result.get("metadata", {}).get("request_compaction") is not True:
        return result
    source = self.state.operations[plan._payload["dependencies"][0]]
    source_plan = self.hydrate_plan(source.attempts[source.selected_attempt or 1].plan)
    return result | {
        "metadata": result["metadata"]
        | {
            "compaction_source": {
                "operation_id": plan.operation_id,
                "context_digest": digest(source_plan._payload["request"]["messages"]),
            }
        }
    }


def check_provider_result(self: CoreDriver, plan: Record, outcome: Definitive) -> None:
    assert plan.operation_id is not None and plan.attempt is not None
    attempt = self.state.operations[plan.operation_id].attempts[plan.attempt]
    handle = attempt.wait["handle"] if attempt.wait and attempt.wait["handle"]["kind"] == "provider" else None
    if handle is not None:
        assert attempt.wait is not None
        handle = self.hydrate_parked_wait(plan.operation_id, plan.attempt, attempt.wait)["handle"]
    validate_provider_result(self.hydrate_plan(plan), outcome, handle)


def parked_steps(
    self: CoreDriver, plan: Record, handle: dict[str, Any], *, after: bool
) -> Generator[OutcomeRequest, Any, Record]:
    try:
        timeout = (yield OutcomeRead.APPROVAL_TIMEOUT) if handle["kind"] == "approval" else None
        governed = handle["kind"] == "approval" and requires_approval(plan._payload.get("policy_decision"))
        if governed and timeout is None:
            timeout = DEFAULT_APPROVAL_TIMEOUT_SECONDS
        if governed:
            now = yield OutcomeRead.APPROVAL_DB_NOW
        else:
            now = (yield OutcomeRead.POLL_LEASE).db_now_ms if handle["kind"] == "provider" or timeout is not None else 0
        if governed and self.state.policy_feature_level == 6:
            request = plan._payload["request"]
            policy = plan._payload["policy_decision"]
            timeout_seconds = timeout if isinstance(timeout, (int, float)) else DEFAULT_APPROVAL_TIMEOUT_SECONDS
            expires_ms = now + max(0, int(timeout_seconds * 1000))
            handle = dict(handle)
            handle["scope"] = {
                "session_id": self.sid,
                "turn_id": plan.turn_id,
                "operation_id": plan.operation_id,
                "attempt": plan.attempt,
                "request_digest": plan._payload["request_digest"],
                "tool": request["name"],
                "arguments_digest": digest(request["arguments"]),
                "policy_digest": policy["policy_digest"],
                "rule_id": policy["rule_id"],
                "expires_ms": expires_ms,
            }
        poll_at_ms = None
        if handle["kind"] == "provider":
            interval = yield OutcomeRead.POLL_INTERVAL
            if after and plan.feature_level == 3 and plan._payload["provider_binding"] == W3_COMMAND_TOOL:
                arguments = self.hydrate_plan(plan)._payload["request"]["arguments"]
                window = arguments.get("yield_time_ms", 1000)
                if type(window) is int and 0 <= window <= 10_000:
                    # Schedule the first read only. The Host owns the original execution window.
                    interval = min(interval, window)
            poll_at_ms = now + interval
        return self.record(
            "op_parked",
            {
                "phase": "after_dispatch" if after else "before_dispatch",
                "handle": handle,
                "poll_at_ms": poll_at_ms,
                "deadline_ms": now + max(0, int(timeout * 1000)) if timeout is not None else None,
            },
            plan,
        )
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def accepted_steps(self: CoreDriver, plan: Record, outcome: Accepted) -> Generator[OutcomeRequest, Any, Record]:
    try:
        validate_acceptance(plan, outcome)
        parked = yield from parked_steps(self, plan, outcome.handle, after=True)
        if outcome.yield_on_steer:
            parked = replace(parked, payload=parked._payload | {"yield_on_steer": True})
        return parked
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def unknown_steps(self: CoreDriver, plan: Record, reason: str) -> Generator[OutcomeRequest, Any, Record]:
    try:
        plan = self.hydrate_plan(plan)
        assert plan.operation_id is not None and plan.attempt is not None
        attempt = self.state.operations[plan.operation_id].attempts[plan.attempt]
        is_model = plan._payload["op_kind"] == "model"
        # Level-3 commands remain unknown until authenticated provider evidence reconciles them.
        retry = (
            plan.feature_level != 3
            and plan._payload["purpose"] != "output_repair"
            and plan.attempt
            < max(2, len(plan._payload["request"].get("metadata", {}).get("vv_session", {}).get("endpoint_order", [])))
            and (is_model or (plan._payload["tool"] or {}).get("idempotency") == "supported")
        )
        retry = (
            retry
            and reason != "provider_result_invalid"
            and (yield OutcomeRead.CANCELLATION_REASON) not in {"cancel", "abort", "close", "lease_lost"}
            and not self.state.cancel_requested
        )
        assert attempt.dispatch is not None
        return self.record(
            "op_unknown",
            {
                "reason": reason,
                "dispatch_evidence": [attempt.dispatch.record_id],
                "observation": {
                    "code": "duplicate_model_request_and_cost" if is_model else "tool_outcome_unknown",
                    "retryable": retry,
                    "usage": None,
                    "active_interval_missing": reason == "worker lost before durable result",
                },
                "retry": "retry" if retry else "stop",
                "retry_at_ms": 0 if retry else None,
                "duplicate_cost_risk": is_model,
                "measurement_missing": True,
            },
            plan,
        )
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def live_budget_inputs_steps(
    self: CoreDriver,
) -> Generator[OutcomeRequest, Any, tuple[RunBudgetLimits, BudgetUsageSnapshot] | None]:
    try:
        state = self.fold.state
        tid = state.active_turn_id
        assert tid is not None
        inputs = retained_budget_inputs(state, tid, hydrator=self)
        if inputs is None:
            return None
        evaluator = retained_evaluator(inputs)
        current_meter = f"active/{tid}/{self.scope.lease.epoch}"
        saved = state.usage_values.get(current_meter)
        usage = self.hydrate_record_field(saved, "usage", saved._payload["usage"]) if saved else None
        if usage is not None and type(usage) is not dict:
            raise RecordError("usage observation must be an object")
        retained_ms = usage.get("elapsed_ms", 0) if usage else 0
        initial = evaluator.snapshot()
        initial = replace(
            initial,
            elapsed_ms=initial.elapsed_ms
            + max(0, ((yield OutcomeRead.ACTIVE_INTERVAL_NS) - self.active_since) // 1000000 - retained_ms),
        )
        return evaluator.limits, initial
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def live_budget_steps(self: CoreDriver) -> Generator[OutcomeRequest, Any, CoreBudgetEvaluator | None]:
    try:
        inputs = yield from live_budget_inputs_steps(self)
        if inputs is None:
            return None
        limits, initial = inputs
        yield OutcomeRead.BIND_BUDGET_METER
        return (yield from CoreBudgetEvaluator.create_steps(limits, initial_usage=initial))
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def budget_record(
    self: CoreDriver,
    identity: str,
    evaluator: CoreBudgetEvaluator,
    exhaustion: BudgetExhaustion | None,
    names: list[str] | None = None,
    source: str | None = None,
) -> Record:
    return self.boundary_record(
        "budget",
        identity,
        {
            "usage": evaluator.snapshot().to_dict(),
            "exhaustion": exhaustion.to_dict() if exhaustion else None,
            "tool_names": names or [],
        },
        source_operation_id=source,
    )


def completed_steps(
    self: CoreDriver,
    plan: Record,
    outcome: Definitive,
    *,
    yielded_by: str | None = None,
    policy_decision: dict[str, str] | None = None,
) -> Generator[OutcomeRequest, Any, list[Record]]:
    try:
        stored_plan = plan
        result = compaction_intent(self, stored_plan, outcome.result)
        plan = self.hydrate_plan(stored_plan)
        if plan._payload["op_kind"] != "model":
            result = yield PrepareToolResources(plan, result)
        outcome = replace(outcome, result=result)
        assert plan.operation_id is not None and plan.attempt is not None and plan.turn_id is not None
        op = self.state.operations[plan.operation_id]
        attempt = op.attempts[plan.attempt]
        turn = self.state.turns[plan.turn_id]
        audit = turn.cancelled or turn.ended or any(a.started for n, a in op.attempts.items() if n > plan.attempt)
        context = "audit" if audit else "correction" if attempt.unknown_consumed else "normal"
        payload = {
            "result": outcome.result,
            "result_digest": digest(outcome.result),
            "usage": outcome.usage,
            "shared_state": outcome.shared_state,
            "evidence": list(outcome.evidence),
            "execution_started": attempt.started,
            "context": context,
            "request_digest": plan._payload["request_digest"],
            "provider_binding": plan._payload["provider_binding"],
        }
        policy_decision = policy_decision or attempt.execution_plan._payload.get("policy_decision")
        if policy_decision is not None:
            payload["policy_decision"] = policy_decision
        if yielded_by is not None:
            payload["yielded_by"] = yielded_by
        result = self.record("op_completed", payload, plan)
        if outcome.output_labels is not None:
            object.__setattr__(result, "_w7_result_labels", outcome.output_labels)
        records = [result, *(yield from completion_effects_steps(self, plan, outcome, context))]
        rejection = outcome.result.get("rejection", {})
        order = plan._payload["request"].get("metadata", {}).get("vv_session", {}).get("endpoint_order", [])
        if (
            op.kind == "model"
            and context == "normal"
            and outcome.result.get("error_code") == "model_request_rejected"
            and rejection.get("retryable") is True
            and plan._payload["purpose"] != "output_repair"
            and plan.attempt < max(2, len(order))
            and not (yield OutcomeRead.SCOPE_CANCELLED)
            and not self.state.cancel_requested
            and not any(r.kind == "boundary_recorded" and r._payload["data"].get("exhaustion") for r in records[1:])
        ):
            delay = (
                0 if rejection.get("status_code") in {401, 403, 404} else MODEL_REJECTION_BACKOFF_SECONDS * 1000 * plan.attempt
            )
            due = (yield OutcomeRead.POLL_LEASE).db_now_ms + delay if delay else 0
            records.append(
                make_record_before_publication(
                    "op_planned",
                    session_id=self.sid,
                    turn_id=plan.turn_id,
                    operation_id=plan.operation_id,
                    attempt=plan.attempt + 1,
                    payload=stored_plan._payload | {"not_before_ms": due},
                )
            )
        return records
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def completion_effects_steps(
    self: CoreDriver, plan: Record, outcome: Definitive, context: str
) -> Generator[OutcomeRequest, Any, list[Record]]:
    try:
        assert plan.operation_id is not None and plan.attempt is not None and plan.turn_id is not None
        records = []
        op = self.state.operations[plan.operation_id]
        turn = self.state.turns[plan.turn_id]
        if context != "normal":
            return records
        if op.kind == "model" and context == "normal":
            if not op.attempts[plan.attempt].started:
                return records
            if any(
                r._payload["data"]["exhaustion"]
                for (tid, stage, _), r in self.state.boundaries.items()
                if tid == plan.turn_id and stage == "budget"
            ):
                return records
            evaluator = yield from live_budget_steps(self)
            if evaluator and self.boundary("budget", f"{plan.operation_id}/complete/{plan.attempt}") is None:
                exhaustion = yield from evaluator.model_call_complete_steps(model_usage(outcome.usage))
                if (yield OutcomeRead.SCOPE_CANCELLED) or (yield OutcomeRead.HOST_CANCELLED):
                    exhaustion = None
                records.append(
                    budget_record(
                        self, f"{plan.operation_id}/complete/{plan.attempt}", evaluator, exhaustion, source=plan.operation_id
                    )
                )
                if exhaustion:
                    return records
                if plan._payload["purpose"] != "primary":
                    return records
                names = [call["name"] for call in outcome.result.get("tool_calls", [])]
                if names:
                    exhaustion = yield from evaluator.preflight_tools_steps(names)
                    records.append(
                        budget_record(
                            self,
                            f"{plan.operation_id}/tool_batch",
                            evaluator,
                            exhaustion,
                            names if exhaustion is None else [],
                            source=plan.operation_id,
                        )
                    )
                    if exhaustion:
                        return records
            if plan._payload["purpose"] != "primary":
                return records
            calls = outcome.result.get("tool_calls", [])
            missing = [
                (i, call)
                for i, call in enumerate(calls)
                if f"{plan.operation_id}/attempt/{plan.attempt}/tool/{i}" not in self.state.operations
            ]
            if not missing:
                return records
            try:
                ContentRef.from_dict(plan._payload["request"])
            except (TypeError, ValueError):
                pass
            else:
                plan = self.hydrate_plan(plan)
                assert plan.operation_id is not None and plan.attempt is not None
            definition = self.hydrated_definition(turn.start)
            for i, call in missing:
                oid = f"{plan.operation_id}/attempt/{plan.attempt}/tool/{i}"
                context_labels = _plan_context_labels(plan)
                if context_labels is None:
                    planned = yield from plan_steps(
                        self,
                        oid,
                        call,
                        "interaction" if call["name"] == "ask_user" else "tool",
                        dependencies=[plan.operation_id],
                        capability=definition.capabilities.get(call["name"]),
                    )
                else:
                    planned = yield from plan_steps(
                        self,
                        oid,
                        call,
                        "interaction" if call["name"] == "ask_user" else "tool",
                        dependencies=[plan.operation_id],
                        capability=definition.capabilities.get(call["name"]),
                        context_labels=context_labels,
                    )
                records.append(planned)
        elif op.kind != "model" and context == "normal":
            evaluator = yield from live_budget_steps(self)
            if evaluator is not None:
                before = evaluator.snapshot()
                exhaustion = yield from evaluator.tool_batch_complete_steps(
                    operation_failed=outcome.result.get("status_code") == "ERROR"
                )
                if (yield OutcomeRead.SCOPE_CANCELLED) or (yield OutcomeRead.HOST_CANCELLED):
                    exhaustion = None
                if evaluator.snapshot() != before or exhaustion:
                    records.append(
                        budget_record(
                            self,
                            f"{plan.operation_id}/tool_complete/{plan.attempt}",
                            evaluator,
                            exhaustion,
                            source=plan.operation_id,
                        )
                    )
        return records
    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error


def yield_results_steps(
    self: CoreDriver, attempts: list[Attempt], item: InboxItem
) -> Generator[OutcomeRequest, Any, list[Record]]:
    try:
        records = []
        for a in attempts:
            assert a.plan.operation_id is not None and a.plan.attempt is not None
            # Resolve identity from retained bytes, then expose only owner-bound logical values below.
            stored_attempt = self.fold.state.operations[a.plan.operation_id].attempts[a.plan.attempt]
            stored_plan = stored_attempt.execution_plan
            plan = self.hydrate_plan(stored_plan)
            assert plan.operation_id is not None and plan.attempt is not None
            assert stored_attempt.wait is not None
            raw_handle = stored_attempt.wait["handle"]
            handle = (
                self.hydrate_parked_wait(plan.operation_id, plan.attempt, stored_attempt.wait)["handle"]
                if self.content_reader is not None
                else raw_handle
            )
            handles = child_handles(handle) if stored_attempt.child_handle else handle
            callback = yield LookupYieldCallback(plan, bool(stored_attempt.child_handle))
            metadata: dict[str, Any] = {"yield_reason": "steer"}
            if stored_attempt.child_handle:
                completed = self.fold.state.child_completions or {}

                def logical_payload(receipt: Record) -> dict[str, Any]:
                    if self.content_reader is None:
                        return receipt._payload["input"]["payload"]
                    try:
                        self.stored_record(receipt)
                    except RecordError:
                        return hydrate_input(self, InboxItem(**receipt._payload["input"])).payload
                    return hydrate_record(self, receipt)._payload["input"]["payload"]

                current_operation = (plan.operation_id, plan.attempt)
                logical_completed = {
                    key: logical_payload(receipt) for key, receipt in completed.items() if key[:2] == current_operation
                }
                handles = [
                    h
                    | {
                        "status": (
                            logical_completed[key]["status"]
                            if (key := (plan.operation_id, plan.attempt, h["session_id"])) in logical_completed
                            else "running"
                        )
                    }
                    | (
                        {k: logical_completed[key][k] for k in ("result", "terminal_seq", "terminal_digest")}
                        if key in logical_completed
                        else {}
                    )
                    for h in handles
                ]
                metadata["children"] = [{"session_id": h["session_id"], "status": h["status"]} for h in handles]
                metadata["running_children"] = [
                    h["session_id"]
                    for h in handles
                    if (plan.operation_id, plan.attempt, h["session_id"]) not in logical_completed
                ]
            result = ToolExecutionResult(
                plan._payload["request"]["id"],
                "Wait interrupted by new input; observed work has not been stopped.",
                metadata=metadata,
            )
            if stored_attempt.child_handle:
                result.content += "\n" + canonical_json_bytes(
                    {"children": metadata["children"], "running_children": metadata["running_children"]}
                ).decode("utf-8")
            if callback is not None:
                try:
                    rendered = yield InvokeYieldCallback(callback, plan, copy_json(handles))
                    if isinstance(rendered, YieldCallbackError):
                        raise rendered.error
                    validate_definitive_result(rendered)
                    validate_output_body(rendered)
                    if rendered.tool_call_id != result.tool_call_id or rendered.directive != ToolDirective.CONTINUE:
                        raise ValueError("invalid yield result")
                    canonical_json_bytes(rendered.to_dict())
                    result = rendered
                except Exception:
                    result.metadata["yield_callback_failed"] = True
            evidence = (f"steer/{item.input_id}",)
            if not stored_attempt.child_handle:
                provider_evidence = handle["evidence"]
                evidence += _provider_evidence(
                    list(provider_evidence) if isinstance(provider_evidence, tuple) else provider_evidence
                )
            records.extend(
                (
                    yield from completed_steps(
                        self,
                        stored_plan,
                        Definitive(result.to_dict(), evidence, output_labels=result.output_labels),
                        yielded_by=item.input_id,
                    )
                )
            )
        return records

    except StopIteration as error:
        raise _OutcomeStopIteration(error) from error
