"""Pure durable-record -> existing RunEvent projection. Never executes or acknowledges."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Any

from vv_agent.budget import BudgetEnforcementBoundary, BudgetExhaustion, BudgetUsageSnapshot
from vv_agent.events import (
    AgentStartedEvent,
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    BudgetExhaustedEvent,
    BudgetSnapshotEvent,
    CycleStartedEvent,
    DiagnosticEvent,
    HandoffCompletedEvent,
    HandoffStartedEvent,
    HostInteractionRequestedEvent,
    HostInteractionResponseConsumedEvent,
    ModelCallCompletedEvent,
    ModelCallFailedEvent,
    ModelCallStartedEvent,
    ModelRetryDuplicateRiskEvent,
    OperationAmbiguousEvent,
    RunCancelledEvent,
    RunCompletedEvent,
    RunEvent,
    RunFailedEvent,
    RunStartedEvent,
    RunStateChangedEvent,
    SubRunCompletedEvent,
    SubRunStartedEvent,
    ToolCallCompletedEvent,
    ToolCallPlannedEvent,
    ToolCallStartedEvent,
    event_from_dict,
)
from vv_agent.interaction import HostInteractionRequest
from vv_agent.kernel._boundary_hydration import (
    SessionHydration,
    _lookup_input_owner,
    _retain_record_payload,
    hydrate_session_input,
    hydrate_session_input_payload,
    hydrate_session_record_payload,
    hydrate_session_records,
    hydrate_session_stored_record,
)
from vv_agent.kernel._boundary_hydration import (
    fold_hydrated_records as fold_hydrated_records,
)
from vv_agent.kernel._content import ContentRef
from vv_agent.kernel._hydration import HydrationError
from vv_agent.types import ModelCallOperation, ToolExecutionResult

from .children import child_handles
from .interactions import user_interaction
from .records import copy_json, digest
from .runtime import model_usage
from .store import StoredRecord
from .tool_results import project_tool_result


def _contains_content_ref(value: Any) -> bool:
    if isinstance(value, ContentRef):
        return True
    if isinstance(value, dict):
        return any(_contains_content_ref(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_content_ref(item) for item in value)
    return False


def hydration_for_store(store: Any, *, tenant_id: str, session_id: str) -> SessionHydration:
    return SessionHydration.from_store(store, tenant_id=tenant_id, session_id=session_id)


def hydration_for_session_store(store: Any, session_id: str) -> SessionHydration:
    tenant_id = getattr(store, "tenant_id", None)
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("session store requires a tenant binding for content hydration")
    return hydration_for_store(store, tenant_id=tenant_id, session_id=session_id)


hydrate_input_payload = hydrate_session_input_payload
hydrate_input = hydrate_session_input
hydrate_record_payload = hydrate_session_record_payload
hydrate_stored_record = hydrate_session_stored_record
hydrate_records = hydrate_session_records


def _hydrate_projection_stored_record(
    stored: StoredRecord,
    hydration: SessionHydration | None,
) -> StoredRecord:
    """Hydrate the fields read by event and span projection.

    ``op_planned.request`` and ``op_prepared.request`` are containers whose
    nested messages are unrelated to event and span projection. Decode those
    containers without following their message links. All other records retain
    the existing full hydration contract.
    """

    record = stored.record
    retained_body = record.encode()
    payload = hydrate_session_record_payload(
        stored,
        hydration,
        hydrate_nested=record.kind not in {"op_planned", "op_prepared"},
    )
    hydrated = replace(record, payload=payload)
    _retain_record_payload(hydrated, retained_body, payload)
    return replace(stored, record=hydrated)


@contextmanager
def projection_records_frame(
    records: Iterable[StoredRecord],
    hydration: SessionHydration | None,
) -> Iterator[tuple[StoredRecord, ...]]:
    """Hydrate one event batch inside one disposable frame."""

    sources = tuple(records)
    if not sources:
        yield ()
        return
    opener = getattr(getattr(hydration, "reader", None), "_read_frame", None)
    if not callable(opener):
        hydrated = {stored.seq: _hydrate_projection_stored_record(stored, hydration) for stored in sources}
        yield tuple(hydrated[stored.seq] for stored in sources)
        return
    with opener(
        record_seqs=(stored.seq for stored in sources),
        input_ids=(input_id for stored in sources if (input_id := _lookup_input_owner(stored.record)) is not None),
        validate_each_read=False,
    ) as reader:
        assert hydration is not None
        framed = replace(hydration, reader=reader, _validated_json_refs=set())
        hydrated = {stored.seq: _hydrate_projection_stored_record(stored, framed) for stored in sources}
        yield tuple(hydrated[stored.seq] for stored in sources)


def project_records(
    records: Iterable[StoredRecord],
    *,
    hydration: SessionHydration | None = None,
    approval_arguments: dict[str, dict[str, Any]] | None = None,
) -> list[RunEvent]:
    """Project a retained prefix. App Server item rendering can request private arguments by event ID."""
    with projection_records_frame(records, hydration) as hydrated_records:
        return _project_hydrated_records(hydrated_records, approval_arguments=approval_arguments)


def _project_hydrated_records(
    records: Iterable[StoredRecord], *, approval_arguments: dict[str, dict[str, Any]] | None = None
) -> list[RunEvent]:
    """Project records whose retained content links have already been verified and hydrated."""

    plans, events, turns = {}, [], {}
    approval_votes: dict[str, set[str]] = {}
    delegations: dict[tuple[str, int], dict] = {}
    interactions: dict[tuple[str, int], HostInteractionRequest] = {}
    compactions: dict[str, str | None] = {}
    for stored in records:
        r = stored.record
        key = (r.session_id, stored.seq, r.record_id)
        p = copy_json(r._payload)
        identity_digest = digest([r.session_id, r.record_id])
        common: dict[str, Any] = {
            "run_id": r.turn_id or r.session_id,
            "trace_id": r.turn_id or r.session_id,
            "session_id": r.session_id,
            "event_id": f"sk/{identity_digest}/event",
            "created_at": stored.created_ms / 1000,
            "metadata": {"session_seq": stored.seq},
        }
        if r.turn_id in turns:
            common["agent_name"] = turns[r.turn_id]["definition"].get("agent_name")
        event: RunEvent | None = None
        if r.kind in {"op_unknown", "input_applied"} and p.get("reason") == "provider_result_invalid":
            invalid_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/provider_result_invalid"}
            events.append(
                DiagnosticEvent(
                    **invalid_common,
                    level="warning",
                    code="provider_result_invalid",
                    details={
                        "operation_id": r.operation_id or p.get("target_operation_id"),
                        "attempt": r.attempt or p.get("input", {}).get("payload", {}).get("attempt"),
                    },
                )
            )
        if r.kind == "input_applied" and p["reason"] == "host compaction request" and p["disposition"] in {"queued", "applied"}:
            compactions[p["input"]["input_id"]] = r.turn_id
        if r.kind == "turn_started":
            for key in p["input_ids"]:
                if key in compactions:
                    compactions[key] = r.turn_id
            turns[r.turn_id] = p
            common["agent_name"] = p["definition"]["task"].get("metadata", {}).get("agent_name")
            if p["definition"]["task"].get("metadata", {}).get("vv_session", {}).get("input_blocked"):
                continue
            event = RunStartedEvent(**common, input=p["definition"]["task"]["user_prompt"])
            events.append(event)
            agent_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/agent"}
            event = AgentStartedEvent(**agent_common)
        elif r.kind == "turn_ended":
            remaining = [key for key, tid in compactions.items() if tid == r.turn_id]
            if remaining:
                failure_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/compaction_failed"}
                events.append(
                    DiagnosticEvent(
                        **failure_common,
                        level="warning",
                        code="context_compaction_failed",
                        details={"request_ids": remaining, "error": p["reason"] or p["status"]},
                    )
                )
            if p["status"] == "completed":
                completed_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/diagnostic"}
                events.append(
                    DiagnosticEvent(
                        **completed_common,
                        level="info",
                        code="run_completed",
                        details={"final_answer": p["result"], "completion_reason": p["reason"] or "no_tool_finish"},
                    )
                )
                event = RunCompletedEvent(**common, final_output=p["result"], status="completed")
            elif p["status"] in {"cancelled", "aborted"}:
                event = RunCancelledEvent(**common, reason=p["reason"] or p["status"])
            else:
                error = p["reason"] or "failed"
                if p["reason"] == "model_request_rejected":
                    error = f"{error}: {p['result']}"
                event = RunFailedEvent(**common, error=error, status="failed")
        elif r.kind == "boundary_recorded":
            data, stage = p["data"], p["stage"]
            if stage in {"memory_started", "memory_completed"}:
                if stage == "memory_completed":
                    for key in data["event"].get("metadata", {}).get("requested_by", []):
                        compactions.pop(key, None)
                event = event_from_dict(data["event"] | {"metadata": data["event"].get("metadata", {}) | common["metadata"]})
            elif stage == "after_cycle":
                code = (
                    "after_cycle_failed"
                    if data["error"]
                    else "after_cycle_steered"
                    if data["action"] == "steer"
                    else "after_cycle_decision"
                )
                event = DiagnosticEvent(
                    **common, level="info", code=code, details={k: data[k] for k in ("action", "disallow_tools", "error")}
                )
            elif stage == "budget":
                exhaustion = BudgetExhaustion.from_dict(data["exhaustion"]) if data["exhaustion"] else None
                boundary = (
                    exhaustion.enforcement_boundary
                    if exhaustion
                    else (
                        BudgetEnforcementBoundary.TOOL_BATCH_COMPLETE
                        if "/tool_complete/" in p["boundary_id"]
                        else BudgetEnforcementBoundary.TOOL_BATCH_PREFLIGHT
                        if p["boundary_id"].endswith("/tool_batch")
                        else BudgetEnforcementBoundary.TERMINAL
                        if p["boundary_id"] == "terminal"
                        else BudgetEnforcementBoundary.MODEL_CALL_COMPLETE
                        if "/complete/" in p["boundary_id"]
                        else BudgetEnforcementBoundary.RUN_START
                        if p["boundary_id"] == "run_start"
                        else BudgetEnforcementBoundary.CYCLE_START
                    )
                )
                kwargs: dict[str, Any] = common | {
                    "enforcement_boundary": boundary,
                    "budget_usage": BudgetUsageSnapshot.from_dict(data["usage"]),
                }
                event = (
                    BudgetExhaustedEvent(**kwargs, budget_exhaustion=exhaustion) if exhaustion else BudgetSnapshotEvent(**kwargs)
                )
            elif stage == "session_memory_saved":
                event = DiagnosticEvent(
                    **common, level="info", code="session_memory_saved", details={"entry_count": len(data["state"]["entries"])}
                )
        elif r.kind == "turn_parked":
            common["metadata"]["interaction"] = user_interaction(r.session_id, r.turn_id, turns[r.turn_id]["generation"], p)
            event = RunStateChangedEvent(**common, state="wait_user")
        elif r.kind == "input_applied" and p["disposition"] == "applied":
            item = p["input"]
            if item["kind"] == "control":
                action = item["payload"]["action"]
                event = RunStateChangedEvent(
                    **common,
                    state=action,
                    cancel_requested={"from": False, "to": True} if action in {"cancel", "abort", "close"} else None,
                )
            elif item["kind"] in {"approval_answer", "approval_vote"}:
                answer = item["payload"]
                plan = plans[(answer["operation_id"], answer["attempt"])]
                if item["kind"] == "approval_vote" and answer["decision"] == "allow_session":
                    voters = approval_votes.setdefault(answer["request_id"], set())
                    actor = item.get("actor", {})
                    subject_id = actor.get("subject_id") if isinstance(actor, dict) else None
                    if isinstance(subject_id, str):
                        voters.add(subject_id)
                    if len(voters) < answer.get("quorum", 1):
                        continue
                approval_common: dict[str, Any] = common | {
                    "metadata": common["metadata"]
                    | {"reason": answer.get("reason", ""), "decision_metadata": answer.get("metadata", {})}
                }
                event = ApprovalResolvedEvent(
                    **approval_common,
                    request_id=answer["request_id"],
                    tool_name=plan["request"]["name"],
                    tool_call_id=plan["request"]["id"],
                    action="allow" if answer["decision"] == "approve" else answer["decision"],
                )
            elif item["kind"] == "child_result":
                answer = item["payload"]
                parent_plan = plans[(answer["operation_id"], answer["attempt"])]
                marker = delegations.get((answer["operation_id"], answer["attempt"]), {})
                if marker.get("mode") == "handoff":
                    handoff_common = {k: v for k, v in common.items() if k != "agent_name"}
                    handoff_common["metadata"] = common["metadata"] | marker["metadata"]
                    event = HandoffCompletedEvent(
                        **handoff_common,
                        source_agent=common.get("agent_name") or "agent",
                        target_agent=marker["agent_name"],
                        tool_call_id=parent_plan["request"]["id"],
                        child_session_id=answer["session_id"],
                        child_run_id=answer["turn_id"],
                        status=answer["status"],
                    )
                else:
                    event = SubRunCompletedEvent(
                        **common,
                        parent_tool_call_id=parent_plan["request"]["id"],
                        child_session_id=answer["session_id"],
                        task_id=answer["turn_id"],
                        status=answer["status"],
                        final_output=str(answer["result"]),
                    )
            elif item["kind"] == "user" and p["target_wait_id"] and p["target_operation_id"] is None:
                event = RunStateChangedEvent(**common, state="running")
            elif item["kind"] == "user" and p["target_operation_id"]:
                plan = plans[(p["target_operation_id"], 1)]
                cycle = int(plan["dependencies"][0].rsplit("/", 1)[1])
                event = HostInteractionResponseConsumedEvent(
                    **common,
                    interaction_id=p["target_wait_id"],
                    logical_cycle=cycle,
                    operation_id=p["target_operation_id"],
                    tool_call_id=plan["request"]["id"],
                    request_digest=str(interactions[(p["target_operation_id"], 1)].request_digest),
                    command_id=item["input_id"],
                    response_digest=p["input_digest"],
                    cycle_index=cycle,
                )
        elif r.kind.startswith("op_"):
            assert r.operation_id is not None and r.attempt is not None
            key = (r.operation_id, r.attempt)
            if r.kind == "op_planned":
                plans[key] = p
            elif r.kind == "op_prepared":
                plans[key] = plans[key] | {"request": p["request"], "tool": p["tool"], "request_digest": p["request_digest"]}
            plan = plans[key]
            kind, request = plan["op_kind"], plan["request"]
            source = r.operation_id if kind == "model" else plan["dependencies"][0]
            cycle = (
                request.get("metadata", {})
                .get("vv_session", {})
                .get(
                    "cycle_index", int(source.rsplit("/", 1)[1]) if plan["purpose"] not in {"compaction", "session_memory"} else 1
                )
            )
            if kind != "model":
                cycle = plans[(source, 1)]["request"]["metadata"].get("vv_session", {}).get("cycle_index", cycle)
            if r.kind == "op_planned" and kind == "model" and plan["purpose"] == "primary" and r.attempt == 1:
                cycle_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/cycle"}
                events.append(CycleStartedEvent(**cycle_common, cycle_index=cycle))
            if r.kind == "op_completed" and kind == "model" and plan["purpose"] == "primary" and p["context"] == "normal":
                response_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/response"}
                events.append(
                    DiagnosticEvent(
                        **response_common,
                        cycle_index=cycle,
                        level="info",
                        code="cycle_llm_response",
                        details={
                            "assistant_message": p["result"].get("content", ""),
                            "tool_calls": p["result"].get("tool_calls", []),
                        },
                    )
                )
            if kind == "model":
                identity: dict[str, Any] = {
                    **common,
                    "call_id": f"{r.operation_id}/{r.attempt}",
                    "operation_id": r.operation_id,
                    "attempt": r.attempt,
                    "operation": {
                        "compaction": ModelCallOperation.MEMORY_COMPACTION,
                        "session_memory": ModelCallOperation.SESSION_MEMORY,
                        "output_repair": ModelCallOperation.OUTPUT_REPAIR,
                    }.get(plan["purpose"], ModelCallOperation.AGENT_CYCLE),
                    "metadata": common["metadata"] | {"purpose": plan["purpose"]},
                    "cycle_index": cycle,
                    "backend": request.get("metadata", {})
                    .get("vv_session", {})
                    .get("model_binding", {})
                    .get(
                        "backend",
                        turns[r.turn_id]["definition"].get("model_binding", {}).get("backend", plan["provider_binding"]),
                    ),
                    "model": request["model"],
                }
                if r.kind == "op_started":
                    event = ModelCallStartedEvent(**identity)
                elif r.kind == "op_completed":
                    if not p["execution_started"]:
                        event = ModelCallFailedEvent(
                            **identity,
                            outcome="definitive",
                            usage=model_usage(p["usage"]),
                            error_code=p["result"].get("error_code", "not_executed"),
                        )
                    elif p["result"].get("error_code"):
                        if p["result"].get("error_code") == "model_request_rejected":
                            identity["metadata"] = identity["metadata"] | {"model_rejection": p["result"]["rejection"]}
                        event = ModelCallFailedEvent(
                            **identity, outcome="definitive", usage=model_usage(p["usage"]), error_code=p["result"]["error_code"]
                        )
                    else:
                        event = ModelCallCompletedEvent(**identity, usage=model_usage(p["usage"]))
                elif r.kind == "op_unknown":
                    events.append(
                        ModelCallFailedEvent(
                            **identity, outcome="ambiguous", usage=model_usage(None), error_code="model_outcome_unknown"
                        )
                    )
                    common["event_id"] = f"sk/{identity_digest}/duplicate-risk"
                    event = ModelRetryDuplicateRiskEvent(
                        **common,
                        operation_id=r.operation_id,
                        operation_kind="model",
                        risk="duplicate_model_request_and_cost",
                        cycle_index=cycle,
                    )
            else:
                tool: dict[str, Any] = {"tool_name": request["name"], "tool_call_id": request["id"], "cycle_index": cycle}
                if r.kind in {"op_planned", "op_started"}:
                    if r.kind == "op_started":
                        diagnostic_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/diagnostic"}
                        events.append(
                            DiagnosticEvent(
                                **diagnostic_common,
                                cycle_index=cycle,
                                level="info",
                                code="tool_started",
                                details={
                                    "tool_name": request["name"],
                                    "tool_call_id": request["id"],
                                    "tool_arguments": request["arguments"],
                                },
                            )
                        )
                    cls = ToolCallPlannedEvent if r.kind == "op_planned" else ToolCallStartedEvent
                    event = cls(
                        **common, **tool, arguments=copy_json(request["arguments"]), tool_metadata=copy_json(plan["tool"]) or None
                    )
                elif r.kind == "op_completed":
                    projected_record = replace(r, payload=p)
                    object.__setattr__(projected_record, "_body", r.encode())
                    descriptor = project_tool_result(replace(stored, record=projected_record))
                    common["metadata"] = common["metadata"] | {"tool_result": descriptor}
                    result = ToolExecutionResult.from_dict(p["result"])
                    tool_result_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/diagnostic"}
                    events.append(
                        DiagnosticEvent(
                            **tool_result_common,
                            cycle_index=cycle,
                            level="info",
                            code="tool_result",
                            details=descriptor,
                        )
                    )
                    event = ToolCallCompletedEvent(
                        **common,
                        **tool,
                        status=result.status_code.value.lower(),
                        directive=result.directive.value,
                        error_code=result.error_code,
                        execution_started=p["execution_started"],
                        duration_ms=None,
                        operation_id=r.operation_id,
                        attempt=r.attempt,
                    )
                elif r.kind == "op_unknown":
                    event = OperationAmbiguousEvent(
                        **common,
                        operation_id=r.operation_id,
                        operation_kind="tool",
                        risk="tool_outcome_unknown",
                        cycle_index=cycle,
                        idempotency_support=(plan["tool"] or {}).get("idempotency", "unknown"),
                    )
                elif r.kind == "op_parked":
                    h = p["handle"]
                    if h["kind"] == "approval":
                        event = ApprovalRequestedEvent(**common, **tool, request_id=h["request_id"], message="Approval required")
                        if approval_arguments is not None:
                            arguments = request.get("arguments")
                            if type(arguments) is not dict or _contains_content_ref(arguments):
                                raise HydrationError("trusted approval arguments are unavailable")
                            approval_arguments[event.event_id] = deepcopy(arguments)
                    elif h["kind"] == "user":
                        common["metadata"]["interaction"] = user_interaction(
                            r.session_id,
                            r.turn_id,
                            turns[r.turn_id]["generation"],
                            p,
                            operation_id=r.operation_id,
                            attempt=r.attempt,
                        )
                        interaction = HostInteractionRequest(
                            interaction_id=h["interaction_id"],
                            logical_cycle=cycle,
                            operation_id=r.operation_id,
                            tool_call_id=request["id"],
                            prompt=h["question"],
                        )
                        interactions[key] = interaction
                        event = HostInteractionRequestedEvent(
                            **common,
                            interaction_id=h["interaction_id"],
                            logical_cycle=cycle,
                            operation_id=r.operation_id,
                            tool_call_id=request["id"],
                            request_digest=str(interaction.request_digest),
                            prompt=h["question"],
                            cycle_index=cycle,
                        )
                    elif h["kind"] == "child":
                        marker = p.get("delegation", {})
                        delegations[key] = marker
                        if marker.get("mode") == "handoff":
                            handoff_common = {k: v for k, v in common.items() if k != "agent_name"}
                            handoff_common["metadata"] = common["metadata"] | marker["metadata"]
                            event = HandoffStartedEvent(
                                **handoff_common,
                                source_agent=common.get("agent_name") or "agent",
                                target_agent=marker["agent_name"],
                                tool_call_id=request["id"],
                                child_session_id=h["session_id"],
                            )
                        else:
                            for index, member in enumerate(child_handles(h)):
                                child_common: dict[str, Any] = common | {"event_id": f"sk/{identity_digest}/child/{index}"}
                                events.append(
                                    SubRunStartedEvent(
                                        **child_common,
                                        parent_tool_call_id=request["id"],
                                        child_session_id=member["session_id"],
                                        task_id=member["turn_id"],
                                    )
                                )
                    else:
                        event = RunStateChangedEvent(**common, state="parked")
        if event is not None:
            events.append(event)
    for projected in events:
        object.__setattr__(projected, "version", "v6")
    return deepcopy(events)
