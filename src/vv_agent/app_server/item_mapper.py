from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from vv_agent.app_server.protocol import ApprovalDecision, ApprovalRequestParams, ApprovalResolveParams, ThreadItem, WarningParams
from vv_agent.app_server.usage_projection import token_usage_to_wire
from vv_agent.events import (
    ApprovalRequestedEvent,
    ApprovalResolvedEvent,
    AssistantDeltaEvent,
    DiagnosticEvent,
    HostInteractionRequestedEvent,
    MemoryCompactCompleted,
    MemoryCompactStarted,
    ModelCallCompletedEvent,
    ModelCallFailedEvent,
    ModelCallStartedEvent,
    ModelToolCallProgressEvent,
    ReasoningDeltaEvent,
    RunCompletedEvent,
    RunEvent,
    RunFailedEvent,
    RunStartedEvent,
    RunStateChangedEvent,
    ToolCallCompletedEvent,
    ToolCallPlannedEvent,
    ToolCallStartedEvent,
)


@dataclass(frozen=True, slots=True)
class ItemProjection:
    item: ThreadItem | None = None
    notification_method: str | None = None
    notification_params: dict[str, Any] = field(default_factory=dict)
    additional_notifications: tuple[tuple[str, dict[str, Any]], ...] = ()
    leading_notifications: tuple[tuple[str, dict[str, Any]], ...] = ()
    terminal_turn: dict[str, Any] | None = None


def item_id_for_event(event: RunEvent) -> str:
    return f"item_{event.event_id}"


def map_run_event(
    event: RunEvent,
    *,
    thread_id: str,
    turn_id: str,
    approval_arguments: dict[str, Any] | None = None,
    sequence: int | None = None,
) -> ItemProjection:
    if isinstance(event, (MemoryCompactStarted, MemoryCompactCompleted)):
        requests = [key for key in event.metadata.get("requested_by", []) if re.fullmatch(r"compaction/[0-9a-f]{64}", key)]
        state = (
            "started"
            if isinstance(event, MemoryCompactStarted)
            else "failed"
            if event.metadata.get("compaction_error")
            else "completed"
        )
        return ItemProjection(
            additional_notifications=tuple(
                (
                    "contextCompaction/" + state,
                    {
                        "threadId": thread_id,
                        "turnId": turn_id,
                        "requestId": key,
                        "eventId": event.event_id + "/" + key,
                        "changed": event.changed if isinstance(event, MemoryCompactCompleted) else False,
                        "error": event.metadata.get("compaction_error"),
                    },
                )
                for key in requests
            )
        )
    if isinstance(event, DiagnosticEvent) and event.code == "provider_result_invalid":
        return ItemProjection(
            notification_method="error/warning",
            notification_params=WarningParams(message=event.code, code=event.code).to_dict(),
        )
    if isinstance(event, DiagnosticEvent) and event.code == "context_compaction_failed":
        return ItemProjection(
            additional_notifications=tuple(
                (
                    "contextCompaction/failed",
                    {
                        "threadId": thread_id,
                        "turnId": turn_id,
                        "requestId": key,
                        "eventId": event.event_id + "/" + key,
                        "changed": False,
                        "error": event.details["error"],
                    },
                )
                for key in event.details["request_ids"]
            )
        )
    if isinstance(event, (HostInteractionRequestedEvent, RunStateChangedEvent)):
        return ItemProjection()
    if isinstance(event, RunStartedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="userMessage",
            status="completed",
            payload={"text": event.input},
        )
        return _projection(item, "item/completed")
    if isinstance(event, AssistantDeltaEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="agentMessage",
            status="inProgress",
            payload={"delta": event.delta},
        )
        return _projection(item, "item/agentMessage/delta", {"delta": event.delta})
    if isinstance(event, ReasoningDeltaEvent):
        cycle_index = event.cycle_index if event.cycle_index is not None else 1
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="reasoning",
            status="inProgress",
            payload={
                "cycleIndex": cycle_index,
                **({"reasoningChars": event.reasoning_chars} if event.reasoning_chars is not None else {}),
            },
            item_id=_reasoning_item_id(event, cycle_index),
            sequence=sequence,
        )
        params = item.to_dict()
        params.update({"delta": event.delta, "cycleIndex": cycle_index})
        if event.reasoning_chars is not None:
            params["reasoningChars"] = event.reasoning_chars
        return ItemProjection(
            item=item,
            notification_method="item/reasoning/delta",
            notification_params=params,
            leading_notifications=(("item/started", _reasoning_lifecycle_item(item, status="started")),),
        )
    if isinstance(event, ModelToolCallProgressEvent):
        delta = {
            "toolCallId": event.tool_call_id,
            "toolCallIndex": event.tool_call_index,
            "toolName": event.tool_name,
            "argumentsChars": event.arguments_chars,
        }
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="toolCall",
            status="inProgress",
            payload={"toolCallId": delta["toolCallId"], "toolName": delta["toolName"]},
        )
        return _projection(item, "item/toolCall/delta", {"delta": delta})
    if isinstance(event, ModelCallCompletedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="modelCall",
            status="completed",
            payload={**_model_call_identity_payload(event), "usage": token_usage_to_wire(event.usage)},
        )
        return _projection(item, "item/completed")
    if isinstance(event, ModelCallFailedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="modelCall",
            status="failed",
            payload={
                **_model_call_identity_payload(event),
                "outcome": event.outcome,
                "usage": token_usage_to_wire(event.usage),
                "errorCode": event.error_code,
            },
        )
        return _projection(item, "item/completed")
    if isinstance(event, ModelCallStartedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="modelCall",
            status="started",
            payload=_model_call_identity_payload(event),
        )
        return _projection(item, "item/started")
    if event.type == "cycle_llm_response":
        assistant_message = event.metadata.get("assistant_message")
        if assistant_message:
            item = _item(
                event,
                thread_id=thread_id,
                turn_id=turn_id,
                item_type="agentMessage",
                status="completed",
                payload={"text": str(assistant_message)},
            )
            return _projection(item, "item/completed")
    if isinstance(event, ToolCallPlannedEvent):
        return ItemProjection()
    if isinstance(event, ToolCallStartedEvent):
        payload: dict[str, Any] = {"toolName": event.tool_name, "toolCallId": event.tool_call_id}
        tool_metadata = _tool_metadata_payload(event.tool_metadata)
        if tool_metadata is not None:
            payload["toolMetadata"] = tool_metadata
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="toolCall",
            status="started",
            payload=payload,
        )
        arguments = dict(event.arguments)
        return _projection(
            item,
            "item/started",
            additional_notifications=(("item/toolCall/delta", {**item.to_dict(), "delta": arguments}),),
        )
    if isinstance(event, ToolCallCompletedEvent):
        payload: dict[str, Any] = {
            "toolName": event.tool_name,
            "toolCallId": event.tool_call_id,
            "status": event.status,
            "directive": event.directive,
            "errorCode": event.error_code,
            "executionStarted": event.execution_started,
            "durationMs": event.duration_ms,
            "operationId": event.operation_id,
            "attempt": event.attempt,
            "result": event.metadata.get("tool_result"),
        }
        tool_metadata = _tool_metadata_payload(event.tool_metadata)
        if tool_metadata is not None:
            payload["toolMetadata"] = tool_metadata
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="toolCall",
            status=_tool_item_status(event.status),
            payload=payload,
        )
        return _projection(item, "item/completed")
    if isinstance(event, ApprovalRequestedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="approval",
            status="started",
            payload={
                "requestId": event.request_id,
                "toolName": event.tool_name,
                "toolCallId": event.tool_call_id,
                "message": event.message,
                "arguments": dict(approval_arguments or {}),
            },
        )
        return _projection(
            item,
            "item/started",
            additional_notifications=(
                (
                    "approval/requested",
                    ApprovalRequestParams(
                        thread_id=thread_id,
                        turn_id=turn_id,
                        request_id=event.request_id,
                        tool_call_id=event.tool_call_id,
                        tool_name=event.tool_name,
                        preview=event.message,
                        arguments=dict(approval_arguments or {}),
                    ).to_dict(),
                ),
            ),
        )
    if isinstance(event, ApprovalResolvedEvent):
        decision = ApprovalDecision.from_wire(event.action)
        approved = decision in {ApprovalDecision.ALLOW, ApprovalDecision.ALLOW_SESSION}
        reason = str(event.metadata.get("reason") or "")
        decision_metadata = dict(event.metadata.get("decision_metadata") or {})
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="approval",
            status="completed",
            payload={
                "requestId": event.request_id,
                "toolName": event.tool_name,
                "toolCallId": event.tool_call_id,
                "action": decision.value,
                "approved": approved,
                "reason": reason,
                "decisionMetadata": decision_metadata,
            },
        )
        return _projection(
            item,
            "item/completed",
            additional_notifications=(
                (
                    "approval/resolved",
                    ApprovalResolveParams(
                        thread_id=thread_id,
                        turn_id=turn_id,
                        request_id=event.request_id,
                        decision=decision,
                        reason=reason,
                        metadata=decision_metadata,
                    ).to_dict(),
                ),
            ),
        )
    if isinstance(event, RunCompletedEvent):
        terminal_turn = {"status": event.status, "finalOutput": event.final_output}
        if event.final_output is None:
            return ItemProjection(terminal_turn=terminal_turn)
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="agentMessage",
            status="completed",
            payload={"text": event.final_output},
        )
        return ItemProjection(
            item=item,
            notification_method="item/completed",
            notification_params=item.to_dict(),
            terminal_turn=terminal_turn,
        )
    if isinstance(event, RunFailedEvent):
        item = _item(
            event,
            thread_id=thread_id,
            turn_id=turn_id,
            item_type="error",
            status="completed",
            payload={"message": event.error},
        )
        return _projection(
            item,
            "item/completed",
            additional_notifications=(
                (
                    "error/warning",
                    WarningParams(
                        message=event.error,
                        code="run_failed",
                    ).to_dict(),
                ),
            ),
        )
    return ItemProjection()


def _tool_item_status(status: str) -> str:
    return {
        "started": "started",
        "success": "completed",
        "error": "failed",
        "wait_response": "inProgress",
    }.get(status, "completed")


def _model_call_identity_payload(
    event: ModelCallStartedEvent | ModelCallCompletedEvent | ModelCallFailedEvent,
) -> dict[str, Any]:
    return {
        "callId": event.call_id,
        "operationId": event.operation_id,
        "attempt": event.attempt,
        "operation": event.operation.value,
        "cycleIndex": event.cycle_index,
        "backend": event.backend,
        "model": event.model,
    }


def _tool_metadata_payload(metadata: Any) -> dict[str, Any] | None:
    if metadata is None:
        return None
    value = metadata.to_dict()
    return {
        "sideEffect": value["side_effect"],
        "idempotency": value["idempotency"],
        "terminal": value["terminal"],
        "capabilityTags": list(value["capability_tags"]),
        "costDimensions": list(value["cost_dimensions"]),
    }


def _item(
    event: RunEvent,
    *,
    thread_id: str,
    turn_id: str,
    item_type: str,
    status: str,
    payload: dict[str, Any],
    item_id: str | None = None,
    sequence: int | None = None,
) -> ThreadItem:
    return ThreadItem(
        item_id=item_id or item_id_for_event(event),
        thread_id=thread_id,
        turn_id=turn_id,
        item_type=item_type,
        status=status,
        payload=payload,
        created_at=event.created_at,
        updated_at=event.created_at,
        sequence=sequence,
    )


def _projection(
    item: ThreadItem,
    method: str,
    extra_params: dict[str, Any] | None = None,
    *,
    additional_notifications: tuple[tuple[str, dict[str, Any]], ...] = (),
) -> ItemProjection:
    params = item.to_dict()
    if extra_params:
        params.update(extra_params)
    return ItemProjection(
        item=item,
        notification_method=method,
        notification_params=params,
        additional_notifications=additional_notifications,
    )


def _reasoning_item_id(event: RunEvent, cycle_index: int) -> str:
    """Stable identity for one model cycle's reasoning item across deltas."""

    return f"item_{event.run_id}/reasoning/{cycle_index}"


def _reasoning_lifecycle_item(item: ThreadItem, *, status: str, sequence: int | None = None) -> dict[str, Any]:
    payload = {"cycleIndex": item.payload.get("cycleIndex")}
    if item.payload.get("reasoningChars") is not None:
        payload["reasoningChars"] = item.payload["reasoningChars"]
    lifecycle = ThreadItem(
        item_id=item.item_id,
        thread_id=item.thread_id,
        turn_id=item.turn_id,
        item_type="reasoning",
        status=status,
        payload=payload,
        created_at=item.created_at,
        updated_at=item.updated_at,
        sequence=sequence,
    )
    return lifecycle.to_dict()
