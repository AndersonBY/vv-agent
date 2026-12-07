"""Trust labels derived from the governed session's retained producer slots."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._canonical_json import canonical_json_bytes
from ._content import ContentLabels, ContentRef, effective_content_labels, join_content_labels
from ._content_publication import declared_content_ref
from ._label_values import Classification, SourceKind
from ._state import child_handles

if TYPE_CHECKING:
    from ._driver_planning import PlanningView
    from ._message_values import Message
    from ._prompt_values import PromptBundle, PromptSection
    from ._records import InboxItem, Record
    from ._store import StoredRecord

SYSTEM_LABELS = ContentLabels((SourceKind.SYSTEM,), Classification.INTERNAL)
USER_LABELS = ContentLabels((SourceKind.USER,), Classification.INTERNAL)
EXTERNAL_INPUT_LABELS = ContentLabels((SourceKind.USER, SourceKind.UNTRUSTED), Classification.INTERNAL)
UNKNOWN_LABELS = ContentLabels((SourceKind.UNTRUSTED,), Classification.INTERNAL)

type ContextMessageSources = dict[int, tuple[Message, bytes, ContentLabels]]


def session_memory_prompt_section(section: PromptSection) -> bool:
    return section.id == "session_memory" and section.source == "session.memory"


def host_prompt_text(bundle: PromptBundle) -> str:
    return "\n\n".join(section.text for section in bundle.sections if not session_memory_prompt_section(section))


def capture_context_message_sources(messages: Sequence[Message]) -> ContextMessageSources:
    """Keep source identity and bytes before a callback can replace or edit a message."""
    return {
        id(message): (message, canonical_json_bytes(message.to_dict()), message._content_labels)
        for message in messages
        if message._content_labels is not None
    }


def preserved_message_labels(
    sources: ContextMessageSources, messages: Sequence[Message], *, slot: str
) -> dict[str, ContentLabels]:
    remaining = sources.copy()
    labels = {}
    for index, message in enumerate(messages):
        source = remaining.pop(id(message), None)
        if source is not None and source[0] is message and source[1] == canonical_json_bytes(message.to_dict()):
            labels[f"{slot}[{index}]"] = source[2]
    return labels


def bind_context_replacement_labels(
    record: Record, sources: ContextMessageSources, messages: Sequence[Message], *, slot: str
) -> None:
    preserved = preserved_message_labels(sources, messages, slot=slot)
    aggregate = join_content_labels(*(labels for _, _, labels in sources.values()))
    object.__setattr__(record, "_w7_context_replacement", (preserved, aggregate))


def _replacement_labels(record: Record, inherited: ContentLabels) -> tuple[dict[str, ContentLabels], ContentLabels]:
    preserved, aggregate = getattr(record, "_w7_context_replacement", ({}, inherited))
    return preserved, join_content_labels(inherited, aggregate)


def input_content_labels(item: InboxItem) -> ContentLabels | None:
    if item.kind not in {"user", "steer", "follow_up"}:
        return None
    content = item.payload["content"]
    if isinstance(content, dict):
        messages = content.get("messages", ())
        if isinstance(messages, list) and any(
            isinstance(message, dict) and ("image_url" in message or "artifact_ref" in message) for message in messages
        ):
            return EXTERNAL_INPUT_LABELS
    return USER_LABELS


def retained_labels(value: Any) -> ContentLabels:
    reference = value if isinstance(value, ContentRef) else ContentRef.from_dict(value)
    return effective_content_labels(reference.labels)


def retained_request_labels(plan: Record) -> ContentLabels:
    return retained_labels(plan._payload["request"])


def applied_labels(payload: dict[str, Any]) -> ContentLabels | None:
    item = payload["input"]
    kind = item["kind"]
    if kind in {"user", "steer", "follow_up"}:
        return retained_labels(item["payload"]["content"])
    if kind in {"child_result", "provider_result"} and item["payload"].get("result") is not None:
        return retained_labels(item["payload"]["result"])
    return None


def retained_context_labels(records: Sequence[StoredRecord]) -> list[ContentLabels]:
    """Read labels from the producer-owned content slots of a verified prefix."""
    labels = []
    admitted = {input_id for row in records if row.record.kind == "turn_started" for input_id in row.record._payload["input_ids"]}
    for row in records:
        record = row.record
        payload = record._payload
        if record.kind == "input_applied" and (payload["disposition"] == "applied" or payload["input"]["input_id"] in admitted):
            if (label := applied_labels(payload)) is not None:
                labels.append(label)
        elif record.kind == "op_planned" and payload["op_kind"] == "model":
            labels.append(retained_request_labels(record))
        elif record.kind == "op_completed" and payload["context"] != "audit":
            labels.append(retained_labels(payload["result"]))
        elif record.kind == "op_parked" and payload.get("interaction_result") is not None:
            labels.append(retained_labels(payload["interaction_result"]))
        elif record.kind == "boundary_recorded" and payload["stage"] == "session_memory_saved":
            labels.extend(retained_labels(entry["content"]) for entry in payload["data"]["state"]["entries"])
        elif record.kind == "context_compacted":
            labels.extend(retained_labels(value) for value in payload["replacement"])
        elif record.kind == "boundary_recorded" and payload["stage"] in {"before_memory", "after_cycle"}:
            key = "messages" if payload["stage"] == "before_memory" else "steering_messages"
            labels.extend(retained_labels(value) for value in payload["data"][key])
    return labels


def effective_context_labels(view: PlanningView) -> ContentLabels:
    """Use the retained prefix so compaction and worker takeover cannot lower trust."""
    labels = [SYSTEM_LABELS]
    active_turn_id = view.state.active_turn_id
    if active_turn_id is not None:
        task = view.hydrated_definition(view.state.turns[active_turn_id].start).task
        if task.initial_messages or task.metadata.get("vv_session", {}).get("memory_initial_state", {}).get("entries"):
            labels.append(UNKNOWN_LABELS)
    labels.extend(retained_context_labels(view.records))
    aggregate = join_content_labels(*labels)
    if SourceKind.UNTRUSTED not in aggregate.source and any(
        view.context_history_task(turn.start).initial_messages
        for turn_id, turn in view.state.turns.items()
        if turn_id != active_turn_id
    ):
        aggregate = join_content_labels(aggregate, UNKNOWN_LABELS)
    return aggregate


def _attempt_request(view: PlanningView, plan: Record) -> Record:
    assert plan.operation_id is not None and plan.attempt is not None
    assert plan.operation_id in view.state.operations
    attempt = view.state.operations[plan.operation_id].attempts[plan.attempt]
    return view.stored_record(attempt.prepared or attempt.plan).record


def _batch_context_labels(view: PlanningView, earlier: list[Record], batch: dict[str, dict[str, ContentLabels]]) -> ContentLabels:
    labels = [effective_context_labels(view)]
    for source in earlier:
        if source.kind == "op_completed" and source._payload["context"] != "audit":
            labels.append(batch[source.record_id]["result"])
        elif (
            source.kind == "input_applied"
            and source._payload["disposition"] == "applied"
            and (label := applied_labels(source._payload)) is not None
        ):
            labels.append(label)
    return join_content_labels(*labels)


def record_content_labels(
    view: PlanningView, record: Record, earlier: list[Record], batch: dict[str, dict[str, ContentLabels]]
) -> dict[str, ContentLabels]:
    """Assign labels only to explicitly producer-owned positions."""
    payload, kind = record._payload, record.kind
    if kind == "op_planned":
        if payload["op_kind"] == "model":
            if declared_content_ref(payload["request"]) is not None:
                return {}
            request = payload["request"]
            labels = effective_context_labels(view)
            messages = {f"request.messages[{index}]": labels for index, _ in enumerate(request["messages"])}
            messages.update(getattr(record, "_w7_message_labels", {}))
            return messages | {"request": join_content_labels(labels, *messages.values())}
        for dependency in payload["dependencies"]:
            for source in reversed(earlier):
                if source.kind == "op_completed" and source.operation_id == dependency:
                    return {"request": batch[source.record_id]["result"]}
            parent = view.state.operations.get(dependency)
            if parent is not None:
                result = parent.attempts[parent.selected_attempt or max(parent.attempts)].result
                if result is not None:
                    return {"request": retained_labels(view.stored_record(result).record._payload["result"])}
        return {"request": _batch_context_labels(view, earlier, batch)}
    if kind == "op_prepared":
        labels = retained_request_labels(_attempt_request(view, record))
        if (extra := getattr(record, "_w7_result_labels", None)) is not None:
            return {"request": labels, "hook_result": join_content_labels(labels, extra)}
        return {"request": labels, "hook_result": labels}
    if kind in {"op_completed", "op_parked"}:
        slot = "interaction_result" if kind == "op_parked" else "result"
        if kind == "op_parked" and payload.get(slot) is None:
            return {}
        plan = _attempt_request(view, record)
        labels = retained_request_labels(plan)
        if plan._payload["op_kind"] == "model":
            return {slot: labels}
        tool = view.hydrate_record_field(plan, "tool", plan._payload["tool"]) if plan._payload["tool"] else {}
        declaration = ContentLabels(
            (SourceKind(tool.get("output_source", SourceKind.UNTRUSTED)),),
            Classification(tool.get("output_classification", Classification.INTERNAL)),
        )
        inherited = [labels, declaration]
        if plan.kind == "op_prepared" and plan._payload["hook_result"] is not None:
            inherited.append(retained_labels(plan._payload["hook_result"]))
        if (extra := getattr(record, "_w7_result_labels", None)) is not None:
            inherited.append(extra)
        sources = earlier
        if kind == "op_completed":
            assert record.operation_id is not None and record.attempt is not None
            attempt = view.state.operations[record.operation_id].attempts[record.attempt]
            if attempt.child_handle:
                completions = view.state.child_completions or {}
                sources = earlier.copy()
                for child in child_handles(attempt.child_handle):
                    receipt = completions.get((record.operation_id, record.attempt, child["session_id"]))
                    if receipt is not None:
                        sources.append(view.stored_record(receipt).record)
        for source in sources:
            if source.kind != "input_applied":
                continue
            source_payload = source._payload
            if source_payload["disposition"] != "applied" or source_payload["target_operation_id"] != record.operation_id:
                continue
            item = source_payload["input"]
            if kind == "op_completed" and item["kind"] == "child_result" and item["payload"]["attempt"] != record.attempt:
                continue
            if (label := applied_labels(source_payload)) is not None:
                inherited.append(label)
        return {slot: join_content_labels(*inherited)}
    if kind == "boundary_recorded" and payload["stage"] == "session_memory_saved":
        labels = _batch_context_labels(view, earlier, batch)
        return {f"session_memory_content[{index}]": labels for index, _ in enumerate(payload["data"]["state"]["entries"])}
    if kind == "context_compacted":
        retained, labels = _replacement_labels(record, _batch_context_labels(view, earlier, batch))
        return {
            f"replacement[{index}]": join_content_labels(labels, UNKNOWN_LABELS) if value["role"] == "system" else labels
            for index, value in enumerate(payload["replacement"])
        } | retained
    if kind == "boundary_recorded" and payload["stage"] == "before_memory":
        retained, inherited = _replacement_labels(record, _batch_context_labels(view, earlier, batch))
        labels = join_content_labels(inherited, UNKNOWN_LABELS)
        defaults = {f"message[{index}]": labels for index, _ in enumerate(payload["data"]["messages"])}
        return defaults | retained
    if kind == "boundary_recorded" and payload["stage"] == "after_cycle":
        labels = _batch_context_labels(view, earlier, batch)
        return {f"message[{index}]": labels for index, _ in enumerate(payload["data"]["steering_messages"])}
    if kind == "turn_ended":
        return {"turn_ended_result": _batch_context_labels(view, earlier, batch)}
    return {}
