from types import SimpleNamespace
from typing import cast

import pytest

from vv_agent.kernel._content import ContentLabels, ContentRef
from vv_agent.kernel._label_values import Classification, SourceKind
from vv_agent.session import delegation
from vv_agent.session.records import Record
from vv_agent.session.reducer import ExecutionState
from vv_agent.session.runtime import Runtime
from vv_agent.session.store import SessionStore, StoredRecord
from vv_agent.types import AgentStatus, SubTaskOutcome

_CHILD = "child"
_TURN = "child/turn/start"
_EXPECTED = ContentLabels((SourceKind.INTERNAL, SourceKind.UNTRUSTED), Classification.RESTRICTED)


@pytest.fixture
def child_snapshot() -> tuple[ExecutionState, tuple[StoredRecord, ...], int]:
    start = Record("start", "turn_started", _CHILD, _TURN, None, None, {"input_ids": []})
    tool_ref = ContentRef("result", "a" * 64, 1, "k1", ContentLabels((SourceKind.UNTRUSTED,), Classification.INTERNAL))
    tool = Record("tool", "op_completed", _CHILD, _TURN, "work", 1, {"context": "normal", "result": tool_ref.to_dict()})
    memory_ref = ContentRef("memory", "d" * 64, 1, "k1", ContentLabels((SourceKind.INTERNAL,), Classification.RESTRICTED))
    compaction = Record("compact", "context_compacted", _CHILD, _TURN, None, None, {"replacement": [memory_ref.to_dict()]})
    reason = ContentRef("reason", "b" * 64, 1, "k1", ContentLabels())
    terminal = Record(
        "terminal", "turn_ended", _CHILD, _TURN, None, None, {"status": "failed", "reason": reason.to_dict(), "result": None}
    )
    later_ref = ContentRef("later", "c" * 64, 1, "k1", ContentLabels((SourceKind.SYSTEM,), Classification.INTERNAL))
    later = Record(
        "later", "op_completed", _CHILD, "later-turn", "later", 1, {"context": "normal", "result": later_ref.to_dict()}
    )
    state = cast(ExecutionState, SimpleNamespace(strict_policy=True, turns={_TURN: SimpleNamespace(start=start)}))
    rows = tuple(
        StoredRecord(record, seq, "commit", 1, 0) for seq, record in enumerate((start, tool, compaction, terminal, later), 1)
    )
    return state, rows, len(rows)


def test_background_terminal_status_labels_stop_at_projected_turn(child_snapshot):
    state, rows, _ = child_snapshot
    tasks = delegation.ChildTasks(cast(SessionStore, object()), "parent", cast(Runtime, object()))

    assert tasks._status_labels(_CHILD, state, rows, (), _TURN, False, has_todos=True) == _EXPECTED


def test_foreground_terminal_projection_keeps_todos_and_labels(child_snapshot, monkeypatch):
    store = cast(SessionStore, SimpleNamespace(read_state=lambda _: child_snapshot))
    runtime = cast(Runtime, object())
    attributes = {"child_admission": {"mode": "configured"}}
    created = Record("created", "session_created", _CHILD, None, None, None, {"attributes": attributes})
    created_row = StoredRecord(created, 1, "commit", 1, 0)
    monkeypatch.setattr(delegation, "_hydrated_records", lambda *_: (created_row,))
    monkeypatch.setattr(delegation, "reconstruct", lambda *_: runtime)
    child_outcome = SubTaskOutcome(
        _CHILD, "worker", AgentStatus.FAILED, error="Reference unavailable.", todo_list=[{"content": "Check inventory."}]
    )
    monkeypatch.setattr(delegation, "outcome", lambda *_, **__: child_outcome)
    plan = Record(
        "plan",
        "op_planned",
        "parent",
        "parent-turn",
        "delegate",
        1,
        {"request": {"id": "call-1", "arguments": {"agent_id": "worker", "task_description": "Check stock."}}},
    )

    projected = delegation.result_for_children(store, plan, [{"session_id": _CHILD, "turn_id": _TURN}], runtime)

    assert projected.metadata["todo_list"] == child_outcome.todo_list
    assert projected.metadata["error"] == child_outcome.error
    assert projected.output_labels == _EXPECTED
    assert "output_labels" not in projected.to_dict()
