"""Retain the provenance of imported messages across ordinary turn boundaries."""

from pathlib import Path

import pytest

from vv_agent import Agent
from vv_agent.kernel._content import join_content_labels
from vv_agent.kernel._content_trust import SYSTEM_LABELS, UNKNOWN_LABELS, USER_LABELS, record_content_labels
from vv_agent.session._driver_scope import _Scope
from vv_agent.session.context import project_context
from vv_agent.session.kernel import _Driver, drive
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.runtime import Runtime, static_session_requirements
from vv_agent.types import Message

from .conftest import Database
from .test_content_trust_acceptance import _MODEL, _SESSION, _config, _driver, _stored

_NOTE = "The fixture table contains three rows."


@pytest.mark.parametrize("imported", [True, False], ids=["imported", "trusted"])
def test_cross_turn_history_preserves_model_and_memory_labels(
    database: Database, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, imported: bool
) -> None:
    agent = Agent("history-labels", "Compare the fixture notes.")
    config = _config(tmp_path, "http://127.0.0.1:1")
    attributes = {"seed": {"messages": [Message("user", _NOTE).to_dict()], "shared_state": {}}} if imported else None
    expected = join_content_labels(SYSTEM_LABELS, USER_LABELS)
    if imported:
        expected = join_content_labels(expected, UNKNOWN_LABELS)
    with _driver(database, tmp_path, agent, config) as surface:
        surface.create(_SESSION, str(tmp_path), attributes, strict_policy=True)
        requirements = static_session_requirements(agent, config, level=2, handler_version=surface.default_handler_version)
        surface.push(
            _SESSION,
            InboxItem(
                "observe",
                "user",
                {"content": {"text": "Compact", "metadata": {"request_compaction": True}, "app_server_compaction": {}}},
                feature_level=2,
                requirements=requirements,
            ),
        )
        runtime = surface.runtime(agent, config, session_id=_SESSION, store=surface.store)
        assert drive(surface.store, _SESSION, runtime=runtime, _one_turn=True)
        before = _stored(surface)
        assert before[-1].record.kind == "turn_ended"
        assert before[-1].record.payload["status"] == "completed"
        assert not any(row.record.kind in {"op_planned", "context_compacted"} for row in before)

        surface.push(
            _SESSION,
            InboxItem("continue", "user", {"content": "Compare the notes."}, feature_level=2, requirements=requirements),
        )
        ttl_ms = 60_000
        lease = surface.store.acquire(_SESSION, owner="label-check", ttl_ms=ttl_ms)
        assert lease is not None
        core = _Driver(surface.store, _SESSION, runtime, _Scope(lease, runtime, now_ms=lease.expires_at_ms - ttl_ms))
        try:
            assert core.step() and core.step()
            with core._logical_state_scope():
                turn_id = core.state.active_turn_id
                assert turn_id == f"{_SESSION}/turn/continue"
                assert core._task().initial_messages == []
                for compacted in (False, True):
                    source = project_context(core._logical_hydrated_records, core.state, compacted=compacted)
                    notes = [message._content_labels for message in source if message.content == _NOTE]
                    assert notes == ([UNKNOWN_LABELS] if imported else [])
                    assert [m._content_labels for m in source if m.role == "system"] == [SYSTEM_LABELS]

                observed = []
                original_endpoints = Runtime.eligible_model_endpoints
                original_definition = _Driver.hydrated_definition

                def capture_endpoints(self, client, model, preferred, labels, regions):
                    observed.append(labels)
                    return original_endpoints(self, client, model, preferred, labels, regions)

                def active_definition_only(self, record):
                    assert record.turn_id == turn_id
                    return original_definition(self, record)

                monkeypatch.setattr(Runtime, "eligible_model_endpoints", capture_endpoints)
                monkeypatch.setattr(_Driver, "hydrated_definition", active_definition_only)
                request = {"model": _MODEL, "messages": [Message("user", "Notes.").to_dict()], "tools": [], "metadata": {}}
                plans = [
                    core.plan(f"{turn_id}/model/{purpose}/fixture", request, "model", purpose=purpose)
                    for purpose in ("primary", "compaction", "session_memory")
                ]
                assert observed == [expected] * len(plans)

                # Publication computes slot labels while the driver is using the raw fold.
                core.state = core.fold.state
                for plan in plans:
                    labels = record_content_labels(core, plan, [], {})
                    assert labels == {"request": expected, "request.messages[0]": expected}
                saved = Record(
                    "saved",
                    "boundary_recorded",
                    _SESSION,
                    turn_id,
                    None,
                    None,
                    {"stage": "session_memory_saved", "data": {"state": {"entries": [{"content": "Three rows."}]}}},
                )
                assert record_content_labels(core, saved, [], {}) == {"session_memory_content[0]": expected}
        finally:
            core.scope.close()
            assert surface.store.release(core.scope.lease)
