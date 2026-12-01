"""Cold S1 recovery keeps raw structural folding separate from semantic validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from scripts import session_kernel_benchmark as benchmark
from vv_agent import Agent, RunConfig, function_tool
from vv_agent.config import ResolvedModelConfig
from vv_agent.kernel._content_publication import declared_content_ref
from vv_agent.kernel._hydration import MissingContentLink
from vv_agent.kernel._records import Record
from vv_agent.kernel._reducer import Fold, TransitionError, _operation, logical_operation_payloads
from vv_agent.kernel._state import Attempt, ExecutionState, Operation, Turn
from vv_agent.kernel._tool_values import ToolDirective, ToolExecutionResult, ToolResultStatus
from vv_agent.llm.scripted import ScriptedLLM
from vv_agent.memory import MemoryManager
from vv_agent.microcompaction import MicrocompactionPolicy
from vv_agent.runtime.hooks import BeforeMemoryCompactEvent
from vv_agent.session import _driver_recovery
from vv_agent.session.kernel import _Driver as SessionDriver
from vv_agent.session.kernel import drive
from vv_agent.session.projection import hydrate_record_payload, hydration_for_session_store, project_records
from vv_agent.session.records import InboxItem, digest
from vv_agent.session.runtime import Runtime
from vv_agent.types import LLMResponse, ToolCall
from vv_agent.workspace import MemoryWorkspaceBackend

from .conftest import open_store
from .helpers import (
    append_fixture_records,
    content_ref,
    create_fixture_session,
    fixture_content_reader,
    push_fixture_input,
    record,
    wrap_fixture_store,
)
from .test_compaction import SUMMARY, tool_history

SID = "s"
WORKSPACE = Path("/workspace")


def _runtime(database, store, llm: ScriptedLLM, tools=()) -> Runtime:
    return Runtime(
        agent=Agent("cold-recovery", "Resume the exact interaction.", tools=list(tools)),
        config=RunConfig(workspace=WORKSPACE, session_memory_enabled=False),
        resolved=ResolvedModelConfig("scripted", "scripted", "scripted", "scripted", []),
        llm=llm,
        heartbeat_store=lambda: open_store(database),
        content_reader=fixture_content_reader(store, SID),
    )


def _prepare_session(database) -> None:
    with open_store(database) as raw:
        raw.install_schema()
        store = wrap_fixture_store(raw)
        create_fixture_session(store, SID)
        push_fixture_input(store, SID, InboxItem("initial", "user", {"content": "start"}))


def _park_approval(database, effects: list[str]):
    @function_tool(needs_approval=True)
    def guarded() -> str:
        effects.append("ran")
        return "allowed"

    with open_store(database) as raw:
        store = wrap_fixture_store(raw)
        llm = ScriptedLLM([LLMResponse("", [ToolCall("guarded-call", "guarded", {})])])
        drive(store, SID, runtime=_runtime(database, store, llm, (guarded,)))
        return guarded, next(row for row in store.read(SID).records if row.record.kind == "op_parked")


@pytest.mark.postgres
@pytest.mark.parametrize("dependency", ["plain", "memory-noop", "old-host-history-hook", "micro"])
def test_closed_receipt_projection_matches_full_recovery_on_one_signed_prefix(database, store_backend, monkeypatch, dependency):
    del store_backend
    assert isinstance(database, str)
    authored = []
    provider_calls = []
    terminal_calls = []

    class HistoryHook:
        def before_memory_compact(self, event: BeforeMemoryCompactEvent):
            authored.append([message.to_dict() for message in event.messages])
            return event.messages

    class MemoryObserver:
        def before_compact(self, event):
            provider_calls.append(event.type)

        def after_compact(self, event):
            provider_calls.append(event.type)

    create_runtime = benchmark._benchmark_runtime
    turn_record = benchmark.turn_record

    def author_runtime(*args, **kwargs):
        runtime = create_runtime(*args, **kwargs)
        if dependency == "old-host-history-hook":
            runtime.hooks.hooks.append(HistoryHook())
        elif dependency == "memory-noop":
            runtime.config = replace(runtime.config, memory_providers=[MemoryObserver()])
            runtime.memory_manager = MemoryManager(compact_threshold=1, keep_recent_messages=100)
        elif dependency == "micro":
            runtime.config = replace(runtime.config, workspace_backend=MemoryWorkspaceBackend())
            runtime.memory_manager = MemoryManager(
                compact_threshold=1000,
                keep_recent_messages=1,
                microcompaction_policy=MicrocompactionPolicy(keep_recent_cycles=1),
            )
        return runtime

    def resume_runtime(*args, **kwargs):
        def hook(point, record):
            if point == "before_turn_end":
                terminal_calls.append(record.kind)

        return author_runtime(*args, **kwargs, hook=hook)

    def archived_tool_history(store, database, tid, text):
        turn = turn_record(store, database, tid, text)
        payload = turn.payload
        payload["definition"]["task"]["initial_messages"] = [message.to_dict() for message in tool_history()]
        return benchmark.make_record_before_publication("turn_started", session_id=SID, turn_id=tid, payload=payload)

    with monkeypatch.context() as patches, benchmark._open_store(database, install_schema=True) as store:
        patches.setattr(benchmark, "_benchmark_runtime", author_runtime)
        if dependency == "micro":
            patches.setattr(benchmark, "turn_record", archived_tool_history)
        seed = benchmark.seed_a12(store, database, turns=3, target_bytes_per_turn=4096)
        captured_head = store.verify_ledger(SID)
        prefix = store.read(SID).records
        historical_body = tuple(row.record.encode() for row in prefix)
        archive_ids = {row.record.record_id for row in prefix if row.record.turn_id in seed["turn_ids"]}
        active = [row.record for row in prefix if row.record.turn_id == seed["active_turn_id"]]
        dependencies = [r for r in active if r.kind in {"boundary_recorded", "context_compacted"} and r._payload["source_digest"]]
        assert [r.kind for r in dependencies] == {
            "plain": [],
            "memory-noop": [],
            "old-host-history-hook": ["boundary_recorded"],
            "micro": ["context_compacted"],
        }[dependency]
        if dependency == "memory-noop":
            markers = [
                row for row in prefix if row.record.turn_id == seed["active_turn_id"] and row.record.kind == "boundary_recorded"
            ]
            assert [row.record._payload["stage"] for row in markers] == ["memory_started", "memory_completed"]
            event = hydrate_record_payload(markers[-1], hydration_for_session_store(store, SID))["data"]["event"]
            assert event["mode"] == "none" and event["changed"] is False
            assert provider_calls == ["memory_compact_started", "memory_compact_completed"]
        if dependency == "old-host-history-hook":
            assert len(authored) == 1 and dependencies[0]._payload["stage"] == "before_memory"
        if dependency == "micro":
            assert dependencies[0]._payload["mode"] == "micro"
            assert len([r for r in active if r.kind == "op_planned"]) == 1
            assert dependencies[0]._payload["summary_operation_id"] is None

    select_archive = SessionDriver._archived_receipt_prefix
    logical_view = SessionDriver._logical_view
    completed = []
    notifications = []
    for use_scope in (False, True):
        selected = []

        def select(driver, hydration, *, scoped=use_scope, observed=selected):
            archived = select_archive(driver, hydration) if scoped else ()
            observed.extend(row.record.turn_id for row in archived)
            return archived

        def check_materialized(driver, **kwargs):
            assert not driver.runtime.hooks.has_hooks()
            view = logical_view(driver, **kwargs)
            if driver._logical_history_deferred:
                assert archive_ids.isdisjoint(driver._logical_frame_verified_record_ids)
                assert archive_ids.isdisjoint(driver._logical_deep_record_ids)
                assert archive_ids.isdisjoint(row.record.record_id for row in driver._logical_hydrated_records)
                assert archive_ids.isdisjoint(row.record.record_id for row in view.hydrated_records)
            return view

        with monkeypatch.context() as patches, benchmark._open_store(database) as store:
            patches.setattr(SessionDriver, "_archived_receipt_prefix", select)
            patches.setattr(SessionDriver, "_logical_view", check_materialized)
            if dependency == "memory-noop":
                patches.setattr(benchmark, "_benchmark_runtime", resume_runtime)
            elif dependency == "micro":
                patches.setattr(benchmark, "_benchmark_runtime", author_runtime)
            benchmark._drive_only(store, database)
            state, rows, _ = store.read_state(SID)
            assert state.active_turn_id is None
            assert tuple(row.record.encode() for row in rows[: captured_head[0]]) == historical_body
            assert [row.record.kind for row in rows[captured_head[0] :]] == ["usage_observed", "turn_ended"]
            assert store.verify_ledger(SID)[0] == captured_head[0] + 2
            completed.append(hydrate_record_payload(rows[-1], hydration_for_session_store(store, SID)))
            if dependency == "memory-noop":
                notifications.append(
                    [
                        event.to_dict()
                        for event in project_records(rows, hydration=hydration_for_session_store(store, SID))
                        if event.type.startswith("memory_compact_")
                    ]
                )
            expected_archive = (
                [turn_id for turn_id in seed["turn_ids"] for _ in range(2)]
                if use_scope and dependency in {"plain", "memory-noop"}
                else []
            )
            assert selected == expected_archive
            benchmark.reset_measured_records(store, seed["base_head"], seed["reset_state"])
            assert store.verify_ledger(SID) == captured_head
    assert completed[0] == completed[1]
    assert completed[1]["status"] == "completed", completed[1]
    assert completed[1]["result"] == "retained answer"
    if dependency == "memory-noop":
        assert terminal_calls == ["turn_ended", "turn_ended"]
        assert notifications[0] == notifications[1]
        assert (
            [event["type"] for event in notifications[1]]
            == provider_calls
            == [
                "memory_compact_started",
                "memory_compact_completed",
            ]
        )

    if dependency not in {"plain", "memory-noop"}:
        return
    seq, slot = (2, "definition") if dependency == "plain" else (markers[0].seq, "memory_event")
    with benchmark._open_store(database) as store:
        store._rows(
            "DELETE FROM sk_content_link WHERE tenant_id=%s AND session_id=%s AND record_seq=%s AND slot=%s",
            (store.tenant_id, SID, seq, slot),
        )
        with pytest.raises(MissingContentLink, match=f"record:{seq}/{slot}"):
            benchmark._drive_only(store, database)
        assert store.verify_ledger(SID) == captured_head


@pytest.mark.postgres
@pytest.mark.parametrize("input_kind", ["steer", "compaction"])
def test_resume_receipt_with_an_applied_active_input(database, store_backend, monkeypatch, input_kind):
    del store_backend
    assert isinstance(database, str)

    def selected(store, steps, **kwargs):
        runtime = benchmark._benchmark_runtime(database, steps, content_reader=fixture_content_reader(store, SID), **kwargs)
        runtime.memory_manager = MemoryManager(keep_recent_messages=1)
        return runtime

    with benchmark._open_store(database, install_schema=True) as store:
        create_fixture_session(store, SID)
        push_fixture_input(store, SID, InboxItem("initial", "user", {"content": "first question"}))
        drive(store, SID, runtime=selected(store, [LLMResponse("first answer " * 250)]))
        push_fixture_input(store, SID, InboxItem("next", "user", {"content": "second question"}))

        def cut_after_receipt(point, record):
            if point != "after_commit" or record is None:
                return
            if record.kind == "op_planned":
                request = {"metadata": {"request_compaction": True}, "app_server_compaction": {}}
                item = (
                    InboxItem("active", "steer", {"content": "clarification"})
                    if input_kind == "steer"
                    else InboxItem("active", "user", {"content": request})
                )
                push_fixture_input(store, SID, item)
            if record.kind == "op_completed":
                raise benchmark.ReceiptCut

        with pytest.raises(benchmark.ReceiptCut):
            drive(store, SID, runtime=selected(store, [LLMResponse("second answer")], hook=cut_after_receipt))
        state, prefix, _ = store.read_state(SID)
        head = store.verify_ledger(SID)
        assert state.active_turn_id is not None
        active = state.applied_inputs["active"]
        assert active.turn_id == state.active_turn_id
        assert active._payload["disposition"] == ("queued" if input_kind == "compaction" else "applied")
        assert prefix[-1].record.kind == "op_completed"

    select_archive = SessionDriver._archived_receipt_prefix

    def no_archive(driver, hydration):
        archived = select_archive(driver, hydration)
        assert not archived, [row.record.kind for row in archived]
        return archived

    def resume(request):
        assert any("first answer" in message.content for message in request.messages)
        if input_kind == "compaction":
            assert request.metadata["purpose"] == "compaction"
            return LLMResponse(SUMMARY)
        assert request.metadata["purpose"] == "primary"
        assert any(message.content == "clarification" for message in request.messages)
        return LLMResponse("final answer")

    with benchmark._open_store(database) as store:
        monkeypatch.setattr(SessionDriver, "_archived_receipt_prefix", no_archive)
        runtime = selected(store, [resume])
        drive(store, SID, runtime=runtime, expected_head=head)
        state, rows, _ = store.read_state(SID)
        assert state.active_turn_id is None
        assert not runtime.llm.steps
        assert rows[: len(prefix)] == prefix
        terminal = hydrate_record_payload(rows[-1], hydration_for_session_store(store, SID))
        assert terminal["status"] == "completed"
        assert terminal["result"] == ("second answer" if input_kind == "compaction" else "final answer")
        assert sum(row.record.kind == "context_compacted" for row in rows) == (input_kind == "compaction")


@pytest.mark.postgres
@pytest.mark.parametrize("resume_action", ["finish", "post-receipt-commit", "context-boundary"])
def test_closed_receipt_projection_reads_an_earlier_real_model_turn(database, store_backend, monkeypatch, resume_action):
    del store_backend
    assert isinstance(database, str)
    with benchmark._open_store(database, install_schema=True) as store:
        create_fixture_session(store, SID)
        push_fixture_input(store, SID, InboxItem("initial", "user", {"content": "first question"}))
        reader = fixture_content_reader(store, SID)
        drive(store, SID, runtime=benchmark._benchmark_runtime(database, [LLMResponse("first answer")], content_reader=reader))
        assert store.read_state(SID)[0].active_turn_id is None

        def after_receipt(point, record):
            if point == "after_commit" and record is not None and record.kind == "op_completed":
                raise benchmark.ReceiptCut

        push_fixture_input(store, SID, InboxItem("next", "user", {"content": "second question"}))
        runtime = benchmark._benchmark_runtime(
            database, [LLMResponse("second answer")], content_reader=reader, hook=after_receipt
        )
        with pytest.raises(benchmark.ReceiptCut):
            drive(store, SID, runtime=runtime)

        if resume_action == "post-receipt-commit":
            active_turn_id = store.read_state(SID)[0].active_turn_id
            append_fixture_records(
                store,
                SID,
                [record("usage_observed", tid=active_turn_id, meter_id="post-receipt")],
                commit_id="post-receipt-observation",
            )
            assert store.read(SID).records[-1].record.kind == "usage_observed"

    selected = []
    select_archive = SessionDriver._archived_receipt_prefix
    run_step = _driver_recovery.step

    def capture(driver, hydration):
        archive = select_archive(driver, hydration)
        selected.extend(row.record.kind for row in archive)
        return archive

    def read_archived_receipt(driver):
        if driver._logical_history_deferred:
            history = next(op for op in driver.state.operations.values() if op.turn_id != driver.state.active_turn_id)
            receipt = history.attempts[1].result
            assert receipt is not None
            ref = receipt._payload["result"]
            assert declared_content_ref(ref) is not None
            assert driver.hydrate_record_field(receipt, "result", ref)["content"] == "first answer"
            if resume_action == "context-boundary":
                messages = [message.to_dict() for message in driver.transcript()]
                driver.commit(
                    [
                        driver.boundary_record(
                            "before_memory",
                            "recovered-context",
                            {"messages": messages, "shared_state": {}},
                            source_digest=digest(messages),
                        )
                    ],
                    guarded=True,
                )
                return True
        return run_step(driver)

    with benchmark._open_store(database) as store:
        monkeypatch.setattr(SessionDriver, "_archived_receipt_prefix", capture)
        monkeypatch.setattr(_driver_recovery, "step", read_archived_receipt)
        benchmark._drive_only(store, database)
        state, rows, _ = store.read_state(SID)
        assert state.active_turn_id is None
        assert ("op_completed" in selected) == (resume_action != "post-receipt-commit")
        assert sum(row.record.kind == "boundary_recorded" for row in rows) == (resume_action == "context-boundary")
        assert hydrate_record_payload(rows[-1], hydration_for_session_store(store, SID))["result"] == "second answer"


@pytest.mark.persistent_store
def test_cold_approval_and_tool_result_resume_on_reopened_store(database, store_backend, monkeypatch: pytest.MonkeyPatch) -> None:
    del store_backend
    effects: list[str] = []
    _prepare_session(database)
    guarded, parked_row = _park_approval(database, effects)
    parked = parked_row.record
    assert declared_content_ref(parked.payload["handle"]["scope"]) is not None
    preflight_calls: list[tuple[str, ...]] = []
    original_preflight = SessionDriver._logical_preflight

    def spy_preflight(
        self: SessionDriver,
        new_records: list[Record],
        commit_records: list[Record],
        *,
        base_fold: Fold | None = None,
    ) -> None:
        assert base_fold is not None
        preflight_calls.append(tuple(new_record.kind for new_record in new_records))
        original_preflight(self, new_records, commit_records, base_fold=base_fold)

    monkeypatch.setattr(SessionDriver, "_logical_preflight", spy_preflight)

    with open_store(database) as raw:
        store = wrap_fixture_store(raw)
        hydration = hydration_for_session_store(store, SID)
        handle = hydrate_record_payload(parked_row, hydration)["handle"]
        push_fixture_input(
            store,
            SID,
            InboxItem(
                "approval-reply",
                "approval_answer",
                {
                    "operation_id": parked.operation_id,
                    "attempt": parked.attempt,
                    "request_id": handle["request_id"],
                    "request_digest": handle["request_digest"],
                    "scope": handle["scope"],
                    "decision": "approve",
                },
                target_turn_id=parked.turn_id,
                generation=0,
            ),
        )
        llm = ScriptedLLM([LLMResponse("complete")])
        drive(store, SID, runtime=_runtime(database, store, llm, (guarded,)))

        rows = store.read(SID).records
        applied = next(
            row.record
            for row in rows
            if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == "approval-reply"
        )
        completed = next(
            row.record for row in rows if row.record.kind == "op_completed" and row.record.operation_id == parked.operation_id
        )
        assert applied.payload["disposition"] == "applied"
        assert declared_content_ref(applied.payload["input"]["payload"]["scope"]) is not None
        assert declared_content_ref(completed.payload["result"]) is not None
        assert effects == ["ran"]
        assert any("input_applied" in kinds for kinds in preflight_calls)
        assert any(row.record.kind == "turn_ended" and row.record.payload["status"] == "completed" for row in rows)


@pytest.mark.persistent_store
def test_cold_user_wait_resumes_on_reopened_store(database, store_backend) -> None:
    del store_backend
    question = "Which environment?"
    _prepare_session(database)

    with open_store(database) as raw:
        store = wrap_fixture_store(raw)
        llm = ScriptedLLM([LLMResponse("", [ToolCall("ask", "ask_user", {"question": question})])])
        drive(store, SID, runtime=_runtime(database, store, llm))
        parked_row = next(row for row in store.read(SID).records if row.record.kind == "op_parked")
        assert declared_content_ref(parked_row.record.payload["interaction_result"]) is not None

    with open_store(database) as raw:
        store = wrap_fixture_store(raw)
        hydration = hydration_for_session_store(store, SID)
        parked = parked_row.record
        wait = hydrate_record_payload(parked_row, hydration)
        push_fixture_input(
            store,
            SID,
            InboxItem(
                "user-reply",
                "user",
                {"content": {"interaction_id": wait["handle"]["interaction_id"], "text": "production"}},
                target_turn_id=parked.turn_id,
                generation=0,
            ),
        )
        llm = ScriptedLLM([LLMResponse("complete")])
        drive(store, SID, runtime=_runtime(database, store, llm))

        rows = store.read(SID).records
        applied = next(
            row.record
            for row in rows
            if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == "user-reply"
        )
        assert applied.payload["disposition"] == "applied"
        assert declared_content_ref(applied.payload["input"]["payload"]["content"]) is not None
        assert not llm.steps
        assert any(row.record.kind == "turn_ended" and row.record.payload["status"] == "completed" for row in rows)


@pytest.mark.sqlite_file
def test_wrong_cold_approval_scope_is_rejected_before_dispatch(database, store_backend) -> None:
    del store_backend
    effects: list[str] = []
    _prepare_session(database)
    guarded, parked_row = _park_approval(database, effects)
    parked = parked_row.record

    with open_store(database) as raw:
        store = wrap_fixture_store(raw)
        hydration = hydration_for_session_store(store, SID)
        handle = hydrate_record_payload(parked_row, hydration)["handle"]
        dispatch_count = sum(row.record.kind == "op_started" for row in store.read(SID).records)
        push_fixture_input(
            store,
            SID,
            InboxItem(
                "wrong-approval",
                "approval_answer",
                {
                    "operation_id": parked.operation_id,
                    "attempt": parked.attempt,
                    "request_id": handle["request_id"],
                    "request_digest": handle["request_digest"],
                    "scope": ["wrong-tool-scope"],
                    "decision": "approve",
                },
                target_turn_id=parked.turn_id,
                generation=0,
            ),
        )
        drive(store, SID, runtime=_runtime(database, store, ScriptedLLM([]), (guarded,)))

        rows = store.read(SID).records
        applied = next(
            row.record
            for row in rows
            if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == "wrong-approval"
        )
        assert applied.payload["disposition"] == "rejected"
        assert sum(row.record.kind == "op_started" for row in rows) == dispatch_count
        assert effects == []


def _interaction_state() -> tuple[ExecutionState, Any]:
    plan = Record(
        "op/o/planned",
        "op_planned",
        SID,
        "t",
        "o",
        1,
        {
            "op_kind": "interaction",
            "purpose": None,
            "request": content_ref("ask-request"),
            "request_digest": "a" * 64,
            "context_version": "1",
            "dependencies": [],
            "tool": content_ref("ask-user-tool"),
            "idempotency_key": None,
            "budget_admission": None,
            "not_before_ms": None,
            "provider_binding": "function",
            "consumed_unknowns": [],
            "policy_decision": None,
        },
    )
    state = ExecutionState(session_id=SID, active_turn_id="t")
    state.turns["t"] = Turn(record("turn_started"))
    state.operations["o"] = Operation("t", "interaction", attempts={1: Attempt(plan)})
    logical_plan = plan.payload | {
        "request": {
            "id": "ask-call",
            "name": "ask_user",
            "arguments": {"question": "Which?"},
            "provider_binding": None,
        }
    }
    return state, logical_plan


@pytest.mark.parametrize("retained", [False, True])
def test_interaction_result_schema_follows_raw_vs_semantic_boundary(retained: bool) -> None:
    state, logical_plan = _interaction_state()
    plan = state.operations["o"].attempts[1].execution_plan
    if retained:
        interaction_result = content_ref("interaction-result")
    else:
        interaction_result = ToolExecutionResult(
            tool_call_id="wrong-call",
            content="Which?",
            status_code=ToolResultStatus.WAIT_RESPONSE,
            directive=ToolDirective.WAIT_USER,
        ).to_dict()
    parked = Record(
        "op/o/parked",
        "op_parked",
        SID,
        "t",
        "o",
        1,
        {
            "phase": "before_dispatch",
            "handle": {"kind": "user", "interaction_id": "q", "question": content_ref("question")},
            "interaction_result": interaction_result,
            "poll_at_ms": None,
            "deadline_ms": None,
        },
    )

    with logical_operation_payloads({plan.record_id: logical_plan}):
        if retained:
            _operation(state, parked)
            assert state.operations["o"].attempts[1].wait is not None
        else:
            with pytest.raises(TransitionError, match="invalid interaction result"):
                _operation(state, parked)
            assert state.operations["o"].attempts[1].wait is None


def test_malformed_interaction_result_ref_is_rejected_before_state_mutation() -> None:
    state, logical_plan = _interaction_state()
    plan = state.operations["o"].attempts[1].execution_plan
    malformed = content_ref("interaction-result") | {"mac": "not-a-hash"}
    parked = Record(
        "op/o/parked",
        "op_parked",
        SID,
        "t",
        "o",
        1,
        {
            "phase": "before_dispatch",
            "handle": {"kind": "user", "interaction_id": "q", "question": content_ref("question")},
            "interaction_result": malformed,
            "poll_at_ms": None,
            "deadline_ms": None,
        },
    )

    with (
        logical_operation_payloads({plan.record_id: logical_plan}),
        pytest.raises(TransitionError, match="malformed ContentRef"),
    ):
        _operation(state, parked)
    assert state.operations["o"].attempts[1].wait is None
