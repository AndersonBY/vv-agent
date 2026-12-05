"""The App Server retains model choices while a root turn is parked."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
from threading import Event

import pytest
from support.app_server_replay import app_server_replay
from support.interactions import text_action
from test_app_server_distributed import eventually, node, request, submission

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import DefaultAppServerHost
from vv_agent.interaction import derive_controller_command_id
from vv_agent.kernel._requirements import normalize_requirements
from vv_agent.kernel._sql import SQLStore
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.model import ModelError
from vv_agent.run_handle import RunHandle
from vv_agent.session import surfaces as session_surfaces
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.session.store import Conflict
from vv_agent.session.timing import SystemClock
from vv_agent.types import AgentStatus, LLMResponse, ToolCall


def test_parked_model_selection_keeps_public_wait_quiescent(tmp_path, monkeypatch):
    sid = "thread"
    provider = ScriptedModelProvider.new(
        "test",
        "a",
        [LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue?"})]), LLMResponse("done")],
    )
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", provider, agent=Agent("test", "Ask before continuing.", model="a"))
        kernel = server.kernel
        # A failed wait assertion must stop the worker before the node fixture drains it.
        stack.callback(kernel.close)
        assert "result" in request(server, 1, "thread/start", {"inputId": sid})
        turn_id = request(server, 2, "turn/start", submission(sid))["result"]["turnId"]
        handle = RunHandle(kernel, sid, turn_id, None, None)
        assert handle.result(timeout=20).status is AgentStatus.WAIT_USER
        ((_, _, wait),) = kernel.waits(sid)
        assert wait["kind"] == "user"

        worker, store = kernel._worker, kernel.store
        scan_paused = Event()
        with monkeypatch.context() as pause:
            # Capture the committed park and ready inbox before another claim can race the handle read.
            pause.setattr(worker, "_periodic_scan", lambda _store: scan_paused.set())
            worker.wake(sid)
            assert scan_paused.wait(20)
            park_head, park_epoch, remaining = store.lease_status(sid)
            assert park_epoch > 0 and remaining == 0
            choice = {"threadId": sid, "inputId": "select-b", "selection": {"model": "b", "route": {}}}
            assert request(server, 3, "thread/model/select", choice)["result"]["accepted"]
            (pending,) = store.peek_inbox(sid)
            assert pending.item.input_id == "select-b" and pending.consumed_seq is None
            assert handle.done(), "A pending model choice must leave the parked user wait observable."
            assert handle.result(timeout=0).status is AgentStatus.WAIT_USER

        with ThreadPoolExecutor(max_workers=1) as pool:
            joined = pool.submit(server.run_adapter.join)
            try:
                joined.result(timeout=20)
            except TimeoutError:
                worker.stop()
                raise
        assert store.lease_status(sid)[0] == park_head
        retained_choice = store.read_input(sid, "select-b")
        assert retained_choice is not None and retained_choice.consumed_seq is None

        action_id = "reply"
        reply = {"threadId": sid, "turnId": turn_id, "actionId": action_id, "action": text_action(wait["interaction"], "Yes")}
        assert request(server, 4, "turn/action", reply)["result"]["accepted"]
        result = handle.result(timeout=20)
        assert result.run_id == turn_id and result.final_output == "done"
        assert [call.model for call in result.token_usage.model_calls] == ["a", "b"]

        _, records, _ = store.read_state(sid)
        reply_id = "controller/" + derive_controller_command_id(sid, turn_id, action_id)
        by_input = [row for row in records if row.record.kind == "input_applied"]
        (answer,) = (row for row in by_input if row.record._payload["input"]["input_id"] == reply_id)
        (selected,) = (row for row in by_input if row.record._payload["input"]["input_id"] == "select-b")
        (terminal,) = (row for row in records if row.record.kind == "turn_ended")
        assert answer.record._payload["disposition"] == selected.record._payload["disposition"] == "applied"
        assert answer.seq < selected.seq < terminal.seq
        assert park_epoch < answer.writer_epoch <= selected.writer_epoch <= terminal.writer_epoch


@pytest.mark.parametrize("unavailable_model", [None, "b"], ids=["compatible", "unresolved"])
def test_cold_peer_restores_parked_root_applied_and_pending_model_routes(
    tmp_path, monkeypatch, unavailable_model, record_property
):
    _recover_parked_root(tmp_path, monkeypatch, unavailable_model, record_property, short_page=False)


@pytest.mark.parametrize("unavailable_model", [None, "c"], ids=["compatible", "unresolved"])
def test_cold_peer_restores_ready_model_beyond_first_inbox_page(tmp_path, monkeypatch, unavailable_model, record_property):
    _recover_parked_root(tmp_path, monkeypatch, unavailable_model, record_property, short_page=True)


def _drive_schedule(store, sid):
    (schedule,) = store._rows(
        "SELECT session_now_ms(),drive_retry_at_ms,next_drive_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s",
        (store.tenant_id, sid),
    )
    return schedule


def _timeout_state(server, sid, turn_id, reply_id):
    store = server.kernel.store
    state, rows, inbox_seq = store.read_state(sid)
    head, epoch, lease_remaining = store.lease_status(sid)
    now, retry_at, due_at = _drive_schedule(store, sid)
    inputs = store.peek_inbox(sid, through_input_seq=inbox_seq, limit=max(1, inbox_seq), ready_only=False)
    watched = {}
    for label, input_id in (("reply", reply_id), ("later", "later"), ("future", "future")):
        item = store.read_input(sid, input_id)
        applied = state.applied_inputs.get(input_id)
        if item is not None:
            watched[label] = {
                "seq": item.input_seq,
                "available_ms": item.item.available_ms,
                "consumed_seq": item.consumed_seq,
                "disposition": applied._payload["disposition"] if applied else None,
            }
    failure = server.kernel._errors.get(sid)
    worker_error = server.kernel._worker.last_error
    return {
        "head": head,
        "epoch": epoch,
        "lease_remaining_ms": lease_remaining,
        "db_now_ms": now,
        "wall_now_ms": SystemClock().now_ms(),
        "drive_retry_at_ms": retry_at,
        "next_drive_ms": due_at,
        "armed": server.kernel._has_armed_client_runtime(sid, turn_id=turn_id),
        "runnable": store.is_runnable(sid),
        "phase": state.phase,
        "active_turn": state.active_turn_id == turn_id,
        "wait_kinds": [wait["handle"]["kind"] for wait in state.waits.values()],
        "inbox": [(entry.input_seq, entry.item.kind, entry.item.available_ms) for entry in inputs],
        "watched_inputs": watched,
        "ledger_tail": [(row.seq, row.writer_epoch, row.record.kind) for row in rows[-12:]],
        "drive_error_type": type(failure.error).__name__ if failure else None,
        "worker_error_type": type(worker_error).__name__ if worker_error else None,
    }


def _recover_parked_root(tmp_path, monkeypatch, unavailable_model, record_property, *, short_page):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="a")
    sid, path = "thread", tmp_path / "store"
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)
    agent = Agent("test", "Ask at the first opportunity.", model="a")
    before = []
    after = []
    recovery_resolutions = []
    applied = {"model": "b", "route": {}}

    def ask(model_request):
        before.append(model_request.model)
        return LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue?"})])

    def finish(model_request):
        after.append(model_request.model)
        return LLMResponse("done")

    class ColdHost(DefaultAppServerHost):
        def resolve_model(self, request):
            model = request["model"]
            recovery_resolutions.append(model)
            if model == unavailable_model:
                raise ModelError(f"model {model} is unavailable on this host")
            return super().resolve_model(request)

    scenario = "cold_parked_root_model_page_cutoff" if short_page else "cold_parked_root_model_routing"
    with app_server_replay(scenario) as replay, ExitStack() as stack:
        mode = "switch" if short_page else replay.choose("parked/pending-selection", ["clear", "switch"])
        pending = None if mode == "clear" else {"model": "c", "route": {}}
        first_provider = ScriptedModelProvider.from_callback("test", "a", ask)
        first = node(stack, path, "A", first_provider, agent=agent, clock=clock)
        assert "result" in request(first, 1, "thread/start", {"inputId": sid})
        assert request(first, 2, "thread/model/select", {"threadId": sid, "inputId": "use-b", "selection": applied})["result"][
            "accepted"
        ]
        turn_id = request(first, 3, "turn/start", submission(sid))["result"]["turnId"]
        first.run_adapter.join()
        store = first.kernel.store
        state, _, _ = store.read_state(sid)
        assert state.active_turn_id == turn_id and before == ["b"]
        assert state.model_selection is not None and state.model_selection._payload["input"]["input_id"] == "use-b"
        applied_input = store.read_input(sid, "use-b")
        assert applied_input is not None and applied_input.consumed_seq is not None
        (selected_tag,) = normalize_requirements(applied_input.item.requirements).capabilities
        assert selected_tag not in state.turns[turn_id].start._payload["requirements"]["capabilities"]
        ((waiting_session, _, wait),) = first.kernel.waits(sid)
        assert waiting_session == sid and wait["kind"] == "user"
        form = wait["interaction"]
        assert form["turnId"] == turn_id
        replay.record("A parked the root on a tool reply after invoking applied model b")

        page_ids = ("clear-1", "clear-2")
        if short_page:
            for item_id in page_ids:
                selection = {"threadId": sid, "inputId": item_id, "selection": None}
                assert request(first, item_id, "thread/model/select", selection)["result"]["accepted"]
        assert request(first, 4, "thread/model/select", {"threadId": sid, "inputId": "later", "selection": pending})["result"][
            "accepted"
        ]
        delayed = {"model": "d", "route": {}}
        first.kernel.push(sid, InboxItem("future", "model_selection", {"selection": delayed}, available_ms=now_ms + 60_000))
        future = store.read_input(sid, "future")
        assert future is not None and future.consumed_seq is None
        future_requirements = normalize_requirements(future.item.requirements)
        (delayed_tag,) = future_requirements.capabilities
        with pytest.raises(Conflict, match="model selection handler does not match the current route"):
            first.kernel.push(
                sid,
                InboxItem(
                    "wrong-handler",
                    "model_selection",
                    {"selection": delayed},
                    feature_level=2,
                    requirements=replace(future_requirements, handler_version="handler/other"),
                ),
            )
        assert store.read_input(sid, "wrong-handler") is None
        worker = first.kernel._worker
        previous_pass = worker.coordinate_pass
        worker.wake(sid)
        assert worker.wait_for_coordinate_pass(previous_pass, timeout=10)
        worker.wait_idle(10)
        worker.stop()
        assert worker.join(5)
        parked, _, _ = store.read_state(sid)
        assert parked.active_turn_id == turn_id and parked.model_selection == state.model_selection
        later = store.read_input(sid, "later")
        assert later is not None and later.consumed_seq is None
        _, old_epoch, remaining = store.lease_status(sid)
        assert old_epoch > 0 and remaining == 0
        replay.record("A stopped after a worker scan left the later choice pending behind the reply")
        db_now, retry_at, due_at = _drive_schedule(store, sid)
        assert db_now == now_ms
        # Worker shutdown can defer a claim made just before it stopped.
        now_ms = max(db_now, retry_at)
        assert now_ms < future.item.available_ms
        source_failure = first.kernel._errors.get(sid)
        record_property(
            "app_server_handoff_schedule",
            json.dumps(
                {
                    "source_epoch": old_epoch,
                    "db_now_ms": db_now,
                    "wall_now_ms": SystemClock().now_ms(),
                    "drive_retry_at_ms": retry_at,
                    "next_drive_ms": due_at,
                    "cold_clock_ms": now_ms,
                    "drive_error_type": type(source_failure.error).__name__ if source_failure else None,
                },
                sort_keys=True,
            ),
        )

        second_provider = ScriptedModelProvider.from_callback("test", "a", finish)
        cold = node(
            stack,
            path,
            "B",
            second_provider,
            host=ColdHost(agent=agent, run_config=RunConfig(model_provider=second_provider)),
            clock=clock,
        )
        cold_worker = cold.kernel._worker

        def stop_cold():
            cold_worker.stop()
            assert cold_worker.join(5)

        stack.callback(stop_cold)
        assert selected_tag not in cold_worker.support.capabilities
        if short_page:
            ready_ids = [*page_ids, "later"]
            assert [entry.item.input_id for entry in store.peek_inbox(sid, limit=len(ready_ids))] == ready_ids
            page_size = int(replay.choose("parked/recovery-first-page-size", ["3", "2"]))
            peek = SQLStore.peek_inbox

            def short_unbounded_peek(sql, session_id, *, through_input_seq=None, limit=256, ready_only=True):
                if session_id == sid and through_input_seq is None and limit == 256 and ready_only:
                    limit = page_size
                return peek(sql, session_id, through_input_seq=through_input_seq, limit=limit, ready_only=ready_only)

            monkeypatch.setattr(session_surfaces, "_INBOX_PAGE_SIZE", page_size, raising=False)
            monkeypatch.setattr(SQLStore, "peek_inbox", short_unbounded_peek)
            first_page = [entry.item.input_id for entry in store.peek_inbox(sid)]
            assert first_page == ready_ids[:page_size]
            replay.record(f"Recovery first page contains {first_page}")
        action_id = "reply"
        params = {"threadId": sid, "turnId": turn_id, "actionId": action_id, "action": text_action(form, "Yes")}
        response = request(cold, 5, "turn/action", params)
        assert response["result"]["accepted"], response
        reply_id = "controller/" + derive_controller_command_id(sid, turn_id, action_id)
        assert store.read_input(sid, reply_id) is not None
        cold_worker.start()
        previous_pass = cold_worker.coordinate_pass
        cold_worker.wake(sid)
        assert cold_worker.wait_for_coordinate_pass(previous_pass, timeout=10)
        cold_worker.wait_idle(10)
        capabilities = cold_worker.support.capabilities
        assert "b" in recovery_resolutions
        assert delayed_tag not in capabilities
        later_tags = set(normalize_requirements(later.item.requirements).capabilities)
        if unavailable_model is not None:
            assert unavailable_model in recovery_resolutions
            denied_tags = {selected_tag} if unavailable_model == "b" else later_tags
            assert denied_tags.isdisjoint(capabilities)
            assert store.lease_status(sid)[1:] == (old_epoch, 0)
            accepted = store.read_input(sid, reply_id)
            assert accepted is not None and accepted.consumed_seq is None
            assert after == []
            replay.record(f"B kept the accepted reply pending when its host could not resolve model {unavailable_model}")
            return

        assert selected_tag in capabilities, "cold worker omitted the applied model required by the parked turn"
        if short_page and not later_tags <= set(capabilities):
            accepted = store.read_input(sid, reply_id)
            assert accepted is not None and accepted.consumed_seq is None
            assert store.lease_status(sid)[1:] == (old_epoch, 0) and after == []
            replay.record("B left the accepted reply pending without taking a lease or invoking a model")
        assert later_tags <= set(capabilities), "cold worker omitted a ready model beyond its first inbox page"
        try:
            eventually(lambda: store.read_state(sid)[0].turns[turn_id].ended, timeout=20)
        except AssertionError as exc:
            diagnostic: dict[str, object]
            try:
                diagnostic = _timeout_state(cold, sid, turn_id, reply_id)
            except Exception as diagnostic_error:
                diagnostic = {"diagnostic_error_type": type(diagnostic_error).__name__}
            diagnostic.update(
                source_epoch=old_epoch,
                applied_capability=selected_tag in capabilities,
                later_capabilities=later_tags <= set(capabilities),
                cold_model_calls=len(after),
            )
            details = json.dumps(diagnostic, sort_keys=True)
            record_property("app_server_cold_drive_timeout", details)
            exc.add_note(f"B cold drive timeout: {details}")
            raise
        finished, rows, _ = store.read_state(sid)
        (terminal,) = (row for row in rows if row.record.kind == "turn_ended")
        assert terminal.writer_epoch > old_epoch and project_result(store, sid, turn_id).final_output == "done"
        (answer,) = (
            row for row in rows if row.record.kind == "input_applied" and row.record._payload["input"]["input_id"] == reply_id
        )
        later = store.read_input(sid, "later")
        assert later is not None and later.consumed_seq is not None and answer.seq < later.consumed_seq
        assert (finished.model_selection is None) == (mode == "clear")
        assert after == (["a"] if mode == "clear" else ["c"])
        future = store.read_input(sid, "future")
        assert future is not None and future.consumed_seq is None
        replay.record("B claimed the parked turn, consumed the reply once, and applied the later choice for its next model call")
