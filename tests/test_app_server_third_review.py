"""Lease takeover and disconnected recovery through real App Server producers."""

from contextlib import ExitStack
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from test_app_server_distributed import node, request, submission, until_method
from test_app_server_review_regressions import record_output
from test_app_server_second_review import eventually, provider

from vv_agent import Agent, ScriptedModelProvider, function_tool
from vv_agent.app_server import ChannelTransport
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


def test_expiry_retry_survives_a_second_abandoned_holder(tmp_path, monkeypatch):
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", provider())
        assert "result" in request(server, 1, "thread/start", {"inputId": "thread"})
        first = server.kernel.store.acquire("thread", owner="holder-A", ttl_ms=2_000)
        assert first is not None
        messages = record_output(server, monkeypatch)
        takeovers = []
        worker = server.kernel._worker
        observe = worker.support.observe

        def takeover_before_claim(store):
            if not takeovers and store.lease_status("thread")[2] == 0:
                second = store.acquire("thread", owner="holder-B", ttl_ms=1_000)
                if second is not None:
                    takeovers.append((second, tuple(store.read_state("thread")[0].turns)))
            if observe is not None:
                observe(store)

        monkeypatch.setattr(worker, "support", replace(worker.support, observe=takeover_before_claim))
        receipt = request(server, 2, "turn/start", submission())["result"]
        assert receipt["accepted"]
        eventually(lambda: bool(takeovers))
        second, turns = takeovers[0]
        assert second.epoch > first.epoch and not turns
        eventually(lambda: bool(server.kernel.store.read_state("thread")[0].turns))
        server.run_adapter.join()
        assert server.kernel.store.read_state("thread")[0].turns["thread/turn/prompt"].ended
        assert not any(m.get("params", {}).get("code") == "lease_retry_exhausted" for m in messages)


def test_resume_before_lease_expiry_routes_fresh_takeover_approval(tmp_path, monkeypatch):
    committed_start, release_writer = Event(), Event()
    effects = []
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    models = ScriptedModelProvider.new(
        "test", "m", [LLMResponse("", [ToolCall("protected-call", "protected", {})]), LLMResponse("done")]
    )
    agent = Agent("test", "Use protected.", tools=[protected])
    path = tmp_path / "store"
    sid = "thread"
    with ExitStack() as stack:
        a = node(stack, path, "A", models, agent=agent, clock=clock)
        b = node(stack, path, "B", models, agent=agent, clock=clock)
        observer = node(stack, path, "observer", models, agent=agent, clock=clock)
        worker = observer.kernel._worker
        worker.support = replace(worker.support, drive=None, project=None, projection_consumers=())
        stack.callback(release_writer.set)
        build_claim_runtime = a.kernel._build_runtime_for_claim

        def stalled_runtime(store, session_id):
            runtime = build_claim_runtime(store, session_id)
            original_hook = runtime.hook

            def stop_after_turn_start(point, record):
                original_hook(point, record)
                if point == "after_commit" and record is not None and record.kind == "turn_started":
                    committed_start.set()
                    assert release_writer.wait(60), "A was not released from the committed turn start"

            runtime.hook = stop_after_turn_start
            return runtime

        monkeypatch.setattr(a.kernel, "_build_runtime_for_claim", stalled_runtime)
        thread = request(a, 1, "thread/start", {"inputId": sid})
        assert "result" in thread, f"A thread/start failed: {thread}"
        start = request(a, 2, "turn/start", submission(sid))
        assert "result" in start, f"A turn/start failed: {start}"
        tid = start["result"]["turnId"]
        assert committed_start.wait(15), "A did not reach the durable turn start"
        store = b.kernel.store
        state, rows, _ = store.read_state(sid)
        (started,) = (row for row in rows if row.record.kind == "turn_started")
        assert state.active_turn_id == tid and not state.operations
        a.processor.disconnect_connection("A")
        _, old_epoch, remaining = store.lease_status(sid)
        assert old_epoch == started.writer_epoch and remaining > 0

        b_messages = record_output(b, monkeypatch)
        observer_messages = record_output(observer, monkeypatch)
        resumed = request(b, 3, "thread/resume", {"threadId": sid})
        assert "result" in resumed, f"B thread/resume failed: {resumed}"
        watching = request(observer, 4, "thread/resume", {"threadId": sid})
        assert "result" in watching, f"Observer thread/resume failed: {watching}"
        assert b.kernel._has_armed_client_runtime(sid)
        assert (sid, tid) not in b.run_adapter._turn_connections
        assert store.lease_status(sid)[1:] == (old_epoch, remaining)

        # Keep A stopped at its durable cut while B's regular scan reaches lease expiry.
        now_ms += remaining

        def approval_parks():
            return [
                row
                for row in store.read(sid, after_seq=started.seq).records
                if row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "approval"
            ]

        eventually(lambda: bool(approval_parks()), timeout=15)
        (parked,) = approval_parks()
        assert parked.writer_epoch == old_epoch + 1 and parked.record.turn_id == tid
        request_id = parked.record._payload["handle"]["request_id"]
        assert not effects
        eventually(lambda: observer.run_adapter._notification_positions[sid].seq >= parked.seq)
        eventually(lambda: any(msg.get("method") == "approval/requested" for msg in observer_messages))
        eventually(lambda: b.run_adapter._notification_positions[sid].seq >= parked.seq)
        b_worker = b.kernel._worker
        b_worker.wait_idle(10)
        assert b_worker.wait_for_coordinate_pass(b_worker.coordinate_pass, 10)

        causal = [
            msg
            for msg in b_messages
            if msg.get("method") in {"approval/requested", "approval/request", "turn/completed"}
            or (msg.get("method") == "thread/status/changed" and msg["params"]["status"] == "approval_wait")
        ]
        methods = [msg["method"] for msg in causal]
        assert methods == [
            "approval/requested",
            "approval/request",
            "thread/status/changed",
            "turn/completed",
        ], f"B missed the new approval delivery for {request_id} at writer epoch {parked.writer_epoch}: {methods}"
        approval = causal[1]
        assert approval["id"] == request_id and approval["params"]["turnId"] == tid
        assert b.router.pending_server_request_count() == 1
        assert observer.router.pending_server_request_count() == 0

        b.processor.process_message("B", {"jsonrpc": "2.0", "id": request_id, "result": {"decision": "allow"}})
        terminal = until_method(observer, "turn/completed", timeout=15)
        assert terminal["params"]["turnId"] == tid and terminal["params"]["status"] == "completed"
        assert effects == ["once"]
        assert worker._drive_thread_ident is None
        assert (sid, tid) not in observer.run_adapter._turn_connections
        assert [msg["params"]["requestId"] for msg in observer_messages if msg.get("method") == "approval/requested"] == [
            request_id
        ]
        assert not any(
            msg.get("method") == "approval/request"
            or (msg.get("method") == "thread/status/changed" and msg["params"]["status"] == "approval_wait")
            for msg in observer_messages
        )


@pytest.mark.parametrize("trigger", ["retry", "wake"])
@pytest.mark.parametrize("approval", [False, True])
def test_disconnected_recovery_does_not_resubscribe_and_approval_is_durable(tmp_path, monkeypatch, trigger, approval):
    effects = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    models = (
        ScriptedModelProvider.new(
            "test", "m", [LLMResponse("", [ToolCall("protected-call", "protected", {})]), LLMResponse("done")]
        )
        if approval
        else provider()
    )
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", models, agent=Agent("test", "Answer.", tools=[protected]))
        now_ms = server.kernel._root_store.clock.now_ms()

        def bind_clock(app):
            # Every SQLite connection must see the same clock across takeover.
            root = app.kernel._root_store
            monkeypatch.setattr(root.clock, "now_ms", lambda: now_ms)
            root.connection.create_function("session_now_ms", 0, root.clock.now_ms)

        bind_clock(server)
        messages = record_output(server, monkeypatch)
        request(server, 1, "thread/start", {"inputId": "thread"})
        store = server.kernel.store
        holder = store.acquire("thread", owner="dead", ttl_ms=2_000)
        assert holder is not None
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        server.run_adapter.join()
        queued = store.read_input("thread", "prompt")
        assert queued is not None and queued.consumed_seq is None
        assert not store.read_state("thread")[0].turns
        server.processor.disconnect_connection("A")
        assert not server.router.is_registered("A")
        if trigger == "wake":
            assert store.release(holder)
            server.wake("thread")
        else:
            now_ms = holder.expires_at_ms
        eventually(lambda: bool(store.read_state("thread")[0].turns))
        server.run_adapter.join()
        assert server.state_manager.subscribers("thread") == set()
        assert server.run_adapter._notification_positions == {}

        if approval:
            assert effects == []
            eventually(lambda: server.run_adapter.public_thread_status("thread")["status"] == "approval_wait")
            ((_, _, wait),) = server.kernel.waits("thread")
            rid = wait["request_id"]
            other = node(stack, tmp_path / "store", "B", models, agent=server.host._agent)
            bind_clock(other)
            assert (
                request(
                    other, 3, "approval/resolve", {"threadId": "thread", "turnId": tid, "requestId": rid, "decision": "allow"}
                )["result"]
                == {}
            )
            input_id = f"approval/{rid}/answer"
            receipt = other.kernel.store.read_input("thread", input_id)
            assert receipt is not None and receipt.item.kind == "approval_answer"
            assert receipt.item.payload["request_digest"] == wait["request_digest"]
            other.run_adapter.join()
            # The node accepting the answer can finish its local join while
            # the other worker still owns the drive. Check shared durability.
            eventually(lambda: store.read_state("thread")[0].turns[tid].ended)
            state, rows, _ = store.read_state("thread")
            applied = state.applied_inputs[input_id]._payload
            assert applied["disposition"] == "applied" and applied["input"]["payload"]["decision"] == "approve"
            assert sum(row.record.kind == "op_started" and row.record.operation_id == wait["operation_id"] for row in rows) == 1
            (terminal,) = (row.record for row in rows if row.record.kind == "turn_ended" and row.record.turn_id == tid)
            assert terminal._payload["status"] == "completed"
            assert effects == ["once"]
        assert store.read_state("thread")[0].turns[tid].ended
        assert server.router.pending_server_request_count() == 0
        assert not any(m.get("method") == "approval/request" for m in messages)
        assert server.state_manager.subscribers("thread") == set()
        assert server.run_adapter._notification_positions == {}


@pytest.mark.parametrize("trigger", ["retry", "wake"])
def test_recovery_uses_a_registered_subscriber_after_original_disconnect(tmp_path, trigger):
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", provider())
        request(server, 1, "thread/start", {"inputId": "thread"})
        transport = ChannelTransport(connection_id="B", outbound_capacity=10000)
        server.router.register_transport(transport)
        peer = SimpleNamespace(transport=transport, processor=server.processor)
        request(peer, "init-B", "initialize", {"clientInfo": {"name": "B"}})
        request(peer, 2, "thread/resume", {"threadId": "thread"})
        holder = server.kernel.store.acquire("thread", owner="dead", ttl_ms=2_000)
        assert holder is not None
        tid = request(server, 3, "turn/start", submission())["result"]["turnId"]
        server.run_adapter.join()
        assert not server.kernel.store.read_state("thread")[0].turns
        server.processor.disconnect_connection("A")
        if trigger == "wake":
            assert server.kernel.store.release(holder)
            server.wake("thread")
        eventually(lambda: bool(server.kernel.store.read_state("thread")[0].turns))
        server.run_adapter.join()
        assert server.kernel.store.read_state("thread")[0].turns[tid].ended
        assert server.state_manager.subscribers("thread") == {"B"}
        assert until_method(peer, "turn/completed")["params"]["turnId"] == tid
