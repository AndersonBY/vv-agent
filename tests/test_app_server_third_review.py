"""Lease takeover and disconnected recovery through real App Server producers."""

from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_app_server_distributed import node, request, submission, until_method
from test_app_server_review_regressions import record_output
from test_app_server_second_review import eventually, provider

from vv_agent import Agent, ScriptedModelProvider, function_tool
from vv_agent.app_server import ChannelTransport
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
