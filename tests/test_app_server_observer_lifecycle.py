"""W4 App Server observation ownership and coordinator lifecycle regressions."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from session.app_server_s1_helpers import declared_content_ref
from session.test_app_server_providers import THREAD as PROVIDER_THREAD
from session.test_app_server_providers import TURN as PROVIDER_TURN
from session.test_app_server_providers import BusinessDB, JobsProvider
from session.test_app_server_providers import Server as ProviderServer
from support import FixedModelProvider
from support.app_server_replay import AppServerReplay, app_server_replay
from test_app_server_distributed import node as _distributed_node
from test_app_server_distributed import request, submission

from vv_agent import Accepted, Agent, ScriptedModelProvider, function_tool
from vv_agent.app_server import AppServer, ChannelTransport
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._provider_outcomes import ProviderResultInvalid
from vv_agent.llm import ScriptedLLM
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.session.records import InboxItem
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


def node(stack, path, connection, provider, *, agent=None, content_key_provider=None, clock=None):
    server = _distributed_node(
        stack,
        path,
        connection,
        provider,
        agent=agent,
        content_key_provider=content_key_provider,
        clock=clock,
    )
    # Static App Server bootstrap persists level-2 sessions. These shared
    # SQLite fixtures install the default level-1 schema directly.
    server.kernel._root_store._rows("UPDATE sk_settings SET write_level=? WHERE singleton=1", (2,))
    return server


def _eventually(predicate: Callable[[], bool], timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    assert predicate()


def _observer_node(stack: ExitStack, path: Path, connection: str, provider, *, clock=None):
    server = node(stack, path, connection, provider, clock=clock)
    support = replace(
        server.kernel._worker.support,
        drive=None,
        project=None,
        projection_consumers=(),
    )
    server.kernel._worker.support = support
    assert server.kernel._worker.support.observe is not None
    return server


def _drain(transport: ChannelTransport, *, timeout: float = 0.0) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    deadline = time.monotonic() + timeout
    while True:
        remaining = max(0.0, deadline - time.monotonic())
        try:
            messages.append(transport.receive_outbound(timeout=remaining))
        except queue.Empty:
            return messages
        if timeout == 0:
            deadline = time.monotonic()


def _until(
    transport: ChannelTransport,
    predicate: Callable[[dict[str, Any]], bool],
    timeout: float = 5,
    *,
    messages: list[dict[str, Any]] | None = None,
):
    messages = [] if messages is None else messages
    for message in messages:
        if predicate(message):
            return message, messages
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            message = transport.receive_outbound(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            break
        messages.append(message)
        if predicate(message):
            return message, messages
    raise AssertionError(f"Timed out waiting for outbound message; got {messages!r}")


def _send(server, transport: ChannelTransport, payload: dict[str, Any]) -> None:
    transport.send_inbound(payload)
    server.processor.process_next(transport)


def _request_with_messages(server, transport: ChannelTransport, request_id: Any, method: str, params: dict[str, Any]):
    _send(
        server,
        transport,
        {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params},
    )
    return _until(transport, lambda message: message.get("id") == request_id)


def _resolved_model() -> ResolvedModelConfig:
    endpoint = EndpointConfig(endpoint_id="fake", api_key="k", api_base="https://example.invalid/v1")
    return ResolvedModelConfig(
        backend="test",
        requested_model="test-model",
        selected_model="test-model",
        model_id="test-model",
        endpoint_options=[EndpointOption(endpoint=endpoint, model_id="test-model")],
    )


def _approval_node(stack: ExitStack, path: Path, connection: str, calls: list[str], *, clock=None):
    @function_tool(needs_approval=True)
    def protected() -> str:
        calls.append("ran")
        return "allowed"

    llm = ScriptedLLM(
        steps=[
            LLMResponse("", [ToolCall("protected", "protected", {})]),
            LLMResponse("done"),
        ]
    )
    provider = FixedModelProvider(llm, _resolved_model())
    return node(
        stack,
        path,
        connection,
        provider,
        agent=Agent("test", "Use protected.", tools=[protected]),
        clock=clock,
    )


def _lifecycle(messages: list[dict[str, Any]]) -> list[tuple[str, str]]:
    return [
        (cast(str, message["method"]), cast(dict[str, Any], message["params"])["turnId"])
        for message in messages
        if message.get("method") in {"turn/started", "turn/completed"}
    ]


def _create_level2_provider_thread(provider_server) -> None:
    kernel = provider_server.server.kernel
    kernel._next_session_requirements = static_session_requirements(
        provider_server.host._agent,
        provider_server.host._run_config,
        handler_version="1",
    )
    kernel.create(
        PROVIDER_THREAD,
        "/fixture",
        attributes={"app_server": {"agent_key": "default", "cwd": None, "metadata": {}}},
        principal={
            "tenant_id": kernel.tenant_id,
            "subject_id": "app-server",
            "subject_kind": "service",
            "attributes": {"role": "app-server"},
        },
    )


class _ProviderSetupClock(SystemClock):
    def __init__(self) -> None:
        self._setup_ms = super().now_ms()
        self._offset_ms: int | None = None

    def now_ms(self) -> int:
        offset_ms = self._offset_ms
        return self._setup_ms if offset_ms is None else super().now_ms() + offset_ms

    def release_at(self, poll_at_ms: int) -> None:
        self._offset_ms = poll_at_ms - super().now_ms()


@pytest.fixture
def provider_setup_clock() -> _ProviderSetupClock:
    return _ProviderSetupClock()


def _start_invalid_provider_wait(provider_server, business, clock: _ProviderSetupClock):
    _create_level2_provider_thread(provider_server)
    provider_server.start()
    wait = provider_server.attempt().wait
    assert business.count("query") == 0
    business.setting("invalid", "call")
    business.finish()
    # Let the coordinator make the initial query before any explicit retry.
    clock.release_at(wait["poll_at_ms"])
    provider_server.server.wake(PROVIDER_THREAD)
    _, warning_messages = _until(
        provider_server.transport,
        lambda message: (
            message.get("method") == "error/warning" and message.get("params", {}).get("code") == "provider_result_invalid"
        ),
    )
    provider_server.messages.extend(warning_messages)
    failure = provider_server.server.kernel._errors[PROVIDER_THREAD]
    assert isinstance(failure.error, ProviderResultInvalid) and failure.terminal
    _eventually(lambda: failure.warning_sent is True)
    attempt = provider_server.attempt()
    assert attempt.state == "parked" and attempt.unknown is None
    assert attempt.wait["handle"] == wait["handle"]
    assert business.count("submit") == business.count("effect") == business.count("query") == 1
    return wait["handle"], failure


def _provider_invalid_warning_count(messages: list[dict[str, Any]]) -> int:
    return sum(
        message.get("method") == "error/warning" and message.get("params", {}).get("code") == "provider_result_invalid"
        for message in messages
    )


def _callback_for_business_job(business, *, input_id: str):
    connection = business.connect()
    try:
        keys = [row[0] for row in connection.execute("SELECT key FROM jobs").fetchall()]
    finally:
        connection.close()
    assert len(keys) == 1
    provider = JobsProvider(business)
    plan, _ = business.job(keys[0])
    return provider.callback(provider.handle(plan, keys[0]), input_id=input_id)


def _tx_push_provider_result(provider_server, item) -> None:
    kernel = provider_server.server.kernel
    with provider_server.server.kernel.store.atomic() as tx:
        kernel._push_in_transaction(
            tx,
            PROVIDER_THREAD,
            item,
            actor_subject_id="provider",
        )
    stored = kernel.store.read_input(PROVIDER_THREAD, item.input_id).item
    assert stored.actor is not None
    assert declared_content_ref(stored.actor["attributes"]) is not None
    assert declared_content_ref(stored.payload["result"]) is not None
    assert declared_content_ref(stored.payload["usage"]) is not None
    provider_server.server.wake(PROVIDER_THREAD)


class _YieldOnSteerJobsProvider(JobsProvider):
    def submit(self, plan, *, context):
        outcome = super().submit(plan, context=context)
        if isinstance(outcome, Accepted):
            outcome = replace(outcome, yield_on_steer=True)
        return outcome


class _S1JobsProvider(JobsProvider):
    def authenticate(self, item, plan):
        # AppServer attaches S1 actor/content references after the provider
        # creates its logical payload. Authenticate the logical input while
        # retaining the raw item for the kernel's S1 validation.
        logical = item.item if hasattr(item, "item") else item
        key = plan.payload["idempotency_key"]
        expected = self.callback(self.handle(plan, key), input_id=logical.input_id)
        retained = logical.to_dict() | {"actor": None}
        return canonical_json_bytes(expected.to_dict()) == canonical_json_bytes(retained)


def test_default_observer_accepts_empty_thread_and_queued_turn_without_provider(tmp_path):
    server = AppServer(transport=ChannelTransport(connection_id="observer", outbound_capacity=10000))
    try:
        server.kernel._worker.support = replace(
            server.kernel._worker.support,
            drive=None,
            project=None,
            projection_consumers=(),
        )
        assert "result" in request(server, "init", "initialize", {"clientInfo": {"name": "observer"}})
        server.processor.process_message("observer", {"jsonrpc": "2.0", "method": "initialized"})
        assert "result" in request(server, 1, "thread/start", {"inputId": "thread"})
        assert "result" in request(server, 2, "thread/resume", {"threadId": "thread"})

        receipt = request(server, 3, "turn/start", submission())["result"]
        assert receipt["accepted"]
        state, _, _ = server.kernel.store.read_state("thread")
        assert state.active_turn_id is None and not state.turns
        assert [entry.item.input_id for entry in server.kernel.store.peek_inbox("thread")] == ["prompt"]

        assert "result" in request(server, 4, "thread/resume", {"threadId": "thread"})
        assert server.kernel._worker.support.drive is None
        assert server.kernel._worker._drive_thread_ident is None
        assert server.kernel._runtimes == {}
    finally:
        server.run_adapter.close()
        server.kernel.close()


def test_pure_observer_continues_after_events_and_traces_are_acked(tmp_path):
    with ExitStack() as stack:
        a = node(stack, tmp_path / "store", "A", FixedModelProvider(ScriptedLLM([LLMResponse("done")]), _resolved_model()))
        b = _observer_node(
            stack,
            tmp_path / "store",
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
        )
        request(a, 1, "thread/start", {"inputId": "thread"})
        assert "result" in request(b, 2, "thread/resume", {"threadId": "thread"})
        assert b.kernel._worker.support.drive is None

        with b.kernel.store.atomic() as tx:
            for consumer in ("events", "traces"):
                batch = tx.consumer_batch("thread", consumer)
                if batch is not None:
                    tx.ack(batch)
        before = {
            cast(str, row[0]): cast(int, row[1])
            for row in b.kernel.store._rows(
                "SELECT consumer,last_seq FROM sk_consumer WHERE session_id='thread' AND consumer IN ('events','traces')"
            )
        }

        tid = request(a, 3, "turn/start", submission())["result"]["turnId"]
        a.run_adapter.join()
        _, messages = _until(b.transport, lambda message: message.get("method") == "turn/completed")
        assert _lifecycle(messages) == [("turn/started", tid), ("turn/completed", tid)]
        after = {
            cast(str, row[0]): cast(int, row[1])
            for row in b.kernel.store._rows(
                "SELECT consumer,last_seq FROM sk_consumer WHERE session_id='thread' AND consumer IN ('events','traces')"
            )
        }
        assert after == before


def test_observer_lifecycle_order_matches_committed_turn_records_once(tmp_path):
    with ExitStack() as stack:
        a = node(
            stack,
            tmp_path / "store",
            "A",
            FixedModelProvider(
                ScriptedLLM([LLMResponse("one"), LLMResponse("two"), LLMResponse("three")]),
                _resolved_model(),
            ),
        )
        b = _observer_node(
            stack,
            tmp_path / "store",
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
        )
        request(a, 1, "thread/start", {"inputId": "thread"})
        request(b, 2, "thread/resume", {"threadId": "thread"})

        messages: list[dict[str, Any]] = []
        previous = None
        for index in range(3):
            previous = request(
                a,
                index + 3,
                "turn/start",
                submission(identity=f"turn{index}", expected=previous),
            )["result"]["turnId"]
            a.run_adapter.join()
            _, completed = _until(b.transport, lambda message: message.get("method") == "turn/completed")
            messages.extend(completed)

        records = a.kernel.store.read_state("thread")[1]
        durable = [
            ("turn/started" if row.record.kind == "turn_started" else "turn/completed", row.record.turn_id)
            for row in records
            if row.record.kind in {"turn_started", "turn_ended"}
        ]
        assert _lifecycle(messages) == durable


def test_remote_completed_child_thread_does_not_block_other_subscription(tmp_path):
    child = Agent("child", "Answer the delegated task.")
    parent = Agent("parent", "Delegate when asked.", tools=[child.as_tool(name="child")])
    provider = ScriptedModelProvider.new(
        "test",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            LLMResponse("child done"),
            LLMResponse("parent done"),
            LLMResponse("one more"),
        ],
    )
    remote, local = "remote", "local"
    with ExitStack() as stack:
        path = tmp_path / "store"
        a = node(stack, path, "A", provider, agent=parent)
        assert "result" in request(a, 1, "thread/start", {"inputId": remote})
        first_turn = request(a, 2, "turn/start", submission(remote))["result"]["turnId"]
        a.run_adapter.join()
        state, _, _ = a.kernel.store.read_state(remote)
        assert state.turns[first_turn].ended and state.active_turn_id is None
        assert any(attempt.child_handle for op in state.operations.values() for attempt in op.attempts.values())

        b = node(stack, path, "B", ScriptedModelProvider.new("test", "m", [LLMResponse("local done")]), agent=parent)
        assert b.kernel._can_drive_client_sessions
        assert "result" in request(b, 3, "thread/resume", {"threadId": remote, "subscribe": True})
        assert b.state_manager.is_subscribed(remote, "B") and remote not in b.kernel._runtimes
        assert "result" in request(b, 4, "thread/start", {"inputId": local})
        assert b.state_manager.is_subscribed(local, "B")

        remote_turn = request(a, 5, "turn/start", submission(remote, identity="next", expected=first_turn))["result"]["turnId"]
        accepted, messages = _request_with_messages(b, b.transport, 6, "turn/start", submission(local))
        local_turn = accepted["result"]["turnId"]
        for sid, tid in ((local, local_turn), (remote, remote_turn)):
            _until(
                b.transport,
                lambda message, sid=sid, tid=tid: (
                    message.get("method") == "turn/completed"
                    and message["params"]["threadId"] == sid
                    and message["params"]["turnId"] == tid
                ),
                timeout=10,
                messages=messages,
            )
            assert [method for method, turn in _lifecycle(messages) if turn == tid] == ["turn/started", "turn/completed"]
        b.run_adapter.join()
        assert remote not in b.kernel._runtimes


def test_blocked_local_model_does_not_block_observer_store_or_thread(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()

    def model(_request):
        entered.set()
        assert release.wait(5)
        return LLMResponse("done")

    with ExitStack() as stack:
        a = node(
            stack,
            tmp_path / "store",
            "A",
            ScriptedModelProvider.from_callback("test", "test-model", model),
        )
        b = _observer_node(
            stack,
            tmp_path / "store",
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
        )
        stack.callback(release.set)
        observed: list[tuple[int, int, int | None]] = []
        observe = b.run_adapter._observe

        def record_observation(store):
            observed.append((threading.get_ident(), id(store), id(getattr(store, "connection", None))))
            observe(store)

        monkeypatch.setattr(b.run_adapter, "_observe", record_observation)
        request(a, 1, "thread/start", {"inputId": "thread"})
        assert "result" in request(b, 2, "thread/resume", {"threadId": "thread"})
        with monkeypatch.context() as observation_guard:
            observation_guard.setattr(b.kernel.store, "read", lambda *_a, **_k: pytest.fail("observer used kernel.store.read"))
            observation_guard.setattr(
                b.kernel.store,
                "read_state",
                lambda *_a, **_k: pytest.fail("observer used kernel.store.read_state"),
            )
            tid = request(a, 3, "turn/start", submission())["result"]["turnId"]
            assert entered.wait(5)
            _, messages = _until(b.transport, lambda message: message.get("method") == "turn/started")
            assert _lifecycle(messages) == [("turn/started", tid)]
            _eventually(lambda: bool(observed))
            assert all(thread_id == b.kernel._worker._thread.ident for thread_id, _, _ in observed)
            assert all(store_id != id(b.kernel.store) for _, store_id, _ in observed)
            assert all(connection_id != id(getattr(b.kernel.store, "connection", None)) for _, _, connection_id in observed)
            assert b.kernel._worker._drive_thread_ident is None
            release.set()
            _until(b.transport, lambda message: message.get("method") == "turn/completed")


def test_observer_resume_never_claims_live_approval_request_owner(tmp_path):
    calls: list[str] = []
    with ExitStack() as stack:
        a = _approval_node(stack, tmp_path / "store", "A", calls)
        b = _observer_node(
            stack,
            tmp_path / "store",
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
        )
        request(a, 1, "thread/start", {"inputId": "thread"})
        request(b, 2, "thread/resume", {"threadId": "thread"})
        tid = request(a, 3, "turn/start", submission())["result"]["turnId"]
        approval, _ = _until(a.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        assert cast(dict[str, Any], approval["params"])["turnId"] == tid
        _, observer_messages = _until(b.transport, lambda message: message.get("method") == "turn/started")
        resume, resumed_messages = _request_with_messages(
            b,
            b.transport,
            "resume-active",
            "turn/resume",
            {"threadId": "thread", "turnId": tid},
        )
        assert resume["result"]["status"] == "interrupted"
        observer_messages.extend(resumed_messages)
        reply, steer_messages = _request_with_messages(
            b,
            b.transport,
            "steer-active",
            "turn/steer",
            {
                "threadId": "thread",
                "inputId": "observer-steer",
                "expectedTurnId": tid,
                "input": [{"type": "text", "text": "context from the observer"}],
            },
        )
        assert reply["result"]["accepted"]
        observer_messages.extend(steer_messages)
        b.kernel._worker.wait_idle()
        observer_messages.extend(_drain(b.transport, timeout=0.2))
        assert b.kernel.store.read_input("thread", "observer-steer") is not None
        assert b.kernel._worker._drive_thread_ident is None
        assert not any(message.get("method") == "approval/request" for message in observer_messages)
        assert ("thread", tid) not in b.run_adapter._turn_connections
        assert b.router.pending_server_request_count() == 0
        assert a.router.pending_server_request_count() == 1


def test_resume_on_warm_observer_reissues_approval_without_historical_lifecycle(tmp_path, provider_setup_clock):
    calls: list[str] = []
    with ExitStack() as stack:
        path = tmp_path / "shared-approval.sqlite"
        a = _approval_node(stack, path, "A", calls, clock=provider_setup_clock)
        b = _observer_node(
            stack,
            path,
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
            clock=provider_setup_clock,
        )
        sid = "thread"
        assert "result" in request(a, 1, "thread/start", {"inputId": sid})
        assert "result" in request(b, 2, "thread/resume", {"threadId": sid})
        tid = request(a, 3, "turn/start", submission(sid))["result"]["turnId"]
        approval, _ = _until(a.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        _, observed = _until(b.transport, lambda message: message.get("method") == "approval/requested", timeout=15)
        assert _lifecycle(observed) == [("turn/started", tid)]
        state, rows, _ = b.kernel.store.read_state(sid)
        assert state.active_turn_id == tid
        parked = next(row for row in rows if row.record.kind == "op_parked")
        assert b.run_adapter._notification_positions[sid].seq >= parked.seq
        assert (sid, tid) not in b.run_adapter._turn_connections
        assert b.router.pending_server_request_count() == 0
        assert a.kernel.store.lease_status(sid)[2] == 0
        a.router.unregister_transport(a.transport.connection_id)

        reconnect = ChannelTransport(connection_id="C")
        b.router.register_transport(reconnect)
        initialized, _ = _request_with_messages(b, reconnect, 10, "initialize", {"clientInfo": {"name": "C"}})
        assert "result" in initialized
        _send(b, reconnect, {"jsonrpc": "2.0", "method": "initialized"})
        resumed, messages = _request_with_messages(b, reconnect, 11, "thread/resume", {"threadId": sid})
        assert resumed["result"]["state"]["projectionWatermark"] >= parked.seq
        assert resumed["result"]["state"]["status"] == "approval_wait"
        assert resumed["result"]["state"]["pendingInteraction"]["requestId"] == approval["id"]
        assert resumed["result"]["turns"][0]["status"] == "interrupted"
        reissued, messages = _until(
            reconnect, lambda message: message.get("method") == "approval/request", timeout=15, messages=messages
        )
        assert reissued["id"] == approval["id"]
        assert b.run_adapter._turn_connections[(sid, tid)] == reconnect.connection_id

        # The parked notifications can follow the request on the same coordinator pass.
        settled = threading.Event()
        b.kernel._worker.post_observation(lambda _store: settled.set())
        assert settled.wait(5)
        messages.extend(_drain(reconnect))
        assert _lifecycle(messages) == []
        assert not any(message.get("method") == "thread/status/changed" for message in messages)
        assert calls == []


def test_seeded_observer_drive_does_not_rebind_live_approval(tmp_path, provider_setup_clock):
    model_entered, release_model = threading.Event(), threading.Event()
    calls: list[str] = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        calls.append("ran")
        return "allowed"

    def first_model(_request):
        model_entered.set()
        assert release_model.wait(15)
        return LLMResponse("", [ToolCall("protected", "protected", {})])

    with app_server_replay("observable_approval_peer_drive") as replay, ExitStack() as stack:
        path = tmp_path / "shared-approval.sqlite"
        agent = Agent("test", "Use protected.", tools=[protected])
        a = _distributed_node(
            stack,
            path,
            "A",
            FixedModelProvider(ScriptedLLM([first_model]), _resolved_model()),
            agent=agent,
            clock=provider_setup_clock,
        )
        b = _distributed_node(
            stack,
            path,
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("", [ToolCall("second", "protected", {})])]), _resolved_model()),
            agent=agent,
            clock=provider_setup_clock,
        )
        stack.callback(release_model.set)
        sid = "thread"
        assert "result" in request(a, 1, "thread/start", {"inputId": sid})
        tid = request(a, 2, "turn/start", submission(sid))["result"]["turnId"]
        assert model_entered.wait(15)
        assert a.kernel.store.lease_status(sid)[2] > 0
        assert "result" in request(b, 3, "thread/resume", {"threadId": sid})
        assert b.kernel._has_armed_client_runtime(sid)
        assert (sid, tid) not in b.run_adapter._turn_connections
        replay.record("B subscribed and armed its runtime while A held the drive lease")

        release_model.set()
        approval, _ = _until(a.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        parked = next(row for row in a.kernel.store.read_state(sid)[1] if row.record.kind == "op_parked")
        _eventually(lambda: b.run_adapter._notification_positions[sid].seq >= parked.seq)
        assert a.router.pending_server_request_count() == 1
        assert b.router.pending_server_request_count() == 0

        # Keep A's UI owner online while only B's regular scan can take the next claim.
        worker = a.kernel._worker
        worker.support = replace(worker.support, _local_drive_roots=lambda: ())
        before = worker.coordinate_pass
        worker.wake(sid)
        assert worker.wait_for_coordinate_pass(before, 5)
        worker.wait_idle(5)
        publisher = a if replay.choose("follow-up/publisher", ["A", "B"]) == "A" else b
        publisher.kernel.push(sid, InboxItem("queued", "follow_up", {"content": "after approval"}))

        _eventually(lambda: "queued" in b.kernel.store.read_state(sid)[0].applied_inputs)
        b.kernel._worker.wait_idle(5)
        state, rows, _ = b.kernel.store.read_state(sid)
        applied = next(row for row in rows if row.record == state.applied_inputs["queued"])
        assert applied.writer_epoch > parked.writer_epoch
        assert state.active_turn_id == tid
        assert any(wait["handle"].get("request_id") == approval["id"] for wait in state.waits.values())
        replay.record("B consumed the follow-up in a newer lease epoch while the original approval was still parked")
        assert (sid, tid) not in b.run_adapter._turn_connections
        assert not any(message.get("method") == "approval/request" for message in _drain(b.transport))
        assert b.router.pending_server_request_count() == 0
        assert a.router.pending_server_request_count() == 1
        assert calls == []

        a.run_adapter.close()
        a.kernel.close()
        resumed, messages = _request_with_messages(b, b.transport, 4, "thread/resume", {"threadId": sid})
        assert "result" in resumed
        reissued, _ = _until(b.transport, lambda message: message.get("method") == "approval/request", messages=messages)
        assert reissued["id"] == approval["id"]
        _send(b, b.transport, {"jsonrpc": "2.0", "id": reissued["id"], "result": {"decision": "allow"}})
        fresh, _ = _until(b.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        assert fresh["id"] != approval["id"]
        assert fresh["params"]["turnId"] == tid
        assert fresh["params"]["toolCallId"] == "second"
        assert b.router.pending_server_request_count() == 1 and calls == ["ran"]
        replay.record("After A closed, B explicitly resumed and received a newly parked approval for the same turn")


def test_observer_turn_resume_of_remote_owned_queued_turn_only_observes(tmp_path):
    with ExitStack() as stack:
        a = node(
            stack,
            tmp_path / "store",
            "A",
            FixedModelProvider(ScriptedLLM([LLMResponse("done")]), _resolved_model()),
        )
        b = _observer_node(
            stack,
            tmp_path / "store",
            "B",
            FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model()),
        )
        request(a, 1, "thread/start", {"inputId": "thread"})
        request(b, 2, "thread/resume", {"threadId": "thread"})
        holder = a.kernel.store.acquire("thread", owner="remote-worker", ttl_ms=60_000)
        tid = request(a, 3, "turn/start", submission())["result"]["turnId"]
        assert tid not in a.kernel.store.read_state("thread")[0].turns

        response, _ = _request_with_messages(
            b,
            b.transport,
            4,
            "turn/resume",
            {"threadId": "thread", "turnId": tid},
        )
        assert response["result"] == {"threadId": "thread", "turnId": tid, "runId": tid, "status": "running"}
        assert b.state_manager.active_turn("thread") is None
        assert not [handle for handle in b.kernel.handles if handle.consumer == "app_server"]
        assert b.kernel._worker.support.drive is None
        assert b.kernel._worker._drive_thread_ident is None

        a.kernel.store.release(holder)
        a.run_adapter.wake("thread")
        a.run_adapter.join()
        _, messages = _until(b.transport, lambda message: message.get("method") == "turn/completed")
        assert _lifecycle(messages) == [("turn/started", tid), ("turn/completed", tid)]


@pytest.mark.parametrize("release", ["disconnect", "unsubscribe", "trusted-wake"])
def test_reconnect_replays_same_request_and_standard_response_answers_it(tmp_path, release):
    calls: list[str] = []
    with ExitStack() as stack:
        server = _approval_node(stack, tmp_path / "store", "A", calls)
        request(server, 1, "thread/start", {"inputId": "thread"})
        keepalive = ChannelTransport(connection_id="keepalive")
        server.router.register_transport(keepalive)
        _send(
            server,
            keepalive,
            {"jsonrpc": "2.0", "id": 20, "method": "initialize", "params": {"clientInfo": {"name": "keepalive"}}},
        )
        _until(keepalive, lambda message: message.get("id") == 20)
        _request_with_messages(server, keepalive, 21, "thread/resume", {"threadId": "thread"})
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        first, _ = _until(server.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        first_params = cast(dict[str, Any], first["params"])

        if release in {"disconnect", "trusted-wake"}:
            server.processor.disconnect_connection("A")
        else:
            request(server, "unsubscribe", "thread/unsubscribe", {"threadId": "thread"})
        assert server.router.pending_server_request_count() == 0
        assert server.run_adapter._turn_connections[(tid.split("/turn/")[0], tid)] is None
        server.run_adapter.join()
        assert not any(message.get("method") == "approval/request" for message in _drain(keepalive))

        if release == "trusted-wake":
            previous_epoch = server.kernel.store.lease_status("thread")[1]
            server.kernel.push("thread", InboxItem("queued", "follow_up", {"content": "after approval"}))
            server.wake("thread")
            replay, _ = _until(keepalive, lambda message: message.get("method") == "approval/request")
            assert server.kernel.store.lease_status("thread")[1] > previous_epoch
            assert replay["id"] == first["id"] and replay["params"]["turnId"] == tid
            assert calls == []
            return

        reconnected = ChannelTransport(connection_id="B")
        server.router.register_transport(reconnected)
        _send(
            server,
            reconnected,
            {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {"clientInfo": {"name": "B"}}},
        )
        _until(reconnected, lambda message: message.get("id") == 3)
        response, messages = _request_with_messages(
            server,
            reconnected,
            4,
            "thread/resume",
            {"threadId": "thread"},
        )
        assert "result" in response
        replay, _ = _until(reconnected, lambda message: message.get("method") == "approval/request", messages=messages)
        replay_params = cast(dict[str, Any], replay["params"])
        assert replay_params["requestId"] == first_params["requestId"]
        assert replay_params["turnId"] == tid

        _, duplicate_messages = _request_with_messages(
            server,
            reconnected,
            5,
            "thread/resume",
            {"threadId": "thread"},
        )
        assert not any(message.get("method") == "approval/request" for message in duplicate_messages)

        _send(
            server,
            reconnected,
            {
                "jsonrpc": "2.0",
                "id": replay["id"],
                "result": {"decision": "allow", "reason": "reconnected"},
            },
        )
        completed, _ = _until(
            reconnected,
            lambda message: message.get("method") == "turn/completed" and message["params"]["status"] in {"completed", "failed"},
        )
        assert completed["params"]["turnId"] == tid
        assert completed["params"]["status"] == "completed"
        assert calls == ["ran"]


@pytest.mark.parametrize("commit_during_publication", [False, True])
def test_reconnect_while_model_runs_moves_live_owner_without_duplicate_approval(tmp_path, monkeypatch, commit_during_publication):
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        calls.append("ran")
        return "allowed"

    def first_model(_request):
        entered.set()
        assert release.wait(15)
        return LLMResponse("", [ToolCall("protected", "protected", {})])

    provider = FixedModelProvider(
        ScriptedLLM(steps=[first_model, LLMResponse("done")]),
        _resolved_model(),
    )
    with ExitStack() as stack:
        server = node(
            stack,
            tmp_path / "store",
            "A",
            provider,
            agent=Agent("test", "Use protected.", tools=[protected]),
        )
        stack.callback(release.set)
        request(server, 1, "thread/start", {"inputId": "thread"})
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        assert entered.wait(15)
        server.processor.disconnect_connection("A")
        assert server.run_adapter._turn_connections[("thread", tid)] is None
        assert server.kernel.store.lease_status("thread")[2] > 0

        reconnected = ChannelTransport(connection_id="B")
        server.router.register_transport(reconnected)
        _send(
            server,
            reconnected,
            {"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {"clientInfo": {"name": "B"}}},
        )
        _until(reconnected, lambda message: message.get("id") == 3)
        _request_with_messages(server, reconnected, 4, "thread/resume", {"threadId": "thread"})
        assert server.run_adapter._turn_connections[("thread", tid)] == "B"

        if commit_during_publication:
            publish_turns = server.run_adapter._publish_turns

            def commit_before_publish(*args, **kwargs):
                if not release.is_set():
                    release.set()
                    _eventually(
                        lambda: any(
                            row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "approval"
                            for row in server.kernel.store.read_state("thread")[1]
                        )
                    )
                return publish_turns(*args, **kwargs)

            monkeypatch.setattr(server.run_adapter, "_publish_turns", commit_before_publish)
            server.run_adapter.wake("thread")
        else:
            release.set()
        approval, messages = _until(reconnected, lambda message: message.get("method") == "approval/request")
        assert [message["params"]["requestId"] for message in messages if message.get("method") == "approval/requested"] == [
            approval["id"]
        ]
        assert "A" not in server.state_manager.subscribers("thread")
        assert server.router.pending_server_request_count() == 1
        _send(
            server,
            reconnected,
            {
                "jsonrpc": "2.0",
                "id": approval["id"],
                "result": {"decision": "allow", "reason": "reconnected owner"},
            },
        )
        completed, messages = _until(
            reconnected,
            lambda message: (
                message.get("method") == "turn/completed" and message.get("params", {}).get("status") in {"completed", "failed"}
            ),
        )
        assert completed["params"]["status"] == "completed"
        assert completed["params"]["turnId"] == tid
        assert not any(message.get("method") in {"approval/request", "approval/requested"} for message in messages)
        assert calls == ["ran"]


def test_completed_turns_release_local_handles_and_adapter_close_clears_wait_state(tmp_path):
    calls: list[str] = []
    with ExitStack() as stack:
        server = _approval_node(stack, tmp_path / "store", "A", calls)
        request(server, 1, "thread/start", {"inputId": "thread"})
        request(server, 2, "turn/start", submission())
        _until(server.transport, lambda message: message.get("method") == "approval/request")
        server.run_adapter.join()
        assert not [handle for handle in server.kernel.handles if handle.consumer == "app_server"]

        server.run_adapter.close()
        assert server.router.pending_server_request_count() == 0
        assert not server.state_manager.subscribers("thread")
        assert not server.run_adapter._turn_connections
        assert not server.run_adapter._notification_positions
        assert server.kernel.store.read_state("thread")[0].active_turn_id is not None


def test_wake_after_kernel_close_is_a_dropped_hint(tmp_path, monkeypatch):
    with ExitStack() as stack:
        server = node(
            stack,
            tmp_path / "store",
            "A",
            FixedModelProvider(ScriptedLLM([LLMResponse("done")]), _resolved_model()),
        )
        request(server, 1, "thread/start", {"inputId": "thread"})
        server.kernel.close()
        server.run_adapter.wake("thread")
        assert server.kernel._worker.started
        assert not server.kernel._worker.running

        def unavailable(_callback):
            raise RuntimeError("observation store unavailable")

        monkeypatch.setattr(server.kernel._worker, "post_observation", unavailable)
        with pytest.raises(RuntimeError, match="observation store unavailable"):
            server.run_adapter.wake("thread")
        assert not server.kernel._worker.running


@pytest.mark.parametrize(
    ("warm", "due_on_wake"),
    [(False, False), (False, True), (True, False)],
    ids=["future", "ready", "warm-future"],
)
def test_trusted_wake_recovers_future_input_after_restart_without_a_second_hint(
    tmp_path, provider_setup_clock, warm, due_on_wake
):
    # Load the tokenizer before testing the coordinator's wake and claim behavior.
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="m")
    path = tmp_path / "scheduled-session.sqlite"
    provider = ScriptedModelProvider.new(
        "test", "m", [LLMResponse("first done"), LLMResponse("done")] if warm else [LLMResponse("done")]
    )
    with ExitStack() as stack:
        first = _distributed_node(stack, path, "A", provider, clock=provider_setup_clock)
        assert "result" in request(first, 1, "thread/start", {"inputId": "scheduled"})
        assert first.kernel.store.read("scheduled", limit=1).records[0].record.feature_level == 2
        if warm:
            prior = request(first, 2, "turn/start", submission("scheduled", "first"))["result"]["turnId"]
            first.run_adapter.join()
            assert first.kernel._registered_client_turn("scheduled", prior) is not None
            assert "result" in request(first, 3, "thread/unsubscribe", {"threadId": "scheduled"})
            peer = first
        else:
            first.kernel.close()
            peer = _distributed_node(stack, path, "B", provider, clock=provider_setup_clock)
        due = provider_setup_clock.now_ms() + 60_000
        peer.kernel.push("scheduled", InboxItem("later", "user", {"content": "run when due"}, available_ms=due))
        worker = peer.kernel._worker
        if not warm:
            assert worker.support.level == 1
            assert not first.kernel._worker.running and worker is not first.kernel._worker
        if due_on_wake:
            provider_setup_clock.release_at(due)
        peer.wake("scheduled")
        if not due_on_wake:
            assert worker.wait_for_coordinate_pass(worker.coordinate_pass, 5)
            state, _, _ = peer.kernel.store.read_state("scheduled")
            if warm:
                assert peer.kernel.store.lease_status("scheduled")[2] == 0
                assert state.active_turn_id is None
                assert list(state.turns) == [prior]
            else:
                assert peer.kernel.store.lease_status("scheduled")[1:] == (0, 0)
                assert not state.turns
            provider_setup_clock.release_at(due)

        def completed():
            turn = peer.kernel.store.read_state("scheduled")[0].turns.get("scheduled/turn/later")
            return turn is not None and turn.ended

        _eventually(completed)
        assert peer.store.read_thread("scheduled").turns[-1].result["finalOutput"] == "done"
        assert peer.kernel._registered_client_turn("scheduled", "scheduled/turn/later") is not None
        assert worker.support.level == 2
        assert not peer.state_manager.subscribers("scheduled")


def test_resume_during_scheduled_local_drive_binds_only_its_approval_owner(tmp_path, provider_setup_clock):
    _scheduled_local_approval(tmp_path, provider_setup_clock)


def test_seeded_scheduled_approval_routes_to_its_local_owner(tmp_path, provider_setup_clock):
    with app_server_replay("scheduled_approval") as replay:
        _scheduled_local_approval(tmp_path, provider_setup_clock, replay)


def test_seeded_trusted_wake_delivers_approval_to_a_preexisting_subscriber(tmp_path, provider_setup_clock, monkeypatch):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="test-model")
    calls: list[str] = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        calls.append("ran")
        return "allowed"

    clock = provider_setup_clock
    sid, tid = "scheduled", "scheduled/turn/later"
    with app_server_replay("presubscribed_wake_approval") as replay, ExitStack() as stack:
        warm = replay.choose("wake/runtime", ["warm-ready", "cold-future"]) == "warm-ready"
        subscription = replay.choose("wake/subscription", ["thread-start", "thread-resume"])
        delayed_route = replay.choose("wake/route", ["after-publication", "unrestricted"]) == "after-publication"
        provider = FixedModelProvider(
            ScriptedLLM(
                [
                    *([LLMResponse("warmup")] if warm else []),
                    LLMResponse("", [ToolCall("protected", "protected", {})]),
                    LLMResponse("done"),
                ]
            ),
            _resolved_model(),
        )
        agent = Agent("test", "Use protected.", tools=[protected])
        server = _distributed_node(stack, tmp_path / "presubscribed-approval.sqlite", "local", provider, agent=agent, clock=clock)
        assert "result" in request(server, 1, "thread/start", {"inputId": sid})
        if subscription == "thread-resume":
            assert "result" in request(server, 2, "thread/unsubscribe", {"threadId": sid})
            assert "result" in request(server, 3, "thread/resume", {"threadId": sid})
        assert server.state_manager.subscribers(sid) == {"local"}
        assert not server.kernel._has_armed_client_runtime(sid)
        if warm:
            prior = request(server, 4, "turn/start", submission(sid, "warmup"))["result"]["turnId"]
            _until(
                server.transport,
                lambda message: message.get("method") == "turn/completed" and message["params"]["turnId"] == prior,
            )
            _eventually(lambda: (sid, prior) not in server.run_adapter._turn_connections)
            assert server.kernel._has_armed_client_runtime(sid)
            _, detach = server.kernel._install_client_observer(
                lambda _store: None, on_local_turn_bound=lambda _lease, _turn_id, _admitted, _child: None
            )
            stack.callback(detach)
        assert server.kernel.store.read_state(sid)[0].active_turn_id is None
        replay.record("authorized local client subscribed before any scheduled turn")

        observer = ChannelTransport(connection_id="observer")
        server.router.register_transport(observer)
        _request_with_messages(server, observer, 10, "initialize", {"clientInfo": {"name": "observer"}})
        _send(server, observer, {"jsonrpc": "2.0", "method": "initialized"})
        response, _ = _request_with_messages(server, observer, 11, "thread/resume", {"threadId": sid})
        assert "result" in response
        worker = server.kernel._worker
        allow_route = threading.Event()
        if delayed_route:
            drain_observations = worker._drain_observations
            stack.callback(allow_route.set)
            # Keep accepting commands while the periodic observer publishes the parked record.
            monkeypatch.setattr(
                worker, "_drain_observations", lambda store: drain_observations(store) if allow_route.is_set() else None
            )

        available = clock.now_ms() + (0 if warm else 60_000)
        server.kernel.push(sid, InboxItem("later", "user", {"content": "run when due"}, available_ms=available))
        server.wake(sid)
        if not warm:
            assert worker.wait_for_coordinate_pass(worker.coordinate_pass, 5)
            assert server.kernel.store.read_state(sid)[0].active_turn_id is None
            clock.release_at(available)

        def parked_after_publication():
            state, rows, _ = server.kernel.store.read_state(sid)
            return (
                state.active_turn_id == tid
                and server.kernel.store.lease_status(sid)[2] == 0
                and any(
                    row.record.kind == "op_parked"
                    and row.record._payload["handle"]["kind"] == "approval"
                    and server.run_adapter._notification_positions[sid].seq >= row.seq
                    for row in rows
                )
            )

        _eventually(parked_after_publication, timeout=15)
        assert server.run_adapter.public_thread_status(sid)["waitKind"] == "approval"
        replay.record("durable approval parked and its notification page advanced")
        observed = []
        if delayed_route:
            assert server.router.pending_server_request_count() == 0
            _, observed = _until(observer, lambda message: message.get("method") == "approval/requested")
            allow_route.set()
            replay.record("allowed recipient routing after the approval record passed the cursor")
        _, notices = _until(
            server.transport,
            lambda message: (
                message.get("method") == "turn/completed"
                and message["params"]["turnId"] == tid
                and message["params"]["status"] == "interrupted"
            ),
            timeout=15,
        )
        (approval,) = (message for message in notices if message.get("method") == "approval/request")
        assert approval["params"]["turnId"] == tid
        assert not calls
        causal_methods = [
            message["method"]
            for message in notices
            if message.get("method") in {"approval/requested", "approval/request", "turn/completed"}
            or (message.get("method") == "thread/status/changed" and message["params"]["status"] == "approval_wait")
        ]
        assert causal_methods == ["approval/requested", "approval/request", "thread/status/changed", "turn/completed"]
        replay.record("approval recipient received the request and both lifecycle notifications in order")
        _send(server, server.transport, {"jsonrpc": "2.0", "id": approval["id"], "result": {"decision": "allow"}})
        completed, messages = _until(
            server.transport,
            lambda message: message.get("method") == "turn/completed" and message["params"]["status"] == "completed",
            timeout=15,
        )
        assert completed["params"]["turnId"] == tid and calls == ["ran"]
        assert [message["params"]["status"] for message in messages if message.get("method") == "turn/completed"] == ["completed"]
        assert all(message.get("method") != "approval/request" for message in messages)
        _, observed = _until(
            observer,
            lambda message: message.get("method") == "turn/completed" and message["params"]["turnId"] == tid,
            messages=observed,
        )
        assert sum(message.get("method") == "approval/requested" for message in observed) == 1
        assert [message["params"]["status"] for message in observed if message.get("method") == "turn/completed"] == ["completed"]
        assert not any(
            message.get("method") == "approval/request"
            or (message.get("method") == "thread/status/changed" and message["params"]["status"] == "approval_wait")
            for message in observed
        )
        replay.record("authorized local approval produced exactly one effect")


def _scheduled_local_approval(tmp_path, provider_setup_clock, replay: AppServerReplay | None = None):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="test-model")
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        calls.append("ran")
        return "allowed"

    def first_model(_request):
        entered.set()
        assert release.wait(30)
        return LLMResponse("", [ToolCall("protected", "protected", {})])

    agent = Agent("test", "Use protected.", tools=[protected])
    provider = FixedModelProvider(ScriptedLLM([first_model, LLMResponse("done")]), _resolved_model())
    other_provider = FixedModelProvider(ScriptedLLM([LLMResponse("unused")]), _resolved_model())
    path = tmp_path / "scheduled-approval.sqlite"
    sid, tid = "scheduled", "scheduled/turn/later"
    with ExitStack() as stack:
        first = _distributed_node(stack, path, "bootstrap", provider, agent=agent, clock=provider_setup_clock)
        assert "result" in request(first, 1, "thread/start", {"inputId": sid})
        first.kernel.close()
        local = _distributed_node(stack, path, "local", provider, agent=agent, clock=provider_setup_clock)
        remote = _distributed_node(stack, path, "remote", other_provider, agent=agent, clock=provider_setup_clock)
        stack.callback(release.set)

        due = provider_setup_clock.now_ms() + 60_000
        local.kernel.push(sid, InboxItem("later", "user", {"content": "run when due"}, available_ms=due))
        local.wake(sid)
        assert not local.kernel.store.read_state(sid)[0].turns
        provider_setup_clock.release_at(due)
        assert entered.wait(15)
        assert local.kernel.store.lease_status(sid)[2] > 0
        assert local.state_manager.active_turn(sid) is None
        if replay is not None:
            replay.record("local drive holds the lease with the model blocked")

        def foreign_observe():
            # The remote cursor is a local handle for observation only.
            assert "result" in request(remote, 2, "thread/resume", {"threadId": sid})
            assert remote.state_manager.active_turn(sid) is not None
            assert "result" in request(remote, 3, "thread/resume", {"threadId": sid})
            assert (sid, tid) not in remote.run_adapter._turn_connections

        def local_resume():
            resumed = request(local, 4, "thread/resume", {"threadId": sid})
            assert resumed["result"]["turns"][-1]["turnId"] == tid
            assert local.run_adapter._turn_connections[(sid, tid)] == "local"

        ready = {"foreign-observe": foreign_observe, "local-resume": local_resume}
        while ready:
            action = next(iter(ready)) if replay is None else replay.choose("approval/subscribe", list(ready))
            ready.pop(action)()
            if replay is not None:
                replay.record(action)
        assert not calls and local.router.pending_server_request_count() == 0
        release.set()

        approval, _ = _until(local.transport, lambda message: message.get("method") == "approval/request", timeout=15)
        assert approval["params"]["turnId"] == tid
        assert remote.router.pending_server_request_count() == 0
        assert not calls
        remote.kernel.close()
        _send(
            local,
            local.transport,
            {"jsonrpc": "2.0", "id": approval["id"], "result": {"decision": "allow"}},
        )
        completed, _ = _until(
            local.transport,
            lambda message: message.get("method") == "turn/completed" and message["params"]["status"] == "completed",
            timeout=15,
        )
        assert completed["params"]["turnId"] == tid
        assert calls == ["ran"]
        if replay is not None:
            replay.record("local approval caused one effect after the observer remained read-only")


def test_due_provider_query_survives_subscription_and_local_handle_release(tmp_path):
    business = BusinessDB(tmp_path / "provider-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "provider-session.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        try:
            provider_server.start()
            handle = provider_server.attempt().wait["handle"]
            assert provider_server.attempt().state == "parked"
            assert provider_server.attempt().result is None
            assert not [item for item in provider_server.server.kernel.handles if item.consumer == "app_server"]

            provider_server.server.processor.disconnect_connection("owner")
            assert not provider_server.server.run_adapter._notification_positions
            assert all(owner is None for owner in provider_server.server.run_adapter._turn_connections.values())
            assert provider_server.server.kernel._worker.running
            assert provider_server.server.kernel._worker.support.drive is not None

            business.finish()
            provider_server.due()
            _eventually(lambda: provider_server.attempt().result is not None, timeout=5)
            provider_server.join()
            assert provider_server.attempt().result is not None
            assert handle
            assert business.count("submit") == 1
            assert business.count("query") >= 1
        finally:
            provider_server.close()


def test_provider_result_invalid_warns_once_and_stays_parked_across_backoff(tmp_path):
    business = BusinessDB(tmp_path / "invalid-provider-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "invalid-provider-session.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        try:
            provider_server.start()
            handle = provider_server.attempt().wait["handle"]
            business.finish()
            business.setting("invalid", "call")
            provider_server.due()
            provider_server.resume()
            _eventually(lambda: PROVIDER_THREAD in provider_server.server.kernel._errors)
            failure = provider_server.server.kernel._errors[PROVIDER_THREAD]
            _eventually(lambda: failure.warning_sent)
            provider_server.messages.extend(_drain(provider_server.transport, timeout=0.2))
            warning = next(
                message
                for message in provider_server.messages
                if message.get("method") == "error/warning" and message.get("params", {}).get("code") == "provider_result_invalid"
            )
            assert warning["params"]["code"] == "provider_result_invalid"

            query_count = business.count("query")
            for _ in range(3):
                provider_server.due()
                provider_server.join()

            provider_server.server.processor.disconnect_connection("owner")
            reconnected = provider_server.connect("reconnected")
            reconnect_response, reconnect_messages = _request_with_messages(
                provider_server.server,
                reconnected,
                4,
                "thread/resume",
                {"threadId": PROVIDER_THREAD},
            )
            assert "result" in reconnect_response
            provider_server.messages.extend(reconnect_messages)
            provider_server.messages.extend(_drain(reconnected, timeout=0.2))
            provider_server.join()

            state, records, _ = provider_server.server.kernel._read_state(PROVIDER_THREAD)
            attempt = provider_server.attempt()
            assert business.count("query") == query_count
            assert business.count("submit") == 1
            assert attempt.state == "parked"
            assert attempt.wait["handle"] == handle
            assert attempt.unknown is None
            assert next(iter(state.waits.values()))["handle"] == handle
            assert any(row.record.kind == "op_parked" for row in records)
            assert not any(row.record.kind == "turn_ended" for row in records)
            assert isinstance(failure.error, ProviderResultInvalid) and failure.terminal
            assert state.next_drive_ms is not None
            assert (
                len(
                    [
                        message
                        for message in provider_server.messages
                        if message.get("method") == "error/warning"
                        and message.get("params", {}).get("code") == "provider_result_invalid"
                    ]
                )
                == 1
            )
            status = provider_server.server.run_adapter.public_thread_status(PROVIDER_THREAD)
            assert status["status"] == "provider_running"
            assert status["waitKind"] == "provider"

            business.setting("invalid", "")
            final_resume, final_messages = _request_with_messages(
                provider_server.server,
                reconnected,
                5,
                "turn/resume",
                {"threadId": PROVIDER_THREAD, "turnId": PROVIDER_TURN},
            )
            assert "result" in final_resume
            provider_server.messages.extend(final_messages)
            provider_server.join()
            _eventually(lambda: provider_server.attempt().state == "completed")
            assert business.count("submit") == 1
        finally:
            provider_server.close()


def test_first_reconnect_warns_when_future_query_invalidates_without_subscriber(tmp_path):
    def is_provider_warning(message: dict[str, Any]) -> bool:
        return message.get("method") == "error/warning" and message.get("params", {}).get("code") == "provider_result_invalid"

    business = BusinessDB(tmp_path / "detached-invalid-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "detached-invalid-session.sqlite")) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        try:
            provider_server.start()
            handle = provider_server.attempt().wait["handle"]
            assert provider_server.attempt().state == "parked"

            provider_server.server.processor.disconnect_connection("owner")
            assert not provider_server.server.state_manager.subscribers(PROVIDER_THREAD)
            assert not provider_server.server.run_adapter._notification_positions

            business.finish()
            business.setting("invalid", "call")
            provider_server.due()
            _eventually(lambda: PROVIDER_THREAD in provider_server.server.kernel._errors)

            failure = provider_server.server.kernel._errors[PROVIDER_THREAD]
            assert isinstance(failure.error, ProviderResultInvalid) and failure.terminal
            assert failure.warning_sent is False
            assert not any(is_provider_warning(message) for message in provider_server.messages)
            assert business.count("submit") == business.count("effect") == business.count("query") == 1
            state, records, _ = store.read_state(PROVIDER_THREAD)
            assert state.active_turn_id == PROVIDER_TURN
            assert provider_server.attempt().wait["handle"] == handle
            assert not any(row.record.kind in {"op_unknown", "turn_ended"} for row in records)

            reconnected = provider_server.connect("reconnected")
            response, messages = _request_with_messages(
                provider_server.server,
                reconnected,
                4,
                "thread/resume",
                {"threadId": PROVIDER_THREAD},
            )
            assert "result" in response
            _until(reconnected, is_provider_warning, messages=messages)
            _eventually(lambda: failure.warning_sent)

            query_count = business.count("query")
            provider_server.due()
            provider_server.join()
            messages.extend(_drain(reconnected, timeout=0.2))
            provider_server.server.processor.disconnect_connection("reconnected")
            reconnected_again = provider_server.connect("reconnected-again")
            response, reconnect_messages = _request_with_messages(
                provider_server.server,
                reconnected_again,
                5,
                "thread/resume",
                {"threadId": PROVIDER_THREAD},
            )
            assert "result" in response
            messages.extend(reconnect_messages)
            messages.extend(_drain(reconnected_again, timeout=0.2))
            assert business.count("query") == query_count
            assert sum(is_provider_warning(message) for message in messages) == 1

            business.setting("invalid", "")
            resumed, resume_messages = _request_with_messages(
                provider_server.server,
                reconnected_again,
                6,
                "turn/resume",
                {"threadId": PROVIDER_THREAD, "turnId": PROVIDER_TURN},
            )
            assert "result" in resumed
            messages.extend(resume_messages)
            provider_server.join()
            _eventually(lambda: provider_server.attempt().state == "completed")
            assert business.count("submit") == business.count("effect") == 1
            assert business.count("query") == 2
        finally:
            provider_server.close()


def test_observer_reconciles_invalid_provider_failure_after_remote_completion(tmp_path, monkeypatch):
    business = BusinessDB(tmp_path / "remote-complete-business.sqlite")
    session_path = tmp_path / "remote-complete-session.sqlite"
    with ExitStack() as stack:
        first_store = stack.enter_context(SQLiteStore.standalone(str(session_path)))
        first_store.configure_input_admission(allow_unsigned=True)
        first_store.install_schema()
        with first_store.atomic():
            first_store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        second_store = stack.enter_context(SQLiteStore.standalone(str(session_path)))
        second_store.configure_input_admission(allow_unsigned=True)
        first = ProviderServer(first_store, business)
        second = ProviderServer(second_store, business)
        s1_jobs = _S1JobsProvider(business)
        original_runtime = second.server.kernel.runtime

        def runtime(*args, **kwargs):
            value = original_runtime(*args, **kwargs)
            value.providers["work"] = s1_jobs
            return value

        monkeypatch.setattr(second.server.kernel, "runtime", runtime)
        stack.callback(first.close)
        stack.callback(second.close)

        first.start()
        first.server.processor.disconnect_connection("owner")
        assert not first.server.state_manager.subscribers(PROVIDER_THREAD)
        assert not first.server.run_adapter._notification_positions

        business.finish()
        business.setting("invalid", "call")
        first.due()
        _eventually(lambda: PROVIDER_THREAD in first.server.kernel._errors)
        failure = first.server.kernel._errors[PROVIDER_THREAD]
        assert isinstance(failure.error, ProviderResultInvalid) and failure.terminal
        assert failure.warning_sent is False
        first.server.kernel._worker.support = replace(
            first.server.kernel._worker.support,
            drive=None,
            project=None,
            projection_consumers=(),
        )

        observer = second.connect("observer")
        response, _messages = _request_with_messages(
            second.server,
            observer,
            1,
            "thread/resume",
            {"threadId": PROVIDER_THREAD},
        )
        assert "result" in response
        business.setting("invalid", "")
        query_count_before_result = business.count("query")
        callback = _callback_for_business_job(business, input_id="remote-completed-result")
        _tx_push_provider_result(second, callback)
        second.due()
        second.resume(transport=observer)
        _eventually(lambda: second.state().turns[PROVIDER_TURN].ended)
        applied = second_store.read_state(PROVIDER_THREAD)[0].applied_inputs[callback.input_id].payload
        assert applied["disposition"] == "applied"
        assert business.count("query") == query_count_before_result
        assert second.attempt().state == "completed"
        assert second.terminal()["status"] == "completed"
        query_count = business.count("query")

        reconnected = first.connect("reconnected")
        resumed, messages = _request_with_messages(
            first.server,
            reconnected,
            2,
            "thread/resume",
            {"threadId": PROVIDER_THREAD},
        )
        assert resumed["result"]["thread"]["status"] == "terminal"
        first.join()
        messages.extend(_drain(reconnected, timeout=0.2))
        retained, retained_messages = _request_with_messages(
            first.server,
            reconnected,
            3,
            "turn/resume",
            {"threadId": PROVIDER_THREAD, "turnId": PROVIDER_TURN},
        )
        messages.extend(retained_messages)
        assert retained["result"]["status"] == "completed"
        assert business.count("query") == query_count
        assert first.server.kernel._errors.get(PROVIDER_THREAD) is None
        assert not [
            message
            for message in messages
            if message.get("method") == "error/warning" and message.get("params", {}).get("code") == "provider_result_invalid"
        ]


def test_recover_attaches_committed_pending_input_before_worker_claim(tmp_path, monkeypatch):
    seen = []
    provider = ScriptedModelProvider.from_callback("test", "m", lambda r: seen.append(r) or LLMResponse("done"))
    with ExitStack() as stack:
        a = node(stack, tmp_path / "attach-store", "A", provider)
        b = node(stack, tmp_path / "attach-store", "B", provider)
        request(a, "thread", "thread/start", {"inputId": "thread"})

        entered = {"A": threading.Event(), "B": threading.Event()}
        release = {"A": threading.Event(), "B": threading.Event()}
        stack.callback(release["A"].set)
        stack.callback(release["B"].set)
        original_scans = {
            "A": a.kernel._worker._periodic_scan,
            "B": b.kernel._worker._periodic_scan,
        }

        def gate_scan(connection, store):
            entered[connection].set()
            release[connection].wait()
            return original_scans[connection](store)

        monkeypatch.setattr(a.kernel._worker, "_periodic_scan", lambda store: gate_scan("A", store))
        monkeypatch.setattr(b.kernel._worker, "_periodic_scan", lambda store: gate_scan("B", store))
        receipt, _ = a.run_adapter.submit_input(
            connection_id="A",
            thread_id="thread",
            input_id="prompt",
            expected_turn_id=None,
            kind="start",
            input=[{"type": "text", "text": "preserve this exact input"}],
        )
        assert entered["A"].wait(1), "node A never reached the admission barrier"
        assert any(entry.item.input_id == "prompt" for entry in a.kernel.store.peek_inbox("thread"))
        assert seen == []
        before = b.kernel.store.read_input("thread", "prompt").item.to_dict()
        assert before["actor"] is not None
        a.processor.disconnect_connection("A")

        try:
            response, messages = _request_with_messages(
                b,
                b.transport,
                "replay",
                "turn/start",
                submission(identity="prompt", text="preserve this exact input"),
            )
            try:
                assert "result" in response
                assert response["result"] == receipt | {"replayed": True}
                assert entered["B"].wait(1), "node B never reached the admission barrier"
                assert not any(
                    message.get("method") == "error/warning" and message.get("params", {}).get("code") == "drive_start"
                    for message in messages
                ), messages
                after = b.kernel.store.read_input("thread", "prompt").item.to_dict()
                assert after == before
                assert any(entry.item.input_id == "prompt" for entry in b.kernel.store.peek_inbox("thread"))
                active = b.state_manager.active_turn("thread")
                assert active is not None and active.turn_id == response["result"]["turnId"]
                assert seen == []
            finally:
                release["B"].set()
            b.kernel._worker.wake("thread")
            b.run_adapter.join()
            _eventually(lambda: store_is_terminal(b.kernel.store))
            assert len(seen) == 1
        finally:
            release["A"].set()
            release["B"].set()


def store_is_terminal(store) -> bool:
    state = store.read_state("thread")[0]
    turn = state.turns.get("thread/turn/prompt")
    return state.active_turn_id is None and turn is not None and turn.ended


def test_standard_tx_valid_provider_result_advances_invalid_fence_after_wake(tmp_path, monkeypatch, provider_setup_clock):
    business = BusinessDB(tmp_path / "standard-tx-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "standard-tx-session.sqlite"), clock=provider_setup_clock) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        s1_jobs = _S1JobsProvider(business)
        original_runtime = provider_server.server.kernel.runtime

        def runtime(*args, **kwargs):
            value = original_runtime(*args, **kwargs)
            value.providers["work"] = s1_jobs
            return value

        monkeypatch.setattr(provider_server.server.kernel, "runtime", runtime)
        try:
            _handle, failure = _start_invalid_provider_wait(provider_server, business, provider_setup_clock)
            business.setting("invalid", "")
            callback = _callback_for_business_job(business, input_id="trusted-standard-result")
            _tx_push_provider_result(provider_server, callback)
            provider_server.join()
            _eventually(lambda: store.read_state(PROVIDER_THREAD)[0].turns[PROVIDER_TURN].ended)

            state, _, _ = store.read_state(PROVIDER_THREAD)
            assert state.active_turn_id is None
            assert provider_server.terminal()["status"] == "completed"
            assert provider_server.attempt().state == "completed"
            assert provider_server.attempt().result is not None
            applied = state.applied_inputs[callback.input_id].payload
            assert applied["disposition"] == "applied"
            _eventually(lambda: provider_server.server.kernel._errors.get(PROVIDER_THREAD) is not failure)
            assert business.count("query") == 1
            assert business.count("submit") == business.count("effect") == 1
            assert _provider_invalid_warning_count(provider_server.messages) == 1
        finally:
            provider_server.close()


def test_declared_yield_provider_steer_continues_parent_without_query(tmp_path, monkeypatch, provider_setup_clock):
    business = BusinessDB(tmp_path / "declared-yield-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "declared-yield-session.sqlite"), clock=provider_setup_clock) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        declared = _YieldOnSteerJobsProvider(business)
        original_runtime = provider_server.server.kernel.runtime

        def runtime(*args, **kwargs):
            value = original_runtime(*args, **kwargs)
            value.providers["work"] = declared
            return value

        monkeypatch.setattr(provider_server.server.kernel, "runtime", runtime)
        try:
            _start_invalid_provider_wait(provider_server, business, provider_setup_clock)
            result = provider_server.rpc(
                "turn/steer",
                {
                    "threadId": PROVIDER_THREAD,
                    "inputId": "steer",
                    "expectedTurnId": PROVIDER_TURN,
                    "input": [{"type": "text", "text": "use the yielded observation"}],
                },
            )
            assert "result" in result
            provider_server.join()
            _eventually(lambda: store.read_state(PROVIDER_THREAD)[0].turns[PROVIDER_TURN].ended)

            state, records, _ = store.read_state(PROVIDER_THREAD)
            assert state.active_turn_id is None
            assert provider_server.terminal()["status"] == "completed"
            assert any(row.record.kind == "op_completed" and row.record.payload.get("yielded_by") == "steer" for row in records)
            assert business.count("query") == 1
            assert business.count("submit") == business.count("effect") == 1
            _eventually(lambda: provider_server.server.kernel._errors == {})
            assert _provider_invalid_warning_count(provider_server.messages) == 1
        finally:
            provider_server.close()


def test_peer_steer_skips_unbound_lease_until_trusted_wake(tmp_path, monkeypatch, provider_setup_clock):
    business = BusinessDB(tmp_path / "peer-steer-business.sqlite")
    path = str(tmp_path / "peer-steer-session.sqlite")

    def install_yield_provider(node):
        build = node.host.build_run_config

        def build_with_yield(request):
            return replace(build(request), tool_providers={"work": _YieldOnSteerJobsProvider(business)})

        monkeypatch.setattr(node.host, "build_run_config", build_with_yield)

    with SQLiteStore.standalone(path, clock=provider_setup_clock) as first_store:
        first_store.configure_input_admission(allow_unsigned=True)
        first_store.install_schema()
        with first_store.atomic():
            first_store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        first = ProviderServer(first_store, business)
        try:
            install_yield_provider(first)
            _create_level2_provider_thread(first)
            first.start()
            assert first.attempt().wait["yield_on_steer"]
            support = first.server.kernel._worker.support
        finally:
            first.close()

    with SQLiteStore.standalone(path, clock=provider_setup_clock) as peer_store:
        peer = ProviderServer(peer_store, business)
        try:
            install_yield_provider(peer)
            kernel = peer.server.kernel
            kernel._ensure_static_worker_support(level=support.level, capabilities=support.capabilities)
            _, epoch, remaining = kernel.store.lease_status(PROVIDER_THREAD)
            assert remaining == 0
            worker = kernel._worker
            before = worker.coordinate_pass
            result = peer.rpc("turn/steer", submission(PROVIDER_THREAD, "peer-steer", PROVIDER_TURN))
            assert result["result"]["accepted"]
            assert worker.wait_for_coordinate_pass(before, 5)
            worker.wait_idle(5)
            assert kernel.store.is_runnable(PROVIDER_THREAD)
            assert kernel.store.lease_status(PROVIDER_THREAD)[1:] == (epoch, 0)
            assert peer.server.state_manager.active_turn(PROVIDER_THREAD) is None

            peer.server.wake(PROVIDER_THREAD)
            peer.wait_terminal()
            assert not peer.server.state_manager.subscribers(PROVIDER_THREAD)
            assert peer.terminal()["status"] == "completed"
            assert business.count("query") == 0
            assert business.count("submit") == business.count("effect") == 1
        finally:
            peer.close()


def test_archive_and_forged_callback_keep_invalid_failure_without_query(tmp_path, provider_setup_clock):
    business = BusinessDB(tmp_path / "archive-forged-business.sqlite")
    with SQLiteStore.standalone(str(tmp_path / "archive-forged-session.sqlite"), clock=provider_setup_clock) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        try:
            handle, failure = _start_invalid_provider_wait(provider_server, business, provider_setup_clock)
            archived = provider_server.rpc("thread/archive", {"threadId": PROVIDER_THREAD})
            assert "result" in archived
            provider_server.join()
            _eventually(lambda: store.read_state(PROVIDER_THREAD)[0].archived)
            state, _, _ = store.read_state(PROVIDER_THREAD)
            assert provider_server.server.kernel._errors[PROVIDER_THREAD] is failure
            assert failure.warning_sent is True
            assert provider_server.attempt().wait["handle"] == handle
            assert business.count("query") == 1
            assert _provider_invalid_warning_count(provider_server.messages) == 1

            callback = _callback_for_business_job(business, input_id="forged-matching-result")
            forged = replace(
                callback,
                payload=callback.payload | {"result": callback.payload["result"] | {"content": "forged business result"}},
            )
            _tx_push_provider_result(provider_server, forged)
            provider_server.join()
            _eventually(lambda: forged.input_id in store.read_state(PROVIDER_THREAD)[0].applied_inputs)
            state, _, _ = store.read_state(PROVIDER_THREAD)
            assert state.applied_inputs[forged.input_id].payload["disposition"] == "rejected"
            assert provider_server.server.kernel._errors[PROVIDER_THREAD] is failure
            assert failure.warning_sent is True
            assert provider_server.attempt().wait["handle"] == handle
            assert business.count("query") == 1
            assert _provider_invalid_warning_count(provider_server.messages) == 1
        finally:
            provider_server.close()


@pytest.mark.parametrize("recovery", ["resume", "cancel"])
def test_provider_invalid_fence_survives_unrelated_rpc_inputs_before_recovery(tmp_path, recovery, provider_setup_clock):
    business = BusinessDB(tmp_path / f"held-invalid-business-{recovery}.sqlite")
    if recovery == "cancel":
        business.setting("cancel", "confirmed")
    with SQLiteStore.standalone(str(tmp_path / f"held-invalid-session-{recovery}.sqlite"), clock=provider_setup_clock) as store:
        store.configure_input_admission(allow_unsigned=True)
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        provider_server = ProviderServer(store, business)
        try:
            handle, failure = _start_invalid_provider_wait(provider_server, business, provider_setup_clock)
            selection = {"threadId": PROVIDER_THREAD, "inputId": "select", "selection": {"model": "m", "route": {}}}
            selected = provider_server.rpc("thread/model/select", selection)
            replayed = provider_server.rpc("thread/model/select", selection)
            assert "result" in selected and replayed["result"] == selected["result"]

            steered = provider_server.rpc(
                "turn/steer",
                {
                    "threadId": PROVIDER_THREAD,
                    "inputId": "steer",
                    "expectedTurnId": PROVIDER_TURN,
                    "input": [{"type": "text", "text": "keep the current provider wait"}],
                },
            )
            assert "result" in steered
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and business.count("query") == 1:
                provider_server.due()
                provider_server.server.wake(PROVIDER_THREAD)
                provider_server.join()
                provider_server.messages.extend(_drain(provider_server.transport, timeout=0.05))
                time.sleep(0.05)

            assert provider_server.server.kernel._errors[PROVIDER_THREAD] is failure
            assert failure.warning_sent is True
            assert business.count("query") == 1
            assert (
                len(
                    [
                        message
                        for message in provider_server.messages
                        if message.get("method") == "error/warning"
                        and message.get("params", {}).get("code") == "provider_result_invalid"
                    ]
                )
                == 1
            )
            assert provider_server.attempt().wait["handle"] == handle
            assert not any(row.record.kind in {"op_unknown", "turn_ended"} for row in store.read_state(PROVIDER_THREAD)[1])

            business.setting("invalid", "")
            if recovery == "resume":
                resumed, _ = _request_with_messages(
                    provider_server.server,
                    provider_server.transport,
                    7,
                    "turn/resume",
                    {"threadId": PROVIDER_THREAD, "turnId": PROVIDER_TURN},
                )
                assert "result" in resumed
                provider_server.join()
                _eventually(
                    lambda: (
                        provider_server.attempt().state == "completed"
                        and (recovered_state := store.read_state(PROVIDER_THREAD)[0]).active_turn_id is None
                        and recovered_state.turns[PROVIDER_TURN].ended
                    )
                )
                assert provider_server.terminal()["status"] == "completed"
            else:
                interrupted = provider_server.rpc(
                    "turn/interrupt",
                    {"threadId": PROVIDER_THREAD, "expectedTurnId": PROVIDER_TURN, "actionId": "cancel"},
                )
                assert "result" in interrupted
                provider_server.join()
                _eventually(lambda: store.read_state(PROVIDER_THREAD)[0].turns[PROVIDER_TURN].ended)
                assert provider_server.terminal()["status"] == "cancelled"
                assert business.count("cancel") == 1
            assert business.count("submit") == business.count("effect") == 1
        finally:
            provider_server.close()
