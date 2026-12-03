from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pytest
from session.app_server_s1_helpers import bind_development_content
from support import FixedModelProvider

from vv_agent import Agent, RunConfig
from vv_agent.app_server import AppServer, ChannelTransport
from vv_agent.app_server.host import DefaultAppServerHost
from vv_agent.app_server.protocol.jsonrpc import JsonValue
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.llm import LlmRequest, ScriptedLLM
from vv_agent.llm.scripted import ScriptStep
from vv_agent.types import LLMResponse

pytestmark = pytest.mark.usefixtures("surface")


@pytest.fixture(autouse=True)
def explicit_development_content_keys(surface) -> None:
    bind_development_content(surface)


def _resolved_model(model: str = "test-model") -> ResolvedModelConfig:
    endpoint = EndpointConfig(endpoint_id="fake", api_key="k", api_base="https://example.invalid/v1")
    return ResolvedModelConfig(
        backend="test",
        requested_model=model,
        selected_model=model,
        model_id=model,
        endpoint_options=[EndpointOption(endpoint=endpoint, model_id=model)],
    )


def test_thread_read_replays_emitted_items(surface) -> None:
    server, transport = _server_with_steps([_finish_response("first")])
    _initialize_and_start_thread(server, transport)
    outbound = _start_turn_and_drain(server, transport, text="hello")
    item_methods = {"item/started", "item/completed", "item/agentMessage/delta"}
    emitted_items = []
    for message in outbound:
        if message.get("method") not in item_methods:
            continue
        item = dict(cast(dict[str, object], message["params"]))
        item.pop("delta", None)
        emitted_items.append(item)

    _send(transport, server, {"jsonrpc": "2.0", "id": 3, "method": "thread/read", "params": {"threadId": "thread_1"}})
    response = _receive_response(transport, 3)
    result = cast(dict[str, object], response["result"])
    replayed_items = cast(list[dict[str, object]], result["items"])

    assert replayed_items == emitted_items
    cast(Any, server.run_adapter).join()
    head_seq = surface.store.read_state("thread_1")[1][-1].seq
    assert server.kernel._observer_cursors["thread_1"] == head_seq


def test_thread_resume_replays_timeline_and_subscribes_to_live_events() -> None:
    server, first = _server_with_steps([_finish_response("first"), _finish_response("second")])
    _initialize_and_start_thread(server, first)
    _start_turn_and_drain(server, first, text="hello")

    second = ChannelTransport(connection_id="conn_2")
    server.router.register_transport(second)
    _send(second, server, {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "test-2"}}})
    _send(second, server, {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}})
    resume_response = _receive_response(second, 11)
    resume_result = cast(dict[str, object], resume_response["result"])
    assert cast(list[object], resume_result["items"])

    _start_turn_and_drain(server, first, text="second")
    live = _drain_until(second, lambda message: message.get("method") == "turn/completed")
    methods = [message.get("method") for message in live if "method" in message]

    assert "turn/started" in methods
    assert "item/completed" in methods
    assert methods[-1] == "turn/completed"


def test_resume_during_active_turn_subscribes_before_later_notifications(surface, request) -> None:
    first_step_ready = threading.Event()
    first_step_can_finish = threading.Event()
    request.addfinalizer(first_step_can_finish.set)

    def first_step(request: LlmRequest) -> LLMResponse:
        _model, _messages = request.model, request.messages
        first_step_ready.set()
        first_step_can_finish.wait()
        return LLMResponse(content="done")

    server, first_transport = _server_with_steps([first_step])
    _send(
        first_transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "first"}}}
    )
    _send(
        first_transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        first_transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "turn/start",
            "params": {
                "inputId": "turn_1",
                "expectedTurnId": None,
                "threadId": "thread_1",
                "input": [{"type": "text", "text": "hello"}],
            },
        },
    )
    assert first_step_ready.wait(timeout=10)

    second_transport = ChannelTransport(connection_id="conn_2")
    server.router.register_transport(second_transport)
    server.processor.process_message(
        "conn_2", {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "second"}}}
    )
    second_transport.receive_outbound(timeout=1)
    server.processor.process_message("conn_2", {"jsonrpc": "2.0", "method": "initialized"})
    server.processor.process_message(
        "conn_2", {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}}
    )
    resume_response = _receive_response(second_transport, 11)
    resumed_thread = resume_response["result"]
    assert isinstance(resumed_thread, dict)
    tid = resumed_thread["turns"][0]["turnId"]
    handles = len(surface.handles)
    server.processor.process_message(
        "conn_2", {"jsonrpc": "2.0", "id": 12, "method": "turn/resume", "params": {"threadId": "thread_1", "turnId": tid}}
    )
    active_response = _receive_response(second_transport, 12)
    active_turn = active_response["result"]
    assert isinstance(active_turn, dict)
    assert active_response["id"] == 12 and active_turn["status"] == "running"
    assert len(surface.handles) == handles

    first_step_can_finish.set()
    messages = _drain_until(second_transport, lambda message: message.get("method") == "turn/completed")
    completed = cast(dict[str, object], messages[-1]["params"])
    assert completed["turnId"] == tid
    assert completed["status"] == "completed"
    assert completed["finalOutput"] == "done"

    assert resume_response["id"] == 11
    assert resumed_thread["thread"]["threadId"] == "thread_1"
    cast(Any, server.run_adapter).join()
    server.processor.process_message(
        "conn_2", {"jsonrpc": "2.0", "id": 13, "method": "turn/resume", "params": {"threadId": "thread_1", "turnId": tid}}
    )
    terminal = _receive_response(second_transport, 13)["result"]
    assert isinstance(terminal, dict)
    assert terminal["status"] == "completed"
    assert terminal["finalOutput"] == "done"
    assert len(surface.handles) == handles


def test_resume_snapshot_allows_worker_completion_before_the_response(monkeypatch, request) -> None:
    model_started = threading.Event()
    release_model = threading.Event()
    snapshot_captured = threading.Event()
    release_snapshot = threading.Event()
    request.addfinalizer(release_model.set)
    request.addfinalizer(release_snapshot.set)

    def model(_request: LlmRequest) -> LLMResponse:
        model_started.set()
        assert release_model.wait(10)
        return _finish_response("done during resume")

    server, owner = _server_with_steps([model])
    _initialize_and_start_thread(server, owner)
    _send(
        owner,
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "turn/start",
            "params": {
                "inputId": "turn_1",
                "expectedTurnId": None,
                "threadId": "thread_1",
                "input": [{"type": "text", "text": "hello"}],
            },
        },
    )
    assert model_started.wait(5)

    observer = ChannelTransport(connection_id="observer")
    server.router.register_transport(observer)
    _send(
        observer,
        server,
        {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "observer"}}},
    )
    assert _receive_response(observer, 10).get("result")
    snapshot = server.processor._snapshot_to_dict
    read_thread = server.store.read_thread
    resume_request = threading.local()

    def mark_snapshot(thread_id, **kwargs):
        resume_request.reading_snapshot = True
        try:
            return snapshot(thread_id, **kwargs)
        finally:
            resume_request.reading_snapshot = False

    def pause_first_snapshot(thread_id):
        result = read_thread(thread_id)
        if getattr(resume_request, "reading_snapshot", False) and not snapshot_captured.is_set():
            assert result.turns[0].status == "running"
            snapshot_captured.set()
            assert release_snapshot.wait(10)
        return result

    monkeypatch.setattr(server.processor, "_snapshot_to_dict", mark_snapshot)
    monkeypatch.setattr(server.store, "read_thread", pause_first_snapshot)
    with ThreadPoolExecutor(max_workers=1) as pool:
        resume = pool.submit(
            server.processor.process_message,
            "observer",
            {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}},
        )
        try:
            assert snapshot_captured.wait(5)
            release_model.set()
            completed = _drain_until(owner, lambda message: message.get("method") == "turn/completed")[-1]
            assert cast(dict[str, object], completed["params"])["finalOutput"] == "done during resume"
            assert not resume.done()
        finally:
            release_model.set()
            release_snapshot.set()
        resume.result(timeout=5)

    messages = _drain_until(observer, lambda message: message.get("id") == 11)
    result = cast(dict[str, Any], messages[-1]["result"])
    terminals = [message for message in messages if message.get("method") == "turn/completed"]
    if result["turns"][0]["status"] != "completed" and not terminals:
        terminals = _drain_until(observer, lambda message: message.get("method") == "turn/completed")[-1:]
    if terminals:
        assert cast(dict[str, object], terminals[-1]["params"])["finalOutput"] == "done during resume"
    else:
        assert result["turns"][0]["result"]["finalOutput"] == "done during resume"
    assert server.state_manager.is_subscribed("thread_1", "observer")
    server.run_adapter.join()


@pytest.mark.parametrize("already_subscribed", [False, True])
def test_resume_snapshot_runtime_error_preserves_prior_subscriptions(monkeypatch, already_subscribed) -> None:
    server, owner = _server_with_steps([])
    _initialize_and_start_thread(server, owner)
    observer = ChannelTransport(connection_id="observer")
    server.router.register_transport(observer)
    _send(
        observer,
        server,
        {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "observer"}}},
    )
    assert _receive_response(observer, 10).get("result")
    if already_subscribed:
        server.state_manager.subscribe("thread_1", "observer")

    def fail_snapshot(_thread_id, **_kwargs):
        raise RuntimeError("snapshot failed")

    monkeypatch.setattr(server.processor, "_snapshot_to_dict", fail_snapshot)
    _send(observer, server, {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}})
    response = _receive_response(observer, 11)
    assert "snapshot failed" in str(response["error"])
    assert server.state_manager.is_subscribed("thread_1", "conn_1")
    assert server.state_manager.is_subscribed("thread_1", "observer") is already_subscribed


def test_resume_during_terminal_page_gets_snapshot_and_next_turn(monkeypatch) -> None:
    release_model = threading.Event()
    terminal_page_started = threading.Event()
    release_page = threading.Event()

    def model(_request: LlmRequest) -> LLMResponse:
        assert release_model.wait(10)
        return _finish_response("first")

    server, owner = _server_with_steps([model, _finish_response("second")])
    _initialize_and_start_thread(server, owner)
    observer = ChannelTransport(connection_id="observer")
    server.router.register_transport(observer)
    _send(observer, server, {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "observer"}}})
    _receive_response(observer, 10)
    write_outbound = owner.write_outbound

    def pause_terminal_page(message):
        if message.get("method") == "thread/status/changed" and message["params"]["status"] == "terminal":
            terminal_page_started.set()
            assert release_page.wait(10)
        write_outbound(message)

    monkeypatch.setattr(owner, "write_outbound", pause_terminal_page)
    try:
        _start_turn(server, owner, text="hello")
        release_model.set()
        assert terminal_page_started.wait(5)
        _send(observer, server, {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}})
        result = cast(dict[str, Any], _receive_response(observer, 11)["result"])
        assert result["state"]["status"] == "terminal"
        assert result["turns"][0]["result"]["finalOutput"] == "first"
    finally:
        release_model.set()
        release_page.set()

    _drain_until(owner, lambda message: message.get("method") == "turn/completed")
    _start_turn_and_drain(server, owner, text="second")
    live = _drain_until(
        observer,
        lambda message: (
            message.get("method") == "turn/completed" and cast(dict[str, Any], message["params"])["finalOutput"] == "second"
        ),
    )
    assert [
        cast(dict[str, Any], message["params"])["finalOutput"] for message in live if message.get("method") == "turn/completed"
    ] == ["second"]
    server.run_adapter.join()


def test_failed_resume_worker_support_does_not_deliver_live_items(monkeypatch) -> None:
    release_model = threading.Event()
    restore_entered = threading.Event()
    release_restore = threading.Event()

    def model(_request: LlmRequest) -> LLMResponse:
        assert release_model.wait(10)
        return _finish_response("first")

    server, owner = _server_with_steps([model])
    _initialize_and_start_thread(server, owner)
    observer = ChannelTransport(connection_id="observer")
    server.router.register_transport(observer)
    _send(observer, server, {"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {"clientInfo": {"name": "observer"}}})
    _receive_response(observer, 10)

    def fail_restore(_thread_id, **_kwargs):
        restore_entered.set()
        assert release_restore.wait(10)
        raise RuntimeError("worker support restore failed")

    try:
        _start_turn(server, owner, text="hello")
        monkeypatch.setattr(server.run_adapter, "_restore_worker_support", fail_restore)
        with ThreadPoolExecutor(max_workers=1) as pool:
            resume = pool.submit(
                server.processor.process_message,
                "observer",
                {"jsonrpc": "2.0", "id": 11, "method": "thread/resume", "params": {"threadId": "thread_1"}},
            )
            try:
                assert restore_entered.wait(5)
                _drain_until(owner, lambda message: message.get("method") == "turn/started")
                release_model.set()
                _drain_until(owner, lambda message: message.get("method") == "turn/completed")
            finally:
                release_restore.set()
            resume.result(timeout=5)
    finally:
        release_model.set()

    messages = _drain_until(observer, lambda message: message.get("id") == 11)
    assert len(messages) == 1
    assert "worker support restore failed" in str(messages[0]["error"])
    server.run_adapter.join()


def _server_with_steps(steps: list[ScriptStep]) -> tuple[AppServer, ChannelTransport]:
    llm = ScriptedLLM(steps=steps)

    transport = ChannelTransport(connection_id="conn_1")
    host = DefaultAppServerHost(
        agent=Agent(name="assistant", instructions="Answer.", model="test-model"),
        run_config=RunConfig(model_provider=FixedModelProvider(llm, _resolved_model()), max_cycles=1),
    )
    return AppServer(transport=transport, host=host), transport


def _finish_response(message: str) -> LLMResponse:
    return LLMResponse(content=message)


def _initialize_and_start_thread(server: AppServer, transport: ChannelTransport) -> None:
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )


def _start_turn(server: AppServer, transport: ChannelTransport, *, text: str) -> None:
    state = server.kernel.store.read_state("thread_1")[0]
    expected = next(reversed(state.turns), None)
    identity = "turn_1" if expected is None else "turn_2"
    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "turn/start",
            "params": {
                "inputId": identity,
                "expectedTurnId": expected,
                "threadId": "thread_1",
                "input": [{"type": "text", "text": text}],
            },
        },
    )


def _start_turn_and_drain(server: AppServer, transport: ChannelTransport, *, text: str) -> list[dict[str, object]]:
    _start_turn(server, transport, text=text)
    return _drain_until(transport, lambda message: message.get("method") == "turn/completed")


def _send(transport: ChannelTransport, server: AppServer, payload: dict[str, object]) -> None:
    transport.send_inbound(payload)
    server.processor.process_next(transport)
    if payload.get("method") == "initialize":
        transport.send_inbound({"jsonrpc": "2.0", "method": "initialized"})
        server.processor.process_next(transport)


def _receive_response(transport: ChannelTransport, response_id: int) -> dict[str, JsonValue]:
    while True:
        message = transport.receive_outbound(timeout=10)
        if message.get("id") == response_id:
            return message


def _drain_until(
    transport: ChannelTransport,
    predicate: Callable[[dict[str, object]], bool],
) -> list[dict[str, object]]:
    outbound: list[dict[str, object]] = []
    while True:
        message = transport.receive_outbound(timeout=10)
        outbound.append(message)
        if predicate(message):
            return outbound
