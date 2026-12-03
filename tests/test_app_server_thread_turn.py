from __future__ import annotations

import threading
from typing import Any, cast

import pytest
from support import FixedModelProvider
from support.interactions import target_of, text_action

from vv_agent import Agent, InteractionAnswer, RunConfig
from vv_agent.app_server import AppServer, ChannelTransport
from vv_agent.app_server.host import DefaultAppServerHost
from vv_agent.app_server.protocol.jsonrpc import JsonValue
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.kernel._content import ContentRef
from vv_agent.llm import LlmRequest, ScriptedLLM
from vv_agent.llm.scripted import ScriptStep
from vv_agent.session.projection import hydrate_input, hydrate_record_payload, hydration_for_session_store
from vv_agent.session.records import InboxItem
from vv_agent.types import LLMResponse, ToolCall

pytestmark = pytest.mark.usefixtures("surface")
TURN_TIMEOUT = 30


def _resolved_model(model: str = "test-model") -> ResolvedModelConfig:
    endpoint = EndpointConfig(endpoint_id="fake", api_key="k", api_base="https://example.invalid/v1")
    return ResolvedModelConfig(
        backend="test",
        requested_model=model,
        selected_model=model,
        model_id=model,
        endpoint_options=[EndpointOption(endpoint=endpoint, model_id=model)],
    )


def test_processor_starts_thread_and_streams_turn_items(monkeypatch) -> None:
    llm = ScriptedLLM(
        steps=[
            LLMResponse(
                content="done",
                raw={
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 2,
                        "total_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    }
                },
            )
        ]
    )

    transport = ChannelTransport(connection_id="conn_1")
    host = DefaultAppServerHost(
        agent=Agent(name="assistant", instructions="Answer.", model="test-model"),
        run_config=RunConfig(model_provider=FixedModelProvider(llm, _resolved_model()), max_cycles=1),
    )
    server = AppServer(transport=transport, host=host)

    for payload in [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}},
        {"jsonrpc": "2.0", "method": "initialized"},
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "thread/start",
            "params": {"inputId": "thread_1", "agentKey": "default", "cwd": "/tmp/work"},
        },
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
    ]:
        transport.send_inbound(payload)
        server.processor.process_next(transport)

    outbound: list[dict[str, object]] = []
    while True:
        message = transport.receive_outbound(timeout=TURN_TIMEOUT)
        outbound.append(message)
        if message.get("method") == "turn/completed":
            break

    response_ids = [message.get("id") for message in outbound if "result" in message]
    methods = [message.get("method") for message in outbound if "method" in message]

    assert response_ids[:3] == [0, 1, 2]
    assert "thread/started" in methods
    assert "turn/started" in methods
    assert "item/started" in methods
    assert "item/completed" in methods
    assert methods[-1] == "turn/completed"
    completed = next(message for message in outbound if message.get("method") == "turn/completed")
    completed_params = cast(dict[str, object], completed["params"])
    token_usage = cast(dict[str, object], completed_params["tokenUsage"])
    cache_usage = cast(dict[str, object], token_usage["cacheUsage"])
    assert cache_usage["status"] == "provider_reported"
    assert cache_usage["readInputTokens"] == 0
    model_calls = cast(list[dict[str, object]], token_usage["modelCalls"])
    assert len(model_calls) == 1
    assert model_calls[0]["backend"] == "test"
    thread_names = {thread.name for thread in threading.enumerate()}
    assert "app-server-notifications" not in thread_names
    assert "session-app-server-pump" not in thread_names
    assert not hasattr(server.store, "runtimes")

    def reject_execution_wake(_thread_id: str) -> None:
        raise AssertionError("projection runtime attempted to wake the execution worker")

    with monkeypatch.context() as projection_patch:
        projection_patch.setattr(server.kernel._worker, "wake", reject_execution_wake)
        assert server.store.read_thread("thread_1").turns[-1].result["finalOutput"] == "done"


def test_runtime_factory_runs_after_inbox_commit_on_worker_thread() -> None:
    server, transport = _server_with_scripted_steps([LLMResponse(content="done")])
    calls: list[tuple[bool, tuple[str, ...]]] = []

    def runtime_factory(store, agent, config, task, session_id):
        calls.append(
            (
                threading.get_ident() == server.kernel._worker._drive_thread_ident,
                tuple(entry.item.input_id for entry in store.peek_inbox(session_id)),
            )
        )
        return server.kernel.runtime(agent, config, task, session_id=session_id, store=store)

    server.kernel.runtime_factory = runtime_factory
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    assert calls == []

    _send(
        transport,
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
    _drain_until_turn_completed(transport)

    assert calls == [(True, ("turn_1",))]


def test_turn_start_and_completion_emit_thread_status_changes() -> None:
    server, transport = _server_with_scripted_steps([LLMResponse(content="done")])
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        transport,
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

    outbound = _drain_until_turn_completed(transport)
    status_changes: list[object] = []
    for message in outbound:
        if message.get("method") != "thread/status/changed":
            continue
        params = message.get("params")
        if isinstance(params, dict):
            status_changes.append(cast(dict[str, object], params).get("status"))

    assert status_changes == ["running", "terminal"]
    records = server.kernel.store.read("thread_1").records
    applied = next(row for row in records if row.record.kind == "input_applied")
    content_ref = applied.record._payload["input"]["payload"]["content"]
    assert ContentRef.from_dict(content_ref).content_id
    planned = next(row for row in records if row.record.kind == "op_planned")
    hydrated = hydrate_record_payload(planned, hydration_for_session_store(server.kernel.store, "thread_1"))
    assert "hello" in [message.get("content") for message in hydrated["request"]["messages"]]


def test_turn_steer_injects_context_into_active_turn_next_cycle(monkeypatch) -> None:
    first_step_ready = threading.Event()
    first_step_can_finish = threading.Event()
    seen_user_messages: list[list[str]] = []

    def first_step(request: LlmRequest) -> LLMResponse:
        _model, _messages = request.model, request.messages
        first_step_ready.set()
        assert first_step_can_finish.wait(timeout=TURN_TIMEOUT)
        return LLMResponse(
            content="continue",
            tool_calls=[ToolCall(id="plan", name="todo_write", arguments={"todos": []})],
        )

    def second_step(request: LlmRequest) -> LLMResponse:
        _model, messages = request.model, request.messages
        seen_user_messages.append([message.content for message in messages if message.role == "user"])
        return LLMResponse(content="done")

    server, transport = _server_with_scripted_steps([first_step, second_step], max_cycles=3)
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        transport,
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
    assert first_step_ready.wait(timeout=TURN_TIMEOUT)

    reply_ids: list[int] = []
    wakes: list[tuple[str, int | None, list[int]]] = []
    write_outbound = transport.write_outbound
    wake = server.run_adapter.wake

    def write(payload: dict[str, Any]) -> None:
        write_outbound(payload)
        if payload.get("id") in {3, 4, 5}:
            reply_ids.append(payload["id"])

    def observe_wake(thread_id: str) -> None:
        # A separate SQL connection cannot see an uncommitted inbox item.
        with server.kernel._open_default_drive_store() as reader:
            stored = reader.read_input(thread_id, "steer_1")
        wakes.append((thread_id, stored.input_seq if stored else None, list(reply_ids)))
        wake(thread_id)

    monkeypatch.setattr(transport, "write_outbound", write)
    monkeypatch.setattr(server.run_adapter, "wake", observe_wake)
    params = {
        "inputId": "steer_1",
        "threadId": "thread_1",
        "expectedTurnId": _active_turn_id(server),
        "input": [{"type": "text", "text": "queued from app server"}],
    }
    envelope = {"jsonrpc": "2.0", "method": "turn/steer"}
    try:
        _send(transport, server, envelope | {"id": 3, "params": params | {"expectedTurnId": "wrong"}})
        assert _receive_response(transport, 3)["error"] == {"code": -32025, "message": "turn_mismatch"}
        assert server.kernel.store.read_input("thread_1", "steer_1") is None
        assert wakes == []

        _send(transport, server, envelope | {"id": 4, "params": params})
        accepted = cast(dict[str, object], _receive_response(transport, 4)["result"])
        assert accepted["accepted"] and not accepted["replayed"]
        assert wakes == [("thread_1", accepted["inputSeq"], [3, 4])]

        _send(transport, server, envelope | {"id": 5, "params": params})
        assert _receive_response(transport, 5)["result"] == accepted | {"replayed": True}
        assert wakes == [("thread_1", accepted["inputSeq"], [3, 4])]
    finally:
        first_step_can_finish.set()
    _drain_until_turn_completed(transport)

    assert seen_user_messages == [
        [
            "hello",
            "queued from app server",
        ]
    ]


def test_turn_steer_rejects_turn_id_mismatch() -> None:
    first_step_ready = threading.Event()
    first_step_can_finish = threading.Event()

    def first_step(request: LlmRequest) -> LLMResponse:
        _model, _messages = request.model, request.messages
        first_step_ready.set()
        assert first_step_can_finish.wait(timeout=TURN_TIMEOUT)
        return LLMResponse(content="done")

    server, transport = _server_with_scripted_steps([first_step])
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        transport,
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
    assert first_step_ready.wait(timeout=TURN_TIMEOUT)

    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "turn/steer",
            "params": {
                "inputId": "steer_1",
                "threadId": "thread_1",
                "expectedTurnId": "wrong",
                "input": [{"type": "text", "text": "ignored"}],
            },
        },
    )

    response = _receive_response(transport, 3)
    assert response == {
        "jsonrpc": "2.0",
        "id": 3,
        "error": {"code": -32025, "message": "turn_mismatch"},
    }
    first_step_can_finish.set()
    _drain_until_turn_completed(transport)


def test_turn_follow_up_starts_next_turn_after_active_turn_completes() -> None:
    first_step_ready = threading.Event()
    first_step_can_finish = threading.Event()
    seen_user_messages: list[list[str]] = []

    def first_step(request: LlmRequest) -> LLMResponse:
        _model, _messages = request.model, request.messages
        first_step_ready.set()
        assert first_step_can_finish.wait(timeout=TURN_TIMEOUT)
        return LLMResponse(content="first")

    def second_step(request: LlmRequest) -> LLMResponse:
        _model, messages = request.model, request.messages
        seen_user_messages.append([message.content for message in messages if message.role == "user"])
        return LLMResponse(content="second")

    server, transport = _server_with_scripted_steps([first_step, second_step])
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        transport,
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
    assert first_step_ready.wait(timeout=TURN_TIMEOUT)
    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "turn/followUp",
            "params": {
                "inputId": "follow_1",
                "threadId": "thread_1",
                "expectedTurnId": _active_turn_id(server),
                "input": [{"type": "text", "text": "continue"}],
            },
        },
    )

    first_step_can_finish.set()
    outbound = _drain_until_turn_completed(transport, count=2)
    methods = [message.get("method") for message in outbound if "method" in message]

    assert methods.count("turn/started") == 2
    assert methods.count("turn/completed") == 2
    assert seen_user_messages == ([["hello", "continue"]])


def test_turn_interrupt_cancels_active_turn() -> None:
    first_step_ready = threading.Event()
    first_step_can_finish = threading.Event()

    def first_step(request: LlmRequest) -> LLMResponse:
        _model, _messages = request.model, request.messages
        first_step_ready.set()
        assert first_step_can_finish.wait(timeout=TURN_TIMEOUT)
        return LLMResponse(content="continue", tool_calls=[])

    server, transport = _server_with_scripted_steps([first_step], max_cycles=2)
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(
        transport,
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "thread/start", "params": {"inputId": "thread_1", "agentKey": "default"}},
    )
    _send(
        transport,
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
    assert first_step_ready.wait(timeout=TURN_TIMEOUT)

    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "turn/interrupt",
            "params": {
                "actionId": "interrupt_1",
                "threadId": "thread_1",
                "expectedTurnId": _active_turn_id(server),
            },
        },
    )
    response = _receive_response(transport, 3)
    first_step_can_finish.set()
    outbound = _drain_until_turn_completed(transport)
    completed = [message for message in outbound if message.get("method") == "turn/completed"][-1]
    completed_params = completed.get("params")

    assert response == {
        "jsonrpc": "2.0",
        "id": 3,
        "result": {
            "threadId": "thread_1",
            "turnId": ("thread_1/turn/turn_1"),
            "actionId": "interrupt_1",
            "accepted": True,
            "status": "running",
        },
    }
    assert isinstance(completed_params, dict)
    assert cast(dict[str, object], completed_params)["status"] == "failed"


def _server_with_scripted_steps(steps: list[ScriptStep], *, max_cycles: int = 1) -> tuple[AppServer, ChannelTransport]:
    llm = ScriptedLLM(steps=steps)

    transport = ChannelTransport(connection_id="conn_1")
    host = DefaultAppServerHost(
        agent=Agent(name="assistant", instructions="Answer.", model="test-model"),
        run_config=RunConfig(model_provider=FixedModelProvider(llm, _resolved_model()), max_cycles=max_cycles),
    )
    return AppServer(transport=transport, host=host), transport


def _send(transport: ChannelTransport, server: AppServer, payload: dict[str, object]) -> None:
    transport.send_inbound(payload)
    server.processor.process_next(transport)
    if payload.get("method") == "initialize":
        transport.send_inbound({"jsonrpc": "2.0", "method": "initialized"})
        server.processor.process_next(transport)


def _receive_response(transport: ChannelTransport, response_id: int) -> dict[str, object]:
    while True:
        message = transport.receive_outbound(timeout=TURN_TIMEOUT)
        if message.get("id") == response_id:
            return message


def _drain_until_turn_completed(
    transport: ChannelTransport, *, count: int = 1, thread_id: str | None = None
) -> list[dict[str, JsonValue]]:
    outbound: list[dict[str, JsonValue]] = []
    completed = 0
    while completed < count:
        message = transport.receive_outbound(timeout=TURN_TIMEOUT)
        outbound.append(message)
        if message.get("method") == "turn/completed":
            params = message["params"]
            assert isinstance(params, dict)
            if thread_id is None or params["threadId"] == thread_id:
                completed += 1
    return outbound


@pytest.mark.capability("app-server-turns")
def test_child_wait_user_is_exposed_and_reply_targets_child(surface):
    from vv_agent import function_tool
    from vv_agent.types import SubAgentConfig, ToolDirective, ToolExecutionResult

    with surface.store.atomic():
        surface.store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")

    @function_tool
    def wait_child() -> ToolExecutionResult:
        return ToolExecutionResult(
            "", "child needs answer", directive=ToolDirective.WAIT_USER, metadata={"question": "child needs answer"}
        )

    llm = ScriptedLLM(
        [
            LLMResponse("", [ToolCall("child", "create_sub_task", {"agent_id": "worker", "task_description": "work"})]),
            LLMResponse("", [ToolCall("ask", "wait_child", {})]),
            LLMResponse("child done"),
            LLMResponse("parent done"),
        ]
    )
    transport = ChannelTransport(connection_id="conn_1")
    server = AppServer(
        transport=transport,
        host=DefaultAppServerHost(
            agent=Agent(
                "assistant",
                "Delegate.",
                model="test-model",
                tools=[wait_child],
                sub_agents={"worker": SubAgentConfig(model="test-model", description="Work.")},
            ),
            run_config=RunConfig(model_provider=FixedModelProvider(llm, _resolved_model()), max_cycles=3),
        ),
    )
    _send(transport, server, {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"clientInfo": {"name": "test"}}})
    _send(transport, server, {"params": {"inputId": "thread_1"}, "jsonrpc": "2.0", "id": 1, "method": "thread/start"})
    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "turn/start",
            "params": {
                "inputId": "turn_1",
                "expectedTurnId": None,
                "threadId": "thread_1",
                "input": [{"type": "text", "text": "delegate"}],
            },
        },
    )
    notifications = _drain_until_turn_completed(transport, thread_id="thread_1")
    completion = notifications[-1]["params"]
    assert isinstance(completion, dict)
    assert completion["status"] == "interrupted"
    status = next(
        params
        for message in notifications
        if message.get("method") == "thread/status/changed"
        and isinstance(params := message["params"], dict)
        and params["pendingInteraction"]
    )
    assert status["status"] == "child_running"
    wait = status["pendingInteraction"]
    cast(Any, server.run_adapter).join()
    assert wait["prompt"] == "child needs answer" and wait["sessionId"] != "thread_1"
    assert wait["kind"] == "user" and wait["answerSpec"]["kind"] == "text"
    parent = surface.store.read_state("thread_1")[0]
    child = surface.store.read_state(wait["sessionId"])[0]
    assert parent.phase == child.phase == "parked"
    parent_tid = parent.active_turn_id
    _send(
        transport,
        server,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "turn/action",
            "params": {
                "threadId": "thread_1",
                "turnId": parent_tid,
                "actionId": "reply-child",
                "action": text_action(wait, "approved child answer"),
            },
        },
    )
    notifications += _drain_until_turn_completed(transport, thread_id="thread_1")
    final = notifications[-1]["params"]
    assert isinstance(final, dict) and final["finalOutput"] == "parent done"
    for message in notifications:
        params = message.get("params", {})
        assert isinstance(params, dict) and params.get("threadId", "thread_1") == "thread_1"
    cast(Any, server.run_adapter).join()
    from vv_agent.interaction import derive_controller_command_id

    input_id = "controller/" + derive_controller_command_id("thread_1", parent_tid, "reply-child")
    child_state = surface.store.read_state(wait["sessionId"])[0]
    applied = child_state.applied_inputs[input_id]
    stored_item = InboxItem(**applied._payload["input"])
    assert ContentRef.from_dict(stored_item.payload["content"]).content_id
    hydrated = hydrate_input(
        stored_item, hydration_for_session_store(surface.store, wait["sessionId"]), include_actor_attributes=True
    )
    assert hydrated.payload["content"]["text"] == "approved child answer"
    assert hydrated.actor is not None
    assert input_id not in surface.store.read_state("thread_1")[0].applied_inputs
    receipt = server.kernel.answer(
        "thread_1",
        server.kernel._runtime_view("thread_1"),
        target_of(wait),
        InteractionAnswer("text", text="approved child answer"),
        input_id,
        actor=hydrated.actor,
    )
    assert receipt.replayed
    from vv_agent.session.store import Conflict

    with pytest.raises(Conflict):
        server.kernel.answer(
            "thread_1",
            server.kernel._runtime_view("thread_1"),
            target_of(wait),
            InteractionAnswer("text", text="different answer"),
            input_id,
            actor=hydrated.actor,
        )
    retained_head = surface.store.read_state("thread_1")[1][-1].seq
    retained_handles = len(surface.handles)
    adapter = cast(Any, server.run_adapter)
    replay = adapter.controller_action(
        connection_id="conn_1",
        thread_id="thread_1",
        turn_id=parent_tid,
        action_id="reply-child",
        action=text_action(wait, "approved child answer"),
    )
    assert replay["accepted"]

    from vv_agent.session.app_server import SubmissionConflict

    with pytest.raises(SubmissionConflict):
        adapter.controller_action(
            connection_id="conn_1", thread_id="thread_1", turn_id=parent_tid, action_id="reply-child", action={"kind": "cancel"}
        )
    assert surface.store.read_state("thread_1")[1][-1].seq == retained_head and len(surface.handles) == retained_handles
    assert not llm.steps


def _active_turn_id(server):
    active = server.state_manager.active_turn("thread_1")
    assert active is not None
    return active.turn_id
