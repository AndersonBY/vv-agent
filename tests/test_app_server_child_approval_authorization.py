"""Implicit foreground-child approvals require the host's read authorization."""

from contextlib import ExitStack, nullcontext
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call, sentinel

import pytest
from support.s1_fixture_values import content_ref, principal
from test_app_server_distributed import eventually, node, request, submission
from test_app_server_review_regressions import record_output

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import ChannelTransport, DefaultAppServerHost, MessageProcessor, OutgoingRouter, RequestId
from vv_agent.app_server.thread_state import ThreadStateManager
from vv_agent.events import ApprovalResolvedEvent
from vv_agent.interaction import derive_controller_command_id
from vv_agent.session import app_server as app_server_module
from vv_agent.session.app_server import _KernelRunAdapter, _KernelThreadStore, _NotificationPosition
from vv_agent.session.records import InboxItem, SessionSpec, make_record
from vv_agent.session.store import StoredInput, StoredRecord
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


def _status_state(thread_id, waits=(), operations=None):
    turn_id = f"{thread_id}-turn"
    return SimpleNamespace(
        active_turn_id=turn_id,
        turns={
            turn_id: SimpleNamespace(ended=False, wait=None, suspended=False, start=SimpleNamespace(_payload={"generation": 0}))
        },
        closed=False,
        archived=False,
        phase="parked",
        next_drive_ms=None,
        operations=operations or {},
        applied_inputs={},
        _pending_turn_waits=lambda _: [((operation_id, 1), {"handle": handle}) for operation_id, handle in waits],
    )


def _status_adapter(store, monkeypatch):
    driver = object.__new__(SessionDriver)
    store.peek_inbox.return_value = ()
    driver.store = store
    monkeypatch.setattr(driver, "_read_state", lambda sid, _store: store.read_state(sid))
    adapter = object.__new__(_KernelRunAdapter)
    adapter.kernel = driver
    adapter.clock = SystemClock()
    adapter._host = Mock()
    adapter._router = Mock()
    adapter._state_manager = ThreadStateManager()
    return adapter


@pytest.mark.parametrize("background", [False, True], ids=["parked", "background"])
def test_parent_status_denies_child_before_reading_and_when_sending(background, monkeypatch):
    handle = {"kind": "child", "session_id": "child", "background": background}
    state = _status_state(
        "parent",
        waits=() if background else [("op", handle)],
        operations={
            "op": SimpleNamespace(
                turn_id="parent-turn",
                state="completed",
                attempts={1: SimpleNamespace(child_handle=handle, state="completed")},
                unconfirmed=False,
            )
        }
        if background
        else None,
    )
    store = Mock()
    store.read_state.side_effect = {"parent": (state, [SimpleNamespace(seq=1)], 0)}.__getitem__
    adapter = _status_adapter(store, monkeypatch)
    adapter._host.authorize.return_value = False

    status = adapter.public_thread_status("parent", connection_id="observer")
    assert status["pendingInteraction"] is None
    store.read_state.assert_called_once_with("parent")
    adapter._host.authorize.assert_called_once_with("observer", "thread/read", {"threadId": "child"})
    projection = adapter._thread_status_projection("parent", connection_id="observer")
    adapter._send_thread_notification("observer", "thread/status/changed", projection)
    adapter._router.send_notification.assert_called_once_with("observer", "thread/status/changed", status)


def test_parent_status_notifications_select_visible_waits_from_the_captured_snapshot(monkeypatch):
    def approval(sid, operation, kind="approval"):
        handle = {"kind": kind, **({"request_id": operation} if kind == "approval" else {})}
        record = SimpleNamespace(kind="op_parked", turn_id=f"{sid}-turn", operation_id=operation, attempt=1, record_id=operation)
        return handle, SimpleNamespace(seq=2, record=record, payload={"handle": handle})

    def waiting(sid, *waits):
        entries = [approval(sid, *wait) for wait in waits]
        records = [row for _, row in entries]
        return _status_state(sid, [(row.record.operation_id, handle) for handle, row in entries]), records, 0

    def children(*ids):
        return {"kind": "child", "session_id": ids[0], "background": False, "siblings": [{"session_id": sid} for sid in ids[1:]]}

    monkeypatch.setattr("vv_agent.session.surfaces.hydration_for_session_store", Mock())
    monkeypatch.setattr("vv_agent.session.surfaces.hydrate_record_payload", lambda row, _: row.payload)
    monkeypatch.setattr(
        "vv_agent.session.interactions.user_interaction", lambda sid, *_args, **_kwargs: {"kind": "user", "sessionId": sid}
    )
    store = Mock()
    store.read_state.side_effect = {
        "parent": (
            _status_state("parent", [("branch", children("denied-ancestor", "z", "b", "a-user"))]),
            [SimpleNamespace(seq=17)],
            0,
        ),
        "denied-ancestor": (_status_state("denied-ancestor", [("nested", children("a-approval"))]), [SimpleNamespace(seq=2)], 0),
        "a-approval": waiting("a-approval", ("hidden",)),
        "z": waiting("z", ("last-session",)),
        "b": waiting("b", ("second-operation",), ("first-operation",)),
        "a-user": waiting("a-user", ("question", "user")),
    }.__getitem__
    adapter = _status_adapter(store, monkeypatch)
    allowed = {"observer": {"a-approval", "a-user", "b", "z"}, "blocked": {"a-approval"}}
    adapter._host.authorize.side_effect = lambda owner, _, params: params["threadId"] in allowed[owner]

    public = adapter.public_thread_status("parent", connection_id="observer")
    assert public["pendingInteraction"]["requestId"] == "first-operation"
    assert all(call.args != ("a-approval",) for call in store.read_state.call_args_list)
    status = adapter._thread_status_projection("parent")
    store.read_state.reset_mock(side_effect=True)
    store.read_state.side_effect = AssertionError("notification must reuse the captured status")
    state = adapter._state_manager
    state.subscribe("parent", "observer")
    state.subscribe("parent", "blocked")

    adapter._notify_subscribers("parent", "thread/status/changed", status)
    by_receiver = {call.args[0]: call.args[2] for call in adapter._router.send_notification.call_args_list}
    assert by_receiver == {"observer": public, "blocked": {**public, "pendingInteraction": None}}
    assert status.status["projectionWatermark"] == 17
    store.read_state.assert_not_called()

    adapter._router.send_notification.reset_mock()
    allowed["observer"].remove("b")
    adapter._notify_subscribers("parent", "thread/status/changed", status)
    by_receiver = {call.args[0]: call.args[2] for call in adapter._router.send_notification.call_args_list}
    assert by_receiver["observer"]["pendingInteraction"]["requestId"] == "last-session"
    assert by_receiver["observer"]["projectionWatermark"] == 17
    store.read_state.assert_not_called()

    adapter._router.send_notification.reset_mock()
    subscriptions = state.reserve_notification_batch("parent", lambda: True)
    assert subscriptions is not None

    def replace_subscription(*_):
        state.unsubscribe("parent", "observer")
        state.subscribe("parent", "observer")
        return True

    adapter._host.authorize.side_effect = replace_subscription
    adapter._send_thread_notification("observer", "thread/status/changed", status, subscription=subscriptions["observer"])
    adapter._router.send_notification.assert_not_called()


@pytest.mark.parametrize("replaced_subscription", [False, True])
def test_child_approval_resolved_requires_current_read_and_subscription(monkeypatch, replaced_subscription):
    created = SimpleNamespace(record=SimpleNamespace(_payload={"parent_session_id": "parent"}))
    applied = SimpleNamespace(seq=2, record=SimpleNamespace(kind="input_applied", turn_id="child-turn"))
    store = Mock()
    store.read_state.return_value = (SimpleNamespace(active_turn_id=None), [created, applied], 0)
    adapter = _status_adapter(store, monkeypatch)
    adapter._store = Mock()
    adapter._notification_positions = {"child": _NotificationPosition(1, implicit_child=True)}
    state = adapter._state_manager
    state.subscribe("child", "observer")
    monkeypatch.setattr(adapter, "_hydration", Mock())
    monkeypatch.setattr(adapter, "_settle_turn_connections", Mock())
    monkeypatch.setattr(adapter, "_has_pending_start_input", Mock(return_value=False))
    resolved = ApprovalResolvedEvent(
        run_id="child-turn",
        trace_id="trace",
        session_id="child",
        tool_name="fixture",
        tool_call_id="tool-call",
        request_id="request",
        action="deny",
        metadata={"session_seq": 2},
    )
    monkeypatch.setattr(app_server_module, "project_records", Mock(return_value=[resolved]))

    def authorize(*_):
        if replaced_subscription:
            state.unsubscribe("child", "observer")
            state.subscribe("child", "observer")
        return replaced_subscription

    adapter._host.authorize.side_effect = authorize
    assert adapter._publish_turns("child", store=store, rows=(applied,))
    assert adapter._notification_positions["child"].seq == 2
    adapter._host.authorize.assert_called_once_with("observer", "thread/read", {"threadId": "child"})
    adapter._router.send_notification.assert_not_called()


@pytest.mark.parametrize("retained", [False, True])
def test_parent_approval_requires_current_authority_for_owning_child(monkeypatch, retained):
    wait = {
        "turn_id": "child-turn",
        "request_id": "request",
        "operation_id": "operation",
        "attempt": 1,
        "request_digest": "digest",
        "scope": "call",
    }
    previous = ("child", InboxItem("approval/request/answer", "approval_answer", wait, "child-turn", 0)) if retained else None
    driver = object.__new__(SessionDriver)
    store = Mock()
    store.read_state.return_value = (SimpleNamespace(active_turn_id="parent-turn"), [], 0)
    driver.store = store
    monkeypatch.setattr(driver, "_retained_reply", Mock(return_value=previous))
    monkeypatch.setattr(driver, "waits", Mock(return_value=[("child", None, wait)]))
    read_policy = Mock(side_effect=AssertionError("a denied approval must never read the child's execution policy"))
    monkeypatch.setattr(driver, "_read_state", read_policy)
    push = Mock(side_effect=AssertionError("a denied approval must never reach the inbox"))
    monkeypatch.setattr(driver, "push", push)
    adapter = object.__new__(_KernelRunAdapter)
    adapter.kernel = driver
    adapter._store = Mock()
    adapter._host = host = Mock()
    adapter._router = router = Mock()
    host.authorize.return_value = False
    params = {"threadId": "parent", "turnId": "parent-turn", "requestId": "request", "decision": "deny"}

    with pytest.raises(PermissionError, match="permission_denied"):
        adapter.resolve_approval(
            connection_id="observer",
            thread_id="parent",
            turn_id="parent-turn",
            request_id="request",
            decision={"action": "deny", "reason": "", "metadata": {}},
            authorization_params=params,
        )

    host.authorize.assert_called_once_with(
        "observer", "approval/resolve", {**params, "threadId": "child", "turnId": "child-turn"}
    )
    read_policy.assert_not_called()
    store.read_input.assert_not_called()
    push.assert_not_called()
    router.cancel_server_request.assert_not_called()


@pytest.mark.parametrize("consumed", [False, True], ids=["pending", "consumed"])
def test_retained_child_reply_requires_current_authority_before_hydration(monkeypatch, consumed):
    action = {
        "kind": "respond",
        "target": {
            "sessionId": "child",
            "turnId": "requested-turn",
            "generation": 0,
            "interactionId": "question",
            "operationId": "operation",
            "attempt": 1,
            "requestDigest": "0" * 64,
        },
        "answer": {"kind": "text", "text": "synthetic reply"},
    }
    params = {"threadId": "parent", "turnId": "parent-turn", "actionId": "reply", "action": action}
    input_id = "controller/" + derive_controller_command_id("parent", "parent-turn", "reply")
    retained = InboxItem(input_id, "user", {"content": content_ref("reply")}, "child-turn", 0, actor=principal())
    created = StoredRecord(
        SessionSpec("parent", principal(), content_ref("workspace"), attributes=content_ref("attributes")).record(),
        seq=1,
        commit_id="create",
        writer_epoch=0,
        created_ms=0,
    )
    parked = StoredRecord(
        make_record(
            "op_parked",
            session_id="parent",
            turn_id="parent-turn",
            operation_id="delegate",
            attempt=1,
            payload={
                "phase": "after_dispatch",
                "handle": {
                    "kind": "child",
                    "session_id": "child",
                    "turn_id": "child-turn",
                    "generation": 0,
                    "background": False,
                    "delivery_target": {
                        "session_id": "parent",
                        "turn_id": "parent-turn",
                        "generation": 0,
                        "operation_id": "delegate",
                        "attempt": 1,
                    },
                },
                "poll_at_ms": None,
                "deadline_ms": None,
            },
        ),
        seq=2,
        commit_id="park",
        writer_epoch=1,
        created_ms=1,
    )
    child = _status_state("child")
    store = Mock()
    adapter = _status_adapter(store, monkeypatch)
    store.atomic.side_effect = nullcontext
    store.read_state.side_effect = {
        "parent": (_status_state("parent"), [created, parked], 0),
        "child": (child, [], 0),
    }.__getitem__
    if consumed:
        child.applied_inputs[input_id] = SimpleNamespace(_payload={"input": retained.to_dict()})
    else:
        pending = StoredInput(retained, input_seq=1, received_ms=1, consumed_seq=None)
        store.peek_inbox.side_effect = {"parent": (), "child": (pending,)}.__getitem__

    adapter._store = thread_store = _KernelThreadStore(adapter.kernel)
    monkeypatch.setattr(thread_store, "_hydration", Mock(return_value=sentinel.parent_hydration))
    creation = Mock(return_value={"attributes": {"app_server": {"agent_key": "fixture", "cwd": "/fixture", "metadata": {}}}})
    monkeypatch.setattr(app_server_module, "hydrate_record_payload", creation)
    forbidden = Mock(side_effect=AssertionError("child authorization must precede content access and delivery"))
    monkeypatch.setattr(adapter.kernel, "_read_state", forbidden)
    monkeypatch.setattr(app_server_module, "hydrate_input", forbidden)
    for method in (
        "_controller_actor_payload",
        "_controller_actor_matches",
        "_recover_written_target",
        "_thread_status_projection",
        "_notify_subscribers",
    ):
        monkeypatch.setattr(adapter, method, forbidden)

    host = adapter._host
    host.resolve_principal = None
    host.authorize.side_effect = lambda _, _method, authorized: authorized["threadId"] == "parent"
    router = OutgoingRouter()
    monkeypatch.setattr(router, "send_response", forbidden)
    monkeypatch.setattr(router, "send_notification", forbidden)
    transport = ChannelTransport(connection_id="observer")
    router.register_transport(transport)
    processor = MessageProcessor(router=router, host=host, store=thread_store, run_adapter=adapter)
    processor.connection_state("observer").initialized = True
    processor.process_message("observer", {"jsonrpc": "2.0", "id": "reply", "method": "turn/action", "params": params})

    response = transport.receive_outbound(timeout=0)
    assert response["id"] == "reply"
    assert response["error"] == {"code": -32027, "message": "permission_denied", "data": {"reason": "permission_denied"}}
    assert host.authorize.call_args_list == [
        call("observer", "turn/action", params),
        call("observer", "turn/action", params | {"threadId": "child", "turnId": "child-turn"}),
    ]
    creation.assert_called_once_with(created, sentinel.parent_hydration, hydrate_nested=False)
    forbidden.assert_not_called()
    store.read_input.assert_not_called()


@pytest.mark.parametrize("access", ["denied", "revoked", "allowed", "unsubscribed"])
def test_implicit_child_approval_requires_host_read_access(tmp_path, monkeypatch, access):
    child_model_entered, release_model = Event(), Event()
    child_read_denied = Event()
    sid, connection = "thread", "owner"

    @function_tool(needs_approval=True)
    def protected(value: str) -> str:
        return value

    child = Agent("child", "Call protected.", tools=[protected])
    parent = Agent("parent", "Delegate.", tools=[child.as_tool(name="child")])

    def child_model(_request):
        child_model_entered.set()
        assert release_model.wait(30), "child model was not released"
        return LLMResponse("", [ToolCall("protected-call", "protected", {"value": "synthetic-child-value"})])

    provider = ScriptedModelProvider.from_steps(
        "test",
        "m",
        [LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]), child_model],
    )
    child_reads = []

    class Host(DefaultAppServerHost):
        child_read_allowed = access != "denied"

        def authorize(self, connection_id, method, params):
            if method != "thread/read" or params.get("threadId") == sid:
                return super().authorize(connection_id, method, params)
            allowed = self.child_read_allowed
            child_reads.append((connection_id, dict(params), allowed))
            if not allowed:
                child_read_denied.set()
            return allowed

    host = Host(agent=parent, run_config=RunConfig(model_provider=provider, approval_timeout_seconds=180))
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", connection, provider, host=host)
        stack.callback(release_model.set)
        messages = record_output(server, monkeypatch)
        created = request(server, 1, "thread/start", {"inputId": sid})
        assert "result" in created, created
        started = request(server, 2, "turn/start", submission(sid))
        assert "result" in started, started
        assert child_model_entered.wait(20), "the admitted child did not run its model"
        store = server.kernel.store
        (child_sid,) = (session_id for session_id in store.list_sessions() if session_id != sid)
        read_request = (connection, {"threadId": child_sid})
        assert server.state_manager.is_subscribed(sid, connection)

        if access in {"revoked", "unsubscribed"}:
            eventually(lambda: server.state_manager.is_subscribed(child_sid, connection))
            assert (*read_request, True) in child_reads
        if access == "revoked":
            child_turn_id = store.read_state(child_sid)[0].active_turn_id
            assert child_turn_id is not None
            assert server.run_adapter._turn_connections[(child_sid, child_turn_id)] == connection
            host.child_read_allowed = False
        if access == "unsubscribed":
            response = request(server, "unsubscribe", "thread/unsubscribe", {"threadId": sid})
            assert response["result"] == {"threadId": sid, "subscribed": False}
            assert not server.state_manager.is_subscribed(sid, connection)
            assert not server.state_manager.is_subscribed(child_sid, connection)
            assert server.router.is_registered(connection)
        release_model.set()

        def approval_parks():
            return [
                row
                for row in store.read(child_sid).records
                if row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "approval"
            ]

        eventually(approval_parks, timeout=15)
        (parked,) = approval_parks()
        request_id = parked.record._payload["handle"]["request_id"]
        eventually(lambda: store.lease_status(child_sid)[2] == 0)

        def approval_messages():
            return [
                message
                for message in messages
                if message.get("method") in {"approval/requested", "approval/request"}
                and (message["params"]["threadId"] == child_sid or message["params"]["requestId"] == request_id)
            ]

        if access == "allowed":
            eventually(lambda: server.router.get_pending_server_request(RequestId(request_id)) is not None, timeout=10)
            eventually(lambda: len(approval_messages()) >= 2)
        if access == "revoked":
            # A coordinator pass can read the child before the approval commits.
            assert child_read_denied.wait(10), "approval observer did not check the revoked child read permission"
        worker = server.kernel._worker
        assert worker.wait_for_coordinate_pass(worker.coordinate_pass, 10)
        delivery = approval_messages()
        pending = server.router.get_pending_server_request(RequestId(request_id))
        if access == "allowed":
            assert (*read_request, True) in child_reads
            assert [message["method"] for message in delivery] == ["approval/requested", "approval/request"]
            assert all(message["params"]["threadId"] == child_sid for message in delivery)
            assert all(message["params"]["turnId"] == parked.record.turn_id for message in delivery)
            assert all(message["params"]["requestId"] == request_id for message in delivery)
            assert delivery[1]["id"] == request_id
            assert delivery[1]["params"]["arguments"] == {"value": "synthetic-child-value"}
            assert pending is not None and pending.connection_id == connection
        elif access in {"denied", "revoked"}:
            assert delivery == [] and pending is None
            assert (*read_request, False) in child_reads
        else:
            assert delivery == [] and pending is None
            status = request(server, "status", "thread/status", {"threadId": sid})["result"]
            assert status["pendingInteraction"] == {
                "kind": "approval",
                "sessionId": child_sid,
                "turnId": parked.record.turn_id,
                "requestId": request_id,
            }


def test_parent_unsubscribe_preserves_independent_child_subscriptions():
    state = ThreadStateManager()
    state.subscribe("root", "owner")
    for child_id, parent_id in (("child", "root"), ("grandchild", "child"), ("explicit", "root")):
        assert state.subscribe_at_snapshot(child_id, "owner", 0, lambda: True, implicit_parent=parent_id)
    state.subscribe("child", "observer")
    assert state.subscribe_at_snapshot("explicit", "owner", 0, lambda: True)

    assert state.unsubscribe("root", "owner") == {"root", "child", "grandchild"}
    assert state.subscribers("child") == {"observer"}
    assert state.subscribers("explicit") == {"owner"}
    assert not state.is_subscribed("grandchild", "owner")
    assert not state.subscribe_at_snapshot("late", "owner", 0, lambda: True, implicit_parent="root")


def test_parent_unsubscribe_preserves_replacement_child_callback(monkeypatch):
    adapter = object.__new__(_KernelRunAdapter)
    adapter._gateway_approval_eligible = None
    state = adapter._state_manager = ThreadStateManager()
    router = adapter._router = OutgoingRouter()
    adapter._notification_positions = {}
    adapter._turn_connections = {}
    for connection in ("owner", "replacement"):
        state.subscribe("root", connection)
        router.register_transport(ChannelTransport(connection_id=connection))
    assert adapter._open_implicit_child("child", "turn", "owner", 0, parent_id="root")
    request_id = RequestId("approval")
    params = {"threadId": "child", "turnId": "turn"}
    router.send_server_request("owner", "approval/request", params, request_id=request_id)
    cancel_matching = router._cancel_matching_server_requests

    def replace_before_cancel(connection_id, **filters):
        assert "child" not in adapter._notification_positions
        assert ("child", "turn") not in adapter._turn_connections
        assert router.cancel_server_request(request_id)
        assert adapter._open_implicit_child("child", "turn", "replacement", 0, parent_id="root", reopening=True)
        router.send_server_request("replacement", "approval/request", params, request_id=request_id)
        return cancel_matching(connection_id, **filters)

    monkeypatch.setattr(router, "_cancel_matching_server_requests", replace_before_cancel)
    adapter.unsubscribe("root", "owner")

    assert adapter._turn_connections[("child", "turn")] == "replacement"
    pending = router.get_pending_server_request(request_id)
    assert pending is not None and pending.connection_id == "replacement"


@pytest.mark.parametrize("write_failure", [False, True], ids=["disconnect", "write-failure"])
def test_transport_disconnect_preserves_replacement_approval(monkeypatch, write_failure):
    adapter = object.__new__(_KernelRunAdapter)
    adapter._gateway_approval_eligible = None
    state = adapter._state_manager = ThreadStateManager()
    router = adapter._router = OutgoingRouter()
    adapter.kernel = SimpleNamespace(store=SimpleNamespace(lease_status=lambda _sid: (1, 1, 0)))
    thread_id, turn_id = "thread", "thread/turn/input"
    adapter._notification_positions = {thread_id: _NotificationPosition(0)}
    adapter._turn_connections = {(thread_id, turn_id): "owner"}
    owner = ChannelTransport(connection_id="owner")
    replacement = ChannelTransport(connection_id="replacement")
    for transport in (owner, replacement):
        state.subscribe(thread_id, transport.connection_id)
        router.register_transport(transport)
    store = object.__new__(_KernelThreadStore)
    processor = MessageProcessor(router=router, store=store, state_manager=state, run_adapter=adapter)
    request_id = RequestId("approval")
    params = {"threadId": thread_id, "turnId": turn_id}
    old = router.send_server_request("owner", "approval/request", params, request_id=request_id)
    cancel_matching = router.cancel_matching_server_requests

    def rebind():
        assert not router.is_registered("owner")
        assert router.get_pending_server_request(request_id) is None
        with pytest.raises(RuntimeError, match="client_disconnected"):
            old.result(timeout=0)
        assert adapter._claim_disconnected_turn_owner("replacement", thread_id, SimpleNamespace(active_turn_id=turn_id))
        router.send_server_request("replacement", "approval/request", params, request_id=request_id)

    def rebind_before_stale_cancel(**filters):
        rebind()
        return cancel_matching(**filters)

    def handle_disconnect(connection_id):
        processor._handle_disconnect(connection_id)
        if adapter._turn_connections[(thread_id, turn_id)] is None:
            rebind()

    monkeypatch.setattr(router, "cancel_matching_server_requests", rebind_before_stale_cancel)
    router.set_disconnect_handler(handle_disconnect)

    if write_failure:
        owner.close()
        router.send_response("owner", RequestId("write"), {})
    else:
        processor.disconnect_connection("owner")

    assert state.subscribers(thread_id) == {"replacement"}
    assert adapter._turn_connections[(thread_id, turn_id)] == "replacement"
    pending = router.get_pending_server_request(request_id)
    assert pending is not None and pending.connection_id == "replacement"
    assert replacement.receive_outbound(timeout=0)["id"] == request_id.to_wire()
