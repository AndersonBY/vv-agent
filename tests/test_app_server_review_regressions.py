"""VA1 review regressions exercise real App Server, Runtime and durable stores."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from queue import Empty
from threading import Event
from time import monotonic

import pytest
from support.interactions import displayed_target
from test_app_server_distributed import eventually, node, request, request_with_outbound, submission
from test_app_server_observer_lifecycle import _until

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import AppServer, AppServerHost, ChannelTransport, DefaultAppServerHost
from vv_agent.app_server.processor import CLIENT_METHODS
from vv_agent.app_server.protocol import ModelListResponse
from vv_agent.interaction import derive_controller_command_id
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.types import LLMResponse, ToolCall


def record_output(server, monkeypatch):
    messages = []
    write = server.transport.write_outbound

    def recorded(message):
        messages.append(message)
        write(message)

    monkeypatch.setattr(server.transport, "write_outbound", recorded)
    return messages


def test_default_runtime_uses_custom_host_resolver(tmp_path, monkeypatch):
    import json

    from vv_agent.model import ModelRef, VvLlmModelProvider

    catalog = tmp_path / "catalog.json"
    catalog.write_text(
        json.dumps(
            {
                "VERSION": "2",
                "backends": {"test": {"models": {"a": {"id": "a-2024", "endpoints": ["local"]}}}},
                "endpoints": [{"id": "local", "api_key": "placeholder", "api_base": "https://example.invalid/v1"}],
            }
        )
    )
    provider = VvLlmModelProvider.from_settings_file(catalog)
    monkeypatch.setattr(
        VvLlmModelProvider, "client", lambda *args: ScriptedModelProvider.new("test", "a-2024", [LLMResponse("done")]).llm
    )

    resolved_requests = []

    class Host(AppServerHost):
        def authorize_tool_result_resource(self, request):
            return False

        def resolve_model(self, request):
            resolved_requests.append(request)
            assert request["model"] == "a-2024" and request["route"] == {}
            resolved = provider.resolve(ModelRef.backend("test", "a"))
            return provider.client(resolved), resolved

        def authorize(self, connection_id, method, params):
            return True

        def resolve_agent(self, request):
            return Agent("test", "Answer.", model=ModelRef.backend("test", "a"))

        def build_run_config(self, request):
            return RunConfig(model_provider=provider)

        def list_models(self, request):
            return ModelListResponse([])

    server = AppServer(transport=ChannelTransport(connection_id="A"), host=Host())
    try:
        request(server, 0, "initialize", {"clientInfo": {"name": "test"}})
        request(server, 1, "thread/start", {"inputId": "thread"})
        request(server, 2, "turn/start", submission())
        server.run_adapter.join()
        assert server.store.read_thread("thread").turns[0].result["finalOutput"] == "done"
        assert len(resolved_requests) == 2
    finally:
        server.kernel.close()


def test_nonholder_acquires_once_and_both_nodes_observe_each_durable_turn(tmp_path, monkeypatch):
    entered, release = Event(), Event()
    calls = []

    def model(req):
        calls.append(req.model)
        if len(calls) == 1:
            entered.set()
            assert release.wait(10)
        return LLMResponse("done")

    with ExitStack() as stack:
        a = node(stack, tmp_path / "store", "A", ScriptedModelProvider.from_callback("test", "m", model))
        b = node(stack, tmp_path / "store", "B", a.host._run_config.model_provider)
        stack.callback(release.set)
        outputs = [record_output(s, monkeypatch) for s in (a, b)]
        claim_attempts = []
        drive_factory = b.kernel._drive_store_factory

        @contextmanager
        def counted_drive_store():
            with drive_factory() as drive_store:
                raw_drive_store = getattr(drive_store, "_store", drive_store)
                claim_runnable = raw_drive_store.claim_runnable

                def counted_claim_runnable(*args, **kwargs):
                    result = claim_runnable(*args, **kwargs)
                    claim_attempts.append(result)
                    return result

                monkeypatch.setattr(raw_drive_store, "claim_runnable", counted_claim_runnable)
                yield drive_store

        monkeypatch.setattr(b.kernel, "_drive_store_factory", lambda: counted_drive_store())
        request(a, 1, "thread/start", {"inputId": "thread"})
        tid = request(a, 2, "turn/start", submission())["result"]["turnId"]
        assert entered.wait(5)
        request(b, 3, "thread/resume", {"threadId": "thread"})
        b.run_adapter.join()
        first_claim_count = len(claim_attempts)
        assert first_claim_count >= 1
        request(b, 4, "turn/followUp", submission(identity="next", expected=tid))
        b.run_adapter.join()
        assert len(claim_attempts) > first_claim_count  # Each explicit wake reaches the worker claim boundary.
        release.set()
        turn_ids = (tid, "thread/turn/next")
        methods = ("turn/started", "turn/completed")
        expected = [(method, turn) for turn in turn_ids for method in methods]

        def lifecycle(messages):
            return [(m["method"], m["params"]["turnId"]) for m in messages if m.get("method") in methods]

        def terminal_and_observed():
            state, _, _ = b.kernel.store.read_state("thread")
            return all(turn in state.turns and state.turns[turn].ended for turn in turn_ids) and all(
                len(lifecycle(messages)) >= len(expected) for messages in outputs
            )

        eventually(terminal_and_observed)
        for messages in outputs:
            assert lifecycle(messages) == expected
        assert calls == ["m", "m"]
        assert request(b, 5, "thread/start", {"inputId": "thread"})["result"]["status"] == "terminal"


def test_authorization_precedes_every_thread_dispatch(tmp_path, monkeypatch):
    class Host(DefaultAppServerHost):
        def authorize(self, connection_id, method, params):
            target = params.get("inputId") if method == "thread/start" else params.get("threadId")
            return not (connection_id == "B" and target == "T")

    server = AppServer(
        transport=ChannelTransport(connection_id="B"),
        host=Host(run_config=RunConfig(model_provider=ScriptedModelProvider.new("test", "m", []))),
    )
    try:
        request(server, 0, "initialize", {"clientInfo": {"name": "B"}})
        server.kernel.create("T", ".", {"app_server": {"agent_key": "default", "cwd": None, "metadata": {}}})
        monkeypatch.setattr(server.store, "read_thread", lambda *a, **kw: pytest.fail("Unauthorized read"))
        monkeypatch.setattr(server.store, "list_threads", lambda **kw: pytest.fail("Unauthorized list"))
        assert request(server, "create", "thread/start", {"inputId": "T"})["error"]["code"] == -32027
        for identity, method in enumerate(CLIENT_METHODS, 1):
            if method.startswith(("thread/", "turn/")) or method == "approval/resolve":
                response = request(server, identity, method, {"threadId": "T", "inputId": "T"})
                expected_error: dict[str, object] = {"code": -32027, "message": "permission_denied"}
                if method == "thread/toolResult/read":
                    expected_error["data"] = {"reason": "permission_denied"}
                assert response["error"] == expected_error, method
        monkeypatch.undo()
        server.kernel.create("U", ".", {"app_server": {"agent_key": "default", "cwd": None, "metadata": {}}})
        listed = request(server, "list", "thread/list", {})["result"]["threads"]
        assert [t["threadId"] for t in listed] == ["U"]
        assert not server.state_manager.subscribers("T")
        assert server.kernel.store.peek_inbox("T") == ()
    finally:
        server.kernel.close()


@pytest.mark.parametrize("method", CLIENT_METHODS)
def test_exactly_one_response_per_request_including_closed_params(tmp_path, monkeypatch, method):
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", ScriptedModelProvider.new("test", "m", []))
        request(server, 1, "thread/start", {"inputId": "thread"})
        messages = record_output(server, monkeypatch)
        params = submission(expected="thread/turn/missing") | {"unknown": True}
        request(server, "review", method, params)
        responses = [m for m in messages if m.get("id") == "review" and ("result" in m or "error" in m)]
        assert len(responses) == 1


def test_post_receipt_start_failure_is_a_notification(tmp_path, monkeypatch):
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", ScriptedModelProvider.new("test", "m", []))
        request(server, 1, "thread/start", {"inputId": "thread"})
        messages = record_output(server, monkeypatch)

        def fail(*args, **kw):
            raise RuntimeError("start failed after durable admission")

        monkeypatch.setattr(server.run_adapter, "_start", fail)
        assert request(server, 2, "turn/start", submission())["result"]["accepted"]
        assert Counter(m["id"] for m in messages if "id" in m) == {2: 1}
        assert any(m.get("method") == "error/warning" and m["params"]["code"] == "drive_start" for m in messages)


@pytest.mark.parametrize(
    "identity",
    [
        "parent/child/digest",
        "approval/rid/answer",
        "app_server/archive",
        "controller/hash",
        " leading",
        "trailing ",
        "newline\n",
        "x" * 129,
        "",
        "模型",
    ],
)
def test_client_ids_cannot_squat_internal_sessions_or_inputs(tmp_path, identity):
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", ScriptedModelProvider.new("test", "m", []))
        assert request(server, 1, "thread/start", {"inputId": identity})["error"]["code"] == -32602
        request(server, 2, "thread/start", {"inputId": "thread"})
        for method in ("turn/start", "turn/steer", "turn/followUp"):
            assert (
                request(server, method, method, submission(identity=identity, expected="thread/turn/initial"))["error"]["code"]
                == -32602
            )
        for method, params in (
            ("thread/model/select", {"threadId": "thread", "inputId": identity, "selection": None}),
            (
                "turn/action",
                {"threadId": "thread", "turnId": "thread/turn/initial", "actionId": identity, "action": {"kind": "cancel"}},
            ),
            ("turn/interrupt", {"threadId": "thread", "expectedTurnId": "thread/turn/initial", "actionId": identity}),
        ):
            assert request(server, method, method, params)["error"]["code"] == -32602
        assert server.kernel.store.peek_inbox("thread") == ()


def test_child_approval_answer_from_b_wakes_a_while_a_stays_connected(tmp_path, record_property):
    effects = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    child = Agent("child", "Call protected.", tools=[protected])
    parent = Agent("parent", "Delegate.", tools=[child.as_tool(name="child")])
    provider = ScriptedModelProvider.new(
        "test",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            LLMResponse("", [ToolCall("protected-call", "protected", {})]),
            LLMResponse("child done"),
            LLMResponse("parent done"),
        ],
    )
    # Load the SDK and tokenizer before measuring cross-node approval delivery.
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model=provider.default_model)

    class WriteOnlyApprover(DefaultAppServerHost):
        def authorize(self, connection_id, method, params):
            return method == "approval/resolve"

    approver = WriteOnlyApprover(agent=parent, run_config=RunConfig(model_provider=provider))
    with ExitStack() as stack:
        a = node(stack, tmp_path / "store", "A", provider, agent=parent)
        b = node(stack, tmp_path / "store", "B", provider, host=approver)
        store = a.kernel.store

        def record_timeout(phase):
            record_property("outbound_timeout_phase", phase)
            record_property("pending_server_requests_at_timeout", a.router.pending_server_request_count())
            record_property("protected_effect_count_at_timeout", len(effects))
            record_property(
                "durable_progress_at_timeout",
                {
                    sid: {
                        "lease": store.lease_status(sid),
                        "records": [(row.seq, row.record.kind) for row in store.read_state(sid)[1]],
                        "ready_inbox": [entry.item.kind for entry in store.peek_inbox(sid)],
                    }
                    for sid in store.list_sessions(limit=100)
                },
            )

        request(a, 1, "thread/start", {"inputId": "thread"})
        assert a.state_manager.is_subscribed("thread", "A")
        start_requested_at = monotonic()
        response, outbound = request_with_outbound(a, 2, "turn/start", submission())
        tid = response["result"]["turnId"]
        milestones = [("turn/start response", round(monotonic() - start_requested_at, 3))]
        # The existing subscription can receive the approval before the response.
        notice = next((message for message in outbound if message.get("method") == "approval/request"), None)
        record_property("approval_request_before_turn_start_response", notice is not None)
        try:
            # Each receive bounds silence between messages during the initial drive.
            while notice is None or notice.get("method") != "approval/request":
                notice = a.transport.receive_outbound(timeout=5)
                outbound.append(notice)
                milestones.append((notice.get("method"), round(monotonic() - start_requested_at, 3)))
        except Empty as exc:
            record_property("approval_wire_milestones_seconds", milestones)
            record_timeout("approval/request")
            raise AssertionError(f"Timed out waiting for approval/request; got {outbound!r}") from exc
        rid = notice["params"]["requestId"]
        assert a.router.is_registered("A")
        assert a.run_adapter._turn_connections[("thread", tid)] == "A"
        params = {"threadId": "thread", "turnId": tid, "requestId": rid, "decision": "allow"}
        assert request(b, 3, "approval/resolve", params)["result"] == {}
        assert a.state_manager.is_subscribed("thread", "A")
        assert not b.state_manager.is_subscribed("thread", "B")
        assert not b.run_adapter._turn_connections
        # Observe natural recovery before either node's local join can cue a scan.
        try:
            completed, _ = _until(
                a.transport,
                lambda message: (
                    message.get("method") == "turn/completed"
                    and message["params"]["threadId"] == "thread"
                    and message["params"]["turnId"] == tid
                    and message["params"]["status"] in {"completed", "failed", "cancelled"}
                ),
                timeout=15,
            )
        except AssertionError:
            record_timeout("turn/completed")
            raise
        assert completed["params"]["status"] == "completed"
        assert a.state_manager.is_subscribed("thread", "A")
        record_property("subscribed_parent_completion", completed["params"]["status"])
        a.run_adapter.join()
        b.run_adapter.join()
        assert effects == ["once"], {
            sid: [
                (r.record.kind, r.record.payload)
                for r in a.kernel.store.read_state(sid)[1]
                if r.record.kind in {"input_applied", "turn_ended", "op_parked"}
            ]
            for sid in a.kernel.store.list_sessions(limit=100)
        }
        state, records, _ = store.read_state("thread")
        assert state.turns[tid].ended and state.active_turn_id is None
        (parent_ended,) = (row for row in records if row.record.kind == "turn_ended" and row.record.turn_id == tid)
        assert parent_ended.record.payload["status"] == "completed"
        (delivery,) = (
            row for row in records if row.record.kind == "input_applied" and row.record.payload["input"]["kind"] == "child_result"
        )
        assert delivery.record.payload["disposition"] == "applied"
        receipt = store.read_input("thread", delivery.record.payload["input"]["input_id"])
        assert receipt is not None and receipt.consumed_seq == delivery.seq
        actor = receipt.item.actor
        assert actor is not None and (actor["subject_kind"], actor["subject_id"]) == ("service", "child-delivery")
        child_result = receipt.item.payload
        child_records = store.read_state(child_result["session_id"])[1]
        (child_ended,) = (
            row for row in child_records if row.record.kind == "turn_ended" and row.record.turn_id == child_result["turn_id"]
        )
        assert (child_result["terminal_seq"], child_result["terminal_digest"]) == (child_ended.seq, child_ended.record.digest)
        assert child_result["status"] == child_ended.record.payload["status"] == "completed"
        record_property("verified_child_result_count", 1)
        record_property("protected_effect_count", len(effects))
        assert a.store.read_thread("thread").turns[0].result["finalOutput"] == "parent done"
        assert a.router.pending_server_request_count() == 0
        assert request(b, 4, "approval/resolve", params)["result"] == {}
        assert request(b, 5, "approval/resolve", params | {"decision": "deny"})["error"]["code"] == -32024


def test_start_or_attach_and_compare_clear_with_barriers(tmp_path, monkeypatch):
    initial_model, release_initial = Event(), Event()
    cleared, allow_completion, pushed, resumed, release_model = (Event() for _ in range(5))
    calls = []

    def model(req):
        calls.append(req)
        if len(calls) == 1:
            initial_model.set()
            assert release_initial.wait(10)
            return LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Choose?"})])
        resumed.set()
        assert release_model.wait(10)
        return LLMResponse("done")

    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", ScriptedModelProvider.from_callback("test", "m", model))
        stack.callback(release_initial.set)
        stack.callback(release_model.set)
        stack.callback(allow_completion.set)
        request(server, 1, "thread/start", {"inputId": "thread"})
        clear = server.state_manager.clear_active_turn
        set_active = server.state_manager.set_active_turn
        handles = []

        def record_active(*, handle, **kwargs):
            set_active(handle=handle, **kwargs)
            handles.append(handle)

        def barrier_clear(*args, **kw):
            result = clear(*args, **kw)
            if result and not cleared.is_set():
                cleared.set()
                assert allow_completion.wait(10)
            return result

        answer = server.kernel.answer

        def barrier_answer(*args, **kwargs):
            receipt = answer(*args, **kwargs)
            pushed.set()
            return receipt

        monkeypatch.setattr(server.state_manager, "set_active_turn", record_active)
        monkeypatch.setattr(server.kernel, "answer", barrier_answer)
        monkeypatch.setattr(server.state_manager, "clear_active_turn", barrier_clear)
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        assert initial_model.wait(5)
        params = {"threadId": "thread", "turnId": tid}
        running = params | {"runId": tid, "status": "running"}
        # The start receipt can precede cursor attachment. Bind it while the model is still running.
        assert request(server, "attach-initial", "turn/resume", params)["result"] == running
        (old_handle,) = handles
        initial = server.state_manager.active_turn("thread")
        assert initial is not None and initial.handle is old_handle
        release_initial.set()

        store = server.kernel.store

        def parked_and_released():
            state, _, _ = store.read_state("thread")
            return (
                state.active_turn_id == tid
                and any(wait["handle"]["kind"] == "user" for wait in state.waits.values())
                and store.lease_status("thread")[2] == 0
            )

        eventually(parked_and_released)
        server.run_adapter.wake("thread")
        assert cleared.wait(5), "the observer did not clear the parked initial handle"
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(
                server.run_adapter.controller_action,
                thread_id="thread",
                turn_id=tid,
                action_id="reply",
                action={
                    "kind": "respond",
                    "target": displayed_target(server.kernel, "thread").to_dict(),
                    "answer": {"kind": "text", "text": "go"},
                },
                connection_id="A",
            )
            assert pushed.wait(5)
            allow_completion.set()
            assert future.result(timeout=5)["accepted"]
        assert resumed.wait(5)
        # Answering wakes the already-armed runtime. Explicit resume reattaches a cursor.
        assert handles == [old_handle]
        assert server.state_manager.active_turn("thread") is None
        assert request(server, 3, "turn/resume", params)["result"] == running
        active = server.state_manager.active_turn("thread")
        assert active is not None and active.handle is not old_handle
        assert request(server, 4, "turn/resume", params)["result"] == running
        assert handles == [old_handle, active.handle]
        assert not clear("thread", tid, handle=old_handle)
        assert server.state_manager.active_turn("thread") is active
        release_model.set()
        server.run_adapter.join()
        assert len(calls) == 2
        assert server.store.read_thread("thread").turns[0].result["finalOutput"] == "done"
        _, records, _ = server.kernel.store.read_state("thread")
        assert [row.record.turn_id for row in records if row.record.kind == "turn_started"] == [tid]
        assert [row.record.turn_id for row in records if row.record.kind == "turn_ended"] == [tid]


def test_approval_inbox_polling_uses_capped_backoff(monkeypatch):
    from types import SimpleNamespace

    from vv_agent.app_server.host import AppServerApprovalProvider
    from vv_agent.app_server.outgoing import OutgoingRouter
    from vv_agent.app_server.protocol import RequestId
    from vv_agent.approval import ApprovalRequest

    router = OutgoingRouter()
    router.register_transport(ChannelTransport(connection_id="A"))
    timeouts, reads = [], []

    def pending_result(timeout):
        timeouts.append(timeout)
        raise TimeoutError

    pending = SimpleNamespace(request_id=RequestId("rid"), result=pending_result)
    monkeypatch.setattr(router, "send_server_request", lambda *args, **kw: pending)

    def answered(request):
        reads.append(request.request_id)
        return len(reads) == 9

    provider = AppServerApprovalProvider(
        connection_id="A",
        thread_id="thread",
        turn_id="turn",
        router=router,
        timeout_seconds=None,
        has_durable_answer=answered,
    )
    assert provider.decide(ApprovalRequest("rid", "protected", "call")) is None
    assert timeouts == [0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0, 1.0]


def test_controller_digest_cannot_be_squatted_in_client_input_namespace(tmp_path):
    from vv_agent.interaction import derive_controller_command_id

    provider = ScriptedModelProvider.new("test", "m", [LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Choose?"})])])
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", provider)
        request(server, 1, "thread/start", {"inputId": "thread"})
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        server.run_adapter.join()
        digest = derive_controller_command_id("thread", tid, "cancel")
        assert request(
            server,
            3,
            "thread/model/select",
            {
                "threadId": "thread",
                "inputId": digest,
                "selection": None,
            },
        )["result"]["accepted"]
        assert request(
            server,
            4,
            "turn/interrupt",
            {
                "threadId": "thread",
                "expectedTurnId": tid,
                "actionId": "cancel",
            },
        )["result"]["accepted"]
        server.run_adapter.join()
        assert server.kernel.store.read_input("thread", digest).item.kind == "model_selection"
        assert server.kernel.store.read_input("thread", "controller/" + digest).item.kind == "control"


@pytest.mark.parametrize("method", ["turn/action", "turn/interrupt"])
def test_write_only_controller_resumes_unconsumed_input_without_subscribing(tmp_path, method):
    path, sid, action_id = tmp_path / "store", "thread", "cancel"
    prompt = LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Choose?"})])
    provider = ScriptedModelProvider.new("test", "m", [prompt])

    class WriteOnlyController(DefaultAppServerHost):
        def authorize(self, connection_id, method, params):
            return method in {"turn/action", "turn/interrupt"}

    host = WriteOnlyController(agent=Agent("test", "Answer."), run_config=RunConfig(model_provider=provider))
    with ExitStack() as stack:
        owner = node(stack, path, "owner", provider)
        assert "result" in request(owner, 1, "thread/start", {"inputId": sid})
        tid = request(owner, 2, "turn/start", submission(sid))["result"]["turnId"]
        owner.run_adapter.join()
        owner.processor.disconnect_connection("owner")
        owner.kernel._worker.stop()
        assert owner.kernel._worker.join(5)

        common = {"threadId": sid, "actionId": action_id}
        params = (
            common | {"turnId": tid, "action": {"kind": "cancel"}}
            if method == "turn/action"
            else common | {"expectedTurnId": tid}
        )
        input_id = "controller/" + derive_controller_command_id(sid, tid, action_id)
        committed = None
        if method == "turn/interrupt":
            ingress = node(stack, path, "ingress", provider, host=host)
            worker = ingress.kernel._worker
            worker.support = replace(worker.support, drive=None, project=None, projection_consumers=())
            committed = request(ingress, 3, method, params)["result"]
            pending = ingress.kernel.store.read_input(sid, input_id)
            assert pending is not None and pending.consumed_seq is None
            assert not ingress.state_manager.is_subscribed(sid, "ingress")
            assert not ingress.run_adapter._turn_connections

        writer = node(stack, path, "writer", provider, host=host)
        assert request(writer, 4, "thread/resume", {"threadId": sid})["error"]["code"] == -32027
        assert not writer.kernel._armed_runtime_roots()
        receipt = request(writer, 5, method, params)["result"]
        assert receipt["accepted"] and (committed is None or receipt == committed)
        assert not writer.state_manager.is_subscribed(sid, "writer")
        assert not writer.run_adapter._turn_connections
        store = writer.kernel.store
        eventually(lambda: store.read_state(sid)[0].turns[tid].ended, timeout=20)
        retained = store.read_input(sid, input_id)
        assert retained is not None and retained.consumed_seq is not None
        assert writer.kernel._armed_runtime_roots() == (sid,)


def test_action_conflict_and_replay_precede_a_later_active_turn(tmp_path):
    entered, release = Event(), Event()
    calls = []

    def model(req):
        calls.append(req)
        if len(calls) == 1:
            return LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Choose?"})])
        entered.set()
        assert release.wait(10)
        return LLMResponse("done")

    with ExitStack() as stack:
        path = tmp_path / "store"
        provider = ScriptedModelProvider.from_callback("test", "m", model)
        server = node(stack, path, "A", provider)
        cold = node(stack, path, "cold", provider)
        stack.callback(release.set)
        request(server, 1, "thread/start", {"inputId": "thread"})
        tid = request(server, 2, "turn/start", submission())["result"]["turnId"]
        server.run_adapter.join()
        action = {"threadId": "thread", "turnId": tid, "actionId": "pause", "action": {"kind": "suspend"}}
        receipt = request(server, 3, "turn/action", action)["result"]
        server.run_adapter.join()
        request(server, 4, "turn/interrupt", {"threadId": "thread", "expectedTurnId": tid, "actionId": "end"})
        server.run_adapter.join()
        request(server, 5, "turn/start", submission(identity="second", expected=tid))
        assert entered.wait(5)
        assert request(server, 6, "turn/action", action)["result"] == receipt
        assert request(server, 7, "turn/action", action | {"action": {"kind": "cancel"}})["error"]["code"] == -32024
        assert request(cold, 8, "turn/action", action)["result"] == receipt
        assert not cold.kernel._armed_runtime_roots()
        assert not cold.state_manager.is_subscribed("thread", "cold")
        assert not cold.run_adapter._turn_connections
        release.set()
        server.run_adapter.join()


def test_observer_cannot_overtake_local_completion_between_clear_and_notify(tmp_path, monkeypatch):
    cleared = Event()
    sid, input_id = "thread", "prompt"
    tid = f"{sid}/turn/{input_id}"
    with ExitStack() as stack:
        server = node(stack, tmp_path / "store", "A", ScriptedModelProvider.new("test", "m", [LLMResponse("done")]))
        messages = record_output(server, monkeypatch)
        clear = server.state_manager.clear_active_turn

        def barrier_clear(thread_id, turn_id, *, handle):
            result = clear(thread_id, turn_id, handle=handle)
            if result and (thread_id, turn_id) == (sid, tid):
                cleared.set()
            return result

        monkeypatch.setattr(server.state_manager, "clear_active_turn", barrier_clear)
        request(server, 1, "thread/start", {"inputId": sid})
        assert request(server, 2, "turn/start", submission(sid, input_id))["result"]["turnId"] == tid
        assert cleared.wait(5)

        # The coordinator can clear against a newer snapshot than its notification page.
        completed, _ = _until(
            server.transport,
            lambda message: (
                message.get("method") == "turn/completed"
                and message["params"]["threadId"] == sid
                and message["params"]["turnId"] == tid
            ),
        )
        assert completed["params"]["status"] == "completed"
        server.run_adapter.join()
        lifecycle = [
            (m["method"], m["params"]["threadId"], m["params"]["turnId"])
            for m in messages
            if m.get("method") in {"turn/started", "turn/completed"}
        ]
        assert lifecycle == [("turn/started", sid, tid), ("turn/completed", sid, tid)]
        terminal = next(
            i
            for i, m in enumerate(messages)
            if m.get("method") == "thread/status/changed"
            and m["params"]["threadId"] == sid
            and m["params"]["status"] == "terminal"
        )
        assert terminal < messages.index(completed)
