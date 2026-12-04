"""Route and recover foreground child approvals across App Server nodes."""

from contextlib import ExitStack
from dataclasses import replace
from sqlite3 import OperationalError
from threading import Event

import pytest
from test_app_server_distributed import eventually, node, request, submission, until_method
from test_app_server_review_regressions import record_output

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import DefaultAppServerHost, RequestId
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


def test_takeover_routes_replyable_foreground_child_approval(tmp_path, monkeypatch):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="m")
    root_started, release_a = Event(), Event()
    child_continued, release_child = Event(), Event()
    effects = []
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    child = Agent("child", "Call protected.", tools=[protected])
    agent = Agent("parent", "Delegate.", tools=[child.as_tool(name="child")])

    def finish_child(_request):
        child_continued.set()
        assert release_child.wait(30), "child model was not released after approval"
        return LLMResponse("child done")

    provider = ScriptedModelProvider.from_steps(
        "test",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            LLMResponse("", [ToolCall("protected-call", "protected", {})]),
            finish_child,
            LLMResponse("parent done"),
        ],
    )
    path, sid = tmp_path / "store", "thread"
    with ExitStack() as stack:
        a = node(stack, path, "A", provider, agent=agent, clock=clock)
        b = node(stack, path, "B", provider, agent=agent, clock=clock)
        observer = node(stack, path, "observer", provider, agent=agent, clock=clock)
        observer_worker = observer.kernel._worker
        observer_worker.support = replace(observer_worker.support, drive=None, project=None, projection_consumers=())
        stack.callback(release_a.set)
        stack.callback(release_child.set)
        build_claim_runtime = a.kernel._build_runtime_for_claim

        def stalled_runtime(store, session_id):
            runtime = build_claim_runtime(store, session_id)
            hook = runtime.hook

            def stop_after_root_start(point, record):
                hook(point, record)
                if session_id == sid and point == "after_commit" and record is not None and record.kind == "turn_started":
                    root_started.set()
                    assert release_a.wait(60), "A was not released from its committed root turn start"

            runtime.hook = stop_after_root_start
            return runtime

        monkeypatch.setattr(a.kernel, "_build_runtime_for_claim", stalled_runtime)
        created = request(a, 1, "thread/start", {"inputId": sid})
        assert "result" in created, created
        started = request(a, 2, "turn/start", submission(sid))
        assert "result" in started, started
        tid = started["result"]["turnId"]
        assert root_started.wait(15), "A did not reach the durable root turn start"
        store = b.kernel.store
        state, root_rows, _ = store.read_state(sid)
        (root_start,) = (row for row in root_rows if row.record.kind == "turn_started")
        assert state.active_turn_id == tid and not state.operations
        a.processor.disconnect_connection("A")
        assert not a.router.is_registered("A")
        _, old_epoch, remaining = store.lease_status(sid)
        assert old_epoch == root_start.writer_epoch and remaining > 0

        b_messages = record_output(b, monkeypatch)
        observer_messages = record_output(observer, monkeypatch)
        for server, connection in ((b, "B"), (observer, "observer")):
            resumed = request(server, 3, "thread/resume", {"threadId": sid})
            assert "result" in resumed, resumed
            assert server.state_manager.is_subscribed(sid, connection)
            assert (sid, tid) not in server.run_adapter._turn_connections
        assert b.kernel._has_armed_client_runtime(sid)
        assert store.lease_status(sid)[1:] == (old_epoch, remaining)
        now_ms += remaining

        def parked_operations(session_id, kind):
            return [
                row
                for row in store.read(session_id).records
                if row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == kind
            ]

        eventually(lambda: bool(parked_operations(sid, "child")), timeout=20)
        (delegation,) = parked_operations(sid, "child")
        handle = delegation.record._payload["handle"]
        assert delegation.record.turn_id == tid and delegation.writer_epoch == old_epoch + 1
        assert not handle["background"] and not release_a.is_set()
        assert handle["delivery_target"] == {
            "session_id": sid,
            "turn_id": tid,
            "operation_id": delegation.record.operation_id,
            "attempt": delegation.record.attempt,
            "generation": state.turns[tid].start._payload["generation"],
        }
        child_sid, child_tid = handle["session_id"], handle["turn_id"]
        assert child_sid != sid and child_tid != tid
        assert set(store.list_sessions(limit=8)) == {sid, child_sid}

        eventually(lambda: bool(parked_operations(child_sid, "approval")), timeout=20)
        (parked,) = parked_operations(child_sid, "approval")
        child_state, child_rows, _ = store.read_state(child_sid)
        child_created = child_rows[0].record
        assert child_created.kind == "session_created"
        assert child_created._payload["parent_session_id"] == sid
        assert child_created._payload["parent_operation_id"] == delegation.record.operation_id
        assert child_created._payload["principal"]["tenant_id"] == root_rows[0].record._payload["principal"]["tenant_id"]
        (child_start,) = (row for row in child_rows if row.record.kind == "turn_started")
        assert child_state.active_turn_id == parked.record.turn_id == child_tid
        assert parked.writer_epoch == child_start.writer_epoch == 1
        request_id = parked.record._payload["handle"]["request_id"]
        assert not effects

        status = request(b, 4, "thread/status", {"threadId": sid})["result"]
        assert status["pendingInteraction"] == {
            "kind": "approval",
            "sessionId": child_sid,
            "turnId": child_tid,
            "requestId": request_id,
        }
        eventually(lambda: store.lease_status(child_sid)[2] == 0)

        def approval_requests():
            return [m for m in b_messages if m.get("method") == "approval/request"]

        try:
            eventually(approval_requests, timeout=10)
        except AssertionError as error:
            error.add_note(
                f"B missed the replyable foreground-child approval {request_id} "
                f"after parent/child writer epochs {delegation.writer_epoch}/{parked.writer_epoch}: "
                f"{[m['method'] for m in b_messages if 'method' in m]}"
            )
            raise

        (approval,) = approval_requests()
        assert approval["id"] == approval["params"]["requestId"] == request_id
        assert approval["params"]["threadId"] == child_sid and approval["params"]["turnId"] == child_tid
        assert approval["params"]["toolCallId"] == "protected-call"
        delivery = [
            message["method"]
            for message in b_messages
            if message.get("method") in {"approval/requested", "approval/request"}
            and message["params"]["requestId"] == request_id
        ]
        assert delivery == ["approval/requested", "approval/request"]
        pending = b.router.get_pending_server_request(RequestId(request_id))
        assert pending is not None and pending.connection_id == "B"

        assert observer_worker.wait_for_coordinate_pass(observer_worker.coordinate_pass, 10)
        assert observer.router.pending_server_request_count() == 0
        assert not any(m.get("method") == "approval/request" for m in observer_messages)
        answer_id = f"approval/{request_id}/answer"
        response = {"jsonrpc": "2.0", "id": request_id, "result": {"decision": "deny"}}
        observer.processor.process_message("observer", response)
        assert store.read_input(child_sid, answer_id) is None and not effects

        b.processor.process_message("B", response | {"result": {"decision": "allow"}})
        assert child_continued.wait(20), "the child did not continue after its approval answer"
        assert not any(m.get("method") == "error/warning" and m["params"]["code"] == "drive_start" for m in b_messages)
        assert b.state_manager.is_subscribed(child_sid, "B")
        unsubscribe = request(b, "unsubscribe", "thread/unsubscribe", {"threadId": sid})
        assert unsubscribe["result"] == {"threadId": sid, "subscribed": False}
        assert not b.state_manager.is_subscribed(sid, "B")
        assert not b.state_manager.is_subscribed(child_sid, "B")
        assert (child_sid, child_tid) not in b.run_adapter._turn_connections
        release_child.set()

        eventually(lambda: store.read_state(sid)[0].turns[tid].ended, timeout=20)
        receipt = store.read_input(child_sid, answer_id)
        assert receipt is not None and receipt.item.target_turn_id == child_tid and receipt.consumed_seq is not None
        assert store.read_input(sid, answer_id) is None
        child_state, child_rows, _ = store.read_state(child_sid)
        (applied,) = (row for row in child_rows if row.seq == receipt.consumed_seq)
        answer = applied.record._payload
        assert child_state.applied_inputs[answer_id] == applied.record and answer["disposition"] == "applied"
        assert answer["input"]["payload"]["decision"] == "approve" and applied.writer_epoch > parked.writer_epoch
        assert b.store.read_thread(sid).turns[0].result["finalOutput"] == "parent done"
        assert effects == ["once"] and b.router.pending_server_request_count() == 0


def test_cold_child_approval_answer_recovers_parent_without_subscribing(tmp_path, monkeypatch):
    effects = []
    next_started, release_next = Event(), Event()
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)
    path, sid = tmp_path / "store", "thread"

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    child = Agent("child", "Call protected.", tools=[protected])
    parent = Agent("parent", "Delegate.", tools=[child.as_tool(name="child")])

    def next_turn(_request):
        next_started.set()
        assert release_next.wait(30), "the next parent turn was not released after replay"
        return LLMResponse("next done")

    provider = ScriptedModelProvider.from_steps(
        "test",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            LLMResponse("", [ToolCall("protected-call", "protected", {})]),
            LLMResponse("child done"),
            LLMResponse("parent done"),
            next_turn,
        ],
    )

    class ChildApprover(DefaultAppServerHost):
        def authorize(self, connection_id, method, params):
            if params.get("threadId") == sid:
                return method == "thread/status"
            return method in {"thread/read", "approval/resolve"}

    host = ChildApprover(agent=parent, run_config=RunConfig(model_provider=provider, approval_timeout_seconds=180))
    with ExitStack() as stack:
        a = node(stack, path, "A", provider, agent=parent, clock=clock)
        assert "result" in request(a, 1, "thread/start", {"inputId": sid})
        root_turn = request(a, 2, "turn/start", submission(sid))["result"]["turnId"]
        notice = until_method(a, "approval/request", timeout=20)["params"]
        a.processor.disconnect_connection("A")
        a.run_adapter.join()
        a.kernel._worker.stop()
        assert a.kernel._worker.join(5), "the original worker did not stop"

        b = node(stack, path, "B", provider, host=host, clock=clock)
        messages = record_output(b, monkeypatch)
        store = b.kernel.store
        pending = request(b, 3, "thread/status", {"threadId": sid})["result"]["pendingInteraction"]
        child_sid, child_turn, request_id = pending["sessionId"], pending["turnId"], pending["requestId"]
        assert pending["kind"] == "approval"
        assert child_sid != sid
        assert (child_sid, child_turn, request_id) == (notice["threadId"], notice["turnId"], notice["requestId"])
        assert not b.kernel._armed_runtime_roots()
        params = {"threadId": child_sid, "turnId": child_turn, "requestId": request_id, "decision": "allow"}
        parent_params = params | {"threadId": sid, "turnId": root_turn}
        rejected = request(b, 4, "approval/resolve", parent_params)
        assert rejected["error"]["code"] == -32027
        for thread_id in (sid, child_sid):
            assert request(b, f"resume-{thread_id}", "thread/resume", {"threadId": thread_id})["error"]["code"] == -32027
        answer_id = f"approval/{request_id}/answer"
        assert store.read_input(child_sid, answer_id) is None and not effects

        recovery_attempts = []

        def unavailable(*args):
            recovery_attempts.append(args)
            raise OperationalError("temporary failure after durable approval admission")

        with monkeypatch.context() as patch:
            patch.setattr(b.run_adapter, "_recover_written_turn", unavailable)
            assert request(b, 5, "approval/resolve", params)["result"] == {}
            assert recovery_attempts == [(sid, root_turn)]
            pending_answer = store.read_input(child_sid, answer_id)
            assert pending_answer is not None and pending_answer.consumed_seq is None
            assert not b.kernel._armed_runtime_roots() and not effects

        retry = request(b, "retry", "approval/resolve", params)
        error = retry.get("error", {})
        assert retry.get("result") == {}, (error.get("code"), error.get("message"))
        eventually(lambda: store.read_state(sid)[0].turns[root_turn].ended, timeout=20)
        assert b.kernel._armed_runtime_roots() == (sid,)
        assert not b.state_manager.is_subscribed(sid, "B")
        assert not b.state_manager.is_subscribed(child_sid, "B")
        assert not b.run_adapter._turn_connections
        receipt = store.read_input(child_sid, answer_id)
        assert receipt is not None and receipt.item.target_turn_id == child_turn and receipt.consumed_seq is not None
        assert (receipt.input_seq, receipt.item) == (pending_answer.input_seq, pending_answer.item)
        assert store.read_input(sid, answer_id) is None
        assert request(b, 6, "approval/resolve", params)["result"] == {}
        assert request(b, 7, "approval/resolve", params | {"decision": "deny"})["error"]["code"] == -32024
        assert effects == ["once"]
        assert not any(m.get("method") == "error/warning" for m in messages)
        b.run_adapter.join()
        b.kernel._worker.stop()
        assert b.kernel._worker.join(5), "the replacement worker did not stop"

        owner = node(stack, path, "owner", provider, agent=parent, clock=clock)
        replay = node(stack, path, "replay", provider, agent=parent, clock=clock)
        stack.callback(release_next.set)
        next_tid = request(owner, 8, "turn/start", submission(sid, identity="next", expected=root_turn))["result"]["turnId"]
        assert next_started.wait(20), "the next parent turn did not reach its model"
        assert store.read_state(sid)[0].active_turn_id == next_tid and next_tid != root_turn
        assert request(replay, 9, "approval/resolve", parent_params)["result"] == {}
        assert not replay.kernel._armed_runtime_roots()
        assert not replay.state_manager.is_subscribed(sid, "replay")
        assert not replay.state_manager.is_subscribed(child_sid, "replay")
        release_next.set()
        eventually(lambda: store.read_state(sid)[0].turns[next_tid].ended, timeout=20)
        assert effects == ["once"]


@pytest.mark.parametrize("delegate", [False, True], ids=["root-approval", "child-approval-via-root"])
def test_write_only_approval_recovers_without_subscribing(tmp_path, monkeypatch, delegate):
    effects = []
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)
    path, sid = tmp_path / "store", "thread"

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    agent = Agent("root", "Call protected.", tools=[protected])
    steps = [LLMResponse("", [ToolCall("protected-call", "protected", {})]), LLMResponse("done")]
    if delegate:
        agent = Agent("parent", "Delegate.", tools=[agent.as_tool(name="child")])
        steps = [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            *steps,
            LLMResponse("parent done"),
        ]
    provider = ScriptedModelProvider.new("test", "m", steps)

    class WriteOnlyApprover(DefaultAppServerHost):
        def authorize(self, connection_id, method, params):
            return method == "approval/resolve"

    host = WriteOnlyApprover(agent=agent, run_config=RunConfig(model_provider=provider))
    with ExitStack() as stack:
        owner = node(stack, path, "owner", provider, agent=agent, clock=clock)
        assert "result" in request(owner, 1, "thread/start", {"inputId": sid})
        root_turn = request(owner, 2, "turn/start", submission(sid))["result"]["turnId"]
        notice = until_method(owner, "approval/request", timeout=20)["params"]
        target_sid, request_id = notice["threadId"], notice["requestId"]
        assert (target_sid != sid) == delegate
        owner.processor.disconnect_connection("owner")
        owner.run_adapter.join()
        owner.kernel._worker.stop()
        assert owner.kernel._worker.join(5)

        writer = node(stack, path, "writer", provider, host=host, clock=clock)
        assert request(writer, 3, "thread/resume", {"threadId": sid})["error"]["code"] == -32027
        assert not writer.kernel._armed_runtime_roots()
        params = {"threadId": sid, "turnId": root_turn, "requestId": request_id, "decision": "allow"}
        assert request(writer, 4, "approval/resolve", params)["result"] == {}
        assert not writer.state_manager.is_subscribed(sid, "writer")
        assert not writer.state_manager.is_subscribed(target_sid, "writer")
        assert not writer.run_adapter._turn_connections
        store = writer.kernel.store
        eventually(lambda: store.read_state(sid)[0].turns[root_turn].ended, timeout=20)
        assert writer.kernel._armed_runtime_roots() == (sid,)
        receipt = store.read_input(target_sid, f"approval/{request_id}/answer")
        assert receipt is not None and receipt.consumed_seq is not None
        assert effects == ["once"]


def test_approval_recovery_does_not_bind_replacement_turn_after_runtime_preparation(tmp_path, monkeypatch):
    path, sid = tmp_path / "store", "thread"
    release_child, next_started, release_next = Event(), Event(), Event()
    effects = []
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("once")
        return "ok"

    child = Agent("child", "Call protected.", tools=[protected])
    parent = Agent("parent", "Delegate.", tools=[child.as_tool(name="child")])

    def finish_child(_request):
        assert release_child.wait(30), "the original turn was not released during recovery"
        return LLMResponse("child done")

    def next_turn(_request):
        next_started.set()
        assert release_next.wait(30), "the replacement turn was not released"
        return LLMResponse("next done")

    provider = ScriptedModelProvider.from_steps(
        "test",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "child", {"task_description": "go"})]),
            LLMResponse("", [ToolCall("protected-call", "protected", {})]),
            finish_child,
            LLMResponse("parent done"),
            next_turn,
        ],
    )
    with ExitStack() as stack:
        owner = node(stack, path, "owner", provider, agent=parent, clock=clock)
        reply = node(stack, path, "reply", provider, agent=parent, clock=clock)
        stack.callback(release_child.set)
        stack.callback(release_next.set)
        assert "result" in request(owner, 1, "thread/start", {"inputId": sid})
        root_turn = request(owner, 2, "turn/start", submission(sid))["result"]["turnId"]
        notice = until_method(owner, "approval/request", timeout=20)["params"]
        assert not reply.kernel._armed_runtime_roots()

        bind = reply.run_adapter._binding
        replacement_turn = None

        def advance_after_binding(*args, **kwargs):
            nonlocal replacement_turn
            binding = bind(*args, **kwargs)
            if replacement_turn is None:
                release_child.set()
                while True:
                    completed = until_method(owner, "turn/completed", timeout=20)["params"]
                    if completed["turnId"] == root_turn and completed["status"] == "completed":
                        break
                replacement = request(owner, "next", "turn/start", submission(sid, identity="next", expected=root_turn))
                replacement_turn = replacement["result"]["turnId"]
                assert next_started.wait(20), "the replacement turn did not reach its model"
            return binding

        monkeypatch.setattr(reply.run_adapter, "_binding", advance_after_binding)
        params = {"threadId": sid, "turnId": root_turn, "requestId": notice["requestId"], "decision": "allow"}
        assert request(reply, 3, "approval/resolve", params)["result"] == {}
        store = reply.kernel.store
        assert next_started.is_set() and replacement_turn is not None
        assert store.read_state(sid)[0].active_turn_id == replacement_turn
        assert not reply.kernel._armed_runtime_roots() and not reply.kernel.handles
        assert not reply.state_manager.is_subscribed(sid, "reply")
        assert not reply.run_adapter._turn_connections
        release_next.set()
        eventually(lambda: store.read_state(sid)[0].turns[replacement_turn].ended, timeout=20)
        assert effects == ["once"]
