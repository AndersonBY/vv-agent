"""Real SQLite takeover with a child summary between two approvals."""

from contextlib import ExitStack
from threading import Event

from support.app_server_replay import app_server_replay
from support.s1_fixture_values import fixture_child_spec
from test_app_server_distributed import eventually, node, request, submission, until_method
from test_app_server_review_regressions import record_output

from vv_agent import Agent, RunConfig, ScriptedModelProvider, SummaryChildTool, function_tool
from vv_agent.app_server import DefaultAppServerHost
from vv_agent.session.children import ChildSession
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


def test_takeover_routes_sibling_approval_after_answered_summary_prerequisite(tmp_path, monkeypatch):
    first_parked, release_a = Event(), Event()
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)

    @function_tool(needs_approval=True)
    def summarized_child() -> str:
        raise AssertionError("the worker must use the child binding")

    @function_tool(needs_approval=True)
    def protected() -> str:
        return "ok"

    agent = Agent("test", "Use the requested tools.", tools=[summarized_child, protected])
    models_a = ScriptedModelProvider.new(
        "test",
        "m",
        [
            LLMResponse("Earlier facts from a completed turn."),
            LLMResponse("", [ToolCall("first-call", "summarized_child", {}), ToolCall("second-call", "protected", {})]),
        ],
    )
    models_b = ScriptedModelProvider.new("test", "m", [])
    path, sid = tmp_path / "store", "thread"

    with app_server_replay("summary_approval_takeover") as replay, ExitStack() as stack:

        def create_node(connection, models):
            host = DefaultAppServerHost(agent=agent, run_config=RunConfig(model_provider=models, approval_timeout_seconds=180))
            server = node(stack, path, connection, models, clock=clock, host=host)

            def runtime_factory(store, agent, config, task, session_id):
                runtime = server.kernel.runtime(agent, config, task, session_id=session_id, store=store)
                child = fixture_child_spec(store, session_id, "summary-child")
                runtime.children["summarized_child"] = SummaryChildTool(
                    requires_summary=lambda _: True,
                    admit=lambda _, summary: ChildSession(child, f"Continue with this summary:\n{summary}", background=True),
                )
                return runtime

            server.kernel.runtime_factory = runtime_factory
            return server

        a, b = create_node("A", models_a), create_node("B", models_b)
        stack.callback(release_a.set)
        build_claim_runtime = a.kernel._build_runtime_for_claim

        def stalled_runtime(store, session_id):
            runtime = build_claim_runtime(store, session_id)
            original_hook = runtime.hook

            def stop_after_first_approval(point, record):
                original_hook(point, record)
                if (
                    point == "after_commit"
                    and record is not None
                    and record.kind == "op_parked"
                    and record._payload["handle"]["kind"] == "approval"
                ):
                    first_parked.set()
                    assert release_a.wait(60), "A was not released from its committed approval"

            runtime.hook = stop_after_first_approval
            return runtime

        monkeypatch.setattr(a.kernel, "_build_runtime_for_claim", stalled_runtime)
        created = request(a, 1, "thread/start", {"inputId": sid})
        assert "result" in created, created
        prior = request(a, 2, "turn/start", submission(sid, "history", text="Remember these earlier facts."))
        assert "result" in prior, prior
        prior_tid = prior["result"]["turnId"]
        completed = until_method(a, "turn/completed")
        assert completed["params"]["turnId"] == prior_tid and completed["params"]["status"] == "completed"

        started = request(a, 3, "turn/start", submission(sid, "tools", expected=prior_tid, text="Use both tools."))
        assert "result" in started, started
        tid = started["result"]["turnId"]
        assert first_parked.wait(15), "A did not reach the first durable approval"
        store = b.kernel.store
        _, rows, _ = store.read_state(sid)
        (first,) = (row for row in rows if row.record.kind == "op_parked" and row.record.turn_id == tid)
        first_record = first.record
        first_oid = first_record.operation_id
        assert first_oid is not None and first_oid.endswith("/tool/0")
        assert first_record.attempt is not None
        assert first_record._payload["handle"]["kind"] == "approval"
        first_request_id = first_record._payload["handle"]["request_id"]
        _, old_epoch, remaining = store.lease_status(sid)
        assert old_epoch == first.writer_epoch and remaining > 0
        deadline = first_record._payload["deadline_ms"]
        assert deadline is not None and deadline > now_ms + remaining

        messages = record_output(b, monkeypatch)
        resumed = request(b, 4, "thread/resume", {"threadId": sid})
        assert "result" in resumed, resumed
        assert resumed["result"]["state"]["pendingInteraction"]["requestId"] == first_request_id
        assert b.state_manager.is_subscribed(sid, "B")
        replay.record("B subscribed while A still held the lease for the first approval")

        disconnect_first = replay.choose("summary-approval/disconnect", ["before-answer", "after-answer"]) == "before-answer"

        def disconnect_a():
            a.processor.disconnect_connection("A")
            assert not a.router.is_registered("A")
            replay.record("A disconnected with its worker still stopped at the first committed park")

        if disconnect_first:
            disconnect_a()
        answer = request(
            b, 5, "approval/resolve", {"threadId": sid, "turnId": tid, "requestId": first_request_id, "decision": "allow"}
        )
        assert answer.get("result") == {}, answer
        answer_id = f"approval/{first_request_id}/answer"
        queued = store.read_input(sid, answer_id)
        assert queued is not None and queued.item.kind == "approval_answer" and queued.consumed_seq is None
        assert b.kernel._has_armed_client_runtime(sid)
        assert (sid, tid) not in b.run_adapter._turn_connections
        assert store.lease_status(sid)[1:] == (old_epoch, remaining)
        replay.record("B durably queued the answer while A still held the lease")
        if not disconnect_first:
            disconnect_a()

        worker = b.kernel._worker
        expiry = now_ms + remaining
        handoff = replay.choose("summary-approval/lease-expiry", ["observe-before-expiry", "advance-to-expiry"])
        if handoff == "observe-before-expiry":
            now_ms = expiry - 1
            assert worker.wait_for_coordinate_pass(worker.coordinate_pass, 10)
            assert store.lease_status(sid)[1:] == (old_epoch, 1)
            queued = store.read_input(sid, answer_id)
            assert queued is not None and queued.consumed_seq is None
            assert (sid, tid) not in b.run_adapter._turn_connections
            assert b.router.pending_server_request_count() == 0
            replay.record("B coordinated one millisecond before expiry without taking the lease or routing an approval")

        # Let normal worker coordination acquire the next lease at the database deadline.
        now_ms = expiry
        replay.record("A's lease reached expiry with B subscribed and the answer still queued")

        def sibling_parks():
            return [
                row
                for row in store.read(sid, after_seq=first.seq).records
                if row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "approval"
            ]

        eventually(lambda: bool(sibling_parks()), timeout=15)
        (second,) = sibling_parks()
        assert second.record.turn_id == tid and second.record.operation_id == f"{first_oid.rsplit('/', 1)[0]}/1"
        assert second.writer_epoch == old_epoch + 1
        second_request_id = second.record._payload["handle"]["request_id"]

        state, rows, _ = store.read_state(sid)
        applied = state.applied_inputs[answer_id]
        assert applied._payload["disposition"] == "applied"
        (answer_row,) = (row for row in rows if row.record.record_id == applied.record_id)
        assert state.operations[first_oid].attempts[first_record.attempt].approval == "approve"
        summary_plan = state.operations[f"{first_oid}/summary"].attempts[1].plan
        assert summary_plan._payload["purpose"] == "compaction"
        (summary_row,) = (row for row in rows if row.record.record_id == summary_plan.record_id)
        assert first.seq < answer_row.seq < summary_row.seq < second.seq
        assert answer_row.writer_epoch == summary_row.writer_epoch == second.writer_epoch
        assert not release_a.is_set() and not a.router.is_registered("A")
        eventually(lambda: b.run_adapter._notification_positions[sid].seq >= second.seq)
        worker.wait_idle(10)
        assert worker.wait_for_coordinate_pass(worker.coordinate_pass, 10)
        replay.record("B applied the answer, planned the child summary and committed the sibling park under its new lease")

        delivered = [message for message in messages if message.get("method") == "approval/request"]
        methods = [message["method"] for message in messages if "method" in message]
        assert [message["id"] for message in delivered] == [second_request_id], (
            f"B missed the newly parked approval {second_request_id} after the answered summary prerequisite "
            f"at writer epoch {second.writer_epoch}: {methods}"
        )
        assert delivered[0]["params"]["turnId"] == tid
        assert delivered[0]["params"]["toolCallId"] == "second-call"
        status = request(b, 6, "thread/status", {"threadId": sid})["result"]
        assert status["status"] == "approval_wait"
        assert status["pendingInteraction"]["requestId"] == second_request_id
        replay.record("Only the unanswered sibling approval was routed to B and projected in thread status")
