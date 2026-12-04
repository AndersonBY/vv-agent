"""A cold App Server needs the applicable model routes of a parked root turn."""

from contextlib import ExitStack
from dataclasses import replace

import pytest
from support.app_server_replay import app_server_replay
from support.interactions import text_action
from test_app_server_distributed import eventually, node, request, submission

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import DefaultAppServerHost
from vv_agent.interaction import derive_controller_command_id
from vv_agent.kernel._requirements import normalize_requirements
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.model import ModelError
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.session.store import Conflict
from vv_agent.session.timing import SystemClock
from vv_agent.types import LLMResponse, ToolCall


@pytest.mark.parametrize("resolves_applied", [True, False], ids=["compatible", "unresolved"])
def test_cold_peer_restores_parked_root_applied_and_pending_model_routes(tmp_path, monkeypatch, resolves_applied):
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
            if model == "b" and not resolves_applied:
                raise ModelError("model b is unavailable on this host")
            return super().resolve_model(request)

    with app_server_replay("cold_parked_root_model_routing") as replay, ExitStack() as stack:
        mode = replay.choose("parked/pending-selection", ["clear", "switch"])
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
        if not resolves_applied:
            assert selected_tag not in capabilities
            assert store.lease_status(sid)[1:] == (old_epoch, 0)
            accepted = store.read_input(sid, reply_id)
            assert accepted is not None and accepted.consumed_seq is None
            assert after == []
            replay.record("B kept the accepted reply pending when its host could not resolve model b")
            return

        assert selected_tag in capabilities, "cold worker omitted the applied model required by the parked turn"
        assert set(normalize_requirements(later.item.requirements).capabilities) <= set(capabilities)
        eventually(lambda: store.read_state(sid)[0].turns[turn_id].ended, timeout=20)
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
