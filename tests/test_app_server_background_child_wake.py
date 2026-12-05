"""A cold App Server can drive a durable reply for a background child."""

import os
from contextlib import ExitStack

import pytest
from support.app_server_replay import app_server_replay
from support.interactions import target_of, text_action
from test_app_server_distributed import node, request, submission

from vv_agent import Agent, ScriptedModelProvider
from vv_agent.interaction import InteractionAnswer, derive_controller_command_id
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.session.interactions import reply_content
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.types import LLMResponse, ToolCall

COLD_INGRESSES = ["trusted-wake", "controller-replay"]


@pytest.mark.parametrize("ingress", COLD_INGRESSES)
def test_cold_app_server_recovers_background_child(tmp_path, monkeypatch, ingress):
    if not any(name in os.environ for name in ("VV_AGENT_APP_SERVER_SEED", "VV_AGENT_APP_SERVER_REPLAY")):
        _recover_background_child(tmp_path, monkeypatch, ingress)
        return
    with app_server_replay(
        "cold_background_child_recovery",
        probe_files=("tests/test_app_server_background_child_wake.py", "tests/sim/world.py"),
    ) as replay:
        _recover_background_child(tmp_path, monkeypatch, ingress, replay=replay)


def _recover_background_child(tmp_path, monkeypatch, ingress, *, replay=None):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="m")
    sid, path = "thread", tmp_path / "store"
    child = Agent("child", "Complete the delegated request.")
    agent = Agent("parent", "Delegate.", tools=[child.as_background_task(name="delegate")])
    delegate = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "do the work"})])
    wait = LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue later?"})])
    with ExitStack() as original:
        source = node(
            original,
            path,
            "A",
            ScriptedModelProvider.new("test", "m", [delegate, LLMResponse("parent done"), wait]),
            agent=agent,
        )
        assert "result" in request(source, 1, "thread/start", {"inputId": sid})
        parent_turn = request(source, 2, "turn/start", submission(sid, "first"))["result"]["turnId"]
        source.run_adapter.join()
        parent_snapshot = source.kernel.store.read_state(sid)
        assert parent_snapshot[0].active_turn_id is None and parent_snapshot[0].turns[parent_turn].ended
        (parent_terminal,) = (row for row in parent_snapshot[1] if row.record.kind == "turn_ended")
        assert project_result(source.kernel.store, sid, parent_turn).final_output == "parent done"
        ((child_id, _, pending),) = source.kernel.waits(sid)
        form = pending["interaction"]
        target = target_of(form)
        assert target.session_id == child_id and child_id != sid
        assert source.kernel.store.read_state(child_id)[0].active_turn_id == target.turn_id

    with ExitStack() as peer:
        cold = node(
            peer,
            path,
            "B",
            ScriptedModelProvider.new("test", "m", [LLMResponse("child done")]),
            agent=agent,
        )
        adapter, store = cold.run_adapter, cold.kernel.store
        action_id = "reply"
        input_id = "controller/" + derive_controller_command_id(sid, parent_turn, action_id)
        answer = InteractionAnswer("text", text="Yes")
        # Model an already-authorized reply committed by a trusted host before its wake.
        cold.kernel.push(
            child_id,
            InboxItem(input_id, "user", {"content": reply_content(target, answer)}, target.turn_id, target.generation),
            actor=adapter._controller_actor_payload(sid, None),
            actor_subject_id="interaction-reply",
        )
        original_input = store.read_input(child_id, input_id)
        assert original_input is not None and original_input.consumed_seq is None
        _, previous_epoch, remaining = store.lease_status(child_id)
        assert previous_epoch > 0 and remaining == 0
        worker = cold.kernel._worker

        def drain_coordinator():
            adapter.join()
            previous = worker.coordinate_pass
            worker.wake(child_id)
            assert worker.wait_for_coordinate_pass(previous, timeout=10)
            worker.wait_idle(10)

        def assert_observation_only():
            drain_coordinator()
            assert not cold.kernel._has_armed_client_runtime(sid)
            assert store.lease_status(child_id)[1] == previous_epoch
            assert store.read_input(child_id, input_id) == original_input

        resumed = request(cold, 3, "thread/resume", {"threadId": sid})
        assert "result" in resumed, resumed
        assert_observation_only()

        if replay is not None:
            replay.record("Cold observation left the admitted reply and lease epoch unchanged.")
            selected_ingress = replay.choose("cold-child/ingress", COLD_INGRESSES)
            if selected_ingress != ingress:
                pytest.skip(f"App Server seed selects {selected_ingress}")
            ingress = selected_ingress

        if ingress == "trusted-wake":
            cold.wake(sid)
        else:
            params = {"threadId": sid, "turnId": parent_turn, "actionId": action_id, "action": text_action(form, "Yes")}
            with monkeypatch.context() as denied:
                denied.setattr(cold.host, "authorize", lambda _, method, p: method != "turn/action" or p["threadId"] == sid)
                rejected = request(cold, 4, "turn/action", params)
                assert rejected["error"]["message"] == "permission_denied"
                assert_observation_only()
            response = request(cold, 5, "turn/action", params)
            assert response["result"]["accepted"], response

        drain_coordinator()
        assert store.lease_status(child_id)[1] > previous_epoch, f"{ingress}: cold child was not claimed"
        child_snapshot = store.read_state(child_id)
        (terminal,) = (row for row in child_snapshot[1] if row.record.kind == "turn_ended")
        assert terminal.record._payload["status"] == "completed", terminal.record._payload["reason"]
        assert project_result(store, child_id, target.turn_id, snapshot=child_snapshot).final_output == "child done"
        applied = store.read_input(child_id, input_id)
        assert applied is not None and applied.input_seq == original_input.input_seq and applied.consumed_seq is not None
        (applied_row,) = (
            row
            for row in child_snapshot[1]
            if row.record.kind == "input_applied" and row.record._payload["input"]["input_id"] == input_id
        )
        assert applied_row.seq == applied.consumed_seq
        parent_state, parent_records, _ = store.read_state(sid)
        assert parent_state.active_turn_id is None and list(parent_state.turns) == [parent_turn]
        assert [row for row in parent_records if row.record.kind == "turn_ended"] == [parent_terminal]
        assert not cold.kernel.handles
        if replay is not None:
            replay.record("The new child owner applied the reply once and the parent terminal stayed unchanged.")
