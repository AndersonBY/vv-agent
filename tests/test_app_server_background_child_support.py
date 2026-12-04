"""Cold background recovery uses the verified child's own trusted worker binding."""

from contextlib import ExitStack
from dataclasses import replace

import pytest
from support.interactions import target_of, text_action
from support.s1_fixture_values import fixture_child_spec
from test_app_server_distributed import node, request, submission

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.interaction import InteractionAnswer, derive_controller_command_id
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.model import resolve_model_selection
from vv_agent.session.children import ChildSession, ChildTool
from vv_agent.session.interactions import reply_content
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.session.runtime import static_session_requirements
from vv_agent.types import LLMResponse, ToolCall


@pytest.mark.parametrize("ingress", ["trusted-wake", "controller-replay", "unsupported-child-model"])
def test_cold_custom_background_child_recovery_proves_worker_support(tmp_path, ingress):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="a")
    sid, child_id, path = "thread", "thread/custom-child", tmp_path / "store"
    child_model = "b"
    child_workspace = tmp_path / "child"
    child_workspace.mkdir()

    @function_tool(name="delegate", description="Delegate a background task.")
    def delegate(task_description: str) -> str:
        raise AssertionError("delegation must use the host child admission")

    agent = Agent("parent", "Delegate.", tools=[delegate])
    delegation = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "do the work"})])
    wait = LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue later?"})])

    def start_node(stack, connection, root_provider, child_provider):
        server = node(stack, path, connection, root_provider, agent=agent)
        required = static_session_requirements(
            agent,
            RunConfig(model_provider=child_provider),
            level=2,
            handler_version=server.kernel.default_handler_version,
        )

        def factory(store, agent, config, task, session_id):
            if session_id == child_id:
                config = replace(config, model_provider=child_provider)
            runtime = server.kernel.runtime(agent, config, task, session_id=session_id, store=store)
            if session_id == sid:

                def admit(plan):
                    spec = fixture_child_spec(store, plan.session_id, child_id)
                    return ChildSession(
                        replace(spec, workspace=str(child_workspace), feature_level=2, bootstrap=required),
                        "Do the work.",
                        background=True,
                    )

                runtime.children["delegate"] = ChildTool(admit)
            else:
                runtime.model_resolver = lambda selection: resolve_model_selection(child_provider, selection)
            return runtime

        server.kernel.runtime_factory = factory
        return server, required

    with ExitStack() as original:
        source, child_support = start_node(
            original,
            "A",
            ScriptedModelProvider.new("test", "a", [delegation, LLMResponse("parent done")]),
            ScriptedModelProvider.new("test", child_model, [wait]),
        )
        source.kernel._ensure_static_worker_support(level=child_support.level, capabilities=child_support.capabilities)
        assert "result" in request(source, 1, "thread/start", {"inputId": sid})
        parent_turn = request(source, 2, "turn/start", submission(sid, "first"))["result"]["turnId"]
        source.run_adapter.join()
        root = source.kernel.store.read_state(sid)[0]
        assert root.active_turn_id is None and root.turns[parent_turn].ended
        assert project_result(source.kernel.store, sid, parent_turn).final_output == "parent done"
        ((waiting_session, _, pending),) = source.kernel.waits(sid)
        form = pending["interaction"]
        target = target_of(form)
        assert waiting_session == target.session_id == child_id
        child = source.kernel.store.read_state(child_id)[0]
        required = child.turns[target.turn_id].start._payload["requirements"]
        assert child.active_turn_id == target.turn_id and required["level"] == 2
        (model_tag,) = (cap for cap in required["capabilities"] if cap.startswith("model:"))

    supported = ingress != "unsupported-child-model"
    child_provider = ScriptedModelProvider.new("test", child_model if supported else "c", [LLMResponse("child done")])
    with ExitStack() as peer:
        cold, _ = start_node(peer, "B", ScriptedModelProvider.new("test", "a", []), child_provider)
        adapter, store, worker = cold.run_adapter, cold.kernel.store, cold.kernel._worker
        assert worker.support.level == 1 and model_tag not in worker.support.capabilities
        assert not cold.state_manager.is_subscribed(sid, "B")
        action_id = "reply"
        input_id = "controller/" + derive_controller_command_id(sid, parent_turn, action_id)
        answer = InteractionAnswer("text", text="Yes")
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

        if ingress == "controller-replay":
            params = {"threadId": sid, "turnId": parent_turn, "actionId": action_id, "action": text_action(form, "Yes")}
            replay = request(cold, 3, "turn/action", params)
            assert replay["result"]["accepted"], replay
        else:
            cold.wake(sid)

        adapter.join()
        previous = worker.coordinate_pass
        worker.wake(child_id)
        assert worker.wait_for_coordinate_pass(previous, timeout=10)
        worker.wait_idle(10)

        assert not cold.state_manager.is_subscribed(sid, "B")
        assert not cold.kernel.handles
        root = store.read_state(sid)[0]
        assert root.active_turn_id is None and list(root.turns) == [parent_turn] and root.turns[parent_turn].ended
        if supported:
            assert store.lease_status(child_id)[1] > previous_epoch, f"{ingress}: cold compatible child was not claimed"
            result = project_result(store, child_id, target.turn_id)
            assert result.final_output == "child done"
            assert [call.model for call in result.token_usage.model_calls] == ["b", "b"]
            applied = store.read_input(child_id, input_id)
            assert applied is not None and applied.input_seq == original_input.input_seq and applied.consumed_seq is not None
            assert worker.support.level >= required["level"] and model_tag in worker.support.capabilities
        else:
            assert model_tag not in worker.support.capabilities
            assert store.lease_status(child_id)[1] == previous_epoch
            assert store.read_input(child_id, input_id) == original_input
