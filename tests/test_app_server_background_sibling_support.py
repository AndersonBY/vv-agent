"""An armed App Server root can recover separately supported background siblings."""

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


@pytest.mark.parametrize("ingress", ["trusted-wake", "controller-replay"])
def test_armed_root_recovers_distinct_background_siblings(tmp_path, monkeypatch, ingress):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="a")
    sid, path = "thread", tmp_path / "store"
    children = {f"{sid}/{model}": model for model in ("b", "c", "d")}

    @function_tool(name="delegate", description="Delegate background tasks.")
    def delegate(task_description: str) -> str:
        raise AssertionError("delegation must use the host child admission")

    agent = Agent("parent", "Delegate.", tools=[delegate])
    delegation = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "do the work"})])
    wait = LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue later?"})])

    def start_node(stack, connection, root_provider, providers):
        server = node(stack, path, connection, root_provider, agent=agent)
        requirements = {
            model: static_session_requirements(
                agent,
                RunConfig(model_provider=provider),
                level=2,
                handler_version=server.kernel.default_handler_version,
            )
            for model, provider in providers.items()
        }

        def factory(store, agent, config, task, session_id):
            if session_id == sid:
                runtime = server.kernel.runtime(agent, config, task, session_id=session_id, store=store)

                def admit(plan):
                    return [
                        ChildSession(
                            replace(
                                fixture_child_spec(store, plan.session_id, child_id),
                                feature_level=2,
                                bootstrap=requirements[model],
                            ),
                            f"Do the work for {model}.",
                            background=True,
                        )
                        for child_id, model in children.items()
                    ]

                runtime.children["delegate"] = ChildTool(admit)
            else:
                provider = providers[children[session_id]]
                config = replace(config, model_provider=provider)
                runtime = server.kernel.runtime(agent, config, task, session_id=session_id, store=store)
                runtime.model_resolver = lambda selection: resolve_model_selection(provider, selection)
            return runtime

        server.kernel.runtime_factory = factory
        return server, requirements

    with ExitStack() as original:
        source, requirements = start_node(
            original,
            "A",
            ScriptedModelProvider.new("test", "a", [delegation, LLMResponse("parent done")]),
            {model: ScriptedModelProvider.new("test", model, [wait]) for model in children.values()},
        )
        source.kernel._ensure_static_worker_support(
            level=2, capabilities=tuple({cap for required in requirements.values() for cap in required.capabilities})
        )
        assert "result" in request(source, 1, "thread/start", {"inputId": sid})
        parent_turn = request(source, 2, "turn/start", submission(sid, "first"))["result"]["turnId"]
        source.run_adapter.join()
        root, records, _ = source.kernel.store.read_state(sid)
        assert root.active_turn_id is None and root.turns[parent_turn].ended
        (root_terminal,) = (row for row in records if row.record.kind == "turn_ended")
        forms = {children[child_id]: pending["interaction"] for child_id, _, pending in source.kernel.waits(sid)}
        assert set(forms) == set(children.values())

    with ExitStack() as peer:
        cold, _ = start_node(
            peer,
            "B",
            ScriptedModelProvider.new("test", "a", []),
            {
                model: ScriptedModelProvider.new("test", "other" if model == "d" else model, [LLMResponse(f"{model} done")])
                for model in children.values()
            },
        )
        adapter, store, worker = cold.run_adapter, cold.kernel.store, cold.kernel._worker
        proof_opens = []
        open_drive_store = cold.kernel._open_drive_store

        def open_for_proof():
            proof_opens.append(True)
            return open_drive_store()

        monkeypatch.setattr(cold.kernel, "_open_drive_store", open_for_proof)

        def drain():
            adapter.join()
            previous = worker.coordinate_pass
            worker.wake(sid)
            assert worker.wait_for_coordinate_pass(previous, timeout=10)
            worker.wait_idle(10)

        def commit_reply(model):
            target = target_of(forms[model])
            action_id = f"reply-{model}"
            input_id = "controller/" + derive_controller_command_id(sid, parent_turn, action_id)
            state = store.read_state(target.session_id)[0]
            assert state.active_turn_id == target.turn_id
            _, epoch, remaining = store.lease_status(target.session_id)
            assert epoch > 0 and remaining == 0
            cold.kernel.push(
                target.session_id,
                InboxItem(
                    input_id,
                    "user",
                    {"content": reply_content(target, InteractionAnswer("text", text="Yes"))},
                    target.turn_id,
                    target.generation,
                ),
                actor=adapter._controller_actor_payload(sid, None),
                actor_subject_id="interaction-reply",
            )
            assert store.read_input(target.session_id, input_id).consumed_seq is None
            return target, input_id, epoch

        def replay(model):
            params = {
                "threadId": sid,
                "turnId": parent_turn,
                "actionId": f"reply-{model}",
                "action": text_action(forms[model], "Yes"),
            }
            response = request(cold, f"replay-{model}", "turn/action", params)
            assert response["result"]["accepted"], response

        def assert_completed(model, reply, *, marker):
            target, input_id, epoch = reply
            assert store.lease_status(target.session_id)[1] > epoch, marker
            result = project_result(store, target.session_id, target.turn_id)
            assert result.final_output == f"{model} done"
            assert [call.model for call in result.token_usage.model_calls] == [model, model]
            assert store.read_input(target.session_id, input_id).consumed_seq is not None

        first = commit_reply("b")
        if ingress == "trusted-wake":
            cold.wake(sid)
        else:
            replay("b")
        drain()
        assert_completed("b", first, marker="first compatible background child was not claimed")
        root_binding = cold.kernel._runtimes[sid]
        assert root_binding.armed
        initial_proofs = len(proof_opens)
        cold.wake(sid)
        drain()
        assert len(proof_opens) == initial_proofs

        second, incompatible = commit_reply("c"), commit_reply("d")
        if ingress == "trusted-wake":
            cold.wake(sid)
        else:
            replay("c")
            replay("d")
        drain()
        assert_completed("c", second, marker=f"{ingress}: armed root omitted the second compatible background child")
        target, input_id, epoch = incompatible
        assert store.lease_status(target.session_id)[1] == epoch
        assert store.read_input(target.session_id, input_id).consumed_seq is None
        assert not any(cap in worker.support.capabilities for cap in requirements["d"].capabilities if cap.startswith("model:"))
        assert cold.kernel._runtimes[sid] is root_binding
        root, records, _ = store.read_state(sid)
        assert root.active_turn_id is None and list(root.turns) == [parent_turn]
        assert [row for row in records if row.record.kind == "turn_ended"] == [root_terminal]
        assert not cold.kernel.handles and not cold.state_manager.is_subscribed(sid, "B")
