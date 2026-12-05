"""App Server child claims use the turn that admitted the child."""

from contextlib import ExitStack
from dataclasses import replace
from threading import Event

import pytest
from support.s1_fixture_values import fixture_child_spec
from test_app_server_distributed import eventually, node, request, submission

from vv_agent import Agent, ChildTool, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import DefaultAppServerHost
from vv_agent.app_server.host import AgentResolutionRequest
from vv_agent.memory.token_utils import count_messages_tokens
from vv_agent.session.children import ChildSession
from vv_agent.session.projection import hydrate_record_payload, hydration_for_session_store
from vv_agent.session.result import project_result
from vv_agent.session.timing import SystemClock
from vv_agent.session.worker import LocalWorker
from vv_agent.types import LLMResponse, ToolCall


def _host(provider, *, background):
    def parent(name, *, output_type=None):
        child = Agent(name, "Complete the delegated request.")
        tool = child.as_background_task if background else child.as_tool
        return Agent(
            "parent",
            "Delegate when asked.",
            tools=[tool(name="delegate", description="Delegate a task.")],
            output_type=output_type,
        )

    first = parent("first-child")
    second = parent("second-child", output_type=dict if background else None)

    class Host(DefaultAppServerHost):
        def resolve_agent(self, request: AgentResolutionRequest) -> Agent:
            return second if (request.metadata or {}).get("phase") == "second" else first

    return Host(run_config=RunConfig(model_provider=provider))


def _pause_after_commit(monkeypatch, server, predicate, entered, release):
    build_runtime = server.kernel._build_runtime_for_claim

    def selected_runtime(store, session_id):
        runtime = build_runtime(store, session_id)
        hook = runtime.hook

        def pause(point, record):
            hook(point, record)
            if point == "after_commit" and record is not None and predicate(session_id, record):
                entered.set()
                assert release.wait(60), "test did not release the worker after its durable commit"

        runtime.hook = pause
        return runtime

    monkeypatch.setattr(server.kernel, "_build_runtime_for_claim", selected_runtime)


def _child_handle(store, sid, turn_id):
    _, rows, _ = store.read_state(sid)
    (handle,) = (
        row.record._payload["handle"]
        for row in rows
        if row.record.turn_id == turn_id and row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "child"
    )
    return handle


def _assert_claimed_child(store, handle, epoch):
    child_id, turn_id = handle["session_id"], handle["turn_id"]

    def ended():
        turn = store.read_state(child_id)[0].turns.get(turn_id)
        return turn is not None and turn.ended

    eventually(ended, timeout=20)
    snapshot = store.read_state(child_id)
    (terminal,) = (row for row in snapshot[1] if row.record.kind == "turn_ended")
    assert terminal.writer_epoch == epoch
    assert terminal.record._payload["status"] == "completed", hydrate_record_payload(
        terminal, hydration_for_session_store(store, child_id)
    )["reason"]
    assert project_result(store, child_id, turn_id, snapshot=snapshot).final_output == "child done"


@pytest.mark.parametrize("custom", [False, True], ids=["native", "custom"])
def test_warm_peer_claims_new_foreground_child_with_owning_turn_binding(tmp_path, monkeypatch, custom):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="m")
    admitted, release_b, claims_enabled = Event(), Event(), Event()
    delegate = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "do the work"})])
    provider = ScriptedModelProvider.new(
        "test", "m", [LLMResponse("first done"), delegate, LLMResponse("child done"), LLMResponse("second done")]
    )
    sid, path = "thread", tmp_path / "store"
    child_workspace = tmp_path / "child-workspace"
    child_workspace.mkdir()
    factory_calls = []

    @function_tool(name="delegate", description="Delegate a task.")
    def custom_delegate(task_description: str) -> str:
        raise AssertionError("delegation must use the host child admission")

    with ExitStack() as stack:

        def peer(connection):
            if not custom:
                return node(stack, path, connection, provider, host=_host(provider, background=False))
            agent = Agent("parent", "Delegate when asked.", tools=[custom_delegate])
            server = node(stack, path, connection, provider, agent=agent)

            def runtime_factory(store, agent, config, task, session_id):
                runtime = server.kernel.runtime(agent, config, task, session_id=session_id, store=store)
                if session_id == sid:

                    def admit(plan):
                        spec = fixture_child_spec(store, plan.session_id, f"{sid}/custom-child")
                        requirements = replace(runtime.requirements_bound(), level=2)
                        return ChildSession(
                            replace(spec, workspace=str(child_workspace), feature_level=2, bootstrap=requirements),
                            "Do the work.",
                        )

                    runtime.children["delegate"] = ChildTool(admit)
                else:
                    factory_calls.append((config.metadata.get("turn_id"), config.workspace))
                return runtime

            server.kernel.runtime_factory = runtime_factory
            return server

        a = peer("A")
        assert "result" in request(a, 1, "thread/start", {"inputId": sid})
        first = request(a, 2, "turn/start", submission(sid, "first"))["result"]["turnId"]
        a.run_adapter.join()
        assert a.store.read_thread(sid).turns[0].result["finalOutput"] == "first done"
        assert "result" in request(a, 3, "thread/unsubscribe", {"threadId": sid})

        worker: LocalWorker = a.kernel._worker
        roots = worker.support._local_drive_roots
        assert roots is not None and roots() == (sid,)
        worker.support = replace(worker.support, _local_drive_roots=lambda: roots() if claims_enabled.is_set() else ())
        worker.wait_idle(5)

        b = peer("B")
        stack.callback(release_b.set)
        _pause_after_commit(
            monkeypatch,
            b,
            lambda session_id, record: (
                session_id == sid and record.kind == "op_parked" and record._payload["handle"]["kind"] == "child"
            ),
            admitted,
            release_b,
        )
        assert "result" in request(b, 4, "thread/resume", {"threadId": sid})
        params = submission(sid, "second", expected=first) | {"metadata": {"phase": "second"}}
        second = request(b, 5, "turn/start", params)["result"]["turnId"]
        store = a.kernel.store
        if not admitted.wait(20):
            _, rows, _ = store.read_state(sid)
            kinds = [row.record.kind for row in rows if row.record.turn_id == second]
            failure = b.kernel._errors.get(sid)
            cause = failure.error if failure else b.kernel._worker.last_error
            raise AssertionError(f"B did not commit the foreground child admission. Retained records: {kinds}") from cause

        state, _, _ = store.read_state(sid)
        assert state.active_turn_id == second and store.lease_status(sid)[2] > 0
        assert state.turns[first].start._payload["requirements"] == state.turns[second].start._payload["requirements"]
        handle = _child_handle(store, sid, second)
        assert not handle["background"]
        child_id = handle["session_id"]
        child_created = store.read(child_id, limit=1).records[0]
        if custom:
            attributes = hydrate_record_payload(child_created, hydration_for_session_store(store, child_id))["attributes"]
            assert attributes["child_handle"] == handle and "child_admission" not in attributes
        assert set(child_created.record._payload["bootstrap"]["capabilities"]) <= set(worker.support.capabilities)
        assert store.lease_status(child_id)[1:] == (0, 0)
        assert a.kernel._registered_client_turn(sid, first) is not None

        claims_enabled.set()
        worker.wake(child_id)
        # B still holds its only drive slot and the root lease. Only A can complete the child.
        _assert_claimed_child(store, handle, epoch=1)
        if custom:
            ((owner_turn, workspace),) = factory_calls
            assert workspace == str(child_workspace)
            assert owner_turn == second, "custom child factory received the wrong admitting turn"
        assert a.kernel._registered_client_turn(sid, first) is not None
        release_b.set()
        eventually(lambda: store.read_state(sid)[0].turns[second].ended, timeout=20)
        assert b.store.read_thread(sid).turns[-1].result["finalOutput"] == "second done"


def test_warm_peer_claims_old_background_child_with_owning_turn_binding(tmp_path, monkeypatch):
    count_messages_tokens([{"role": "user", "content": "tokenizer warmup"}], model="m")
    child_started, release_a = Event(), Event()
    clock = SystemClock()
    now_ms = clock.now_ms()
    monkeypatch.setattr(clock, "now_ms", lambda: now_ms)
    delegate = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "do the work"})])
    wait = LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue later?"})])
    provider = ScriptedModelProvider.new("test", "m", [delegate, LLMResponse("first done"), wait, LLMResponse("child done")])
    sid, path = "thread", tmp_path / "store"
    with ExitStack() as stack:
        a = node(stack, path, "A", provider, host=_host(provider, background=True), clock=clock)
        b = node(stack, path, "B", provider, host=_host(provider, background=True), clock=clock)
        stack.callback(release_a.set)
        _pause_after_commit(
            monkeypatch,
            a,
            lambda session_id, record: session_id != sid and record.kind == "turn_started",
            child_started,
            release_a,
        )
        assert "result" in request(a, 1, "thread/start", {"inputId": sid})
        first = request(a, 2, "turn/start", submission(sid, "first"))["result"]["turnId"]
        assert child_started.wait(20), "A did not start the first turn's background child"
        store = b.kernel.store
        assert store.read_state(sid)[0].turns[first].ended
        handle = _child_handle(store, sid, first)
        assert handle["background"]
        child_id = handle["session_id"]
        child_state, _, _ = store.read_state(child_id)
        assert child_state.active_turn_id == handle["turn_id"] and not child_state.operations

        resumed = request(b, 3, "thread/resume", {"threadId": sid})
        assert "result" in resumed, resumed
        params = submission(sid, "second", expected=first) | {"metadata": {"phase": "second"}}
        second = request(b, 4, "turn/start", params)["result"]["turnId"]
        eventually(
            lambda: (
                store.lease_status(sid)[2] == 0
                and any(wait["handle"]["kind"] == "user" for wait in store.read_state(sid)[0].waits.values())
            ),
            timeout=20,
        )
        state, _, _ = store.read_state(sid)
        assert state.active_turn_id == second and state.turns[first].ended
        assert state.turns[first].start._payload["requirements"] == state.turns[second].start._payload["requirements"]
        binding = b.kernel._registered_client_turn(sid, second)
        assert binding is not None and binding[1].metadata["phase"] == "second"
        assert binding[0].output_type is dict
        assert project_result(store, sid, first).final_output == "first done"
        _, old_epoch, remaining = store.lease_status(child_id)
        assert old_epoch == 1 and remaining > 0

        now_ms += remaining
        # The peer's periodic scan rediscovers the child when its lease expires.
        _assert_claimed_child(store, handle, epoch=old_epoch + 1)
        assert b.kernel._registered_client_turn(sid, second) == binding
        assert store.read_state(sid)[0].active_turn_id == second
