"""Exercise W5 hints and deltas through the SQL-backed session driver."""

from contextlib import ExitStack, closing, contextmanager

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from support.interactions import target_of, text_action

from tests.session.test_content_trust_acceptance import _config
from tests.test_app_server_distributed import eventually, node, request, submission
from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.gateway.bus import InProcessStreamBus, InProcessWakeBus
from vv_agent.interaction import InteractionAnswer, derive_controller_command_id
from vv_agent.kernel._content import ContentLabels
from vv_agent.llm.vv_llm_client import VvLlmClient
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.interactions import reply_content
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse, ToolCall


def test_wake_hint_follows_committed_input_and_omits_replays():
    with InProcessWakeBus() as bus, bus.subscribe() as subscription, closing(SessionDriver(wake_bus=bus)) as driver:
        driver.create("thread", ".")
        item = InboxItem("id", "user", {"content": "hello"})
        driver.push("thread", item)
        assert subscription.receive(1) == (driver.tenant_id, "thread")
        assert driver.store.read_input("thread", "id") is not None
        assert driver.push("thread", item).replayed
        assert subscription.receive(0) is None

        with pytest.raises(RuntimeError, match="abort"), driver.store.atomic():
            driver.push("thread", InboxItem("rolled-back", "user", {"content": "discard"}))
            assert subscription.receive(0) is None
            raise RuntimeError("abort")
        assert driver.store.read_input("thread", "rolled-back") is None
        assert subscription.receive(0) is None


@pytest.mark.parametrize("drop_wake", [False, True])
def test_app_server_worker_recovers_an_unbound_input(tmp_path, drop_wake):
    path = str(tmp_path / "shared.sqlite")
    provider = ScriptedModelProvider.new("fixture", "test", [LLMResponse("done")])
    host = DefaultAppServerHost(agent=Agent("worker", "Answer."), run_config=RunConfig(model_provider=provider))
    with (
        InProcessWakeBus() as bus,
        closing(LocalKeyProvider(b"w" * 32, state_path=tmp_path / "keys.sqlite")) as keys,
        SQLiteStore.standalone(path) as source,
        SQLiteStore.standalone(path) as target,
    ):
        source.install_schema()
        source.configure_input_admission(allow_unsigned=True)
        target.configure_input_admission(allow_unsigned=True)
        ingress = AppServer(
            transport=ChannelTransport(connection_id="ingress"), store=source, host=host, content_key_provider=keys
        )
        worker = AppServer(store=target, host=host, content_key_provider=keys, wake_bus=bus)
        with closing(worker.kernel), closing(ingress.kernel):
            assert "result" in request(ingress, "init", "initialize", {"clientInfo": {"name": "ingress"}})
            created = request(ingress, 1, "thread/start", {"inputId": "thread"})
            assert "result" in created, created
            thread = created["result"]["threadId"]
            if drop_wake:
                bus.close()
            ingress.kernel.push(thread, InboxItem("input", "user", {"content": "start"}))
            if not drop_wake:
                bus.publish(worker.kernel.tenant_id, thread)

            turn_id = f"{thread}/turn/input"

            def ended():
                turn = worker.kernel.store.read_state(thread)[0].turns.get(turn_id)
                return turn is not None and turn.ended

            eventually(ended)
            assert not ingress.kernel._has_armed_client_runtime(thread)
            assert sum(r.record.kind == "op_started" for r in target.read(thread).records) == 1


@pytest.mark.parametrize("background", [False, True], ids=["foreground-approval", "background-reply"])
def test_gateway_worker_cold_recovers_a_committed_child_input(tmp_path, monkeypatch, background):
    effects = []

    @function_tool(needs_approval=True)
    def protected() -> str:
        effects.append("one effect")
        return "ok"

    child = Agent("child", "Complete the request.", tools=[] if background else [protected])
    delegate = child.as_background_task(name="delegate") if background else child.as_tool(name="delegate")
    parent = Agent("parent", "Delegate.", tools=[delegate])
    delegation = LLMResponse("", [ToolCall("delegate-call", "delegate", {"task_description": "go"})])
    child_pause = (
        LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue later?"})])
        if background
        else LLMResponse("", [ToolCall("protected-call", "protected", {})])
    )
    replies = [delegation, LLMResponse("parent done"), child_pause] if background else [delegation, child_pause]
    provider = ScriptedModelProvider.new("test", "m", replies)
    path = tmp_path / "store"
    with ExitStack() as stack:
        first = node(stack, path, "first", provider, agent=parent)
        store = first.kernel.store
        assert "result" in request(first, 1, "thread/start", {"inputId": "thread"})
        root_turn_id = request(first, 2, "turn/start", submission())["result"]["turnId"]

        def parked():
            root = store.read_state("thread")[0]
            return bool(first.kernel.waits("thread")) and (not background or root.turns[root_turn_id].ended)

        eventually(parked, timeout=20)
        ((child_id, _, wait),) = first.kernel.waits("thread")
        child_turn_id = wait["turn_id"]
        assert child_id != "thread"
        first.kernel._worker.stop()
        assert first.kernel._worker.join(10)

        follow_up = [LLMResponse("child done")] if background else [LLMResponse("child done"), LLMResponse("parent done")]
        resumed_provider = ScriptedModelProvider.new("test", "m", follow_up)
        ingress = node(stack, path, "ingress", resumed_provider, agent=parent)
        monkeypatch.setattr(ingress.run_adapter, "_recover_written_target", lambda *_args, **_kwargs: None)
        if background:
            reply_id = "reply"
            reply_action = text_action(wait["interaction"], "Yes")
            response = request(
                ingress,
                3,
                "turn/action",
                {
                    "threadId": "thread",
                    "turnId": root_turn_id,
                    "actionId": reply_id,
                    "action": reply_action,
                },
            )
            assert response["error"]["message"] == "stale_interaction"
            target = target_of(wait["interaction"])
            input_id = "controller/" + derive_controller_command_id("thread", root_turn_id, reply_id)
            assert store.read_input(child_id, input_id) is None
            direct = request(
                ingress,
                "child-reply",
                "turn/action",
                {"threadId": child_id, "turnId": child_turn_id, "actionId": reply_id, "action": reply_action},
            )
            assert direct["error"]["code"] == -32020
            direct_input_id = "controller/" + derive_controller_command_id(child_id, child_turn_id, reply_id)
            assert store.read_input(child_id, direct_input_id) is None
            # Seed the already-authorized child reply at the trusted host's durable ingress.
            ingress.kernel.push(
                child_id,
                InboxItem(
                    input_id,
                    "user",
                    {"content": reply_content(target, InteractionAnswer("text", text="Yes"))},
                    target.turn_id,
                    target.generation,
                ),
                actor=ingress.run_adapter._controller_actor_payload("thread", None),
                actor_subject_id="interaction-reply",
            )
        else:
            response = request(
                ingress,
                3,
                "approval/resolve",
                {"threadId": child_id, "turnId": child_turn_id, "requestId": wait["request_id"], "decision": "allow"},
            )
            assert response.get("result") == {}
        (pending,) = store.peek_inbox(child_id)
        assert pending.consumed_seq is None
        due = [item.session_id for item in store.list_runnable(work_kinds=("drive",))]
        assert child_id in due and "thread" not in due
        parent_terminals = [row for row in store.read("thread").records if row.record.kind == "turn_ended"]
        old_epoch = store.lease_status(child_id)[1]
        assert not effects and not ingress.kernel._armed_runtime_roots()

        bus = stack.enter_context(InProcessWakeBus())
        bus.close()
        target = stack.enter_context(SQLiteStore.standalone(str(path)))
        target.configure_input_admission(allow_unsigned=True)
        worker = AppServer(
            store=target,
            host=ingress.host,
            content_key_provider=ingress.kernel.content_key_provider,
            wake_bus=bus,
        )
        stack.callback(worker.kernel.close)
        eventually(lambda: store.read_state(child_id)[0].turns[child_turn_id].ended, timeout=20)
        eventually(lambda: store.read_state("thread")[0].turns[root_turn_id].ended, timeout=20)
        receipt = store.read_input(child_id, pending.item.input_id)
        assert receipt is not None and receipt.input_seq == pending.input_seq and receipt.consumed_seq is not None
        assert store.lease_status(child_id)[1] > old_epoch
        assert [
            row.seq
            for row in store.read(child_id).records
            if row.record.kind == "input_applied" and row.record._payload["input"]["input_id"] == pending.item.input_id
        ] == [receipt.consumed_seq]
        assert effects == ([] if background else ["one effect"])
        (child_terminal,) = (row for row in store.read(child_id).records if row.record.kind == "turn_ended")
        assert child_terminal.record._payload["status"] == "completed"
        (root_terminal,) = (row for row in store.read("thread").records if row.record.kind == "turn_ended")
        assert root_terminal.record._payload["status"] == "completed"
        if background:
            assert [root_terminal] == parent_terminals


def test_gateway_worker_claims_an_idle_model_selection(tmp_path):
    provider = ScriptedModelProvider.new("test", "m", [])
    path = tmp_path / "store"
    selection = {"model": "n", "route": {}}
    with ExitStack() as stack:
        ingress = node(stack, path, "ingress", provider)
        assert "result" in request(ingress, 1, "thread/start", {"inputId": "thread"})
        assert request(ingress, 2, "thread/model/select", {"threadId": "thread", "inputId": "choose", "selection": selection})[
            "result"
        ]["accepted"]
        store = ingress.kernel.store
        pending = store.read_input("thread", "choose")
        assert pending is not None and pending.consumed_seq is None
        assert store.read_state("thread")[0].active_turn_id is None
        bus = stack.enter_context(InProcessWakeBus())
        bus.close()
        target = stack.enter_context(SQLiteStore.standalone(str(path)))
        target.configure_input_admission(allow_unsigned=True)
        worker = AppServer(
            store=target, host=ingress.host, content_key_provider=ingress.kernel.content_key_provider, wake_bus=bus
        )
        stack.callback(worker.kernel.close)
        eventually(lambda: store.read_state("thread")[0].model_selection is not None)
        state, _, _ = store.read_state("thread")
        assert state.model_selection._payload["input"]["input_id"] == "choose"
        assert not state.turns
        applied = store.read_input("thread", "choose")
        assert applied is not None and applied.input_seq == pending.input_seq and applied.consumed_seq is not None


def test_worker_stream_uses_committed_identity_and_utf8_offsets(tmp_path, monkeypatch):
    observed = []
    callbacks = []

    def complete(_client, request, callback):
        observed.append(request.metadata["call_id"])
        callbacks.append(callback)
        callback({"event": "assistant_delta", "content_delta": "你", "threadId": "foreign", "writerEpoch": 99})
        callback({"event": "reasoning_delta", "reasoning_delta": "private"})
        callback({"event": "tool_call_progress", "tool_call_id": "x", "function_name": "tool", "arguments_delta": "secret"})
        callback({"event": "assistant_delta", "content_delta": "🌊"})
        callback({"event": "assistant_delta", "content_delta": "ok"})
        return LLMResponse("你🌊ok")

    monkeypatch.setattr(VvLlmClient, "complete_with_stream", complete)
    authorizations = []

    def authorize(key, labels):
        authorizations.append((key, labels))
        return len(authorizations) != 2

    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())

    @contextmanager
    def open_store():
        with SQLiteStore.standalone(str(tmp_path / "session.sqlite")) as store:
            store.configure_input_admission(signer)
            yield store

    with InProcessStreamBus() as bus, open_store() as store, closing(LocalKeyProvider(b"k" * 32)) as keys:
        store.install_schema()
        store.enable_strict_policy_writes()
        driver = SessionDriver(
            store=store,
            open_store=open_store,
            content_key_provider=keys,
            worker_level=5,
            stream_bus=bus,
            authorize_stream=authorize,
        )
        driver.create("thread", str(tmp_path), strict_policy=True)
        with (
            closing(driver),
            bus.subscribe_session(driver.tenant_id, "thread") as sub,
            bus.subscribe_session("foreign", "thread") as other,
        ):
            config = _config(tmp_path, "http://127.0.0.1:1")
            handle = driver.start("thread", Agent("worker", "Answer."), config, "start")
            assert handle.result(timeout=8).final_output == "你🌊ok"
            first = sub.receive(1)
            assert first is not None
            key, offset, delta = first
            assert (key.tenant_id, key.session_id, key.turn_id, key.call_id) == (
                driver.tenant_id,
                "thread",
                handle.run_id,
                observed[0],
            )
            assert (offset, delta) == (0, "你".encode())
            assert sub.receive(1) == (key, 7, b"ok")
            (started,) = (row for row in driver.store.read("thread").records if row.record.kind == "op_started")
            assert started.writer_epoch == key.writer_epoch
            assert len(authorizations) == 3
            assert all(isinstance(labels, ContentLabels) and labels.source for _, labels in authorizations)
            callbacks[0]({"event": "assistant_delta", "content_delta": "late"})
            assert sub.receive(0) is None
            assert other.receive(0) is None
