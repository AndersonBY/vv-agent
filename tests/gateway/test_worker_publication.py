"""Exercise W5 hints and deltas through the SQL-backed session driver."""

from contextlib import closing, contextmanager

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from tests.session.test_content_trust_acceptance import _config
from tests.test_app_server_distributed import eventually, request
from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.gateway.bus import InProcessStreamBus, InProcessWakeBus
from vv_agent.kernel._content import ContentLabels
from vv_agent.llm.vv_llm_client import VvLlmClient
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse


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
