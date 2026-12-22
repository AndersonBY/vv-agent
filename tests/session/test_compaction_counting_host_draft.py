"""Draft retained counting through the managed host entry point."""

import multiprocessing
import traceback
from contextlib import closing
from dataclasses import replace
from functools import partial
from threading import Event

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_s1_postgres_rls import TENANT_A, _dsn
from test_s1_postgres_rls import disposable_pg as disposable_pg
from test_s1_postgres_rls import rls_database as rls_database
from test_s1_postgres_rls_matrix import _provision_with_settings_lock

from vv_agent import Agent, RunConfig
from vv_agent.app_server import ChannelTransport, DefaultAppServerHost
from vv_agent.app_server.outgoing import OutgoingRouter
from vv_agent.app_server.thread_state import ThreadStateManager
from vv_agent.kernel._compaction_counting import _tokenizer_capability
from vv_agent.kernel._content_publication import COUNTING_EVIDENCE
from vv_agent.kernel._requirements import normalize_requirements
from vv_agent.kernel._sql import UnsupportedWorkerCapabilities
from vv_agent.kernel._store import DEFAULT_TENANT_ID
from vv_agent.model import ScriptedModelProvider
from vv_agent.session import surfaces
from vv_agent.session.app_server import _KernelRunAdapter, _KernelThreadStore
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.kernel import drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse, Message

from .conftest import open_store
from .test_compaction import SUMMARY, history
from .test_recovery_matrix import receive
from .test_w4_cursor_worker import _wait_for


@pytest.fixture
def managed_store(store_backend, request, tmp_path):
    if store_backend == "postgres":
        database = request.getfixturevalue("rls_database")
        _provision_with_settings_lock(database)
        with (
            PostgresStore.schema_admin_standalone(_dsn(database, database.migration_role, database.migration_password)) as owner,
            owner.atomic(),
        ):
            owner._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")

        return partial(PostgresStore.worker_standalone, _dsn(database, database.worker_role, database.worker_password)), TENANT_A

    path = tmp_path / "sessions.sqlite"
    with open_store(path, allow_unsigned=False) as store:
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")

    return partial(open_store, path, allow_unsigned=False), DEFAULT_TENANT_ID


def unavailable_binding(_model):
    raise ValueError("capacity policy unavailable")


def _managed_counting_config(workspace, complete):
    return RunConfig(
        workspace=workspace,
        model_provider=ScriptedModelProvider.from_callback("deepseek", "deepseek-chat", complete),
        session_memory_enabled=False,
        metadata={"memory_keep_recent_messages": 1},
    )


def _cut_managed_counting_after_commit(open_host, tenant, key_state, signing_key, workspace, pipe):
    def cut(point, record):
        if point == "after_commit" and record is not None and record.kind == "context_compacted":
            pipe.send(("barrier", record.record_id))
            pipe.recv()

    def runtime_factory(claim_store, agent, config, task, sid):
        runtime = writer.runtime(agent, config, task, session_id=sid, store=claim_store)
        runtime.memory_manager.compact_threshold = 1000
        runtime.ttl_ms = 3000
        runtime.hook = cut
        return runtime

    def complete(request):
        assert request.metadata["purpose"] == "compaction"
        return LLMResponse(SUMMARY)

    try:
        with open_host() as store, closing(LocalKeyProvider(bytes(range(32)), state_path=key_state)) as provider:
            store.configure_input_admission(
                Ed25519LedgerSigner("host-counting-cut", Ed25519PrivateKey.from_private_bytes(signing_key))
            )
            with closing(
                SessionDriver(
                    store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider, runtime_factory=runtime_factory
                )
            ) as writer:
                # Keep the genuine abandoned lease short enough to expire during this test.
                writer._worker.support = replace(writer._worker.support, lease_ttl_ms=3000)
                writer.create(
                    "s",
                    str(workspace),
                    attributes={
                        "seed": {
                            "messages": [message.to_dict() for message in history()],
                            "shared_state": {},
                            "unseen_input_protection": False,
                            "response_rejection": True,
                        }
                    },
                )
                agent = Agent("host", "Be precise.", model="deepseek-chat")
                writer.start("s", agent, _managed_counting_config(workspace, complete), "go", input_id="initial").result(
                    timeout=45
                )
        pipe.send(("error", "managed writer completed without reaching the commit cut"))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def test_host_cold_resume_of_active_signed_counting_turn(managed_store, tmp_path, monkeypatch):
    open_host, tenant = managed_store
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    key_state = tmp_path / "keys.sqlite"
    private_key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("host-counting-cut", private_key)
    ctx = multiprocessing.get_context("spawn")
    pipe, child = ctx.Pipe()
    process = ctx.Process(
        target=_cut_managed_counting_after_commit,
        args=(open_host, tenant, key_state, private_key.private_bytes_raw(), workspace, child),
    )
    process.start()
    child.close()
    try:
        committed = receive(pipe, "barrier", timeout=45)
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        pipe.close()
    assert process.exitcode is not None and process.exitcode < 0

    calls = []
    factories = []

    def complete(request):
        calls.append(request.metadata["purpose"])
        return LLMResponse("continued after process death")

    def runtime_factory(claim_store, agent, config, task, sid):
        assert claim_store is not cold.store and claim_store.tenant_id == tenant
        factories.append(sid)
        runtime = cold.runtime(agent, config, task, session_id=sid, store=claim_store)
        runtime.memory_manager.compact_threshold = 1000
        return runtime

    agent = Agent("host", "Be precise.", model="deepseek-chat")
    config = _managed_counting_config(workspace, complete)
    with open_host() as store, closing(LocalKeyProvider(bytes(range(32)), state_path=key_state)) as provider:
        store.configure_input_admission(signer)
        with closing(
            SessionDriver(
                store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider, runtime_factory=runtime_factory
            )
        ) as cold:
            tid = "s/turn/initial"
            state, prefix, inbox_seq = cold.store.read_state("s")
            assert state.active_turn_id == tid and not state.turns[tid].ended
            capability = _tokenizer_capability(state.turns[tid].start.payload["tokenizer_binding"])
            assert prefix[-1].record.record_id == committed
            assert prefix[-1].record.kind == "context_compacted" and prefix[-1].record.feature_level == 4
            evidence = prefix[-1].record.payload[COUNTING_EVIDENCE]
            assert cold.read_record_content("s", prefix[-1].seq, evidence, slot=COUNTING_EVIDENCE)["observations"]
            head = cold.store.verify_ledger("s")
            assert capability not in store.worker_supports.capabilities
            with monkeypatch.context() as missing_tokenizer:
                missing_tokenizer.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
                with pytest.raises(UnsupportedWorkerCapabilities, match="tokenizer:"):
                    cold.start("s", agent, config, None)
            assert not factories and not calls
            assert cold.store.verify_ledger("s") == head
            assert capability not in store.worker_supports.capabilities

            with cold.start("s", agent, config, None, autostart=False) as resumed:
                assert resumed.run_id == tid and not factories
                assert capability not in store.worker_supports.capabilities
                resumed.start()
                assert resumed.result(timeout=45).final_output == "continued after process death"
            assert capability in store.worker_supports.capabilities
            assert factories == ["s"] and calls == ["primary"]
            state, rows, resumed_inbox_seq = cold.store.read_state("s")
            assert resumed_inbox_seq == inbox_seq
            assert state.active_turn_id is None and set(state.turns) == {tid} and state.turns[tid].ended
            assert tuple(row.record.encode() for row in rows[: len(prefix)]) == tuple(row.record.encode() for row in prefix)
            [terminal] = [row for row in rows[len(prefix) :] if row.record.kind == "turn_ended"]
            assert terminal.writer_epoch > prefix[-1].writer_epoch
            assert all(row.record.kind != "context_compacted" for row in rows[len(prefix) :])
            assert cold.store.verify_ledger("s")[0] == terminal.seq


@pytest.mark.parametrize("cut", ["pending", "queued", "active-follow-up"])
def test_cold_host_resumes_verified_inbox_and_follow_up(managed_store, tmp_path, monkeypatch, cut):
    open_host, tenant = managed_store
    signer = Ed25519LedgerSigner("host-counting-route", Ed25519PrivateKey.generate())
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    calls = []

    def complete(request):
        calls.append(request.metadata["purpose"])
        return LLMResponse("resumed")

    config = _managed_counting_config(tmp_path, complete)

    class PauseDrive(Exception):
        pass

    def drive_to_record(driver, kind):
        runtime = driver.runtime(agent, config, None, session_id="s", store=driver.store)

        def pause(point, record):
            if point == "after_commit" and record is not None and record.kind == kind:
                raise PauseDrive

        runtime.hook = pause
        runtime.heartbeat_store = driver.store.heartbeat_store
        with pytest.raises(PauseDrive):
            drive(driver.store, "s", runtime=runtime)

    key_state = tmp_path / "keys.sqlite"
    key = bytes(range(32))

    def host(store, provider, **options):
        store.configure_input_admission(signer)
        return closing(SessionDriver(store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider, **options))

    with open_host() as store, closing(LocalKeyProvider(key, state_path=key_state)) as provider, host(store, provider) as writer:
        writer.create("s", str(tmp_path))
        if cut == "active-follow-up":
            assert writer.start("s", agent, config, "first", input_id="initial").result(timeout=20).final_output == "resumed"
            initial = writer.store.read_input("s", "initial")
            assert initial is not None and initial.item.requirements is not None
            assert normalize_requirements(initial.item.requirements).level == 4
        else:
            monkeypatch.setattr(writer._worker, "start", lambda: None)
            writer.start("s", agent, config, "first", input_id="initial")
            if cut == "queued":
                drive_to_record(writer, "input_applied")
            assert not calls

    input_id = "initial"
    if cut == "active-follow-up":
        input_id = "follow-up"
        monkeypatch.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
        with (
            open_host() as store,
            closing(LocalKeyProvider(key, state_path=key_state)) as provider,
            host(store, provider) as gateway,
        ):
            monkeypatch.setattr(gateway._worker, "start", lambda: None)
            gateway.start("s", agent, config, "continue", input_id=input_id)
            drive_to_record(gateway, "turn_started")
        assert calls == ["primary"]

    calls.clear()
    factories = []

    def runtime_factory(store, agent, config, task, sid):
        factories.append(sid)
        return cold.runtime(agent, config, task, session_id=sid, store=store)

    with (
        open_host() as store,
        closing(LocalKeyProvider(key, state_path=key_state)) as provider,
        host(store, provider, runtime_factory=runtime_factory, handler_versions=("1", "other")) as cold,
    ):
        state, prefix, inbox_seq = cold.store.read_state("s")
        tid = f"s/turn/{input_id}"
        if cut == "active-follow-up":
            assert state.active_turn_id == tid
            assert normalize_requirements(state.turns[tid].start.payload["requirements"]).level == 2
        else:
            assert not state.turns
            assert (input_id in state.applied_inputs) == (cut == "queued")
        before = cold.store.lease_status("s")

        with monkeypatch.context() as incompatible:

            def unexpected_projection(*args, **kwargs):
                pytest.fail("incompatible cold registration projected retained content")

            incompatible.setattr(surfaces, "project_result", unexpected_projection)
            with pytest.raises(Conflict, match="handler_version"):
                cold.start("s", agent, config, None, handler_version="other")
            wrong_agent = Agent("host", "Be precise.", model="different")
            wrong_config = replace(config, model_provider=ScriptedModelProvider.new("test", "different", []))
            with pytest.raises(UnsupportedWorkerCapabilities, match="model:"):
                cold.start("s", wrong_agent, wrong_config, None)
            if cut != "active-follow-up":
                incompatible.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
                with pytest.raises(UnsupportedWorkerCapabilities, match="tokenizer:"):
                    cold.start("s", agent, config, None)
        assert not factories and not calls
        assert cold.store.lease_status("s") == before

        resumed = cold.start("s", agent, config, None)
        assert resumed.run_id == tid
        assert resumed.result(timeout=20).final_output == "resumed"
        state, rows, final_inbox_seq = cold.store.read_state("s")
        assert final_inbox_seq == inbox_seq
        assert tuple(row.record.encode() for row in rows[: len(prefix)]) == tuple(row.record.encode() for row in prefix)
        assert state.turns[tid].ended
        assert factories == ["s"] and calls == ["primary"]


def test_app_server_cold_subscription_requires_current_counting_binding(managed_store, tmp_path, monkeypatch):
    open_host, tenant = managed_store
    signer = Ed25519LedgerSigner("app-counting-resume", Ed25519PrivateKey.generate())
    key_state = tmp_path / "keys.sqlite"
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    calls = []

    def complete(request):
        calls.append(request.metadata["purpose"])
        return LLMResponse("resumed")

    config = _managed_counting_config(tmp_path, complete)

    def host(store, provider):
        store.configure_input_admission(signer)
        return closing(SessionDriver(store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider))

    class PauseDrive(Exception):
        pass

    def pause(point, record):
        if point == "after_commit" and record is not None and record.kind == "turn_started":
            raise PauseDrive

    with (
        open_host() as store,
        closing(LocalKeyProvider(bytes(range(32)), state_path=key_state)) as provider,
        host(store, provider) as writer,
    ):
        writer.create("s", str(tmp_path), attributes={"app_server": {"agent_key": "default", "cwd": None, "metadata": {}}})
        content = {
            "text": "go",
            "messages": [Message("user", "go").to_dict()],
            "app_server": {"input": [{"type": "text", "text": "go"}], "metadata": {}, "kind": "start", "expected_turn_id": None},
        }
        with monkeypatch.context() as staged:
            staged.setattr(writer._worker, "start", lambda: None)
            writer.start("s", agent, config, content, input_id="initial")
            runtime = writer.runtime(agent, config, session_id="s")
            runtime.hook = pause
            runtime.heartbeat_store = writer.store.heartbeat_store
            with pytest.raises(PauseDrive):
                drive(writer.store, "s", runtime=runtime)

    tid = "s/turn/initial"
    with (
        open_host() as store,
        closing(LocalKeyProvider(bytes(range(32)), state_path=key_state)) as provider,
        host(store, provider) as cold,
    ):
        state, _, _ = cold.store.read_state("s")
        assert state.active_turn_id == tid
        capability = _tokenizer_capability(state.turns[tid].start.payload["tokenizer_binding"])
        transport = ChannelTransport(connection_id="test", outbound_capacity=10000)
        router = OutgoingRouter()
        router.register_transport(transport)
        adapter = _KernelRunAdapter(
            kernel=cold,
            host=DefaultAppServerHost(agent=agent, run_config=config),
            store=_KernelThreadStore(cold),
            state_manager=ThreadStateManager(),
            router=router,
        )
        before = cold.store.lease_status("s")
        assert capability not in cold._worker.support.capabilities
        adapter.subscribe("s", "test")
        assert capability in cold._worker.support.capabilities

        with monkeypatch.context() as unavailable:
            unavailable.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
            with pytest.raises(UnsupportedWorkerCapabilities, match="tokenizer:"):
                adapter.resume_turn(connection_id="test", thread_id="s", turn_id=tid)
        assert cold.store.lease_status("s") == before
        assert not calls

        adapter.resume_turn(connection_id="test", thread_id="s", turn_id=tid)
        _wait_for(lambda: cold.store.read_state("s")[0].turns[tid].ended, timeout=20)
        assert project_result(cold.store, "s", tid).final_output == "resumed"
        assert calls == ["primary"]


def test_host_summary_publishes_and_cold_worker_replays(managed_store, tmp_path, monkeypatch):
    open_host, tenant = managed_store
    signer = Ed25519LedgerSigner("host-counting", Ed25519PrivateKey.generate())
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    calls = []

    def complete(request):
        purpose = request.metadata["purpose"]
        calls.append(purpose)
        return LLMResponse(SUMMARY if purpose == "compaction" else "first")

    config = _managed_counting_config(workspace, complete)

    def runtime_factory(claim_store, agent, config, task, sid):
        runtime = writer.runtime(agent, config, task, session_id=sid, store=claim_store)
        runtime.memory_manager.compact_threshold = 1000
        return runtime

    key_state = tmp_path / "keys.sqlite"
    key = bytes(range(32))
    with open_host() as store, closing(LocalKeyProvider(key, state_path=key_state)) as provider:
        store.configure_input_admission(signer)
        with closing(
            SessionDriver(
                store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider, runtime_factory=runtime_factory
            )
        ) as writer:
            writer.create(
                "s",
                str(workspace),
                attributes={
                    "seed": {
                        "messages": [message.to_dict() for message in history()],
                        "shared_state": {},
                        "unseen_input_protection": False,
                        "response_rejection": True,
                    }
                },
            )
            result = writer.start("s", agent, config, "go", input_id="initial").result(timeout=45)
            assert result.final_output == "first"
            assert calls == ["compaction", "primary"]
            rows = writer.store.read("s").records
            initial = writer.store.read_input("s", "initial")
            assert initial is not None and initial.item.requirements is not None
            assert normalize_requirements(initial.item.requirements).level == 4
            [first] = [row for row in rows if row.record.kind == "turn_started"]
            assert first.record.payload["tokenizer_binding"]["implementation_id"].startswith("vv-agent/utf8-estimate-v1")
            [row] = [row for row in rows if row.record.kind == "context_compacted"]
            assert row.record.feature_level == 4 and row.record.payload["mode"] == "summary"
            ref = row.record.payload[COUNTING_EVIDENCE]
            assert writer.read_record_content("s", row.seq, ref, slot=COUNTING_EVIDENCE)["observations"]
            prefix = tuple(entry.record.encode() for entry in rows)
            context = writer.messages("s")
            assert any(message.name == "memory_summary" for message in context)

    monkeypatch.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
    cold_config = RunConfig(
        workspace=workspace,
        model_provider=ScriptedModelProvider.new("deepseek", "deepseek-chat", [LLMResponse("second")]),
        session_memory_enabled=False,
    )
    with (
        open_host() as cold_store,
        closing(LocalKeyProvider(key, state_path=key_state)) as provider,
    ):
        cold_store.configure_input_admission(signer)
        with closing(SessionDriver(store=cold_store, tenant_id=tenant, worker_level=4, content_key_provider=provider)) as cold:
            assert cold.messages("s") == context
            assert cold.read_record_content("s", row.seq, ref, slot=COUNTING_EVIDENCE)["observations"]
            assert cold.start("s", agent, cold_config, "again", input_id="next").result(timeout=45).final_output == "second"
            rows = cold.store.read("s").records
            assert tuple(entry.record.encode() for entry in rows[: len(prefix)]) == prefix
            follow_up = cold.store.read_input("s", "next")
            assert follow_up is not None and follow_up.item.requirements is not None
            assert normalize_requirements(follow_up.item.requirements).level == 2
            assert not any(tag.startswith("tokenizer:") for tag in cold_store.worker_supports.capabilities)
            [second] = [entry for entry in rows[len(prefix) :] if entry.record.kind == "turn_started"]
            assert second.record.payload["tokenizer_binding"] is None
            assert cold_store.for_tenant(tenant).verify_ledger("s")


def test_host_gateway_queues_ordinary_follow_up_during_bound_turn(managed_store, tmp_path):
    open_host, tenant = managed_store
    signer = Ed25519LedgerSigner("host-counting", Ed25519PrivateKey.generate())
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    started, finish_first = Event(), Event()
    answers = iter(("first", "second"))

    def complete(_request):
        answer = next(answers)
        if answer == "first":
            started.set()
            if not finish_first.wait(45):
                raise TimeoutError("the first model request was not released")
        return LLMResponse(answer)

    config = RunConfig(
        workspace=tmp_path,
        model_provider=ScriptedModelProvider.from_callback("deepseek", "deepseek-chat", complete),
        session_memory_enabled=False,
    )
    with open_host() as store, closing(LocalKeyProvider(bytes(range(32)), state_path=tmp_path / "keys.sqlite")) as provider:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, tenant_id=tenant, worker_level=4, content_key_provider=provider)) as writer:
            writer.create("s", str(tmp_path))
            first = writer.start("s", agent, config, "go", input_id="initial")
            try:
                assert started.wait(45)
                with open_host() as gateway_store:
                    gateway_store.configure_input_admission(signer)
                    with closing(
                        SessionDriver(store=gateway_store, tenant_id=tenant, worker_level=4, content_key_provider=provider)
                    ) as gateway:
                        assert not any(cap.startswith("tokenizer:") for cap in gateway_store.worker_supports.capabilities)
                        gateway.push("s", InboxItem("next", "follow_up", {"content": "continue"}))
                        submitted = gateway.store.read_input("s", "next")
                        assert submitted is not None and submitted.item.requirements is not None
                        pending = normalize_requirements(submitted.item.requirements)
                        assert pending.level == 2 and pending.handler_version == "1"
                        assert not any(cap.startswith("tokenizer:") for cap in pending.capabilities)
                        state, _, _ = gateway.store.read_state("s")
                        assert state.active_turn_id == "s/turn/initial"
                        assert state.turns[state.active_turn_id].start.payload["requirements"]["level"] == 4
            finally:
                finish_first.set()

            assert first.result(timeout=45).final_output == "first"
            next_turn = "s/turn/next"

            def follow_up_ended():
                state, _, _ = writer.store.read_state("s")
                return next_turn in state.turns and state.turns[next_turn].ended

            _wait_for(follow_up_ended, timeout=45)
            assert project_result(writer.store, "s", next_turn).final_output == "second"
            rows = writer.store.read("s").records
            initial, follow_up = (row.record for row in rows if row.record.kind == "turn_started")
            assert initial.payload["tokenizer_binding"] is not None
            assert follow_up.payload["requirements"]["level"] == 2 and follow_up.payload["tokenizer_binding"] is None


@pytest.mark.parametrize(
    ("write_level", "tokenizer_available", "opt_in"),
    [
        pytest.param(2, True, True, id="lower-write-ceiling"),
        pytest.param(4, False, True, id="missing-tokenizer"),
        pytest.param(4, True, False, id="default-worker"),
    ],
)
def test_host_keeps_legacy_admission_without_all_prerequisites(
    store, write_level, tokenizer_available, opt_in, tmp_path, monkeypatch
):
    store.configure_input_admission(Ed25519LedgerSigner("host-counting", Ed25519PrivateKey.generate()))
    with store.atomic():
        store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (write_level,))
    if not tokenizer_available:
        monkeypatch.setattr(surfaces, "_draft_message_counting_binding", unavailable_binding)
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    config = RunConfig(
        workspace=tmp_path,
        model_provider=ScriptedModelProvider.new("deepseek", "deepseek-chat", [LLMResponse("ordinary")]),
        session_memory_enabled=False,
    )
    with closing(LocalKeyProvider(bytes(range(32)), state_path=tmp_path / "keys.sqlite")) as provider:
        driver = (
            SessionDriver(store=store, content_key_provider=provider, worker_level=4)
            if opt_in
            else SessionDriver(store=store, content_key_provider=provider)
        )
        with closing(driver):
            driver.create("s", str(tmp_path))
            assert driver.start("s", agent, config, "go", input_id="initial").result(timeout=15).final_output == "ordinary"
            submitted = driver.store.read_input("s", "initial")
            assert submitted is not None and submitted.item.requirements is None
            [started] = [entry.record for entry in driver.store.read("s").records if entry.record.kind == "turn_started"]
            assert started.payload["tokenizer_binding"] is None
            assert store.max_feature_level == write_level
            assert any(tag.startswith("tokenizer:") for tag in store.worker_supports.capabilities) == (
                opt_in and tokenizer_available
            )
