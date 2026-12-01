"""Draft retained counting through the managed host entry point."""

from contextlib import closing

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from test_s1_postgres_rls import TENANT_A, _dsn
from test_s1_postgres_rls import disposable_pg as disposable_pg
from test_s1_postgres_rls import rls_database as rls_database
from test_s1_postgres_rls_matrix import _provision_with_settings_lock

from vv_agent import Agent, RunConfig, _token_counting
from vv_agent.kernel._content_publication import COUNTING_EVIDENCE
from vv_agent.kernel._requirements import normalize_requirements
from vv_agent.kernel._store import DEFAULT_TENANT_ID
from vv_agent.model import ScriptedModelProvider
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse

from .conftest import open_store
from .test_compaction import SUMMARY, history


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

        def open_worker():
            return PostgresStore.worker_standalone(_dsn(database, database.worker_role, database.worker_password))

        return open_worker, TENANT_A

    path = tmp_path / "sessions.sqlite"
    with open_store(path, allow_unsigned=False) as store:
        store.install_schema()
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")

    def open_sqlite():
        return open_store(path, allow_unsigned=False)

    return open_sqlite, DEFAULT_TENANT_ID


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

    config = RunConfig(
        workspace=workspace,
        model_provider=ScriptedModelProvider.from_callback("deepseek", "deepseek-chat", complete),
        session_memory_enabled=False,
        metadata={"memory_keep_recent_messages": 1},
    )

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
            assert first.record.payload["tokenizer_binding"]["implementation_id"].startswith("deepseek-tokenizer/0.3.0/")
            [row] = [row for row in rows if row.record.kind == "context_compacted"]
            assert row.record.feature_level == 4 and row.record.payload["mode"] == "summary"
            ref = row.record.payload[COUNTING_EVIDENCE]
            assert writer.read_record_content("s", row.seq, ref, slot=COUNTING_EVIDENCE)["observations"]
            prefix = tuple(entry.record.encode() for entry in rows)
            context = writer.messages("s")
            assert any(message.name == "memory_summary" for message in context)

    monkeypatch.setattr(_token_counting, "_replayable_deepseek_tokenizer", lambda: None)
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


@pytest.mark.parametrize(("write_level", "tokenizer_available"), [(2, True), (4, False)])
def test_host_keeps_legacy_admission_without_both_prerequisites(store, write_level, tokenizer_available, tmp_path, monkeypatch):
    store.configure_input_admission(Ed25519LedgerSigner("host-counting", Ed25519PrivateKey.generate()))
    with store.atomic():
        store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (write_level,))
    if not tokenizer_available:
        monkeypatch.setattr(_token_counting, "_replayable_deepseek_tokenizer", lambda: None)
    agent = Agent("host", "Be precise.", model="deepseek-chat")
    config = RunConfig(
        workspace=tmp_path,
        model_provider=ScriptedModelProvider.new("deepseek", "deepseek-chat", [LLMResponse("ordinary")]),
        session_memory_enabled=False,
    )
    with (
        closing(LocalKeyProvider(bytes(range(32)), state_path=tmp_path / "keys.sqlite")) as provider,
        closing(SessionDriver(store=store, worker_level=4, content_key_provider=provider)) as driver,
    ):
        driver.create("s", str(tmp_path))
        assert driver.start("s", agent, config, "go", input_id="initial").result(timeout=15).final_output == "ordinary"
        submitted = driver.store.read_input("s", "initial")
        assert submitted is not None and submitted.item.requirements is None
        [started] = [entry.record for entry in driver.store.read("s").records if entry.record.kind == "turn_started"]
        assert started.payload["tokenizer_binding"] is None
        assert store.max_feature_level == write_level
        assert any(tag.startswith("tokenizer:") for tag in store.worker_supports.capabilities) == tokenizer_available
