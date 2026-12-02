"""End-to-end S1 session forget and purge lifecycle tests."""

from __future__ import annotations

from base64 import b64decode, b64encode
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from os import _exit
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from support.s1_fixture_values import create_fixture_session, fixture_content_reader, push_fixture_input, wrap_fixture_store

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.app_server.protocol.errors import AppServerErrorCode
from vv_agent.kernel._boundary_hydration import SessionHydration
from vv_agent.kernel._content import (
    INPUT_CONTENT,
    Classification,
    ContentCleanupUnavailable,
    ContentLabels,
    ContentRef,
    ContentSessionWriter,
    ContentUnavailable,
    KeyDestroyOutcome,
    KeyDestroyStatus,
    KeyUnavailable,
    Principal,
    TombstoneState,
    WrappedDataKey,
    _tombstone_message,
)
from vv_agent.kernel._postgres import SCHEMA_TABLES as POSTGRES_SCHEMA_TABLES
from vv_agent.kernel._records import InboxItem, SessionSpec
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import LedgerIntegrityError, SessionNotLive, SQLStore
from vv_agent.kernel._sqlite import SCHEMA_TABLES as SQLITE_SCHEMA_TABLES
from vv_agent.kernel._store import Conflict, SessionStore
from vv_agent.memory import MemoryManager
from vv_agent.session._fork_retention import fork_source_fence
from vv_agent.session.content_runtime import SessionContentWriter, durable_content_store
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import (
    PURGE_DELETE_TABLES,
    SESSION_DELETION_TABLES,
    DeletionAuthenticity,
    DeletionSignerUnavailable,
    SessionDeletionStore,
)
from vv_agent.session.kernel import drive
from vv_agent.session.memory import save_projection, session_memory
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.records import digest
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.types import LLMResponse
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import Database, open_store
from .helpers import acquire_fixture_lease
from .helpers import append_fixture_records as _append_fixture_records
from .helpers import record as _record
from .test_app_server_fork import request, send
from .test_children import delivered, fixture_runtime, parent_runtime, start

TENANT = "tenant-a"
MASTER_KEY = b"d" * 32
PURGE_KEY_DESTROYED_EXIT = 73


@pytest.fixture
def key_provider(tmp_path: Path) -> Iterator[LocalKeyProvider]:
    provider = LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "content-keys.sqlite3")
    try:
        yield provider
    finally:
        provider.close()


class Signer:
    def __init__(self, key: Ed25519PrivateKey | None = None) -> None:
        self.key = Ed25519PrivateKey.generate() if key is None else key
        self.key_id = "ledger-signing-key"

    def bind_key(self):
        signer = self

        class Bound:
            key_id = signer.key_id

            @staticmethod
            def sign(message: bytes) -> bytes:
                return signer.key.sign(message)

        return Bound()

    def verify(self, key_id: str, message: bytes, signature: bytes) -> bool:
        if key_id != self.key_id:
            return False
        try:
            self.key.public_key().verify(signature, message)
        except InvalidSignature:
            return False
        return True


def _principal(
    store: SQLStore,
    session_id: str,
    tenant_id: str = TENANT,
    subject_id: str = "service/deleter",
) -> Principal:
    with store.for_tenant(TENANT).atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=session_id)
        attributes = writer.put_json({"role": subject_id})
    return Principal(tenant_id, subject_id, "service", attributes)


@contextmanager
def _sqlite(
    path: Path,
    provider: LocalKeyProvider,
    *,
    signed: bool = True,
) -> Iterator[tuple[SQLiteStore, Signer | None]]:
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        signer = Signer() if signed else None
        if signer is not None:
            store.configure_input_admission(signer)
        wrap_fixture_store(store, provider)
        yield store, signer


def _fixture_store(store: SQLStore, provider: LocalKeyProvider) -> SessionStore:
    return wrap_fixture_store(store.for_tenant(TENANT), provider)


def _create_session(
    store: SQLStore,
    provider: LocalKeyProvider,
    session_id: str,
    *,
    parent: str | None = None,
) -> None:
    wrapped = _fixture_store(store, provider)
    if parent is None:
        create_fixture_session(wrapped, session_id, subject_id=f"fixture/{session_id}")
        return
    with wrapped.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=session_id)

        def spec(content: ContentSessionWriter) -> SessionSpec:
            actor, _ = content.service_principal(f"fixture/{session_id}")
            return SessionSpec(
                session_id,
                actor,
                content.put_json(f"/tmp/{session_id}").to_dict(),
                parent_session_id=parent,
                parent_operation_id=f"op/{session_id}",
                attributes=content.put_json({"seed": {"messages": [], "shared_state": {}}}).to_dict(),
            )

        writer.create_session(spec, consumers=())


def _publish_content(
    store: SQLiteStore | PostgresStore,
    provider: LocalKeyProvider,
    session_id: str,
) -> tuple[SQLiteContentStore | PostgresContentStore, ContentRef]:
    adapter = PostgresContentStore(store, provider) if isinstance(store, PostgresStore) else SQLiteContentStore(store, provider)
    with store.for_tenant(TENANT).atomic() as tx:
        ref = adapter.put(
            TENANT,
            session_id,
            f"secret:{session_id}".encode(),
            ContentLabels(classification=Classification.CONFIDENTIAL),
        )
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=session_id)
        writer.link_record(1, ref, "session.attributes.seed.messages[0]")
    return adapter, ref


def _pending_input(store: SQLStore, provider: LocalKeyProvider, session_id: str) -> None:
    push_fixture_input(
        _fixture_store(store, provider),
        session_id,
        InboxItem("pending-input", "control", {"action": "suspend"}),
    )


def _append_unknown_effect(store: SQLiteStore, provider: LocalKeyProvider, session_id: str) -> None:
    turn_id = f"{session_id}/turn"
    operation_id = f"{session_id}/operation"
    records = (
        _record("turn_started", sid=session_id, tid=turn_id),
        _record("op_planned", sid=session_id, tid=turn_id, oid=operation_id),
        _record("op_started", sid=session_id, tid=turn_id, oid=operation_id),
        _record("op_unknown", sid=session_id, tid=turn_id, oid=operation_id),
    )
    _append_fixture_records(_fixture_store(store, provider), session_id, records, commit_id="unknown-effect")


def _count(store: SQLStore, table: str, session_id: str) -> int:
    return store._one(
        f"SELECT COUNT(*) FROM {table} WHERE tenant_id=%s AND session_id=%s",
        (TENANT, session_id),
    )[0]


def _tombstone(store: SQLStore, session_id: str):
    return store._scoped(TENANT)._tombstone(session_id)


@pytest.fixture
def retention_store(database, key_provider):
    with open_store(database, allow_unsigned=False) as store:
        store.install_schema()
        store.configure_input_admission(Signer())
        wrap_fixture_store(store, key_provider)
        yield wrap_fixture_store(store.for_tenant(TENANT), key_provider)


def _age_retention_sessions(store):
    for table, column in (("sk_session", "created_ms"), ("sk_commit", "created_ms"), ("sk_inbox", "received_ms")):
        store._rows(f"UPDATE {table} SET {column}=1 WHERE tenant_id=%s", (TENANT,))


@pytest.mark.persistent_store
def test_retention_pages_keep_activity_references_and_tenant_boundary(retention_store, key_provider):
    store = retention_store
    for sid in (
        "01-expired",
        "02-unacked",
        "03-pending",
        "04-parent",
        "05-fork",
        "06-unknown",
        "07-active",
        "08-leased",
        "09-parked",
        "10-pinned",
    ):
        create_fixture_session(
            store,
            sid,
            attributes={"app_server": {}} if sid == "05-fork" else None,
            consumers=("events",) if sid in {"01-expired", "02-unacked", "05-fork"} else (),
            subject_id="retention-service",
        )
    create_fixture_session(
        store, "child", parent_session_id="04-parent", parent_operation_id="child-op", consumers=("child_delivery",)
    )
    push_fixture_input(store, "03-pending", InboxItem("wait", "control", {"action": "suspend"}))
    _append_fixture_records(
        store,
        "01-expired",
        tuple(_record(kind, sid="01-expired") for kind in ("turn_started", "turn_ended")),
        commit_id="finished-turn",
    )
    with store.atomic() as tx:
        batch = tx.consumer_batch("01-expired", "events")
        assert batch is not None
        tx.ack(batch)
    _append_fixture_records(
        store,
        "06-unknown",
        (
            *(_record(kind, sid="06-unknown") for kind in ("turn_started", "op_planned", "op_started", "op_unknown")),
            _record("turn_ended", sid="06-unknown", status="aborted", unconfirmed_operations=["o"]),
        ),
        commit_id="unresolved-effect",
    )
    _append_fixture_records(store, "07-active", (_record("turn_started", sid="07-active"),), commit_id="start-turn")
    assert store.acquire("08-leased", owner="retention-race", ttl_ms=60_000) is not None
    _append_fixture_records(
        store,
        "09-parked",
        (
            *(_record(kind, sid="09-parked") for kind in ("turn_started", "op_planned", "op_started")),
            _record("op_unknown", sid="09-parked", retry="manual", retry_at_ms=None),
        ),
        commit_id="parked-for-reconciliation",
    )
    _age_retention_sessions(store)
    with store.atomic() as tx:
        SessionContentWriter.bind(tx, tenant_id=TENANT, session_id="10-pinned").put_json({"stage": "in-progress"})
    create_fixture_session(store, "11-recent", consumers=())
    other_store = wrap_fixture_store(store.for_tenant("tenant-b"), key_provider)
    create_fixture_session(other_store, "01-expired", consumers=())
    other_store._rows("UPDATE sk_session SET created_ms=1 WHERE tenant_id=%s", ("tenant-b",))
    actor = Principal.from_dict(store.read("01-expired", limit=1).records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, durable_content_store(store))
    sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True, limit=2)
    receipts, after = sweep()
    assert after == "02-unacked"
    assert [(r.session_ids, r.authenticity) for r in receipts] == [(("01-expired",), DeletionAuthenticity.SIGNED)]
    while after is not None:
        receipts, after = sweep(after=after)
        assert receipts == ()
    tombstone = deletion.read_skeleton(TENANT, "01-expired").tombstone
    assert tombstone is not None and tombstone.actor == actor and tombstone.state == TombstoneState.COMPLETE
    assert store._rows("SELECT session_id FROM sk_session WHERE tenant_id=%s AND deletion_state='forgotten'", (TENANT,)) == [
        ("01-expired",)
    ]
    assert other_store.read("01-expired").records


@pytest.mark.persistent_store
@pytest.mark.parametrize("parent_still_parked", [False, True])
def test_retention_forgets_a_delivered_subtree_without_destroying_protected_members(
    retention_store, database, monkeypatch, parent_still_parked
):
    store = retention_store
    parent, child = "00-parent", "child"
    start(store, parent)
    runtime = replace(parent_runtime(store, database, sid=parent), heartbeat_store=store.heartbeat_store)
    drive(store, parent, runtime=runtime)
    child_runtime = replace(
        fixture_runtime(store, database, child, [LLMResponse("child done")]), heartbeat_store=store.heartbeat_store
    )
    drive(store, child, runtime=child_runtime)
    actor = Principal.from_dict(store.read(parent, limit=1).records[0].record._payload["principal"])
    deletion = SessionDeletionStore(store, durable_content_store(store))
    now = SQLStore._now

    def sweep(authorize=lambda *_: True):
        with monkeypatch.context() as patch:
            patch.setattr(SQLStore, "_now", lambda scoped: now(scoped) + 172_800_000)
            return deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=authorize)

    def finish_parent():
        drive(store, parent, runtime=runtime)
        assert store.read_state(parent)[0].phase == "idle" and not runtime.llm.steps
        with store.atomic() as tx:
            batch = tx.consumer_batch(parent, "events")
            assert batch is not None
            tx.ack(batch)

    assert sweep() == ((), None)
    assert store._tombstone(child) is None
    assert delivered(store)
    if not parent_still_parked:
        finish_parent()
    else:
        parent_lease = store.acquire(parent, owner="applying-child-result", ttl_ms=60_000)
        assert parent_lease is not None
        try:
            assert store._one(
                f"SELECT lease_until_ms>({store.clock_sql}) FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                (TENANT, parent),
            ) == (True,)
            assert sweep() == ((), None)
            assert store._tombstone(child) is None
        finally:
            assert store.release(parent_lease)
    assert sweep(lambda _, sid, __: sid != child) == ((), None)
    with fork_source_fence(store, child) as fence:
        assert fence is not None
        assert sweep() == ((), None)
        assert store._tombstone(parent) is None and store._tombstone(child) is None

    receipts, after = sweep()
    erased = (child,) if parent_still_parked else (child, parent)
    assert after is None and [receipt.session_ids for receipt in receipts] == [erased]
    for sid in erased:
        tombstone = deletion.read_skeleton(TENANT, sid).tombstone
        assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
        assert _count(store, "sk_session_key", sid) == 0
        assert _count(store, "sk_content", sid) == 0
    if parent_still_parked:
        assert store._tombstone(parent) is None
        finish_parent()
        child_tombstone = store._tombstone(child)
        receipts, after = sweep()
        assert after is None and [receipt.session_ids for receipt in receipts] == [(child, parent)]
        assert store._tombstone(child) == child_tombstone
    assert sweep() == ((), None)


@pytest.mark.persistent_store
def test_retention_reclaims_an_expired_lease_left_after_turn_commit(retention_store, monkeypatch):
    store = retention_store
    sid = "finished"
    create_fixture_session(store, sid, consumers=(), subject_id="retention-service")
    actor = Principal.from_dict(store.read(sid, limit=1).records[0].record.payload["principal"])
    with monkeypatch.context() as patch:
        patch.setattr(type(store), "release", lambda *_: False)
        _append_fixture_records(store, sid, tuple(_record(kind, sid=sid) for kind in ("turn_started", "turn_ended")))
    _age_retention_sessions(store)
    assert store._one(
        "SELECT phase,lease_owner,next_drive_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s", (TENANT, sid)
    ) == ("idle", "s1-fixture-append", None)
    deletion = SessionDeletionStore(store, durable_content_store(store))
    sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
    assert sweep() == ((), None)
    store._rows("UPDATE sk_session SET lease_until_ms=%s WHERE tenant_id=%s AND session_id=%s", (store._now() - 1, TENANT, sid))
    receipts, after = sweep()
    assert after is None and [receipt.session_ids for receipt in receipts] == [(sid,)]
    tombstone = deletion.read_skeleton(TENANT, sid).tombstone
    assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE


@pytest.mark.postgres
def test_retention_refuses_a_postgres_snapshot_that_can_hide_new_descendants(retention_store):
    store = retention_store
    create_fixture_session(store, "parent", consumers=())
    actor = Principal.from_dict(store.read("parent", limit=1).records[0].record._payload["principal"])
    _age_retention_sessions(store)
    deletion = SessionDeletionStore(store, durable_content_store(store))
    store._rows("SET default_transaction_isolation = 'repeatable read'")
    try:
        with pytest.raises(ContentCleanupUnavailable, match="requires READ COMMITTED"):
            deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
    finally:
        store._rows("RESET default_transaction_isolation")
    assert store._tombstone("parent") is None


@pytest.mark.persistent_store
def test_retention_page_skips_above_reader_level_without_advancing_consumer(retention_store):
    store = retention_store
    store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    bootstrap = SessionRequirements.normalized(level=2, handler_version="1", capabilities=())

    def level_two(content: ContentSessionWriter) -> SessionSpec:
        principal, _ = content.service_principal("retention-fixture")
        return SessionSpec(
            content.session_id,
            principal,
            content.put_json("/fixture").to_dict(),
            attributes={"seed": {"messages": [], "shared_state": {}}},
            feature_level=2,
            bootstrap=bootstrap,
        )

    for session_id, consumers in (("01-level-two", ()), ("03-unacked", ("events",))):
        with store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=session_id)
            writer.create_session(level_two, consumers=consumers)

    create_fixture_session(store, "02-level-one", consumers=())
    _age_retention_sessions(store)
    create_fixture_session(store, "retention-authority", consumers=(), subject_id="retention-service")
    actor = Principal.from_dict(store.read("retention-authority").records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, durable_content_store(store))
    sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True, limit=3)

    store.configure_reader(level=1)
    receipts, after = sweep()
    assert [receipt.session_id for receipt in receipts] == ["02-level-one"]
    assert after == "03-unacked"
    assert sweep(after=after) == ((), None)
    assert store._rows("SELECT session_id FROM sk_session WHERE tenant_id=%s AND deletion_state='forgotten'", (TENANT,)) == [
        ("02-level-one",)
    ]

    store.configure_reader(level=2)
    receipts, after = sweep()
    assert [receipt.session_id for receipt in receipts] == ["01-level-two"]
    assert after is None
    assert store._rows(
        "SELECT c.last_seq,s.deletion_state FROM sk_consumer c JOIN sk_session s "
        "ON (c.tenant_id,c.session_id)=(s.tenant_id,s.session_id) WHERE c.tenant_id=%s AND c.session_id='03-unacked'",
        (TENANT,),
    ) == [(0, "live")]


class _ForkInterrupted(BaseException):
    pass


@pytest.mark.persistent_store
@pytest.mark.parametrize("outcome", ["published", "cancelled", "pinned-connection-lost"])
def test_retention_coordinates_with_an_app_server_fork(retention_store, database, key_provider, tmp_path, monkeypatch, outcome):
    if outcome == "pinned-connection-lost" and not isinstance(database, str):
        pytest.skip("only a PostgreSQL fence has a separately terminable server connection")
    store = retention_store
    source_backend = LocalWorkspaceBackend(tmp_path / "source")
    target_backend = LocalWorkspaceBackend(tmp_path / "target")
    artifact_path = ".vv-agent/artifacts/expired-source/retained.txt"
    artifact_bytes = b"retained fork evidence"
    source_backend.write_text_exclusive(artifact_path, artifact_bytes.decode())
    host = DefaultAppServerHost(
        agent=Agent("fixture", "Be precise."),
        run_config=RunConfig(
            model_provider=ScriptedModelProvider.from_steps("test", "m", []),
            workspace_backend=source_backend,
        ),
    )
    source = "expired-source"
    params = {"threadId": source, "forkId": "copy"}
    destination = "fork/" + digest([source, "copy"])
    server = AppServer(
        store=store,
        host=host,
        content_key_provider=key_provider,
        transport=ChannelTransport(connection_id="test", outbound_capacity=1000),
    )
    read_started = Event()
    release_read = Event()
    preparation_started = Event()
    release_preparation = Event()
    try:
        send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
        assert send(server, "create", "thread/start", {"inputId": source})["threadId"] == source
        actor = Principal.from_dict(store.read(source, limit=1).records[0].record.payload["principal"])
        _age_retention_sessions(store)
        with open_store(database, allow_unsigned=False) as independent:
            independent.configure_input_admission(store._input_admission_policy()[2])
            sweeper = wrap_fixture_store(independent.for_tenant(TENANT), key_provider)
            deletion = SessionDeletionStore(sweeper, durable_content_store(sweeper))
            sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
            assert sweep() == ((), None)  # A normal App Server root with unacknowledged consumers is retained.
            with sweeper.atomic() as tx:
                for consumer in ("events", "app_server", "traces"):
                    batch = tx.consumer_batch(source, consumer)
                    assert batch is not None
                    tx.ack(batch)

            original = server.kernel.store.read

            def pause_before_first_source_read(session_id, *args, **kwargs):
                if session_id == source and not read_started.is_set():
                    read_started.set()
                    assert release_read.wait(10)
                return original(session_id, *args, **kwargs)

            build_run_config = host.build_run_config

            def pause_artifact_setup(req):
                config = build_run_config(req)
                if req.thread_id != destination:
                    return config
                preparation_started.set()
                assert release_preparation.wait(10)
                if outcome == "cancelled":
                    raise _ForkInterrupted()
                return replace(config, workspace_backend=target_backend)

            evidence = {"path": artifact_path, "size_bytes": len(artifact_bytes), "sha256": sha256(artifact_bytes).hexdigest()}
            monkeypatch.setattr(server.kernel.store, "read", pause_before_first_source_read)
            monkeypatch.setattr(host, "build_run_config", pause_artifact_setup)
            monkeypatch.setattr(MemoryManager, "compaction_evidence", lambda *_: {"artifacts": [{"artifact_ref": evidence}]})
            with ThreadPoolExecutor(max_workers=1) as workers:
                fork = workers.submit(server.run_adapter.fork_thread, params)
                try:
                    assert read_started.wait(10)
                    assert sweep() == ((), None)
                    release_read.set()
                    assert preparation_started.wait(10)
                    with sweeper.atomic():
                        lock = " FOR NO KEY UPDATE NOWAIT" if isinstance(database, str) else ""
                        assert sweeper._one(
                            "SELECT lease_owner FROM sk_session WHERE tenant_id=%s AND session_id=%s" + lock,
                            (TENANT, source),
                        ) == (None,)
                    assert sweep() == ((), None)
                    assert sweeper.read(source, limit=1).records
                    if outcome == "pinned-connection-lost":
                        assert sweeper._rows(
                            "SELECT pg_terminate_backend(pid, 5000) FROM pg_catalog.pg_locks "
                            "WHERE locktype='advisory' AND mode='ShareLock' AND granted "
                            "AND database=(SELECT oid FROM pg_catalog.pg_database WHERE datname=current_database())"
                        ) == [(True,)]
                finally:
                    release_read.set()
                    release_preparation.set()
                if outcome == "cancelled":
                    with pytest.raises(_ForkInterrupted):
                        fork.result(10)
                elif outcome == "pinned-connection-lost":
                    with pytest.raises(Conflict, match="fork source fence is no longer held"):
                        fork.result(10)
                else:
                    assert fork.result(10)["threadId"] == destination

            receipts, after = sweep()
            assert after is None and [receipt.session_ids for receipt in receipts] == [(source,)]
            assert (
                request(server, "new-fork", "thread/fork", params | {"forkId": "new"})["error"]["code"]
                == AppServerErrorCode.THREAD_NOT_FOUND
            )
            if outcome == "published":
                assert send(server, "replay", "thread/fork", params)["replayed"] is True
                assert server.run_adapter.read_context(destination)["lineage"]["sourceThreadId"] == source
                assert target_backend.read_bytes(artifact_path) == artifact_bytes
            else:
                assert (
                    sweeper._rows("SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s", (TENANT, destination))
                    == []
                )
    finally:
        release_read.set()
        release_preparation.set()
        server.kernel.close()


def _hold_sqlite_fork_source(path: str, acquired, stopped) -> None:
    with SQLiteStore.standalone(path) as store, fork_source_fence(store.for_tenant(TENANT), "process-source"):
        acquired.set()
        stopped.wait(20)


@pytest.mark.sqlite_file
def test_sqlite_retention_recovers_when_the_preparing_process_exits(retention_store, database):
    store = retention_store
    create_fixture_session(store, "process-source", consumers=())
    actor = Principal.from_dict(store.read("process-source", limit=1).records[0].record.payload["principal"])
    _age_retention_sessions(store)
    deletion = SessionDeletionStore(store, durable_content_store(store))
    sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
    spawn = get_context("spawn")
    acquired = spawn.Event()
    stopped = spawn.Event()
    child = spawn.Process(target=_hold_sqlite_fork_source, args=(str(database), acquired, stopped))
    child.start()
    try:
        assert acquired.wait(10)
        assert sweep() == ((), None)
    finally:
        child.terminate()
        child.join(10)
        if child.is_alive():
            child.kill()
            child.join(10)
    assert not child.is_alive()
    receipts, after = sweep()
    assert after is None and [receipt.session_ids for receipt in receipts] == [("process-source",)]


@pytest.mark.persistent_store
def test_retention_rechecks_late_input_and_retries_the_committed_signed_fence(
    retention_store, database, key_provider, monkeypatch
):
    store = retention_store
    for sid in ("late", "retry"):
        create_fixture_session(store, sid, consumers=())
    _age_retention_sessions(store)
    actor = Principal.from_dict(store.read("retry").records[0].record.payload["principal"])
    content = durable_content_store(store)
    deletion = SessionDeletionStore(store, content)

    def authorize(actor, session_id, action):
        if session_id == "late":
            with open_store(database, allow_unsigned=False) as connection:
                connection.configure_input_admission(store._input_admission_policy()[2])
                writer = wrap_fixture_store(connection.for_tenant(TENANT), key_provider)
                push_fixture_input(writer, "late", InboxItem("late", "control", {"action": "suspend"}))
        return True

    destroy = key_provider.destroy

    def unavailable(*_):
        return KeyDestroyOutcome(False, KeyDestroyStatus.KEY_UNAVAILABLE, None, reason="provider unavailable")

    monkeypatch.setattr(key_provider, "destroy", unavailable)
    with pytest.raises(KeyUnavailable):
        deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=authorize)
    assert store._rows("SELECT session_id,deletion_state FROM sk_session WHERE tenant_id=%s ORDER BY session_id", (TENANT,)) == [
        ("late", "live"),
        ("retry", "forgetting"),
    ]
    pending = deletion.read_skeleton(TENANT, "retry").tombstone
    assert pending is not None and pending.state == TombstoneState.PENDING
    assert store._rows("SELECT state FROM sk_session_key WHERE tenant_id=%s AND session_id='retry'", (TENANT,)) == [
        ("destroying",)
    ]
    with pytest.raises(ContentUnavailable, match="fenced for deletion"):
        push_fixture_input(store, "retry", InboxItem("too-late", "control", {"action": "suspend"}))
    monkeypatch.setattr(key_provider, "destroy", destroy)
    denied = deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=lambda *_: False)
    assert denied == ((), None)
    other_actor = replace(actor, subject_id="another-retention-service")
    assert deletion.forget_expired_sessions(TENANT, retention_days=1, actor=other_actor, authorize=lambda *_: True) == ((), None)
    receipts, after = deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
    assert after is None and [r.session_id for r in receipts] == ["retry"]
    assert deletion.read_skeleton(TENANT, "retry").tombstone == replace(pending, state=TombstoneState.COMPLETE)


@pytest.mark.persistent_store
def test_retention_serializes_lease_acquisition_with_the_deletion_fence(retention_store, database, monkeypatch):
    store = retention_store
    create_fixture_session(store, "race", consumers=())
    _age_retention_sessions(store)
    actor = Principal.from_dict(store.read("race").records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, durable_content_store(store))
    eligible = SessionDeletionStore._retention_eligible
    verified, contender_ready, allow_fence = Event(), Event(), Event()

    def pause_after_verification(scoped, session_id, cutoff):
        assert eligible(scoped, session_id, cutoff)
        verified.set()
        assert allow_fence.wait(10)
        return True

    def acquire_contended_lease():
        with open_store(database, allow_unsigned=False) as connection:
            connection.configure_input_admission(store._input_admission_policy()[2])
            contender_ready.set()
            return connection.for_tenant(TENANT).acquire("race", owner="contender", ttl_ms=60_000)

    monkeypatch.setattr(SessionDeletionStore, "_retention_eligible", staticmethod(pause_after_verification))
    with ThreadPoolExecutor(max_workers=2) as workers:
        retention = workers.submit(
            deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True
        )
        try:
            assert verified.wait(10)
            contender = workers.submit(acquire_contended_lease)
            assert contender_ready.wait(10)
            with pytest.raises(TimeoutError):
                contender.result(0.1)
        finally:
            allow_fence.set()
        with pytest.raises(SessionNotLive):
            contender.result(10)
        receipts, after = retention.result(10)
    assert after is None and [receipt.session_id for receipt in receipts] == ["race"]


@pytest.mark.postgres
def test_retention_skips_a_postgres_key_held_by_content_publication(retention_store, database, key_provider):
    store = retention_store
    store._rows("SELECT set_config('lock_timeout','1000ms',false)")
    create_fixture_session(store, "publishing", consumers=())
    _age_retention_sessions(store)
    actor = Principal.from_dict(store.read("publishing").records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, durable_content_store(store))
    with open_store(database, allow_unsigned=False) as connection:
        connection.configure_input_admission(store._input_admission_policy()[2])
        writer_store = wrap_fixture_store(connection.for_tenant(TENANT), key_provider)
        with writer_store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id="publishing")
            writer.put_json({"stage": "in-progress"})
            assert deletion.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=lambda *_: True) == (
                (),
                None,
            )
    assert store.read("publishing").records


@pytest.mark.parametrize(
    ("backend", "schema_tables"),
    (("sqlite", SQLITE_SCHEMA_TABLES), ("postgres", POSTGRES_SCHEMA_TABLES)),
)
def test_deletion_inventory_is_closed_over_backend_schema(backend: str, schema_tables: frozenset[str]) -> None:
    # sk_settings is the database singleton (schema major and write level), not tenant session data.
    expected_session_tables = schema_tables - {"sk_settings"}
    assert set(SESSION_DELETION_TABLES) == expected_session_tables
    assert "sk_settings" not in SESSION_DELETION_TABLES
    assert SESSION_DELETION_TABLES[-1] == "sk_tombstone"
    assert set(PURGE_DELETE_TABLES) == expected_session_tables - {"sk_tombstone"}


def test_forget_and_purge_leave_no_session_memory_projection_plaintext(
    tmp_path: Path,
    key_provider: LocalKeyProvider,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = "SESSION_MEMORY_PROJECTION_SECRET"
    workspace = tmp_path / "workspace"
    task = SimpleNamespace(
        metadata={"session_id": "session", "session_memory_storage_dir": ".memory/session"},
        task_id="task",
        use_workspace=True,
        model="scripted",
    )
    memory = session_memory(task, workspace)
    assert memory.storage_path() is None

    receipt = object()
    projection_driver = SimpleNamespace(
        state=SimpleNamespace(
            boundaries={("turn", "session_memory_saved", None): receipt},
            turns={"turn": SimpleNamespace(start=SimpleNamespace(task=task))},
            active_turn_id="turn",
        ),
        runtime=SimpleNamespace(config=SimpleNamespace(workspace=str(workspace))),
        hydrated_definition=lambda _start: SimpleNamespace(task=task),
    )
    monkeypatch.setattr(
        "vv_agent.session.memory.hydrate_boundary_data",
        lambda _driver, _receipt: {"state": {"entries": [{"content": marker}]}},
    )
    save_projection(cast(Any, projection_driver))

    def projection_contains_plaintext() -> bool:
        return any(marker in path.read_text(encoding="utf-8") for path in workspace.rglob("*") if path.is_file())

    assert projection_contains_plaintext() is False
    with _sqlite(tmp_path / "memory-projection.sqlite", key_provider) as (store, signer):
        _create_session(store, key_provider, "session")
        actor = _principal(store, "session")
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, key_provider), signer=signer)
        workspace.mkdir(parents=True, exist_ok=True)
        host_file = workspace / "host-owned.txt"
        host_file.write_text("caller-owned workspace content", encoding="utf-8")

        deletion.forget_session(TENANT, "session", actor=actor)
        assert projection_contains_plaintext() is False
        deletion.purge_session(TENANT, "session", actor=actor)
        assert projection_contains_plaintext() is False
        assert host_file.read_text(encoding="utf-8") == "caller-owned workspace content"


def test_forget_fences_active_and_parked_sessions_and_retries_destroy(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    for phase in ("active", "parked"):
        path = tmp_path / f"forget-{phase}.sqlite"
        with _sqlite(path, key_provider) as (store, signer):
            session_id = f"session-{phase}"
            _create_session(store, key_provider, session_id)
            _pending_input(store, key_provider, session_id)
            adapter, ref = _publish_content(store, key_provider, session_id)
            actor = _principal(store, session_id)
            store._rows(
                "UPDATE sk_session SET phase=%s WHERE tenant_id=%s AND session_id=%s",
                (phase, TENANT, session_id),
            )
            lease = acquire_fixture_lease(
                store.for_tenant(TENANT),
                session_id,
                owner=f"worker-{phase}",
                ttl_ms=60_000,
            )
            assert lease is not None

            original_destroy = key_provider.destroy
            monkeypatch.setattr(
                key_provider,
                "destroy",
                lambda _tenant, _key: KeyDestroyOutcome(
                    False,
                    KeyDestroyStatus.KEY_UNAVAILABLE,
                    None,
                    "provider unavailable",
                ),
            )
            deletion = SessionDeletionStore(store, adapter, signer=signer)
            with pytest.raises(KeyUnavailable):
                deletion.forget_session(TENANT, session_id, actor=actor)

            state, epoch, tombstone_state = store._one(
                "SELECT s.deletion_state,s.lease_epoch,t.state FROM sk_session s "
                "JOIN sk_tombstone t ON t.tenant_id=s.tenant_id AND t.session_id=s.session_id "
                "WHERE s.tenant_id=%s AND s.session_id=%s",
                (TENANT, session_id),
            )
            assert (state, tombstone_state) == ("forgetting", "pending")
            assert epoch > lease.epoch
            assert store._one(
                "SELECT lease_owner FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                (TENANT, session_id),
            ) == (None,)

            with pytest.raises(SessionNotLive):
                store.for_tenant(TENANT).read(session_id)
            with pytest.raises(SessionNotLive):
                store.for_tenant(TENANT).read_input(session_id, "pending-input")
            with pytest.raises(SessionNotLive):
                store.for_tenant(TENANT).acquire(session_id, owner="late-worker", ttl_ms=1000)
            with pytest.raises(SessionNotLive), store.for_tenant(TENANT).atomic() as tx:
                tx.push(
                    session_id,
                    InboxItem("late-input", "control", {"action": "cancel"}, actor=actor.to_dict()),
                )
            with pytest.raises(SessionNotLive), store.for_tenant(TENANT).atomic() as tx:
                tx.create(
                    SessionSpec(
                        f"child-{session_id}",
                        actor.to_dict(),
                        actor.attributes.to_dict(),
                        parent_session_id=session_id,
                        parent_operation_id="op/child",
                        attributes=actor.attributes.to_dict(),
                    ),
                    consumers=(),
                )
            with pytest.raises(ContentUnavailable):
                adapter.get(TENANT, session_id, ref)
            with pytest.raises(ContentUnavailable), store.for_tenant(TENANT).atomic():
                adapter.put(TENANT, session_id, b"late publication", ContentLabels())

            monkeypatch.setattr(key_provider, "destroy", original_destroy)
            receipt = deletion.forget_session(TENANT, session_id, actor=actor)
            assert receipt.authenticity is DeletionAuthenticity.SIGNED
            skeleton = deletion.read_skeleton(TENANT, session_id)
            assert skeleton.records and skeleton.inputs
            assert skeleton.tombstone is not None and skeleton.tombstone.state is TombstoneState.COMPLETE
            assert skeleton.chain_digest == skeleton.tombstone.chain_digest
            assert _count(store, "sk_content", session_id) == 0
            assert _count(store, "sk_content_link", session_id) == 0
            assert _count(store, "sk_session_key", session_id) == 0
            assert _count(store, "sk_record", session_id) == 1
            with pytest.raises(ContentUnavailable):
                adapter.get(TENANT, session_id, ref)


@pytest.mark.persistent_store
@pytest.mark.parametrize("operation", ["forget", "purge"])
def test_same_connection_deletion_evicts_only_its_reference_caches(database, key_provider, monkeypatch, operation):
    with open_store(database, allow_unsigned=False) as store:
        store.install_schema()
        signer = Signer()
        store.configure_input_admission(signer)
        wrapped = wrap_fixture_store(store, key_provider)
        tenant_id = store.tenant_id
        sibling_view = store._scoped(tenant_id)
        assert sibling_view.connection is store.connection
        marker = "private inbox fixture " * 4096
        refs = {}
        for session_id in ("keep", "target"):
            create_fixture_session(wrapped, session_id)
            push_fixture_input(wrapped, session_id, InboxItem("pending", "user", {"content": marker}))
            store.read_state(session_id)
            pending = store.read_input(session_id, "pending")
            assert pending is not None
            ref = refs[session_id] = ContentRef.from_dict(pending.item.payload["content"])
            assert marker.encode() not in store._stored_input_body_cache[(tenant_id, session_id, 1)]
            reader = fixture_content_reader(wrapped, session_id)
            with reader._read_frame(input_ids=("pending",)) as framed:
                hydration = SessionHydration(framed, tenant_id=tenant_id, session_id=session_id)
                assert hydration.read("input:pending", INPUT_CONTENT, ref) == marker
        sibling_view.read_state("target")
        sibling_view.read_state("keep")
        _, records, _ = store.read_state("target")
        actor = Principal.from_dict(records[0].record._payload["principal"])
        deletion = SessionDeletionStore(store, durable_content_store(wrapped), signer=signer)
        begin = sibling_view.begin_forget if operation == "forget" else sibling_view.begin_purge

        with pytest.raises(RuntimeError, match="rollback fence"), sibling_view.atomic():
            begin("target", actor, bound_signer=signer.bind_key(), verifier=signer, allow_unsigned=False)
            raise RuntimeError("rollback fence")
        assert store.read_state("target")[1] == records
        assert sibling_view.read_state("target")[1] == records
        keep_prefix = store._cached_prefix("keep")
        assert keep_prefix is not None

        delete = deletion.forget_session if operation == "forget" else deletion.purge_session
        with monkeypatch.context() as pending_key:
            pending_key.setattr(
                key_provider,
                "destroy",
                lambda _tenant, _key: KeyDestroyOutcome(False, KeyDestroyStatus.KEY_UNAVAILABLE, None, "unavailable"),
            )
            with pytest.raises(KeyUnavailable):
                delete(tenant_id, "target", actor=actor)
        for instance in (store, sibling_view):
            assert instance._cached_prefix("target") is None
            assert (tenant_id, "target", 1) not in instance._stored_input_body_cache
            assert (tenant_id, "target", 1) not in instance._stored_input_digest_cache
            assert all(key[:2] != (tenant_id, "target") for key in instance._commit_parse_cache)
        assert store._cached_prefix("keep") is keep_prefix
        assert (tenant_id, "keep", 1) in sibling_view._stored_input_body_cache
        assert all(key[:2] != (tenant_id, "target") for key in store._input_item_parse_cache)
        assert (tenant_id, "keep", refs["keep"].mac) in store._canonical_json_macs
        assert (tenant_id, "target", refs["target"].mac) not in store._canonical_json_macs

        receipt = delete(tenant_id, "target", actor=actor)
        assert delete(tenant_id, "target", actor=actor) == receipt
        if operation == "forget":
            skeleton = deletion.read_skeleton(tenant_id, "target")
            assert skeleton.inputs[0].item.payload["content"] == refs["target"].to_dict()
        assert all(key[:2] != (tenant_id, "target") for key in store._input_item_parse_cache)
        assert any(key[:2] == (tenant_id, "keep") for key in store._input_item_parse_cache)


def test_forget_crash_after_content_erase_resumes_pending_tombstone(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "forget-crash.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "session")
        adapter, _ref_value = _publish_content(store, key_provider, "session")
        actor = _principal(store, "session")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        original_complete = SQLStore.complete_forget

        def crash(_store: SQLStore, _session_id: str) -> None:
            raise RuntimeError("crash before tombstone completion")

        monkeypatch.setattr(SQLStore, "complete_forget", crash)
        with pytest.raises(RuntimeError, match="crash"):
            deletion.forget_session(TENANT, "session", actor=actor)
        assert store._one(
            "SELECT s.deletion_state,t.state FROM sk_session s JOIN sk_tombstone t "
            "ON t.tenant_id=s.tenant_id AND t.session_id=s.session_id WHERE s.session_id='session'"
        ) == ("forgetting", "pending")
        assert _count(store, "sk_content", "session") == 0
        assert _count(store, "sk_session_key", "session") == 0

        monkeypatch.setattr(SQLStore, "complete_forget", original_complete)
        deletion.forget_session(TENANT, "session", actor=actor)
        deletion.forget_session(TENANT, "session", actor=actor)
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='session'") == ("forgotten",)
        assert store._one("SELECT state FROM sk_tombstone WHERE session_id='session'") == ("complete",)


def _exit_after_purge_key_destroy(database: Database, key_state: Path, signing_key: bytes, actor: Principal) -> None:
    class ExitAfterDestroy(LocalKeyProvider):
        def destroy(self, tenant_id: str, key_id: str) -> KeyDestroyOutcome:
            outcome = super().destroy(tenant_id, key_id)
            assert outcome.status is KeyDestroyStatus.DESTROYED
            # Exit before the SQL caller receives the committed destroy result.
            _exit(PURGE_KEY_DESTROYED_EXIT)

    with (
        open_store(database, allow_unsigned=False) as store,
        closing(ExitAfterDestroy(MASTER_KEY, state_path=key_state)) as provider,
    ):
        signer = Signer(Ed25519PrivateKey.from_private_bytes(signing_key))
        store.configure_input_admission(signer)
        adapter = durable_content_store(store, key_provider=provider)
        SessionDeletionStore(store, adapter).purge_session(TENANT, "session", actor=actor)


@pytest.mark.persistent_store
def test_purge_recovers_after_process_exits_with_key_destroyed(database: Database, tmp_path: Path) -> None:
    key_state = tmp_path / "content-keys.sqlite3"
    signer = Signer()
    with (
        open_store(database, allow_unsigned=False) as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as provider,
    ):
        store.install_schema()
        store.configure_input_admission(signer)
        _create_session(store, provider, "session")
        adapter, ref = _publish_content(store, provider, "session")
        assert adapter.get(TENANT, "session", ref) == b"secret:session"
        actor = _principal(store, "session")
        (wrapped_key,) = store._one("SELECT wrapped_key FROM sk_session_key WHERE key_id=%s", (ref.key_id,))
        envelope = WrappedDataKey(TENANT, "session", ref.key_id, wrapped_key)

    child = get_context("spawn").Process(
        target=_exit_after_purge_key_destroy,
        args=(database, key_state, signer.key.private_bytes_raw(), actor),
    )
    child.start()
    try:
        child.join(20)
        assert child.exitcode == PURGE_KEY_DESTROYED_EXIT
    finally:
        if child.is_alive():
            child.kill()
            child.join(5)
        child.close()

    with (
        open_store(database, allow_unsigned=False) as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as provider,
    ):
        store.configure_input_admission(signer)
        adapter = durable_content_store(store, key_provider=provider)
        deletion = SessionDeletionStore(store, adapter)
        pending = _tombstone(store, "session")
        assert pending is not None and pending.state is TombstoneState.PENDING
        assert pending.actor == actor
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='session'") == ("purging",)
        assert _count(store, "sk_content", "session") > 0
        assert _count(store, "sk_session_key", "session") == 1
        with pytest.raises(KeyUnavailable, match="session data key is unavailable"):
            provider.unwrap(TENANT, "session", envelope)
        scoped = store.for_tenant(TENANT)
        with pytest.raises(SessionNotLive, match="fenced for deletion"):
            scoped.read("session")
        with pytest.raises(ContentUnavailable, match="fenced for deletion"), scoped.atomic():
            adapter.put(TENANT, "session", b"late publication", ContentLabels())

        receipt = deletion.purge_session(TENANT, "session", actor=actor)
        assert receipt.authenticity is DeletionAuthenticity.SIGNED
        assert receipt == deletion.purge_session(TENANT, "session", actor=actor)
        assert deletion.verify_tombstones(TENANT, "session") == (replace(pending, state=TombstoneState.COMPLETE),)
        assert all(_count(store, table, "session") == 0 for table in PURGE_DELETE_TABLES)


def test_unknown_effect_is_fenced_but_retained_for_skeleton(tmp_path, key_provider: LocalKeyProvider) -> None:
    path = tmp_path / "unknown-effect.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "unknown")
        _append_unknown_effect(store, key_provider, "unknown")
        adapter, _ref_value = _publish_content(store, key_provider, "unknown")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        receipt = deletion.forget_session(TENANT, "unknown", actor=_principal(store, "unknown"))
        assert receipt.remote_effect_state == "unknown"
        with pytest.raises(SessionNotLive):
            store.for_tenant(TENANT).read("unknown")
        skeleton = deletion.read_skeleton(TENANT, "unknown")
        assert [item.record.kind for item in skeleton.records] == [
            "session_created",
            "turn_started",
            "op_planned",
            "op_started",
            "op_unknown",
        ]


def test_forget_cascades_tombstones_and_content_over_the_entire_scope(
    tmp_path,
    key_provider: LocalKeyProvider,
) -> None:
    with _sqlite(tmp_path / "forget-scope.sqlite", key_provider) as (store, signer):
        assert signer is not None
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        adapter, child_ref = _publish_content(store, key_provider, "child")
        adapter, grandchild_ref = _publish_content(store, key_provider, "grandchild")
        actor = _principal(store, "root")
        actor_ref = actor.attributes
        deletion = SessionDeletionStore(store, adapter, signer=signer)

        receipt = deletion.forget_session(TENANT, "root", actor=actor)

        assert set(receipt.session_ids) == {"root", "child", "grandchild"}
        states = dict(
            store._rows(
                "SELECT session_id,deletion_state FROM sk_session WHERE tenant_id=%s ORDER BY session_id",
                (TENANT,),
            )
        )
        assert states == {"child": "forgotten", "grandchild": "forgotten", "root": "forgotten"}
        tombstones = deletion.verify_tombstones(TENANT, "root")
        assert {item.session_id for item in tombstones} == {"root", "child", "grandchild"}
        assert {item.scope_root_session_id for item in tombstones} == {"root"}
        assert {item.actor.attributes.key_id for item in tombstones} == {actor_ref.key_id}
        assert actor_ref.key_id != signer.key_id
        assert _count(store, "sk_content", "child") == 0
        assert _count(store, "sk_content", "grandchild") == 0
        assert _count(store, "sk_session_key", "child") == 0
        assert _count(store, "sk_session_key", "grandchild") == 0
        assert _count(store, "sk_record", "root") == 1
        assert _count(store, "sk_record", "child") == 1
        assert _count(store, "sk_record", "grandchild") == 1
        with pytest.raises(ContentUnavailable):
            adapter.get(TENANT, "child", child_ref)
        with pytest.raises(ContentUnavailable):
            adapter.get(TENANT, "grandchild", grandchild_ref)

        store._rows(
            "UPDATE sk_tombstone SET scope_root_session_id='other' WHERE tenant_id=%s AND session_id='child'",
            (TENANT,),
        )
        with pytest.raises(LedgerIntegrityError, match="signature"):
            deletion.verify_tombstones(TENANT, "other")


@pytest.mark.persistent_store
def test_purge_cascades_child_first_and_retains_only_verifiable_tombstones(
    database,
    key_provider: LocalKeyProvider,
) -> None:
    with open_store(database, allow_unsigned=False) as store:
        store.install_schema()
        signer = Signer()
        store.configure_input_admission(signer)
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        _pending_input(store, key_provider, "child")
        assert [row.item.input_id for row in store.for_tenant(TENANT).peek_inbox("child")] == ["pending-input"]
        adapter, ref = _publish_content(store, key_provider, "grandchild")
        assert adapter.get(TENANT, "grandchild", ref) == b"secret:grandchild"
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        actor = _principal(store, "root")
        receipt = deletion.purge_session(TENANT, "root", actor=actor)
        assert receipt.session_ids == ("child", "grandchild", "root")
        assert receipt.authenticity is DeletionAuthenticity.SIGNED
        tombstones = deletion.verify_tombstones(TENANT, "root")
        assert {item.session_id for item in tombstones} == {"root", "child", "grandchild"}
        assert all(item.state is TombstoneState.COMPLETE for item in tombstones)
        for table in PURGE_DELETE_TABLES:
            assert store._one(f"SELECT COUNT(*) FROM {table} WHERE tenant_id=%s", (TENANT,))[0] == 0
        assert (
            store._one(
                "SELECT COUNT(*) FROM sk_tombstone WHERE tenant_id=%s AND state='complete'",
                (TENANT,),
            )[0]
            == 3
        )
        assert not hasattr(adapter, "_session_keys")
        with pytest.raises(ContentUnavailable):
            adapter.get(TENANT, "grandchild", ref)

        repeated = deletion.purge_session(TENANT, "root", actor=actor)
        assert repeated == receipt
        assert deletion.verify_tombstones(TENANT, "root") == tombstones
        signature = store._one("SELECT signature FROM sk_tombstone WHERE session_id='child'")[0]
        store._rows(
            "UPDATE sk_tombstone SET signature=%s WHERE tenant_id=%s AND session_id='child'",
            (bytes([signature[0] ^ 1]) + signature[1:], TENANT),
        )
        with pytest.raises(LedgerIntegrityError, match="signature"):
            deletion.verify_tombstones(TENANT, "root")


@pytest.mark.persistent_store
def test_purge_returns_the_same_receipt_after_a_competing_completion(
    database: Database, key_provider: LocalKeyProvider, monkeypatch: pytest.MonkeyPatch
) -> None:
    signer = Signer()
    with open_store(database, allow_unsigned=False) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        actor = _principal(store, "root")
        deletion = SessionDeletionStore(store, durable_content_store(store))
        complete_purge = SQLStore.complete_purge
        competing_receipts = []

        def complete_after_competing_purge(scoped, session_id):
            with (
                monkeypatch.context() as patch,
                open_store(database, allow_unsigned=False) as other,
                closing(LocalKeyProvider(MASTER_KEY, state_path=key_provider._state_path)) as other_provider,
            ):
                patch.setattr(SQLStore, "complete_purge", complete_purge)
                other.configure_input_admission(signer)
                competing_deletion = SessionDeletionStore(other, durable_content_store(other, key_provider=other_provider))
                competing_receipts.append(competing_deletion.purge_session(TENANT, session_id, actor=actor))
            return complete_purge(scoped, session_id)

        monkeypatch.setattr(SQLStore, "complete_purge", complete_after_competing_purge)
        receipt = deletion.purge_session(TENANT, "root", actor=actor)
        assert competing_receipts == [receipt]
        assert receipt.session_ids == ("child", "grandchild", "root")


def test_missing_signer_fails_before_fence_and_unsigned_mode_is_explicitly_weak(
    tmp_path,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "unsigned.sqlite"
    with _sqlite(path, key_provider, signed=False) as (setup, _signer):
        setup.configure_input_admission(allow_unsigned=True)
        _create_session(setup, key_provider, "session")
        _publish_content(setup, key_provider, "session")
        actor = _principal(setup, "session")

    with SQLiteStore.standalone(str(path)) as store:
        adapter = SQLiteContentStore(store, key_provider)
        with pytest.raises(DeletionSignerUnavailable):
            SessionDeletionStore(store, adapter).forget_session(TENANT, "session", actor=actor)
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='session'") == ("live",)

    with SQLiteStore.standalone(str(path)) as store:
        store.configure_input_admission(allow_unsigned=True)
        adapter = SQLiteContentStore(store, key_provider)
        deletion = SessionDeletionStore(store, adapter, allow_unsigned=True)
        receipt = deletion.forget_session(TENANT, "session", actor=actor)
        assert receipt.authenticity is DeletionAuthenticity.HASH_ONLY
        tombstone = deletion.verify_tombstones(TENANT, "session")[0]
        assert tombstone.key_id == "hash-only/sha256"
        signature = store._one("SELECT signature FROM sk_tombstone WHERE session_id='session'")[0]
        store._rows(
            "UPDATE sk_tombstone SET signature=%s WHERE tenant_id=%s AND session_id='session'",
            (bytes([signature[0] ^ 1]) + signature[1:], TENANT),
        )
        with pytest.raises(LedgerIntegrityError, match="hash-only tombstone"):
            deletion.verify_tombstones(TENANT, "session")


def test_wrong_tenant_cannot_fence_or_delete_a_session(tmp_path, key_provider: LocalKeyProvider) -> None:
    path = tmp_path / "tenant.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "session")
        adapter, _ref_value = _publish_content(store, key_provider, "session")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        with pytest.raises(PermissionError, match="another tenant"):
            deletion.forget_session(TENANT, "session", actor=_principal(store, "session", "tenant-b"))
        with pytest.raises(Conflict, match="not found in tenant"):
            deletion.forget_session("tenant-b", "session", actor=_principal(store, "session", "tenant-b"))
        assert store._one(
            "SELECT deletion_state FROM sk_session WHERE tenant_id=%s AND session_id='session'",
            (TENANT,),
        ) == ("live",)
        assert store._one(
            "SELECT COUNT(*) FROM sk_tombstone WHERE tenant_id=%s AND session_id='session'",
            (TENANT,),
        ) == (0,)


def test_child_forget_then_parent_forget_cascades_three_levels(tmp_path, key_provider: LocalKeyProvider) -> None:
    path = tmp_path / "child-before-parent-forget.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        assert signer is not None
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        retention = _principal(store, "root", subject_id="service/retention")
        compliance = _principal(store, "root", subject_id="service/compliance")
        adapter, _ref_value = _publish_content(store, key_provider, "grandchild")
        deletion = SessionDeletionStore(store, adapter, signer=signer)

        child_receipt = deletion.forget_session(TENANT, "child", actor=retention)
        parent_receipt = deletion.forget_session(TENANT, "root", actor=compliance)

        assert set(child_receipt.session_ids) == {"child", "grandchild"}
        assert set(parent_receipt.session_ids) == {"root", "child", "grandchild"}
        states = dict(store._rows("SELECT session_id,deletion_state FROM sk_session WHERE tenant_id=%s", (TENANT,)))
        assert states == {"root": "forgotten", "child": "forgotten", "grandchild": "forgotten"}
        child_tombstone = _tombstone(store, "child")
        grandchild_tombstone = _tombstone(store, "grandchild")
        root_tombstone = _tombstone(store, "root")
        assert child_tombstone is not None and grandchild_tombstone is not None and root_tombstone is not None
        assert child_tombstone.scope_root_session_id == "root"
        assert grandchild_tombstone.scope_root_session_id == "root"
        assert child_tombstone.actor == compliance
        assert grandchild_tombstone.actor == compliance
        assert root_tombstone.actor == compliance
        assert signer.verify(child_tombstone.key_id, _tombstone_message(child_tombstone), b64decode(child_tombstone.signature))


def test_retention_forget_then_compliance_admin_purge_is_accepted(
    tmp_path,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "different-actors.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        retention = _principal(store, "root", subject_id="service/retention")
        compliance = _principal(store, "root", subject_id="service/compliance")
        adapter, _ref_value = _publish_content(store, key_provider, "child")
        deletion = SessionDeletionStore(store, adapter, signer=signer)

        forgotten = deletion.forget_session(TENANT, "root", actor=retention)
        purged = deletion.purge_session(TENANT, "root", actor=compliance)

        assert set(forgotten.session_ids) == {"root", "child"}
        assert set(purged.session_ids) == {"root", "child"}
        tombstones = deletion.verify_tombstones(TENANT, "root")
        assert {item.session_id for item in tombstones} == {"root", "child"}
        assert {item.actor.subject_id for item in tombstones} == {compliance.subject_id}
        assert all(item.state is TombstoneState.COMPLETE for item in tombstones)


def test_child_forget_then_parent_purge_preserves_descendant_tombstone_evidence(
    tmp_path,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "child-before-parent-purge.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        retention = _principal(store, "root", subject_id="service/retention")
        compliance = _principal(store, "root", subject_id="service/compliance")
        adapter, _ref_value = _publish_content(store, key_provider, "grandchild")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        child_forget = deletion.forget_session(TENANT, "child", actor=retention)
        child_tombstone = _tombstone(store, "child")
        assert child_tombstone is not None

        receipt = deletion.purge_session(TENANT, "root", actor=compliance)

        assert set(child_forget.session_ids) == {"child", "grandchild"}
        assert set(receipt.session_ids) == {"root", "child", "grandchild"}
        retained = {item.session_id: item for item in deletion.verify_tombstones(TENANT, "root")}
        assert set(retained) == {"root", "child", "grandchild"}
        assert retained["child"].scope_root_session_id == "root"
        assert retained["child"].actor == compliance


def test_repeated_forget_reuses_complete_tombstones_without_destroying_again(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "repeat-forget.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        assert signer is not None
        _create_session(store, key_provider, "session")
        actor = _principal(store, "session")
        adapter, _ref_value = _publish_content(store, key_provider, "session")
        calls: list[str] = []
        original_destroy = key_provider.destroy

        def counted_destroy(tenant_id: str, key_id: str):
            calls.append(key_id)
            return original_destroy(tenant_id, key_id)

        monkeypatch.setattr(key_provider, "destroy", counted_destroy)
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        first = deletion.forget_session(TENANT, "session", actor=actor)
        first_tombstone = _tombstone(store, "session")
        assert first_tombstone is not None
        second = deletion.forget_session(TENANT, "session", actor=actor)
        second_tombstone = _tombstone(store, "session")

        assert first == second
        assert calls
        assert len(calls) == 1
        assert first_tombstone.signature == second_tombstone.signature


def test_external_locator_cleanup_failure_stays_pending_and_retry_converges(
    tmp_path,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "external-cleanup.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        adapter, ref = _publish_content(store, key_provider, "child")
        store._rows(
            "UPDATE sk_content SET ciphertext=NULL,object_locator=%s WHERE tenant_id=%s AND session_id=%s AND content_id=%s",
            (b"remote://content/child", TENANT, "child", ref.content_id),
        )
        calls: list[bytes] = []

        def cleaner(_tenant_id: str, _session_id: str, locator: bytes) -> None:
            calls.append(locator)
            if len(calls) == 1:
                raise RuntimeError("remote deletion outcome unknown")

        adapter.set_object_locator_cleaner(cleaner)
        deletion = SessionDeletionStore(store, adapter, signer=signer)

        retention = _principal(store, "root", subject_id="service/retention")
        with pytest.raises(RuntimeError, match="outcome unknown"):
            deletion.forget_session(TENANT, "root", actor=retention)
        pending = store._rows(
            "SELECT s.deletion_state,t.state FROM sk_session s JOIN sk_tombstone t "
            "ON t.tenant_id=s.tenant_id AND t.session_id=s.session_id WHERE s.tenant_id=%s",
            (TENANT,),
        )
        assert set(pending) == {("forgetting", "pending")}

        receipt = deletion.forget_session(TENANT, "root", actor=retention)

        assert set(receipt.session_ids) == {"root", "child"}
        assert calls == [b"remote://content/child", b"remote://content/child"]
        assert all(item.state is TombstoneState.COMPLETE for item in deletion.verify_tombstones(TENANT, "root"))


def test_incomplete_locked_scope_is_rejected_before_content_erasure(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "incomplete-scope.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "grandchild", parent="child")
        adapter, _ref_value = _publish_content(store, key_provider, "grandchild")
        original_begin = SQLStore.begin_forget

        def incomplete_scope(store: SQLStore, *args, **kwargs):
            scope = original_begin(store, *args, **kwargs)
            return tuple(session_id for session_id in scope if session_id != "grandchild")

        session_ids = ("root", "child", "grandchild")
        content_tables = ("sk_session_key", "sk_content", "sk_content_link")
        actor = _principal(store, "root")
        before_counts = {
            (session_id, table): _count(store, table, session_id) for session_id in session_ids for table in content_tables
        }
        assert before_counts[("grandchild", "sk_content")] > 1

        monkeypatch.setattr(SQLStore, "begin_forget", incomplete_scope)
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        with pytest.raises(LedgerIntegrityError, match="root descendant inventory"):
            deletion.forget_session(TENANT, "root", actor=actor)
        after_counts = {
            (session_id, table): _count(store, table, session_id) for session_id in session_ids for table in content_tables
        }
        assert after_counts == before_counts


def test_signed_tombstone_with_cross_scope_root_is_rejected(tmp_path, key_provider: LocalKeyProvider) -> None:
    path = tmp_path / "forged-scope.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        assert signer is not None
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        adapter, _ref_value = _publish_content(store, key_provider, "child")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        retention = _principal(store, "root", subject_id="service/retention")
        deletion.forget_session(TENANT, "child", actor=retention)
        tombstone = _tombstone(store, "child")
        assert tombstone is not None
        forged_unsigned = replace(tombstone, scope_root_session_id="unrelated")
        forged = replace(
            forged_unsigned,
            signature=b64encode(signer.bind_key().sign(_tombstone_message(forged_unsigned))).decode("ascii"),
        )
        store._rows(
            "UPDATE sk_tombstone SET scope_root_session_id=%s,signature=%s WHERE tenant_id=%s AND session_id=%s",
            (forged.scope_root_session_id, b64decode(forged.signature), TENANT, "child"),
        )

        scoped = deletion._scoped(TENANT)
        authority = deletion._authority(scoped)
        with pytest.raises(LedgerIntegrityError, match="scope root"):
            deletion._verify_scope_evidence(
                scoped,
                TENANT,
                "child",
                ("child",),
                require_present=True,
                expected_states={"forgotten"},
                require_complete=True,
                authority=authority,
            )


def test_signed_tombstone_with_wrong_head_is_rejected(tmp_path, key_provider: LocalKeyProvider) -> None:
    path = tmp_path / "forged-head.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        assert signer is not None
        _create_session(store, key_provider, "session")
        adapter, _ref_value = _publish_content(store, key_provider, "session")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        deletion_actor = _principal(store, "session")
        compliance = _principal(store, "session", subject_id="service/compliance")
        deletion.forget_session(TENANT, "session", actor=deletion_actor)
        tombstone = _tombstone(store, "session")
        assert tombstone is not None
        forged_unsigned = replace(tombstone, final_seq=tombstone.final_seq + 1)
        forged = replace(
            forged_unsigned,
            signature=b64encode(signer.bind_key().sign(_tombstone_message(forged_unsigned))).decode("ascii"),
        )
        store._rows(
            "UPDATE sk_tombstone SET final_seq=%s,signature=%s WHERE tenant_id=%s AND session_id=%s",
            (forged.final_seq, b64decode(forged.signature), TENANT, "session"),
        )

        with pytest.raises(LedgerIntegrityError, match="final head"):
            deletion.purge_session(TENANT, "session", actor=compliance)


def test_scope_validation_uses_one_root_bounded_query(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "bounded-query.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        _create_session(store, key_provider, "child", parent="root")
        _create_session(store, key_provider, "unrelated")
        adapter, _ref_value = _publish_content(store, key_provider, "child")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        calls: list[str] = []
        original_rows = store._rows

        def counted_rows(query: str, params: tuple = ()):
            calls.append(query)
            return original_rows(query, params)

        monkeypatch.setattr(store, "_rows", counted_rows)
        members = deletion._read_scope(
            store,
            TENANT,
            "root",
            ("root", "child"),
            require_present=True,
        )

        assert {member.session_id for member in members} == {"root", "child"}
        assert len(calls) == 1
        assert "WITH RECURSIVE deletion_scope" in calls[0]


def test_deletion_table_counts_are_batched_across_scope_members(
    tmp_path,
    monkeypatch,
    key_provider: LocalKeyProvider,
) -> None:
    path = tmp_path / "batched-counts.sqlite"
    with _sqlite(path, key_provider) as (store, signer):
        _create_session(store, key_provider, "root")
        adapter, _ref_value = _publish_content(store, key_provider, "root")
        deletion = SessionDeletionStore(store, adapter, signer=signer)
        calls: list[str] = []
        original_rows = store._rows

        def counted_rows(query: str, params: tuple = ()):
            calls.append(query)
            return original_rows(query, params)

        monkeypatch.setattr(store, "_rows", counted_rows)
        counts = deletion._count_rows_for_sessions(
            store,
            TENANT,
            PURGE_DELETE_TABLES,
            tuple(f"session-{index}" for index in range(20)),
        )

        assert len(calls) == 1
        assert counts == dict.fromkeys(PURGE_DELETE_TABLES, 0)
