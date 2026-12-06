from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import replace
from functools import partial
from hashlib import sha256
from itertools import groupby
from multiprocessing import get_context
from queue import Empty
from threading import Event, Lock
from time import monotonic_ns, sleep
from unittest.mock import Mock
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from vv_agent import Agent, RunConfig
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.app_server.protocol.errors import AppServerErrorCode
from vv_agent.kernel._budget_values import RunBudgetLimits
from vv_agent.kernel._child_store import ChildSession
from vv_agent.kernel._content import (
    ContentCleanupUnavailable,
    ContentIntegrityError,
    ContentRef,
    ContentUnavailable,
    KeyDestroyOutcome,
    KeyDestroyStatus,
    KeyUnavailable,
    Principal,
    TombstoneState,
    WrappedDataKey,
)
from vv_agent.kernel._content_publication import (
    link_declared_record_content,
    publish_record_content,
    resolve_record_content_links,
)
from vv_agent.kernel._content_runtime import (
    SessionContentWriter,
    _ContentSessionStoreAdapter,
    _root_content_publication,
    content_runtime_binding_for,
)
from vv_agent.kernel._driver_dispatch import AdmitChildren
from vv_agent.kernel._external_content import _child_admission_id, _SQLiteObjectContent
from vv_agent.kernel._hydration import MissingContent
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import SQLSessionTx, SQLStore
from vv_agent.kernel._store import Conflict, Lease, LeaseLost, SessionStore
from vv_agent.model import ScriptedModelProvider
from vv_agent.run_handle import RunHandle
from vv_agent.session import _postgres_allocation_journal
from vv_agent.session._drive_phase import _lease_anchor_now_ms
from vv_agent.session._driver_dispatch import _DispatchHost
from vv_agent.session._driver_scope import _Scope
from vv_agent.session._fork_retention import fork_source_fence
from vv_agent.session._postgres_allocation_journal import (
    JournalRole,
    PostgresAllocationJournal,
    PostgresObjectJournal,
    _restore_journal_digest,
    _restore_journal_snapshot,
)
from vv_agent.session._restore_generation import _RestoreEvidence, _RestoreGenerationRegister, _RestoreManifest
from vv_agent.session._s3_allocation_policy import _S3AllocationPolicy
from vv_agent.session._s3_transport import _S3Reply, _S3Request, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import CHILD_RESULT, SESSION_WORKSPACE, ContentRuntimeUnavailable
from vv_agent.session.content_store import LocalKeyProvider, _restore_provider_digest
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.kernel import _Driver
from vv_agent.session.ledger import Ed25519LedgerSigner, Ed25519LedgerVerifier
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.projection import hydrate_record_payload, hydration_for_session_store
from vv_agent.session.records import InboxItem, digest
from vv_agent.session.runtime import Runtime
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3ProcessTransport
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.worker import LocalWorker, UnmatchedWorkObserver, WorkerSupport, WorkerSupports
from vv_agent.tools.function import function_tool
from vv_agent.types import LLMResponse, ToolCall

from .fold_history import logical_record
from .helpers import fixture_child_spec
from .test_app_server_fork import request, send

pytestmark = pytest.mark.postgres
TENANT = "s3-fixture"


def _client(endpoint, access, secret, session_token=None):
    boto3 = pytest.importorskip("boto3")
    config = pytest.importorskip("botocore.config")
    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
        aws_session_token=session_token,
        region_name="us-east-1",
        config=config.Config(
            retries={"total_max_attempts": 1},
            connect_timeout=2,
            read_timeout=2,
            proxies={},
            s3={"addressing_style": "path"},
        ),
    )


class _LosePutAck:
    def __init__(self, transport):
        self._transport = transport
        self.endpoint_url = transport.endpoint_url
        self.fail = False

    def execute(self, request, *, deadline_ns, authorize=None):
        response = self._transport.execute(request, deadline_ns=deadline_ns, authorize=authorize)
        if self.fail and request.operation == "put_object" and request.if_match is not None:
            assert response.status == 200
            raise _S3TransportTimeout(may_have_dispatched=True)
        return response


@pytest.fixture
def rustfs(monkeypatch):
    port = os.environ.get("VV_AGENT_TEST_LOOPBACK_RUSTFS_PORT")
    if port is None:
        pytest.skip("a disposable loopback RustFS server is required")
    monkeypatch.setattr("vv_agent.session._s3_transport._STARTUP_NS", 20_000_000_000)
    endpoint = f"http://127.0.0.1:{int(port)}"
    client = partial(_client, endpoint, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"])
    bucket = f"w2d-pg-{uuid4().hex}"
    with closing(client()) as inspector, S3ProcessTransport(client, endpoint_url=endpoint) as transport:
        inspector.create_bucket(Bucket=bucket)
        try:
            yield bucket, _LosePutAck(transport), inspector
        finally:
            for entry in inspector.list_objects_v2(Bucket=bucket).get("Contents", ()):
                inspector.delete_object(Bucket=bucket, Key=entry["Key"])
            inspector.delete_bucket(Bucket=bucket)


@pytest.fixture
def rustfs_policy(rustfs):
    bucket, transport, inspector = rustfs
    endpoint = transport.endpoint_url
    boto3 = pytest.importorskip("boto3")
    access, secret = os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    sts = boto3.client(
        "sts",
        endpoint_url=endpoint,
        region_name=inspector.meta.region_name,
        config=inspector.meta.config,
        aws_access_key_id=access,
        aws_secret_access_key=secret,
    )
    arn = f"arn:aws:s3:::{bucket}"
    with closing(sts):
        auth = sts.assume_role(
            RoleArn="arn:aws:iam::123456789012:role/publisher",
            RoleSessionName=f"publisher-{uuid4().hex[:8]}",
            DurationSeconds=900,
            Policy=json.dumps(
                {
                    "Version": "2012-10-17",
                    "Statement": [
                        {"Effect": "Allow", "Action": ["s3:PutObject", "s3:GetObject"], "Resource": f"{arn}/*"},
                        {"Effect": "Allow", "Action": ["s3:GetBucketVersioning", "s3:ListBucket"], "Resource": arn},
                    ],
                }
            ),
        )["Credentials"]
    publisher = partial(_client, endpoint, auth["AccessKeyId"], auth["SecretAccessKey"], auth["SessionToken"])
    with (
        S3ProcessTransport(publisher, endpoint_url=endpoint) as upload,
        S3ProcessTransport(partial(_client, endpoint, access, secret), endpoint_url=endpoint) as policy,
    ):
        yield _LosePutAck(upload), policy, publisher


@pytest.fixture
def publication_authority():
    return {}


@pytest.fixture
def object_primary(database, postgres_admin_dsn, rustfs, tmp_path, request):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    nonce = uuid4().hex
    journal_db = f"journal_{nonce}"
    tenant_role = f"tenant_{nonce}"
    foreign_role = f"foreign_{nonce}"
    mode = getattr(request, "param", None)
    role_bindings = (
        JournalRole("anonymous"),
        JournalRole("binder", TENANT),
        JournalRole("scope", TENANT),
        JournalRole("key-intent", TENANT),
    )
    if mode in {"retirement", "terminal"}:
        role_bindings += (JournalRole("cleanup", TENANT),)
    roles = {f"journal_{index}_{nonce}": role for index, role in enumerate(role_bindings)}
    password = uuid4().hex
    bucket, transport, inspector = rustfs
    with psycopg.connect(postgres_admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(journal_db)))
        try:
            for role in roles:
                admin.execute(
                    sql.SQL("CREATE ROLE {} LOGIN PASSWORD {} NOINHERIT").format(sql.Identifier(role), sql.Literal(password))
                )
            with (
                PostgresStore.schema_admin_standalone(database) as owner,
                closing(LocalKeyProvider(b"p" * 32, state_path=tmp_path / "provider.sqlite")) as provider,
            ):
                owner.install_schema()
                (database_id,) = owner._one("SELECT database_id FROM sk_settings")
                journal_dsn = make_conninfo(postgres_admin_dsn, dbname=journal_db)
                with psycopg.connect(journal_dsn, autocommit=True) as journal_admin:
                    identity = PostgresAllocationJournal.provision(
                        journal_admin, database_id=database_id, namespace=bucket, roles=roles
                    )
                credentials = {
                    role: PostgresAllocationJournal(make_conninfo(journal_dsn, user=login, password=password), identity, role)
                    for login, role in roles.items()
                }
                journal = PostgresObjectJournal(
                    anonymous=credentials[JournalRole("anonymous")],
                    binder=credentials[JournalRole("binder", TENANT)],
                    scope=credentials[JournalRole("scope", TENANT)],
                    keys=credentials[JournalRole("key-intent", TENANT)],
                    _cleanup=credentials.get(JournalRole("cleanup", TENANT)),
                )
                generation = None
                if mode in {"generation", "retirement", "terminal"}:
                    signing_key = Ed25519PrivateKey.generate()
                    path = tmp_path / "restore-authority.sqlite"
                    scope = {"installation_id": database_id, "tenant_id": TENANT}
                    register = _RestoreGenerationRegister(path, verifier=signing_key.public_key(), **scope)
                    register.provision()
                    target_id = owner._s3_publication_target_id()
                    with psycopg.connect(journal_dsn, autocommit=True) as journal_admin:
                        journal_digest = _restore_journal_digest(journal_admin, identity=identity, tenant_id=TENANT)
                    evidence = _RestoreEvidence(
                        primary=sha256(b"fixture-pg").hexdigest(),
                        journal=journal_digest,
                        provider=sha256(b"fixture-provider").hexdigest(),
                        objects=sha256(b"fixture-object").hexdigest(),
                    )
                    manifest = _RestoreManifest(
                        **scope, ticket=register.seal_ticket(), target_id=target_id, evidence=evidence, signature=b""
                    )
                    manifest = replace(manifest, signature=signing_key.sign(manifest.signing_bytes()))
                    register.seal(manifest)
                    generation = (register, register.activate(manifest, target_id=target_id, observed=evidence))
                    request.getfixturevalue("publication_authority").update(
                        path=path, generation=generation, signing_key=signing_key, journal_dsn=journal_dsn, manifest=manifest
                    )
                    with (
                        PostgresStore.schema_admin_standalone(database) as other_owner,
                        pytest.raises(ContentUnavailable, match="does not identify this publication target"),
                    ):
                        other_owner.provision_s3_content(
                            journal=journal,
                            transport=transport,
                            bucket=bucket,
                            key_provider=provider,
                            _restore_generation=generation,
                        )
                allocation_policy = None
                if mode == "terminal":
                    transport, policy, publisher = request.getfixturevalue("rustfs_policy")
                    issuer_path = tmp_path / "issuer" / "address.sqlite"
                    issuer_path.parent.mkdir(mode=0o700)
                    allocation_policy = (issuer_path, policy)
                    request.getfixturevalue("publication_authority").update(
                        issuer_path=issuer_path, policy=policy, publisher=publisher
                    )
                objects = owner.provision_s3_content(
                    journal=journal,
                    transport=transport,
                    bucket=bucket,
                    key_provider=provider,
                    _restore_generation=generation,
                    _allocation_policy=allocation_policy,
                )
                owner.install_tenant_rls(TENANT, tenant_role, password)
                owner.install_tenant_rls("foreign", foreign_role, password)
                dsn = make_conninfo(database, user=tenant_role, password=password)
                foreign_dsn = make_conninfo(database, user=foreign_role, password=password)
                yield owner, dsn, foreign_dsn, provider, objects, transport, inspector, bucket
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(journal_db)))
            with psycopg.connect(database, autocommit=True) as primary_admin:
                for role in (tenant_role, foreign_role):
                    if primary_admin.execute("SELECT 1 FROM pg_roles WHERE rolname=%s", (role,)).fetchone() is not None:
                        primary_admin.execute(sql.SQL("DROP OWNED BY {}").format(sql.Identifier(role)))
            for role in (*roles, tenant_role, foreign_role):
                admin.execute(sql.SQL("DROP ROLE IF EXISTS {}").format(sql.Identifier(role)))


def test_owner_w3_ceiling_activation_preserves_postgres_rustfs_binding(object_primary):
    owner, dsn, _, provider, objects, _, _, _ = object_primary
    installation = owner._object_installation()
    assert installation is not None and installation[1] is not None
    signer = Ed25519LedgerSigner("activation", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as tenant:
        assert tenant.max_feature_level == 1
        with pytest.raises(ContentUnavailable, match="W3 write activation requires the PostgreSQL schema owner"):
            tenant.enable_w3_writes()
        owner.enable_w3_writes()
        owner.enable_w3_writes()
        assert tenant.max_feature_level == 3
        assert owner._object_installation() == installation
        tenant.configure_input_admission(signer)
        with closing(SessionDriver(store=tenant)) as driver:
            driver.create("legacy", "/fixture")
            created = driver.store.read("legacy").records[0].record
            assert created.feature_level == 1
            assert driver.read_record_content("legacy", 1, created.payload["workspace"], slot=SESSION_WORKSPACE) == "/fixture"


def test_signed_postgres_s3_root_publication_retained_read_and_failure_guards(object_primary, monkeypatch):
    owner, dsn, foreign_dsn, provider, objects, transport, inspector, bucket = object_primary
    journal = objects.journal
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    owner.configure_input_admission(signer)
    with pytest.raises(ContentUnavailable, match="fenced root publication"), owner.atomic():
        pytest.fail("the open schema owner retained its pre-provisioning write mode")
    with pytest.raises(ContentUnavailable, match="worker activation"):
        owner.claim_runnable(owner="owner", ttl_ms=60_000)
    host_clock = objects.clock_ns
    clock: int | None = None
    objects = replace(objects, clock_ns=lambda: host_clock() if clock is None else clock)
    open_store = partial(PostgresStore.s3_tenant_standalone, objects=objects, key_provider=provider)
    with pytest.raises((ContentUnavailable, ValueError)), open_store(foreign_dsn):
        pytest.fail("a foreign role acquired the journal tenant's object runtime")
    with (
        PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as raw,
        pytest.raises(ContentRuntimeUnavailable, match="requires its external content binding"),
    ):
        SessionDriver(store=raw, content_key_provider=provider)
    with open_store(dsn) as store, open_store(dsn) as contender:
        store.configure_input_admission(signer)
        contender.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver, closing(SessionDriver(store=contender)) as competing_driver:
            with driver.store._root_publication(), pytest.raises(Conflict, match="publication is busy"):
                competing_driver.create("busy", "/rejected")
            assert not inspector.list_objects_v2(Bucket=bucket).get("Contents")
            assert not journal.key_intents_for_admission(TENANT, "busy", "busy", "session/create")

            driver.create("root", "/fixture")
            record = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(record.payload["workspace"])
            item = InboxItem("input", "user", {"content": "synthetic PostgreSQL S3 content"})
            assert not driver.push("root", item).replayed
            assert driver.push("root", item).replayed
            assert store._rows("SELECT DISTINCT ciphertext IS NULL,octet_length(object_locator) FROM sk_content") == [(True, 33)]
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/fixture"
            with pytest.raises(ContentUnavailable, match="worker activation"):
                store.acquire("root", owner="tenant", ttl_ms=60_000)
            assert store.lease_status("root")[1:] == (0, 0)
            with pytest.raises(ContentRuntimeUnavailable, match="immediate root user"):
                driver.push("root", InboxItem("unsupported", "user", {"content": "later"}, available_ms=1))
            with pytest.raises(ContentRuntimeUnavailable, match="fenced root publication"), driver.store.atomic():
                pytest.fail("an unfenced transaction acquired the object runtime")

            clock = 1
            push = driver._push_in_transaction

            def expire_after_staging(*args, **kwargs):
                nonlocal clock
                receipt = push(*args, **kwargs)
                clock = 5_000_000_002
                return receipt

            with monkeypatch.context() as patch:
                patch.setattr(driver, "_push_in_transaction", expire_after_staging)
                with pytest.raises(KeyUnavailable, match="external persistence deadline expired"):
                    driver.push("root", InboxItem("expired", "user", {"content": "synthetic PostgreSQL S3 content"}))
            clock = None
            assert tuple(row.item.input_id for row in store.peek_inbox("root")) == ("input",)

            transport.fail = True
            with pytest.raises(CiphertextTemporarilyUnavailable) as raised:
                driver.create("orphan", "/failed-ack")
            assert raised.value.may_have_dispatched
            assert store._rows("SELECT session_id FROM sk_session WHERE session_id='orphan'") == []
            assert store._rows("SELECT content_id FROM sk_content WHERE session_id='orphan'") == []
            (intent,) = journal.key_intents_for_admission(TENANT, "orphan", "orphan", "session/create")
            assert intent.state == "allocating"
            transport.fail = False

    with open_store(dsn) as cold:
        cold.configure_input_admission(signer)
        with closing(SessionDriver(store=cold)) as driver:
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/fixture"
            inbox = cold.peek_inbox("root")[0].item
            ref = ContentRef.from_dict(inbox.payload["content"])
            assert driver.read_input_content("root", "input", ref) == "synthetic PostgreSQL S3 content"
            objects_before = inspector.list_objects_v2(Bucket=bucket)["KeyCount"]
            deletion = SessionDeletionStore(cold, PostgresContentStore(cold, provider))
            for _ in range(2):
                with pytest.raises(ContentCleanupUnavailable, match="pending currentness and terminal storage evidence"):
                    deletion.forget_session(TENANT, "root", actor=Principal.from_dict(record.payload["principal"]))
            assert cold._one("SELECT state FROM sk_tombstone WHERE session_id='root'") == ("pending",)
            assert inspector.list_objects_v2(Bucket=bucket)["KeyCount"] == objects_before
            with pytest.raises(ContentUnavailable):
                driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)

    with open_store(dsn) as store, closing(SessionDriver(store=store)) as driver:
        store.configure_input_admission(signer)
        driver.create("inflight", "/fixture")
        push = driver._push_in_transaction

        def close_owner_after_staging(*args, **kwargs):
            receipt = push(*args, **kwargs)
            owner.connection.close()
            return receipt

        monkeypatch.setattr(driver, "_push_in_transaction", close_owner_after_staging)
        with pytest.raises(ContentUnavailable, match="original current primary"):
            driver.push("inflight", InboxItem("late", "user", {"content": "queued"}))
        assert not store.peek_inbox("inflight")

    with pytest.raises(ContentUnavailable, match="original current primary"), open_store(dsn):
        pytest.fail("a closed activation allowed object publication")


def test_postgres_s3_activation_ends_when_primary_owner_backend_exits(object_primary, postgres_admin_dsn):
    import psycopg

    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    open_store = partial(PostgresStore.s3_tenant_standalone, objects=objects, key_provider=provider)
    with open_store(dsn) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            record = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(record.payload["workspace"])
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/fixture"
            original_epoch = store._object_primary_epoch()
            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]

            with psycopg.connect(postgres_admin_dsn, autocommit=True) as admin:
                assert admin.execute(
                    "SELECT pg_terminate_backend(%s, 5000)", (owner.connection.info.backend_pid,)
                ).fetchone() == (True,)

            assert not owner.connection.closed
            assert store._object_primary_epoch() == original_epoch
            with pytest.raises(ContentUnavailable, match="original current primary"):
                driver.create("late", "/must-not-publish")
            with pytest.raises(ContentUnavailable, match="original current primary"):
                driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)
            with pytest.raises(ContentUnavailable, match="original current primary"), open_store(dsn):
                pytest.fail("a disconnected activation accepted a new tenant store")

            assert not store._rows("SELECT session_id FROM sk_session WHERE session_id='late'")
            assert not objects.journal.key_intents_for_admission(TENANT, "late", "late", "session/create")
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
@pytest.mark.parametrize("cut", ["after_record_get", "after_input_get"])
def test_retained_postgres_s3_read_rechecks_activation_after_get(
    object_primary, publication_authority, postgres_admin_dsn, monkeypatch, cut
):
    import psycopg
    from psycopg.pq import TransactionStatus

    owner, dsn, _, provider, objects, transport, _, _ = object_primary
    register, active = publication_authority["generation"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            record = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(record.payload["workspace"])
            if cut == "after_record_get":
                read = partial(driver.read_record_content, "root", 1, workspace, slot=SESSION_WORKSPACE)
                expected = "/fixture"

                def finish_activation():
                    with psycopg.connect(postgres_admin_dsn, autocommit=True) as admin:
                        assert admin.execute(
                            "SELECT pg_terminate_backend(%s, 5000)", (owner.connection.info.backend_pid,)
                        ).fetchone() == (True,)
                    assert not owner.connection.closed

                reason = "original current primary"
            else:
                driver.push("root", InboxItem("input", "user", {"content": "fixture user input"}))
                (stored,) = store.peek_inbox("root")
                ref = ContentRef.from_dict(stored.item.payload["content"])
                read = partial(driver.read_input_content, "root", "input", ref)
                expected = "fixture user input"
                finish_activation = partial(register.drain, active)
                reason = "generation is no longer active"
            assert read() == expected
            with store.connection.transaction():
                store.connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
                with pytest.raises(ContentUnavailable, match="require a store-owned snapshot"):
                    read()

            execute = transport.execute

            def finish_activation_after_get(request, **kwargs):
                assert request.operation == "get_object"
                assert store.connection.info.transaction_status == TransactionStatus.IDLE
                response = execute(request, **kwargs)
                assert response.status == 200
                finish_activation()
                return response

            monkeypatch.setattr(transport, "execute", finish_activation_after_get)
            with pytest.raises(MissingContent) as rejected:
                read()
            assert isinstance(rejected.value.__cause__, ContentUnavailable)
            assert reason in str(rejected.value.__cause__)
            assert store.connection.info.transaction_status == TransactionStatus.IDLE


def test_postgres_s3_activation_rejects_provider_snapshot_with_current_signed_head(object_primary, tmp_path):
    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    snapshot_path = tmp_path / "old-provider.sqlite"
    signer = Ed25519LedgerSigner("ephemeral-ledger", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            record = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(record.payload["workspace"])
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/fixture"
            expected_head = store.verify_ledger("root")
            (intent,) = objects.journal.key_intents_for_admission(TENANT, "root", "root", "session/create")
            assert provider._verify_exact_retirement(intent.intent) is None
            with closing(sqlite3.connect(snapshot_path)) as snapshot:
                provider._state_connection().backup(snapshot)
            provider_id = objects.provider_instance_id
            before_retirement = _restore_provider_digest(provider._state_path, provider_instance_id=provider_id)

            # An acknowledged provider retirement can precede journal confirmation.
            retired = provider._retire_exact_key(intent.intent)
            assert retired.evidence_id is not None
            assert provider._verify_exact_retirement(intent.intent) == retired.evidence_id
            assert store.verify_ledger("root", expected_head=expected_head) == expected_head
            assert objects.journal.key_intents_for_admission(TENANT, "root", "root", "session/create") == (intent,)
            assert _restore_provider_digest(snapshot_path, provider_instance_id=provider_id) == before_retirement
            assert _restore_provider_digest(provider._state_path, provider_instance_id=provider_id) != before_retirement
            with pytest.raises(KeyUnavailable):
                driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)
            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]

            with closing(LocalKeyProvider(b"p" * 32, state_path=snapshot_path)) as stale:
                assert stale._exact_key_provider_instance_id() == objects.provider_instance_id
                assert stale._verify_exact_retirement(intent.intent) is None
                assert not owner.connection.closed
                with (
                    pytest.raises(ContentUnavailable, match="original key provider"),
                    PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=stale),
                ):
                    pytest.fail("a stale key-provider snapshot acquired the live PostgreSQL activation")
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before


def _pending_publication(path):
    with closing(sqlite3.connect(path)) as authority:
        return authority.execute("SELECT pending FROM restore_generation").fetchone()[0]


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_unmatched_work_observer_reports_unknown_for_named_postgres_object_queue(object_primary):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("named-work-observer", Ed25519PrivateKey.generate())

    def sample(open_store):
        samples = []
        observer = UnmatchedWorkObserver(
            lambda: (1, (WorkerSupports(),)),
            lambda count, age: samples.append((count, age)),
            interval_seconds=1,
            alert_after_seconds=10,
        )
        LocalWorker(WorkerSupport(open_store=open_store, observe=observer))._scan()
        return samples

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            driver.push("root", InboxItem("start", "user", {"content": "pending work"}))
            assert store.is_runnable("root")
            scoped = driver.store
            assert isinstance(scoped, _ContentSessionStoreAdapter)
            assert driver._named_postgres_sessions(scoped) == ()

            assert sample(scoped.drive_store_factory()) == [(None, None)]
            with PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as reader:
                reader.configure_input_admission(signer)
                assert sample(reader.drive_store_factory()) == [(None, None)]

            pending = store.read_input("root", "start")
            assert pending is not None and pending.consumed_seq is None


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_unmatched_work_observer_reports_only_bound_postgres_object_roots(object_primary, caplog):
    owner, dsn, _, provider, objects, _, _, _ = object_primary
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    signer = Ed25519LedgerSigner("named-observer-scope", Ed25519PrivateKey.generate())
    capability = "fixture:required"
    requirements = SessionRequirements.normalized(level=2, handler_version="1", capabilities=(capability,))
    item = InboxItem("start", "user", {"content": "pending"}, feature_level=2, requirements=requirements)
    agent = Agent("fixture", "Answer.", model="m")
    config = RunConfig(model_provider=ScriptedModelProvider.new("scripted", "m", []))

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as first,
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as second,
        PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as reader,
    ):
        for store in (first, second, reader):
            store.configure_input_admission(signer)
        with (
            closing(SessionDriver(store=first, worker_level=2)) as incompatible,
            closing(SessionDriver(store=second, worker_level=2, capabilities=(capability,))) as compatible,
        ):
            for driver, sid in ((incompatible, "a-bound"), (compatible, "b-bound")):
                driver.create(sid, "/fixture")
                driver._register_runtime(sid, driver.runtime(agent, config, session_id=sid), armed=True)
                driver.push(sid, item)
            incompatible.create("outside-scope", "/fixture")
            incompatible.push("outside-scope", item)
            lease_status = {sid: reader.lease_status(sid) for sid in ("a-bound", "b-bound", "outside-scope")}

            named = {"a-bound": (first.worker_supports,), "b-bound": (second.worker_supports,)}
            scope = named
            samples = []
            now = 0
            observer = UnmatchedWorkObserver(
                lambda: (1, scope),
                lambda count, age: samples.append((count, age)),
                interval_seconds=1,
                alert_after_seconds=10,
                monotonic=lambda: now,
            )
            worker = LocalWorker(WorkerSupport(open_store=reader.drive_store_factory(), observe=observer))
            worker._scan()
            scope = {"a-bound": named["a-bound"]}
            now = 5
            worker._scan()
            scope = named
            now = 10
            worker._scan()
            scope = {"b-bound": named["b-bound"]}
            now = 11
            worker._scan()
            scope = {**named, "missing": named["a-bound"]}
            now = 12
            worker._scan()

            assert samples == [(1, 0), (1, 5), (1, 10), (0, 0), (None, None)]
            warnings = [record.message for record in caplog.records if record.name == "vv_agent.session.worker"]
            assert warnings == ["Runnable session work has no compatible declared worker (1 unmatched, oldest 10.0s)"]
            assert {sid: reader.lease_status(sid) for sid in lease_status} == lease_status


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_unmatched_work_observer_requires_signed_named_postgres_child_scope(object_primary, monkeypatch, caplog, tmp_path):
    owner, dsn, foreign_dsn, provider, objects, _, _, _ = object_primary
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("named-child-scope", key)
    verifier = Ed25519LedgerVerifier({"named-child-scope": key.public_key()})
    child = Agent("worker", "Return the child result.", model="m")
    parent = Agent("parent", "Delegate once.", model="m", tools=[child.as_tool()])
    model = ScriptedModelProvider.new(
        "scripted", "m", [LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Work"})])]
    )

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as reader,
        PostgresStore.tenant_standalone(foreign_dsn, tenant_id="foreign") as foreign,
    ):
        store.configure_input_admission(signer)
        reader.configure_input_admission(verifier)
        foreign.configure_input_admission(verifier)
        with closing(SessionDriver(store=store, worker_level=2)) as driver:
            monkeypatch.setattr(driver._worker, "start", lambda: None)
            driver.create("root", str(tmp_path))
            driver.start("root", parent, RunConfig(model_provider=model, workspace=tmp_path), "Delegate once.")
            # Stop scanning as soon as the parent has admitted its child so the child remains unclaimed.
            deadline = monotonic_ns() + 30_000_000_000
            while True:
                driver._worker._scan()
                state, records, _ = reader.read_state("root")
                children = [a.child_handle for op in state.operations.values() for a in op.attempts.values() if a.child_handle]
                if children:
                    break
                failure = driver._errors.get("root")
                if (failure is not None and failure.terminal) or state.terminal_seq or monotonic_ns() >= deadline:
                    kinds = [row.record.kind for row in records]
                    cause = type(failure.error).__name__ if failure is not None else None
                    _, epoch, remaining_ms = reader.lease_status("root")
                    pytest.fail(
                        f"Root did not admit a child: retained records={kinds}, worker failure={cause}, "
                        f"terminal_seq={state.terminal_seq}, lease_epoch={epoch}, lease_remaining_ms={remaining_ms}"
                    )
                sleep(0.1)
            (handle,) = children
            child_id = handle["session_id"]
            assert child_id in {work.session_id for work in reader.list_runnable(work_kinds=("drive",))}
            before = {sid: reader.lease_status(sid) for sid in ("root", child_id)}

            root_only = {"root": (store.worker_supports,)}
            child_only = {child_id: (WorkerSupports(),)}
            scope = root_only
            now = 0
            samples = []
            observer = UnmatchedWorkObserver(
                lambda: (1, scope),
                lambda count, age: samples.append((count, age)),
                interval_seconds=1,
                alert_after_seconds=10,
                monotonic=lambda: now,
            )
            worker = LocalWorker(WorkerSupport(open_store=reader.drive_store_factory(), observe=observer))
            worker._scan()
            scope = {**root_only, **child_only}
            now = 1
            worker._scan()
            now = 11
            worker._scan()
            scope = child_only
            now = 12
            worker._scan()
            scope = {**root_only, **child_only}
            now = 13
            LocalWorker(WorkerSupport(open_store=foreign.drive_store_factory(), observe=observer))._scan()
            now = 14
            with PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as unsigned:
                unsigned.configure_input_admission(allow_unsigned=True)
                LocalWorker(WorkerSupport(open_store=unsigned.drive_store_factory(), observe=observer))._scan()

            assert samples == [(0, 0), (1, 0), (1, 10), (None, None), (None, None), (None, None)]
            warnings = [record.message for record in caplog.records if record.name == "vv_agent.session.worker"]
            assert warnings == ["Runnable session work has no compatible declared worker (1 unmatched, oldest 10.0s)"]
            assert {sid: reader.lease_status(sid) for sid in before} == before


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_postgres_s3_named_worker_skips_locked_root_without_wake(object_primary, publication_authority):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("named-claim-lock", Ed25519PrivateKey.generate())
    agent = Agent("fixture", "Answer.", model="m")
    model = ScriptedModelProvider.new("scripted", "m", [LLMResponse("ready"), LLMResponse("unlocked")])
    config = RunConfig(model_provider=model)

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as producer:
            for sid in ("a-locked", "b-ready", "unbound"):
                producer.create(sid, "/fixture")
                producer.push(sid, InboxItem("start", "user", {"content": "pending work"}))

        def terminal_statuses(sid):
            records = store.read(sid, limit=100).records
            return [row.record._payload["status"] for row in records if row.record.kind == "turn_ended"]

        locked_before = store.lease_status("a-locked")
        unbound_before = store.lease_status("unbound")
        with closing(SessionDriver(store=store)) as driver:
            for sid in ("a-locked", "b-ready"):
                runtime = driver.runtime(agent, config, session_id=sid)
                driver._register_runtime(sid, runtime, armed=True)
            assert not driver._worker.active_wake_sessions

            with PostgresStore.tenant_standalone(dsn, tenant_id=TENANT) as locker, locker._transaction():
                assert locker._one(
                    "SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s FOR NO KEY UPDATE",
                    (TENANT, "a-locked"),
                ) == ("a-locked",)
                driver._worker._scan()
                assert terminal_statuses("b-ready") == ["completed"]
                assert store.lease_status("a-locked") == locked_before

            driver._worker._scan()
            assert terminal_statuses("a-locked") == ["completed"]
            assert terminal_statuses("b-ready") == ["completed"]
            assert store.lease_status("unbound") == unbound_before
            assert _pending_publication(publication_authority["path"]) is None


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_postgres_s3_named_scan_rotates_after_tenant_publication_busy(object_primary, publication_authority, monkeypatch):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("named-scan-fairness", Ed25519PrivateKey.generate())
    agent = Agent("fixture", "Answer.", model="m")
    model = ScriptedModelProvider.new("scripted", "m", [LLMResponse("a1"), LLMResponse("b"), LLMResponse("a2")])
    config = RunConfig(model_provider=model)
    # Independent process-local slots make the stores contend at the PostgreSQL publication fence.
    publisher_objects = replace(objects, _publication_lock=Lock())

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        PostgresStore.s3_tenant_standalone(dsn, objects=publisher_objects, key_provider=provider) as publisher,
    ):
        store.configure_input_admission(signer)
        publisher.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver, closing(SessionDriver(store=publisher)) as other:
            # Admit through the public surface; run the coordinator one scan at a time.
            monkeypatch.setattr(driver._worker, "start", lambda: None)
            driver.create("a-hot", "/fixture")
            driver.create("b-waiting", "/fixture")
            a1 = driver.start("a-hot", agent, config, "first", input_id="a1")
            b = driver.start("b-waiting", agent, config, "waiting", input_id="b")

            def complete_one_scan(handle: RunHandle, output: str, *, untouched: str) -> None:
                untouched_before = store.lease_status(untouched)
                driver._worker._scan()
                assert store.lease_status(untouched) == untouched_before
                assert store._one(
                    "SELECT lease_owner,lease_until_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                    (TENANT, handle.session_id),
                ) == (None, None)
                assert [
                    row.record._payload["status"]
                    for row in store.read(handle.session_id, limit=128).records
                    if row.record.kind == "turn_ended" and row.record.turn_id == handle.run_id
                ] == ["completed"]

                # The next coordinator pass observes this commit before attempting another claim.
                observe = driver._worker.support.observe
                assert observe is not None
                with driver._worker._open_coordinator_store() as observation_store:
                    observe(observation_store)
                assert handle.result(timeout=0).final_output == output

            before = {sid: store.lease_status(sid) for sid in ("a-hot", "b-waiting")}
            assert all(store.is_runnable(sid) for sid in before)
            with _root_content_publication(other.store, ("session/lease-acquire", "a-hot", "host-publisher")):
                driver._worker._scan()
                assert {sid: store.lease_status(sid) for sid in before} == before
            assert not driver._worker.active_wake_sessions

            complete_one_scan(a1, "a1", untouched="b-waiting")

            a2 = driver.start("a-hot", agent, config, "second", input_id="a2")
            assert all(store.is_runnable(sid) for sid in before)
            complete_one_scan(b, "b", untouched="a-hot")
            complete_one_scan(a2, "a2", untouched="b-waiting")
            assert _pending_publication(publication_authority["path"]) is None


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", ["before-put", "confirmed-put"])
def test_registered_postgres_input_recovers_witnessed_rollback(object_primary, publication_authority, cut, monkeypatch):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    assert journal is not None
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("input-rollback-fixture", Ed25519PrivateKey.generate())
    item = InboxItem("stable-input", "user", {"content": "retry the original input"})
    xids, uploaded = [], []
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            retained = set(journal.scoped_allocations(TENANT, ("root",)))
            append = SQLSessionTx.push

            def interrupt():
                xids.append(store._transaction_id())
                assert json.loads(_pending_publication(path)) == ["session/input", "root", item.input_id]
                raise KeyUnavailable(f"fixture rollback {cut}")

            def cut_after_push(tx, session_id, value):
                append(tx, session_id, value)
                uploaded.extend(set(journal.scoped_allocations(TENANT, (session_id,))) - retained)
                assert uploaded and all(entry.put_confirmed for entry in uploaded)
                interrupt()

            with monkeypatch.context() as patch:
                if cut == "before-put":
                    patch.setattr(provider, "restore_data_key", lambda _: interrupt())
                else:
                    patch.setattr(SQLSessionTx, "push", cut_after_push)
                with pytest.raises(KeyUnavailable, match=f"fixture rollback {cut}"):
                    driver.push("root", item)

            (xid,) = xids
            assert store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) == ("aborted",)
            assert store.read_input("root", item.input_id) is None
            assert _pending_publication(path) is None
            assert set(journal.scoped_allocations(TENANT, ("root",))) == retained
            assert {row["Key"] for row in inspector.list_objects_v2(Bucket=bucket)["Contents"]} == {
                objects.objects._key(row.allocation_id) for row in retained
            }
            assert not driver.push("root", item).replayed
            assert driver.push("root", item).replayed


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", ["confirmed-put", "unknown-put", "pin-outlasts-budget"])
def test_registered_postgres_live_root_append_rollback(object_primary, publication_authority, cut, monkeypatch):
    _, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    assert journal is not None
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("root-append-rollback", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/retained")
            driver.push("root", InboxItem("fixture-input", "user", {"content": "Test ordinary append."}))
            producer = driver.store
            assert isinstance(producer, _ContentSessionStoreAdapter)
            lease = producer._claim_object_root("root", owner="live-root-append-fixture", ttl_ms=60_000)
            assert lease is not None
            retained_head = store.verify_ledger("root")
            retained_allocations = set(journal.scoped_allocations(TENANT, ("root",)))
            (retained_key,) = journal.scoped_key_intents(TENANT, ("root",))
            wrapped_key = store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'")
            creation = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(creation.payload["workspace"])
            issuer = objects.objects._issuer
            assert issuer is not None
            turn_id = "root/turn/fixture"
            runtime = driver.runtime(
                Agent("fixture", "Start a turn.", model="m"),
                RunConfig(model_provider=ScriptedModelProvider.new("fixture", "m", [])),
            )
            definition = runtime.definition(runtime.compile("Test ordinary append.", turn_id))
            record = logical_record(
                "turn_started",
                sid="root",
                tid=turn_id,
                definition=definition,
                definition_digest=digest(definition),
                budget=RunBudgetLimits().to_dict(),
            )

            def append_turn(tx):
                writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id="root")
                publication = publish_record_content(writer, (record,))
                receipt = tx.append(
                    "root", lease=lease, expected_seq=retained_head[0], commit_id="ordinary", records=publication.records
                )
                link_declared_record_content(writer, resolve_record_content_links(publication.links, receipt.record_sequences))

            uploaded = set()
            expired_claims, extended_pins = set(), set()
            claim_bound = journal.claim_bound
            live_ms = journal._live_allocation_ms

            def claim_expired(allocation, *, require_expired_pin):
                assert require_expired_pin
                assert live_ms(allocation) is None
                expired_claims.add(allocation.allocation_id)
                return claim_bound(allocation, require_expired_pin=require_expired_pin)

            monkeypatch.setattr(journal, "claim_bound", claim_expired)
            if cut == "pin-outlasts-budget":

                def long_pin(allocation, **_kwargs):
                    extended_pins.add(allocation.allocation_id)
                    return 60_000

                monkeypatch.setattr(journal, "_live_allocation_ms", long_pin)
            upload.fail = cut == "unknown-put"
            error = (
                pytest.raises(CiphertextTemporarilyUnavailable)
                if upload.fail
                else pytest.raises(RuntimeError, match="rollback cut")
            )
            with (
                error as stopped,
                producer._leased_object_publication(lease, retained_head[0], monotonic_ns() + 30_000_000_000, monotonic_ns) as tx,
            ):
                xid = store._transaction_id()
                append_turn(tx)
                uploaded = set(journal.scoped_allocations(TENANT, ("root",))) - retained_allocations
                assert uploaded and all(row.put_confirmed for row in uploaded)
                assert all(row.owner.key_id == retained_key.intent.key_id for row in uploaded)
                for row in uploaded:
                    assert not issuer.require_retired_allocation(row, deadline_ns=monotonic_ns() + 5_000_000_000)
                assert store.read("root").head_seq == retained_head[0] + 1
                raise RuntimeError("rollback cut")

            assert store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) == ("aborted",)
            assert store.verify_ledger("root") == retained_head
            assert journal.scoped_key_intents(TENANT, ("root",)) == (retained_key,)
            assert store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'") == wrapped_key
            assert provider._verify_exact_retirement(retained_key.intent, require_owned=True) is None
            if cut != "confirmed-put":
                assert json.loads(_pending_publication(path)) == [
                    "session/append",
                    "root",
                    str(lease.epoch),
                    str(retained_head[0]),
                ]
                assert not expired_claims
                remaining = set(journal.scoped_allocations(TENANT, ("root",))) - retained_allocations
                if cut == "unknown-put":
                    assert stopped.value.may_have_dispatched is True
                    assert any(not row.put_confirmed for row in remaining)
                else:
                    assert remaining == uploaded
                    assert extended_pins == {row.allocation_id for row in uploaded}
                    assert all(row.state == "bound" and not row.delete_confirmed for row in remaining)
                    assert {objects.objects._key(row.allocation_id) for row in remaining} <= {
                        row["Key"] for row in inspector.list_objects_v2(Bucket=bucket)["Contents"]
                    }
                return

            assert _pending_publication(path) is None
            assert expired_claims == {row.allocation_id for row in uploaded}
            assert set(journal.scoped_allocations(TENANT, ("root",))) == retained_allocations
            retained_objects = {objects.objects._key(row.allocation_id) for row in retained_allocations}
            assert {row["Key"] for row in inspector.list_objects_v2(Bucket=bucket)["Contents"]} == retained_objects
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/retained"
            with producer._leased_object_publication(
                lease, retained_head[0], monotonic_ns() + 30_000_000_000, monotonic_ns
            ) as tx:
                append_turn(tx)
            assert _pending_publication(path) is None
            assert producer.release(lease)
            committed_head = store.verify_ledger("root")
            assert committed_head[0] == retained_head[0] + 1
    with _reopen_fixture_primary(object_primary, publication_authority, signer) as reopened:
        assert reopened.verify_ledger("root") == committed_head
        assert reopened._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'") == wrapped_key
        with closing(SessionDriver(store=reopened)) as observer:
            assert observer.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/retained"


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", [None, "delete", "journal", "issuer"])
def test_postgres_collects_only_expired_confirmed_orphans(object_primary, publication_authority, monkeypatch, cut):
    import psycopg
    from botocore.exceptions import ClientError

    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    adapter = objects.objects
    issuer = adapter._issuer
    policy = publication_authority["policy"]
    path = publication_authority["path"]
    register, active = publication_authority["generation"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/retained")
            root = store.read("root", limit=1).records[0].record
            workspace = ContentRef.from_dict(root.payload["workspace"])
            retained = set(journal.scoped_allocations(TENANT, ("root",)))
            live = next(entry for entry in retained if entry.owner.content_id == workspace.content_id)

            publication = driver.store
            assert isinstance(publication, _ContentSessionStoreAdapter)
            body = b"rolled back inside a savepoint"
            with publication._root_publication(("session/input", "root", "savepoint")) as tx, store.connection.transaction():
                ref = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id="root").put_bytes(body)
                raise psycopg.Rollback()
            (orphan,) = set(journal.scoped_allocations(TENANT, ("root",))) - retained
            assert orphan.put_confirmed and orphan.owner.content_id == ref.content_id
            key = adapter._key(orphan.allocation_id)
            assert _pending_publication(path) is None
            assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (ref.content_id,))
            latest_pin = max(orphan.pin_until_ms, live.pin_until_ms)
            if cut is None:
                with publication._root_publication(("session/input", "root", "staged")) as tx:
                    staged_ref = tx.content_writer(tenant_id=TENANT, session_id="root").put_bytes(body)
                assert (staged_ref.mac, staged_ref.key_id) == (ref.mac, ref.key_id)
                (staged,) = set(journal.scoped_allocations(TENANT, ("root",))) - retained - {orphan}
                assert staged.owner.content_id == staged_ref.content_id
                assert store._one("SELECT state FROM sk_content WHERE content_id=%s", (staged_ref.content_id,)) == ("staged",)
                retained.add(staged)
                latest_pin = max(latest_pin, staged.pin_until_ms)

            journal_clock = _postgres_allocation_journal.CLOCK
            monkeypatch.setattr(_postgres_allocation_journal, "CLOCK", str(orphan.pin_until_ms - 1))
            assert not store.collect_s3_orphan("foreign", orphan.allocation_id)
            assert not store.collect_s3_orphan(TENANT, orphan.allocation_id)
            assert journal.get(orphan.allocation_id) == orphan
            assert inspector.head_object(Bucket=bucket, Key=key)["ContentLength"] > 0

            monkeypatch.setattr(_postgres_allocation_journal, "CLOCK", str(latest_pin))
            assert not store.collect_s3_orphan(TENANT, live.allocation_id)
            if cut is None:
                assert not store.collect_s3_orphan(TENANT, staged.allocation_id)
            unrelated = '["session/input","root","pending"]'
            settle_unrelated = register._reserve_publication(active, unrelated)
            with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                store.collect_s3_orphan(TENANT, orphan.allocation_id)
            assert _pending_publication(path) == unrelated
            assert journal.get(orphan.allocation_id) == orphan
            assert inspector.head_object(Bucket=bucket, Key=key)["ContentLength"] > 0
            settle_unrelated()

            execute, finish, release = policy.execute, journal.finish_reap, issuer.release_erased_allocation

            def lose_delete_reply(request, **kwargs):
                reply = execute(request, **kwargs)
                if request.operation == "delete_object":
                    assert reply.status == 204 and request.key == key
                    raise _S3TransportTimeout(may_have_dispatched=True)
                return reply

            def lose_journal_reply(*args, **kwargs):
                assert finish(*args, **kwargs)
                raise ContentUnavailable("lost journal release reply")

            def lose_issuer_reply(*args):
                release(*args)
                raise ContentUnavailable("lost issuer release reply")

            if cut is not None:
                with monkeypatch.context() as patch:
                    if cut == "delete":
                        patch.setattr(policy, "execute", lose_delete_reply)
                        failure = pytest.raises(ContentCleanupUnavailable, match="deletion is unconfirmed")
                    elif cut == "journal":
                        patch.setattr(journal, "finish_reap", lose_journal_reply)
                        failure = pytest.raises(ContentUnavailable, match="lost journal")
                    else:
                        patch.setattr(issuer, "release_erased_allocation", lose_issuer_reply)
                        failure = pytest.raises(ContentUnavailable, match="lost issuer")
                    with failure:
                        store.collect_s3_orphan(TENANT, orphan.allocation_id)
                assert json.loads(_pending_publication(path)) == ["session/reap-s3-orphan", orphan.allocation_id.hex()]
                claim = journal.get(orphan.allocation_id)
                if cut == "delete":
                    assert claim is not None and claim.state == "reaping" and not claim.delete_confirmed
                else:
                    assert claim is None
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    register.drain(active)
                with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                    driver.push("root", InboxItem("blocked", "user", {"content": "cleanup pending"}))
                assert not store.collect_s3_orphan(TENANT, b"x" * 32)

            assert store.collect_s3_orphan(TENANT, orphan.allocation_id)
            assert not store.collect_s3_orphan(TENANT, orphan.allocation_id)
            assert _pending_publication(path) is None
            assert set(journal.scoped_allocations(TENANT, ("root",))) == retained
            with closing(sqlite3.connect(publication_authority["issuer_path"])) as db:
                assert (
                    db.execute("SELECT 1 FROM allocation_owner WHERE allocation_id=?", (orphan.allocation_id,)).fetchone() is None
                )
            with pytest.raises(ClientError, match="404"):
                inspector.head_object(Bucket=bucket, Key=key)
            assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/retained"
            monkeypatch.setattr(_postgres_allocation_journal, "CLOCK", journal_clock)
            assert not driver.push("root", InboxItem("next", "user", {"content": "still writable"})).replayed


@contextmanager
def _reopen_fixture_primary(object_primary, publication_authority, verifier):
    import psycopg

    owner, dsn, _, provider, objects, transport, _, bucket = object_primary
    register, active = publication_authority["generation"]
    authority_key = publication_authority["signing_key"]

    def sign(manifest):
        return replace(manifest, signature=authority_key.sign(manifest.signing_bytes()))

    def isolated_host():
        # The test owns all backing services and runs one owner at a time.
        pass

    owner_dsn = owner._conninfo
    with (
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal,
    ):
        ticket = owner._drain_s3_for_reopen(
            objects=objects, key_provider=provider, register=register, active=active, check_host_fence=isolated_host
        )
        baseline = sign(
            owner._s3_reopen_baseline(
                objects=objects,
                key_provider=provider,
                register=register,
                ticket=ticket,
                tenant_connection=tenant,
                journal_connection=journal,
                verifier=verifier,
                deadline_ns=monotonic_ns() + 25_000_000_000,
                check_host_fence=isolated_host,
            )
        )
        owner.connection.close()
        with (
            PostgresStore.schema_admin_standalone(owner_dsn) as successor,
            closing(LocalKeyProvider(b"p" * 32, state_path=provider._state_path)) as reopened_provider,
        ):
            manifest = sign(replace(baseline, target_id=successor._s3_publication_target_id()))
            reopened_objects, _ = successor._reopen_s3_content(
                journal=objects.journal,
                transport=transport,
                bucket=bucket,
                key_provider=reopened_provider,
                allocation_policy=(publication_authority["issuer_path"], publication_authority["policy"]),
                register=register,
                baseline=baseline,
                manifest=manifest,
                tenant_connection=tenant,
                journal_connection=journal,
                verifier=verifier,
                deadline_ns=monotonic_ns() + 25_000_000_000,
                check_host_fence=isolated_host,
            )
            with PostgresStore.s3_tenant_standalone(dsn, objects=reopened_objects, key_provider=reopened_provider) as reopened:
                reopened.configure_input_admission(verifier)
                assert reopened_objects.supports_child_turns
                yield reopened


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_signed_postgres_s3_root_model_turn_reopens_with_authenticated_content(object_primary, publication_authority):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    ledger_key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("object-model-ledger", ledger_key)
    verifier = Ed25519LedgerVerifier({"object-model-ledger": ledger_key.public_key()})
    request = "unique-managed-object-model-request"
    response = "unique-managed-object-model-response"
    tool_result = "unique-managed-object-tool-result"
    calls = []
    claim_owner = "supervisor/object-worker"
    owners = []

    def bind_claim(claim_store: SessionStore, _runtime: Runtime, lease: Lease) -> None:
        assert lease.session_id == "root" and lease.tenant_id == TENANT
        _, epoch, remaining_ms = claim_store.lease_status(lease.session_id)
        assert epoch == lease.epoch and remaining_ms > 0
        owners.append(lease.owner)

    @function_tool
    def report_fixture() -> str:
        calls.append("called")
        return tool_result

    model = ScriptedModelProvider.new(
        "scripted", "m", [LLMResponse("", [ToolCall("fetch", "report_fixture", {})]), LLMResponse(response)]
    )
    agent = Agent("fixture", "Call the tool, then respond.", model="m", tools=[report_fixture])
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, claim_owner=claim_owner, bind_runtime_claim=bind_claim)) as driver:
            driver.create("root", "/fixture")
            assert isinstance(driver.store, _ContentSessionStoreAdapter)
            stale = Lease("root", "expired-owner", 0, 1, TENANT)
            with (
                pytest.raises(LeaseLost),
                driver.store._leased_object_publication(stale, 1, monotonic_ns() + 5_000_000_000, monotonic_ns),
            ):
                pytest.fail("an expired lease acquired object publication")
            assert _pending_publication(publication_authority["path"]) is None
            handle = driver.start("root", agent, RunConfig(model_provider=model), request)
            assert handle.result(timeout=60).final_output == response
        assert calls == ["called"]
        assert set(owners) == {claim_owner}
        head = store.verify_ledger("root")
        epoch, lease_owner = store._one("SELECT lease_epoch,lease_owner FROM sk_session WHERE session_id='root'")
        assert epoch > 0 and lease_owner is None
        assert _pending_publication(publication_authority["path"]) is None
        assert store._one("SELECT count(*) FROM sk_checkpoint WHERE session_id='root'") == (head[0],)
        assert store._rows("SELECT DISTINCT ciphertext IS NULL,octet_length(object_locator) FROM sk_content") == [(True, 33)]
        bodies = store._rows("SELECT body FROM sk_record UNION ALL SELECT body FROM sk_inbox")
        assert all(marker.encode() not in body for (body,) in bodies for marker in (request, response, tool_result))
        assert inspector.list_objects_v2(Bucket=bucket)["KeyCount"] == store._one("SELECT count(*) FROM sk_content")[0]

    with _reopen_fixture_primary(object_primary, publication_authority, verifier) as reopened:
        assert reopened.verify_ledger("root", expected_head=head) == head
        records = reopened.read("root", limit=256).records
        hydration = hydration_for_session_store(reopened, "root")
        planned = [hydrate_record_payload(row, hydration) for row in records if row.record.kind == "op_planned"]
        completed = [hydrate_record_payload(row, hydration) for row in records if row.record.kind == "op_completed"]
        assert request in json.dumps(planned)
        assert response in json.dumps(completed)
        assert tool_result in json.dumps(completed)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cleanup", ["manual", "retention", "retention_replay"])
def test_signed_postgres_s3_native_child_delivery_reencrypts_the_result(
    object_primary, publication_authority, tmp_path, monkeypatch, cleanup
):
    owner, dsn, _, provider, objects, _, _, _ = object_primary
    assert objects.supports_child_turns
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    child_model, parent_model = "fixture-child", "fixture-parent"
    child = Agent("worker", "Return the child fixture result.", model=child_model)
    parent = Agent("parent", "Delegate, then answer from the result.", model=parent_model, tools=[child.as_tool()])
    child_reply = "signed child fixture result"
    final_reply = "parent received the fixture result"
    ledger_key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("object-child-ledger", ledger_key)
    verifier = Ed25519LedgerVerifier({"object-child-ledger": ledger_key.public_key()})
    publication_errors, model_calls = Counter(), []
    publish = _ContentSessionStoreAdapter._root_publication

    def scope(sid):
        return "root" if sid == "root" else "child"

    def failure_chain(error):
        chain = []
        while error is not None and len(chain) < 4:
            reason = str(error)
            chain.append(
                (
                    type(error).__name__,
                    reason
                    if reason
                    in {
                        "external persistence deadline expired",
                        "external allocation policy request did not confirm success",
                        "external ciphertext policy grant did not confirm closure",
                        "external ciphertext journal is unavailable",
                        "restore generation is unavailable for publication",
                        "restore publication settlement could not be confirmed",
                    }
                    else None,
                )
            )
            error = error.__cause__ or error.__context__
        return tuple(chain)

    @contextmanager
    def observe_publication(adapter, operation=None, **kwargs):
        try:
            with publish(adapter, operation, **kwargs) as tx:
                yield tx
        except Exception as exc:
            if operation and operation[0] in {"session/append", "session/child-delivery"}:
                publication_errors[operation[0], scope(operation[1]), failure_chain(exc)] += 1
            raise

    monkeypatch.setattr(_ContentSessionStoreAdapter, "_root_publication", observe_publication)

    def respond(request):
        metadata = request.metadata
        # A retried model call keeps its original phase after an unrecorded reply.
        phase = (request.model, metadata["vv_session"]["cycle_index"])
        model_calls.append((phase, metadata["operation_id"], metadata["attempt"]))
        if phase == (parent_model, 1):
            return LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Work"})])
        if phase == (child_model, 1):
            return LLMResponse(child_reply)
        assert phase == (parent_model, 2)
        (delivered,) = [message for message in request.messages if message.role == "tool" and message.tool_call_id == "delegate"]
        assert child_reply in delivered.content
        return LLMResponse(final_reply)

    config = RunConfig(
        model_provider=ScriptedModelProvider.from_callback("fixture", parent_model, respond),
        workspace=tmp_path,
    )
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, worker_level=2)) as driver:
            driver.create("root", str(tmp_path))
            handle = driver.start("root", parent, config, "Delegate once.")
            try:
                result = handle.result(timeout=100)
            except Exception as exc:
                pending = json.loads(_pending_publication(publication_authority["path"]) or "[]")
                active_errors = {scope(sid): failure_chain(failure.error) for sid, failure in driver._errors.copy().items()}
                pytest.fail(
                    f"result={failure_chain(exc)}; worker={failure_chain(driver._worker.last_error)}; drives={active_errors}; "
                    f"heads={[(scope(sid), store.read(sid).records[-1].record.kind) for sid in store.list_sessions()]}; "
                    f"pending={[(pending[0], scope(pending[1]))] if pending else []}; "
                    f"publication_errors={dict(publication_errors)}; "
                    f"calls={[(phase, attempt) for phase, _, attempt in model_calls]}"
                )
            assert result.final_output == final_reply, (
                result.completion_reason,
                [(phase, attempt) for phase, _, attempt in model_calls],
            )
            (child_id,) = [sid for sid in store.list_sessions() if sid != "root"]
            root_state, root_records, _ = store.read_state("root")
            (attempt,) = [a for op in root_state.operations.values() for a in op.attempts.values() if a.child_handle]
            journal = objects.journal._key_retirement_journal
            (key,) = [key for key in journal.scoped_key_intents(TENANT, (child_id,)) if key.intent.session_id == child_id]
            expected_admission = ("root", _child_admission_id(attempt.plan.record_id))
            assert (key.intent.admission_root_id, key.intent.admission_id) == expected_admission
            child_records = store.read(child_id).records
            phases = [(phase, list(calls)) for phase, calls in groupby(model_calls, key=lambda call: call[0])]
            assert [phase for phase, _ in phases] == [(parent_model, 1), (child_model, 1), (parent_model, 2)]
            for (model, _), calls in phases:
                (operation_id,) = {operation_id for _, operation_id, _ in calls}
                attempts = [number for _, _, number in calls]
                assert attempts in ([1], [2], [1, 2])
                if attempts[-1] == 2:
                    records = child_records if model == child_model else root_records
                    (unknown,) = [
                        row.record
                        for row in records
                        if row.record.kind == "op_unknown" and row.record.operation_id == operation_id and row.record.attempt == 1
                    ]
                    assert unknown._payload["retry"] == "retry" and unknown._payload["duplicate_cost_risk"] is True
            terminal = child_records[-1]
            assert terminal.record.kind == "turn_ended"
            delivered_id = f"child/{child_id}/{terminal.record.record_id}"
            delivered = store.read_input("root", delivered_id)
            assert delivered is not None and delivered.consumed_seq is not None
            assert delivered.item.payload["terminal_digest"] == terminal.record.digest
            child_ref = ContentRef.from_dict(terminal.record._payload["result"])
            parent_ref = ContentRef.from_dict(delivered.item.payload["result"])
            assert child_ref.key_id == key.intent.key_id and parent_ref.key_id != child_ref.key_id
            child_value = driver.read_record_content(child_id, terminal.seq, child_ref, slot="turn_ended_result")
            parent_value = driver.read_input_content("root", delivered_id, parent_ref, slot=CHILD_RESULT)
            assert child_value == parent_value == child_reply
            assert store._one(
                "SELECT last_seq FROM sk_consumer WHERE session_id=%s AND consumer='child_delivery'", (child_id,)
            ) == (terminal.seq,)
            assert _pending_publication(publication_authority["path"]) is None
            actor = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
            child_key = WrappedDataKey(
                TENANT,
                child_id,
                *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id=%s", (child_id,)),
            )
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            if cleanup != "manual":
                assert journal is not None and objects.objects._issuer is not None
                _age_postgres_retention_tree(driver, store, monkeypatch)
                _wait_for_retention_pins(journal, objects.journal._pin_until_ms, TENANT, "root")
                if cleanup == "retention_replay":
                    _exercise_postgres_retention_resume(
                        store, dsn, provider, objects, deletion, signer, actor, child_id, publication_authority, monkeypatch
                    )
                else:
                    receipts, after = _resume_postgres_subtree_retirement(
                        lambda: deletion.forget_expired_sessions(
                            TENANT, retention_days=1, actor=actor, authorize=lambda *_: True
                        ),
                        publication_authority,
                        "root",
                    )
                    assert after is None and [receipt.session_ids for receipt in receipts] == [(child_id, "root")]
                    assert not store._rows("SELECT 1 FROM sk_session_key")
                    assert _pending_publication(publication_authority["path"]) is None
                return
            forgotten = _resume_postgres_subtree_retirement(
                lambda: deletion.forget_session(TENANT, child_id, actor=actor), publication_authority, child_id
            )
            assert forgotten.session_ids == (child_id,)
            assert deletion.read_skeleton(TENANT, child_id).chain_digest == store.verify_ledger(child_id)[1]
            with pytest.raises(KeyUnavailable):
                provider.unwrap(TENANT, child_id, child_key)
            assert deletion.purge_session(TENANT, child_id, actor=actor).session_ids == (child_id,)
            assert driver.read_input_content("root", delivered_id, parent_ref, slot=CHILD_RESULT) == child_reply
            assert _pending_publication(publication_authority["path"]) is None
            parent_head = store.verify_ledger("root")
            child_tombstone = store._tombstone(child_id)

    with _reopen_fixture_primary(object_primary, publication_authority, verifier) as reopened:
        assert reopened.verify_ledger("root", expected_head=parent_head) == parent_head
        assert reopened.list_sessions() == ("root",)
        assert reopened._tombstone(child_id) == child_tombstone
        with closing(SessionDriver(store=reopened)) as reopened_driver:
            assert reopened_driver.read_input_content("root", delivered_id, parent_ref, slot=CHILD_RESULT) == child_reply
            with pytest.raises(KeyUnavailable):
                reopened_driver.content_key_provider.unwrap(TENANT, child_id, child_key)


def _postgres_child_rollback_context(driver, store, path, stages, calls, commit_failures):
    from traceback import extract_tb

    def summarize(error):
        return type(error).__name__, [(frame.name, frame.lineno) for frame in extract_tb(error.__traceback__)[-6:]]

    try:
        heads = [("root" if sid == "root" else "child", store.read(sid).records[-1].record.kind) for sid in store.list_sessions()]
        operation = _pending_publication(path)
        publication = json.loads(operation)[0] if operation is not None else None
    except Exception as error:
        heads, publication = [], summarize(error)
    worker = driver._worker.last_error
    return {
        "stages": stages.copy(),
        "model_calls": tuple(calls),
        "heads": heads,
        "publication": publication,
        "worker": summarize(worker) if worker is not None else None,
        "drive_failures": [
            ("root" if sid == "root" else "child", summarize(failure.error)) for sid, failure in driver._errors.copy().items()
        ],
        "commit_failures": [(stage, summarize(error)) for stage, error in commit_failures.copy().items()],
    }


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", ["confirmed-put", "unknown-put"])
def test_registered_postgres_live_child_append_rollback(
    object_primary, publication_authority, cut, tmp_path, monkeypatch, record_property
):
    from vv_agent.kernel._driver import CoreDriver

    owner, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    journal = objects.journal._key_retirement_journal
    assert journal is not None
    path = publication_authority["path"]
    observed = Event()
    terminal_attempts, xids, failures = [], [], []
    before, uploaded, calls = [], [], []
    stages, commit_failures = {}, {}
    commit, append = CoreDriver.commit, SQLSessionTx.append
    leased_publication = _ContentSessionStoreAdapter._leased_object_publication

    def cut_terminal_commit(kernel, records, *args, **kwargs):
        stages["terminal"] = "inventory"
        sid = kernel.sid
        allocation_scope = (sid,)
        retained = set(journal.scoped_allocations(TENANT, allocation_scope))
        (key,) = journal.scoped_key_intents(TENANT, allocation_scope)
        prefix = kernel.store.read(sid).records
        assert prefix[-1].record.kind == "op_completed"
        before.append((kernel.scope.lease, prefix, retained, key, tuple(calls)))

        @contextmanager
        def capture_xid(producer, lease, *args, **kwargs):
            with leased_publication(producer, lease, *args, **kwargs) as tx:
                if lease.session_id == sid:
                    stages["terminal"] = "publication"
                    xids.append(producer._root._transaction_id())
                yield tx

        def after_append(tx, session_id, *, records, **kwargs):
            terminal = session_id == sid and any(record.kind == "turn_ended" for record in records)
            if terminal:
                stages["terminal"] = "sql_append"
            receipt = append(tx, session_id, records=records, **kwargs)
            if terminal:
                stages["terminal"] = "verify_confirmed_put"
                uploaded.extend(set(journal.scoped_allocations(TENANT, allocation_scope)) - retained)
                assert uploaded and all(row.put_confirmed for row in uploaded)
                assert all(row.owner is not None and row.owner.key_id == key.intent.key_id for row in uploaded)
                stages["terminal"] = "injected"
                raise KeyUnavailable("fixture cut after confirmed child terminal PUT")
            return receipt

        with monkeypatch.context() as fault:
            fault.setattr(_ContentSessionStoreAdapter, "_leased_object_publication", capture_xid)
            if cut == "confirmed-put":
                fault.setattr(SQLSessionTx, "append", after_append)
            else:
                fault.setattr(upload, "fail", True)
            terminal_attempts.append((sid, kernel.state.active_turn_id))
            return commit(kernel, records, *args, **kwargs)

    def commit_with_cut(kernel, records, *args, **kwargs):
        scope = "root" if kernel.sid == "root" else "child"
        kinds = tuple(record.kind for record in records)
        terminal = scope == "child" and "turn_ended" in kinds
        first_terminal = terminal and not terminal_attempts
        try:
            if first_terminal:
                return cut_terminal_commit(kernel, records, *args, **kwargs)
            if terminal:
                terminal_attempts.append((kernel.sid, kernel.state.active_turn_id))
            return commit(kernel, records, *args, **kwargs)
        except Exception as error:
            commit_failures.setdefault((scope, kinds), error)
            if first_terminal and (
                (cut == "confirmed-put" and stages.get("terminal") == "injected" and isinstance(error, KeyUnavailable))
                or (cut == "unknown-put" and isinstance(error, CiphertextTemporarilyUnavailable) and error.may_have_dispatched)
            ):
                failures.append(error)
                observed.set()
            raise

    parent_first, child_first, parent_final = ("fixture-parent", 1), ("fixture-child", 1), ("fixture-parent", 2)
    child_reply = "retained child result"
    responses = {
        parent_first: LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Work"})]),
        child_first: LLMResponse(child_reply),
        parent_final: LLMResponse("parent received the child result"),
    }

    def respond(request):
        metadata = request.metadata
        phase = request.model, metadata["vv_session"]["cycle_index"]
        calls.append((phase, metadata["operation_id"], metadata["attempt"]))
        if phase == parent_final:
            (delivered,) = [
                message for message in request.messages if message.role == "tool" and message.tool_call_id == "delegate"
            ]
            assert child_reply in delivered.content
        return responses[phase]

    monkeypatch.setattr(CoreDriver, "commit", commit_with_cut)
    signer = Ed25519LedgerSigner("object-child-append-rollback", Ed25519PrivateKey.generate())
    child = Agent("worker", "Return the result.", model="fixture-child")
    parent = Agent("parent", "Delegate once and answer.", model="fixture-parent", tools=[child.as_tool()])
    config = RunConfig(
        model_provider=ScriptedModelProvider.from_callback("fixture", "fixture-parent", respond), workspace=tmp_path
    )
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, worker_level=2)) as driver:
            driver.create("root", str(tmp_path))
            handle = driver.start("root", parent, config, "Delegate once.")
            assert observed.wait(100), _postgres_child_rollback_context(driver, store, path, stages, calls, commit_failures)
            if cut == "confirmed-put":
                assert handle.result(timeout=100).final_output == "parent received the child result"
            driver._worker.wait_idle(timeout=15)

            (snapshot,) = before
            lease, prefix, retained, key, calls_before_cut = snapshot
            (xid,) = xids
            (failure,) = failures
            sid = lease.session_id
            assert store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) == ("aborted",)
            child_records = store.read(sid).records
            assert child_records[: len(prefix)] == prefix
            assert journal.scoped_key_intents(TENANT, (sid,)) == (key,)
            assert provider._verify_exact_retirement(key.intent, require_owned=True) is None
            current = set(journal.scoped_allocations(TENANT, (sid,)))
            assert retained <= current
            stored = {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]}
            assert {objects.objects._key(row.allocation_id) for row in retained} <= stored
            assert set(store.list_sessions()) == {"root", sid}

            *parent_calls, child_call = calls_before_cut
            assert child_call == (child_first, prefix[-1].record.operation_id, 1) and prefix[-1].record.attempt == 1
            assert parent_calls and all(phase == parent_first for phase, _, _ in parent_calls), calls_before_cut
            (parent_operation,) = {operation_id for _, operation_id, _ in parent_calls}
            attempts = [attempt for _, _, attempt in parent_calls]
            record_property("parent_model_attempts_before_child_terminal_cut", json.dumps(attempts))
            assert attempts in ([1], [2], [1, 2]), calls_before_cut
            root_records = store.read("root").records
            (parent_completed,) = [
                row.record
                for row in root_records
                if row.record.operation_id == parent_operation and row.record.kind == "op_completed"
            ]
            assert parent_completed.attempt == attempts[-1]
            # A pre-cut model retry must be authorized by the durable outcome of the prior attempt.
            if attempts[-1] == 2:
                (unknown,) = [
                    row.record
                    for row in root_records
                    if row.record.operation_id == parent_operation and row.record.kind == "op_unknown" and row.record.attempt == 1
                ]
                assert unknown._payload["retry"] == "retry" and unknown._payload["duplicate_cost_risk"] is True
            calls_after_cut = calls[len(calls_before_cut) :]
            delivery_rows = store._rows(
                "SELECT input_id,consumed_seq FROM sk_inbox WHERE tenant_id=%s AND session_id='root' AND kind='child_result'",
                (TENANT,),
            )
            if cut == "confirmed-put":
                assert str(failure) == "fixture cut after confirmed child terminal PUT"
                assert len(terminal_attempts) == 2 and terminal_attempts[0] == terminal_attempts[1]
                assert [(phase, attempt) for phase, _, attempt in calls_after_cut] == [(parent_final, 1)], calls_after_cut
                (terminal,) = [row for row in child_records if row.record.kind == "turn_ended"]
                result_ref = ContentRef.from_dict(terminal.record.payload["result"])
                assert result_ref.key_id == key.intent.key_id
                child_result = driver.read_record_content(sid, terminal.seq, result_ref, slot="turn_ended_result")
                assert child_result == child_reply
                input_id = f"child/{sid}/{terminal.record.record_id}"
                delivered = store.read_input("root", input_id)
                assert delivered is not None and delivered.consumed_seq is not None
                assert delivery_rows == [(input_id, delivered.consumed_seq)]
                assert delivered.item.payload["terminal_digest"] == terminal.record.digest
                assert _pending_publication(path) is None
                assert not set(uploaded).intersection(current)
                assert not {objects.objects._key(row.allocation_id) for row in uploaded}.intersection(stored)
            else:
                assert isinstance(failure, CiphertextTemporarilyUnavailable) and failure.may_have_dispatched
                assert len(terminal_attempts) == 1 and not calls_after_cut
                assert not delivery_rows
                assert child_records == prefix
                (uncertain,) = current - retained
                assert not uncertain.put_confirmed and objects.objects._key(uncertain.allocation_id) in stored
                assert json.loads(_pending_publication(path)) == ["session/append", sid, str(lease.epoch), str(prefix[-1].seq)]


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_child_delivery_recovers_witnessed_rollback(
    object_primary, publication_authority, tmp_path, monkeypatch
):
    from vv_agent.kernel._driver import CoreDriver

    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    journal = objects.journal._key_retirement_journal
    assert journal is not None
    path = publication_authority["path"]
    observed, rolled_back, pending = Event(), [], []
    stages, calls, commit_failures = {}, [], {}
    commit = CoreDriver.commit
    ack, deliver = SQLSessionTx.ack, SessionDriver._deliver_child_session

    def observe_commit(kernel, records, *args, **kwargs):
        scope = "root" if kernel.sid == "root" else "child"
        kinds = tuple(record.kind for record in records)
        terminal = scope == "child" and "turn_ended" in kinds
        if terminal:
            stages["terminal"] = "started"
        try:
            result = commit(kernel, records, *args, **kwargs)
        except Exception as error:
            commit_failures.setdefault((scope, kinds), error)
            raise
        if terminal:
            stages["terminal"] = "committed"
        return result

    def cut_after_ack(tx, batch):
        if batch.consumer != "child_delivery" or rolled_back:
            return ack(tx, batch)
        stages["delivery"] = "ack"
        ack(tx, batch)
        stages["delivery"] = "verify_parent_locator"
        terminal = next(row for row in batch.records if row.record.kind == "turn_ended")
        input_id = f"child/{batch.session_id}/{terminal.record.record_id}"
        ((locator,),) = tx.store._rows(
            "SELECT c.object_locator FROM sk_content c JOIN sk_content_link l USING(tenant_id,session_id,content_id) "
            "WHERE c.tenant_id=%s AND c.session_id='root' AND l.input_id=%s AND l.slot=%s",
            (TENANT, input_id, CHILD_RESULT),
        )
        allocation = journal.get(locator[1:])
        assert allocation is not None and allocation.put_confirmed
        assert allocation.owner is not None and allocation.owner.session_id == "root"
        stages["delivery"] = "verify_reservation"
        assert json.loads(_pending_publication(path)) == ["session/child-delivery", batch.session_id, str(batch.from_seq - 1)]
        rolled_back.append((tx.transaction_id, batch, input_id, allocation))
        stages["delivery"] = "injected"
        raise KeyUnavailable("fixture cut after confirmed child delivery")

    def observe_delivery(driver, store, sid):
        stages.setdefault("delivery", "scan")
        try:
            return deliver(driver, store, sid)
        except Exception as error:
            commit_failures.setdefault(("delivery", stages["delivery"]), error)
            if isinstance(error, KeyUnavailable) and str(error) == "fixture cut after confirmed child delivery":
                stages["delivery"] = "verify_rollback_settlement"
                pending.append(_pending_publication(path))
                stages["delivery"] = "observed"
                observed.set()
            raise

    monkeypatch.setattr(CoreDriver, "commit", observe_commit)
    monkeypatch.setattr(SQLSessionTx, "ack", cut_after_ack)
    monkeypatch.setattr(SessionDriver, "_deliver_child_session", observe_delivery)
    child = Agent("worker", "Return the child result.", model="fixture-child")
    parent = Agent("parent", "Delegate once and answer.", model="fixture-parent", tools=[child.as_tool()])
    responses = {
        ("fixture-parent", 1): LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Work"})]),
        ("fixture-child", 1): LLMResponse("unique child delivery result"),
        ("fixture-parent", 2): LLMResponse("parent received the result"),
    }

    def respond(request):
        phase = request.model, request.metadata["vv_session"]["cycle_index"]
        calls.append(phase)
        return responses[phase]

    model = ScriptedModelProvider.from_callback("fixture", "fixture-parent", respond)
    signer = Ed25519LedgerSigner("child-delivery-rollback-fixture", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, worker_level=2)) as driver:
            driver.create("root", str(tmp_path))
            handle = driver.start("root", parent, RunConfig(model_provider=model, workspace=tmp_path), "Delegate once.")
            assert observed.wait(100), _postgres_child_rollback_context(driver, store, path, stages, calls, commit_failures)
            ((xid, batch, input_id, allocation),) = rolled_back
            assert store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) == ("aborted",)
            assert pending == [None]
            assert handle.result(timeout=100).final_output == "parent received the result"
            assert journal.get(allocation.allocation_id) is None
            assert objects.objects._key(allocation.allocation_id) not in {
                row["Key"] for row in inspector.list_objects_v2(Bucket=bucket)["Contents"]
            }
            delivered = store.read_input("root", input_id)
            assert delivered is not None and delivered.consumed_seq is not None
            assert driver.read_input_content("root", input_id, delivered.item.payload["result"], slot=CHILD_RESULT) == (
                "unique child delivery result"
            )
            assert store._one(
                "SELECT last_seq FROM sk_consumer WHERE session_id=%s AND consumer='child_delivery'", (batch.session_id,)
            ) == (batch.through_seq,)


def _age_postgres_retention_tree(driver, store, monkeypatch):
    with _root_content_publication(driver.store, ("retention-fixture", "root-consumers")) as tx:
        for consumer in ("events", "app_server", "traces"):
            batch = tx.consumer_batch("root", consumer)
            assert batch is not None
            tx.ack(batch)
    now = SQLStore._now
    monkeypatch.setattr(SQLStore, "_now", lambda scoped: now(scoped) + 172_800_000)


def _resume_postgres_subtree_retirement(retire, publication_authority, session_id):
    policy_transport = publication_authority["policy"]
    reserved = None
    for attempt in range(8):
        try:
            return retire()
        except (KeyUnavailable, ContentUnavailable) as exc:
            if attempt == 7 or str(exc) not in {
                "external persistence deadline expired",
                "external allocation policy request did not confirm success",
            }:
                raise
            pending = _pending_publication(publication_authority["path"])
            assert pending is not None
            operation = json.loads(pending)
            assert isinstance(operation, list) and len(operation) == 3
            assert operation[:2] == ["session/retire-subtree", session_id] and isinstance(operation[2], str)
            assert reserved is None or pending == reserved
            reserved = pending
            # A bounded request can invalidate the host-owned process. Restart outside the primary transaction.
            policy_transport.close()
            policy_transport.start()
    raise AssertionError("subtree retirement did not converge across bounded persistence windows")


def test_postgres_subtree_retirement_retry_reopens_unavailable_policy_transport(monkeypatch):
    transport = S3ProcessTransport(Mock(), endpoint_url="http://127.0.0.1:1")
    policy = _S3AllocationPolicy(transport, "fixture")
    resumed = Mock(return_value=_S3Reply(status=200, policy=json.dumps(policy._document(None))))
    restart = Mock(side_effect=lambda: monkeypatch.setattr(transport, "execute", resumed))
    monkeypatch.setattr(transport, "start", restart)
    pending = json.dumps(["session/retire-subtree", "child", "a" * 64])
    monkeypatch.setattr(f"{__name__}._pending_publication", lambda _: pending)
    deadline = monotonic_ns() + 5_000_000_000
    verify = Mock(side_effect=lambda: policy.require(None, deadline_ns=deadline))

    _resume_postgres_subtree_retirement(verify, {"path": None, "policy": transport}, "child")

    assert verify.call_count == 2
    restart.assert_called_once_with()
    resumed.assert_called_once_with(_S3Request("get_bucket_policy", "fixture"), deadline_ns=deadline)


def _exercise_postgres_retention_resume(
    store, dsn, provider, objects, deletion, signer, actor, child_id, publication_authority, monkeypatch
):
    issuer = objects.objects._issuer
    assert issuer is not None
    sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor)
    assert sweep(authorize=lambda _, sid, __: sid == "root") == ((), None)
    assert store._tombstone("root") is None and store._tombstone(child_id) is None

    def lose_settlement(*_args, **_kwargs):
        raise ContentUnavailable("lost subtree retention settlement")

    with monkeypatch.context() as patch:
        patch.setattr(issuer, "release_erased_owners", lose_settlement)
        with pytest.raises(ContentUnavailable, match="lost subtree retention settlement"):
            _resume_postgres_subtree_retirement(lambda: sweep(authorize=lambda *_: True), publication_authority, "root")
    pending = _pending_publication(publication_authority["path"])
    assert pending is not None and pending.startswith('["session/retire-subtree","root",')
    tombstones = tuple(store._tombstone(sid) for sid in (child_id, "root"))
    assert all(item is not None and item.state is TombstoneState.COMPLETE for item in tombstones)
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as retry:
        retry.configure_input_admission(signer)
        resumed = SessionDeletionStore(retry, PostgresContentStore(retry, provider))
        receipts, after = _resume_postgres_subtree_retirement(
            lambda: resumed.forget_expired_sessions(TENANT, retention_days=1, actor=actor, authorize=lambda *_: True),
            publication_authority,
            "root",
        )
        assert after is None and [receipt.session_ids for receipt in receipts] == [(child_id, "root")]
        assert tuple(retry._tombstone(sid) for sid in (child_id, "root")) == tombstones
        assert not retry._rows("SELECT 1 FROM sk_session_key")
    assert _pending_publication(publication_authority["path"]) is None


@pytest.mark.parametrize("object_primary", ["plain", "retirement", "terminal"], indirect=True)
def test_postgres_s3_child_admission_requires_a_registered_retirement_scope(object_primary):
    owner, dsn, _, provider, objects, _, _, _ = object_primary
    root_turns = objects.root_model_turns
    if root_turns:
        assert objects.supports_child_turns
        objects = replace(objects, reserve_subtree_retirement=None)
    assert not objects.supports_child_turns
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    child = Agent("worker", "Return a result.", model="m")
    parent = Agent("parent", "Delegate once.", model="m", tools=[child.as_tool()])
    calls = []

    def call(request):
        calls.append(request)
        return LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Work"})])

    config = RunConfig(model_provider=ScriptedModelProvider.from_callback("fixture", "m", call))
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("object-child-ledger", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            if root_turns:
                with pytest.raises(ContentRuntimeUnavailable, match="external content child admission is unavailable"):
                    driver.start("root", parent, config, "Delegate once.").result(timeout=60)
                assert len(calls) == 1
                intents = objects.journal._key_retirement_journal.scoped_key_intents(TENANT, ("root",))
                assert [item.intent.session_id for item in intents] == ["root"]
            else:
                with pytest.raises(ContentRuntimeUnavailable, match="PostgreSQL object worker activation is unavailable"):
                    driver.start("root", parent, config, "Delegate once.")
                assert not calls and not store.peek_inbox("root")
            assert store.list_sessions() == ("root",)
            assert all(row.record.kind != "op_parked" for row in store.read("root").records)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize(
    "cut",
    [
        "second_child_put",
        "after_parent_append",
        "changed_reservation",
        "cleanup_ack_lost",
        "cleanup_rollback",
        "cleanup_connect_budget",
    ],
)
def test_postgres_s3_child_batch_preserves_atomicity_on_publication_failure(
    object_primary, publication_authority, cut, monkeypatch
):
    from psycopg import Rollback, sql

    owner, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    assert objects.supports_child_turns
    child_ids = ("batch/one", "batch/two")
    journal = objects.journal._key_retirement_journal
    staged_keys, staged_allocations, xids, lost_deletes = [], [], [], []
    lost_puts, rolled_back_claims = [], []
    retained_parent, staged_parent, parent_claims = set(), set(), set()
    prefix = objects.objects._key(b"\0" * 32).removesuffix("0" * 64)
    owner._rows("CREATE TABLE host_child (session_id text PRIMARY KEY)")

    append = SQLSessionTx.append
    execute = upload.execute

    def lose_second_put(request, *, deadline_ns, authorize=None):
        reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
        if request.operation == "put_object" and request.if_match is not None:
            alloc = journal.get(bytes.fromhex(request.key.removeprefix(prefix)))
            assert alloc is not None and alloc.owner is not None
            if alloc.owner.session_id == child_ids[1]:
                assert reply.status == 200
                lost_puts.append(alloc.allocation_id)
                raise _S3TransportTimeout(may_have_dispatched=True)
        return reply

    def after_parent_append(tx, session_id, *, records, **kwargs):
        result = append(tx, session_id, records=records, **kwargs)
        if session_id == "root" and any(record.kind == "op_parked" for record in records):
            assert tx.store._rows("SELECT session_id FROM host_child ORDER BY session_id") == [(sid,) for sid in child_ids]
            assert set(tx.store.list_sessions()) == {"root", *child_ids}
            staged_keys.extend(key for key in journal.scoped_key_intents(TENANT, child_ids))
            staged_allocations.extend(journal.scoped_allocations(TENANT, child_ids))
            if cut == "after_parent_append":
                staged_parent.update(
                    row.allocation_id
                    for row in journal.scoped_allocations(TENANT, ("root",))
                    if row.owner is not None and row.owner.session_id == "root" and row.allocation_id not in retained_parent
                )
            xids.append(tx.transaction_id)
            assert {key.intent.session_id for key in staged_keys} == set(child_ids)
            assert {row.owner.session_id for row in staged_allocations} == set(child_ids)
            if cut == "changed_reservation":
                with closing(sqlite3.connect(publication_authority["path"])) as register, register:
                    register.execute("UPDATE restore_generation SET pending_nonce=lower(hex(randomblob(32)))")
            raise RuntimeError("cut after parent child-admission append")
        return result

    if cut == "cleanup_ack_lost":
        policy = publication_authority["policy"]
        execute_policy = policy.execute

        def lose_delete_reply(request, **kwargs):
            reply = execute_policy(request, **kwargs)
            if request.operation == "delete_object":
                assert reply.status == 204
                lost_deletes.append(request.key)
                raise _S3TransportTimeout(may_have_dispatched=True)
            return reply

        monkeypatch.setattr(policy, "execute", lose_delete_reply)
    if cut == "cleanup_rollback":

        def rollback_cleanup(allocation, **_kwargs):
            rolled_back_claims.append(allocation.allocation_id)
            raise Rollback()

        monkeypatch.setattr(journal, "claim_bound", rollback_cleanup)
    if cut == "after_parent_append":
        claim_bound = journal.claim_bound

        def observe_parent_pin(allocation, *, require_expired_pin=False):
            if allocation.allocation_id in staged_parent:
                parent_claims.add((allocation.allocation_id, require_expired_pin, journal._live_allocation_ms(allocation)))
            return claim_bound(allocation, require_expired_pin=require_expired_pin)

        monkeypatch.setattr(journal, "claim_bound", observe_parent_pin)
    if cut == "cleanup_connect_budget":
        now = objects.clock_ns
        recover = objects.recover_rollback
        assert recover is not None
        get_key = journal.get_key_intent
        test_clock, journal_errors = [], []
        recovery_started_ns = None

        def recover_with_clock(*args):
            nonlocal recovery_started_ns
            recovery_started_ns = now()
            return recover(*args)

        def expire_connect_budget(*args):
            try:
                key = get_key(*args)
            except ContentCleanupUnavailable as exc:
                journal_errors.append(str(exc))
                raise
            if not test_clock:
                assert recovery_started_ns is not None
                test_clock.append(recovery_started_ns + 14_000_000_000)
            return key

        object.__setattr__(objects, "clock_ns", lambda: test_clock[0] if test_clock else now())
        object.__setattr__(objects, "recover_rollback", recover_with_clock)
        monkeypatch.setattr(journal, "get_key_intent", expire_connect_budget)
    signer = Ed25519LedgerSigner("object-child-cut", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        owner.connection.execute(
            sql.SQL("GRANT SELECT, INSERT ON host_child TO {}").format(sql.Identifier(store.connection.info.user))
        )
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            driver.push("root", InboxItem("fixture-input", "user", {"content": "Batch."}))
            producer = driver.store
            assert isinstance(producer, _ContentSessionStoreAdapter)
            lease = producer._claim_object_root("root", owner="child-batch-fixture", ttl_ms=60_000)
            assert lease is not None
            runtime = driver.runtime(
                Agent("parent", "Admit a batch.", model="m"),
                RunConfig(model_provider=ScriptedModelProvider.new("fixture", "m", [])),
                session_id="root",
                store=producer,
            )
            turn_id = "root/turn/batch"
            definition = runtime.definition(runtime.compile("Batch.", turn_id))
            request = ToolCall("batch-call", "batch", {}).to_dict()
            seed = (
                logical_record(
                    "turn_started",
                    sid="root",
                    tid=turn_id,
                    definition=definition,
                    definition_digest=digest(definition),
                    budget=RunBudgetLimits().to_dict(),
                ),
                logical_record(
                    "op_planned",
                    sid="root",
                    tid=turn_id,
                    oid="tool/batch",
                    op_kind="tool",
                    purpose=None,
                    request=request,
                    request_digest=digest(request),
                    budget_admission={},
                ),
            )
            # Commit the signed fixture prefix before starting the normal batch publication budget.
            with producer._root_publication(("session/append", "root", str(lease.epoch), "1"), duration_ns=15_000_000_000) as tx:
                writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id="root")
                publication = publish_record_content(writer, seed)
                receipt = tx.append("root", lease=lease, expected_seq=1, commit_id="parent-plan", records=publication.records)
                link_declared_record_content(writer, resolve_record_content_links(publication.links, receipt.record_sequences))
            expected_head, expected_digest = store.verify_ledger("root")
            assert _pending_publication(publication_authority["path"]) is None
            if cut == "after_parent_append":
                retained_parent.update(row.allocation_id for row in journal.scoped_allocations(TENANT, ("root",)))
            scope = _Scope(lease, runtime, now_ms=_lease_anchor_now_ms(producer, "root", lease, runtime.clock))
            kernel = _Driver(producer, "root", runtime, scope)
            stored_plan = kernel.state.operations["tool/batch"].attempts[1].plan
            plan = kernel.hydrate_plan(stored_plan)

            def admit(actual_plan):
                assert actual_plan.record_id == stored_plan.record_id
                assert producer.read("root", limit=1).head_seq == expected_head
                for child_id in child_ids:
                    store._rows("INSERT INTO host_child VALUES (%s)", (child_id,))
                return tuple(ChildSession(fixture_child_spec(producer, "root", child_id), "work") for child_id in child_ids)

            started = kernel.record(
                "op_started",
                {
                    "dispatch_id": "tool/batch/1",
                    "authorization_version": runtime.handler_version,
                    "epoch": lease.epoch,
                    "mode": "provider",
                },
                plan,
            )
            host = _DispatchHost(kernel, binding=admit)
            admission = AdmitChildren([started], plan, None, None, stored_plan)
            if cut == "second_child_put":
                monkeypatch.setattr(upload, "execute", lose_second_put)
                with pytest.raises(CiphertextTemporarilyUnavailable) as error:
                    host._handle(admission)
                assert error.value.may_have_dispatched is True
            else:
                monkeypatch.setattr(SQLSessionTx, "append", after_parent_append)
                with pytest.raises(RuntimeError, match="cut after parent child-admission append"):
                    host._handle(admission)
            assert store.list_sessions() == ("root",)
            assert store._rows("SELECT session_id FROM host_child") == []
            assert not any(record.record.kind == "op_parked" for record in store.read("root").records)
            assert store.verify_ledger("root") == (expected_head, expected_digest)
            pending = _pending_publication(publication_authority["path"])
            allocations = journal.scoped_allocations(TENANT, ("root",))
            keys = staged_keys or journal.scoped_key_intents(TENANT, child_ids)
            assert {(key.intent.session_id, key.intent.admission_root_id, key.intent.admission_id) for key in keys} == {
                (sid, "root", _child_admission_id(stored_plan.record_id)) for sid in child_ids
            }
            for xid in xids:
                assert store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) == ("aborted",)
            if cut == "after_parent_append":
                assert pending is None
                assert staged_parent and parent_claims == {(allocation_id, True, None) for allocation_id in staged_parent}
                assert not journal.scoped_key_intents(TENANT, child_ids)
                assert all(provider._verify_exact_retirement(key.intent, require_owned=True) for key in staged_keys)
                stored = {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]}
                assert {entry.owner.session_id for entry in allocations} == {"root"}
                assert stored == {objects.objects._key(entry.allocation_id) for entry in allocations}
                assert not stored.intersection(objects.objects._key(entry.allocation_id) for entry in staged_allocations)
            else:
                _, lease_epoch, _ = store.lease_status("root")
                assert json.loads(pending) == ["session/append", "root", str(lease_epoch), str(expected_head)]
                assert {entry.owner.session_id for entry in allocations if entry.owner is not None} >= set(child_ids)
                assert any(not entry.put_confirmed for entry in allocations) == (cut == "second_child_put")
                assert all(provider._verify_exact_retirement(key.intent) is None for key in keys)
                if cut == "second_child_put":
                    (lost_id,) = lost_puts
                    assert {entry.allocation_id for entry in allocations if not entry.put_confirmed} == {lost_id}
                if cut == "cleanup_ack_lost":
                    (lost_key,) = lost_deletes
                    entry = journal.get(bytes.fromhex(lost_key.removeprefix(prefix)))
                    assert entry.state == "reaping" and entry.put_confirmed and not entry.delete_confirmed
                    assert lost_key not in {row["Key"] for row in inspector.list_objects_v2(Bucket=bucket)["Contents"]}
                if cut in {"cleanup_rollback", "cleanup_connect_budget"}:
                    assert all(journal.get(entry.allocation_id) == entry for entry in staged_allocations)
                if cut == "cleanup_rollback":
                    (claim_id,) = rolled_back_claims
                    assert claim_id in {entry.allocation_id for entry in staged_allocations}
                if cut == "cleanup_connect_budget":
                    assert journal_errors == ["PostgreSQL rollback journal connect budget expired"]
        if cut == "after_parent_append":
            assert producer.release(lease)
            actor = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            assert deletion.purge_session(TENANT, "root", actor=actor).session_ids == ("root",)
            assert _pending_publication(publication_authority["path"]) is None
    if cut == "after_parent_append":
        with _reopen_fixture_primary(object_primary, publication_authority, signer) as reopened:
            assert reopened.list_sessions() == ()
            tombstone = reopened._tombstone("root")
            assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
            assert (tombstone.final_seq, tombstone.chain_digest) == (expected_head, expected_digest)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_postgres_s3_leased_append_waits_for_heartbeat_generation_settlement(object_primary, publication_authority):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("object-model-contention", Ed25519PrivateKey.generate())
    settling, waiting, allow_settlement = Event(), Event(), Event()
    lock = objects._publication_lock
    observed_lock = Mock(wraps=lock)
    reserve_publication = objects.reserve_publication
    assert reserve_publication is not None

    def acquire(*, timeout):
        if timeout > 0 and lock.locked():
            waiting.set()
        return lock.acquire(timeout=timeout)

    observed_lock.acquire.side_effect = acquire

    def reserve(operation):
        settle = reserve_publication(operation)
        if json.loads(operation)[0] != "session/lease-renew":
            return settle

        def pause_before_settlement():
            settling.set()
            assert allow_settlement.wait(10)
            settle()

        return pause_before_settlement

    objects = replace(objects, reserve_publication=reserve, _publication_lock=observed_lock)
    open_store = partial(PostgresStore.s3_tenant_standalone, dsn, objects=objects, key_provider=provider)
    with open_store() as store, open_store() as contender, ThreadPoolExecutor(max_workers=2) as threads:
        store.configure_input_admission(signer)
        contender.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver, closing(SessionDriver(store=contender)) as peer:
            driver.create("root", "/fixture")
            driver.push("root", InboxItem("message", "user", {"content": "go"}))
            assert isinstance(driver.store, _ContentSessionStoreAdapter)
            contender_store = peer.store
            assert isinstance(contender_store, _ContentSessionStoreAdapter)
            lease = driver.store._claim_object_root("root", owner="worker", ttl_ms=60_000)
            assert lease is not None

            def append():
                with contender_store._leased_object_publication(lease, 1, monotonic_ns() + 5_000_000_000, monotonic_ns):
                    assert _pending_publication(publication_authority["path"]) is None

            heartbeat = threads.submit(driver.store.renew, lease, ttl_ms=60_000)
            try:
                assert settling.wait(10)
                assert json.loads(_pending_publication(publication_authority["path"])) == [
                    "session/lease-renew",
                    "root",
                    str(lease.epoch),
                ]
                publication = threads.submit(append)
                assert waiting.wait(10)
                assert not publication.done()
            finally:
                allow_settlement.set()
            heartbeat.result(timeout=5)
            publication.result(timeout=5)
            assert _pending_publication(publication_authority["path"]) is None
            assert driver.store.release(lease)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_unknown_postgres_s3_model_result_put_keeps_the_generation_pending(object_primary, publication_authority, monkeypatch):
    owner, dsn, _, provider, objects, transport, _, _ = object_primary
    register, active = publication_authority["generation"]
    signer = Ed25519LedgerSigner("object-model-ledger", Ed25519PrivateKey.generate())
    observed = Event()
    execute = transport.execute

    def lose_result_reply(request, **kwargs):
        try:
            return execute(request, **kwargs)
        except _S3TransportTimeout:
            observed.set()
            raise

    monkeypatch.setattr(transport, "execute", lose_result_reply)

    def complete(_request):
        transport.fail = True
        return LLMResponse("unconfirmed-managed-model-response")

    model = ScriptedModelProvider.from_callback("scripted", "m", complete)
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            driver.start("root", Agent("fixture", "Return a response.", model="m"), RunConfig(model_provider=model), "go")
            assert observed.wait(35)
            driver._worker.wait_idle(timeout=15)
        head = store.verify_ledger("root")
        assert store._one("SELECT kind FROM sk_record WHERE session_id='root' AND seq=%s", (head[0],)) == ("op_started",)
        assert not store._rows("SELECT seq FROM sk_record WHERE kind='op_completed'")
        assert json.loads(_pending_publication(publication_authority["path"]))[:2] == ["session/append", "root"]
        journal = objects.journal._key_retirement_journal
        (uncertain,) = [entry for entry in journal.scoped_allocations(TENANT, ("root",)) if not entry.put_confirmed]
        monkeypatch.setattr(_postgres_allocation_journal, "CLOCK", str(uncertain.pin_until_ms))
        assert not store.collect_s3_orphan(TENANT, uncertain.allocation_id)
        assert journal.get(uncertain.allocation_id) == uncertain
        assert json.loads(_pending_publication(publication_authority["path"]))[:2] == ["session/append", "root"]
        with pytest.raises(ContentUnavailable, match="still owns publication"):
            owner._drain_s3_for_reopen(
                objects=objects,
                key_provider=provider,
                register=register,
                active=active,
                check_host_fence=lambda: None,
            )


def _planned_reopen_child(channel, config, journal, publisher, baseline, host_fence):
    import psycopg

    def check_fence():
        if not host_fence.is_set():
            raise ContentUnavailable("test host lost storage writer exclusion")

    key = Ed25519PrivateKey.from_private_bytes(config["ledger_key"])
    signer = Ed25519LedgerSigner("reopen-ledger", key)
    register = _RestoreGenerationRegister(
        config["register"],
        installation_id=journal.identity.database_id,
        tenant_id=TENANT,
        verifier=Ed25519PublicKey.from_public_bytes(config["authority_key"]),
    )
    endpoint = config["endpoint"]
    policy_client = partial(
        _client, endpoint, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    )
    with (
        PostgresStore.schema_admin_standalone(config["owner"]) as owner,
        psycopg.connect(config["tenant"], autocommit=True) as tenant,
        psycopg.connect(config["journal"], autocommit=True) as journal_admin,
        closing(LocalKeyProvider(b"p" * 32, state_path=config["provider"])) as provider,
        S3ProcessTransport(publisher, endpoint_url=endpoint) as upload,
        S3ProcessTransport(policy_client, endpoint_url=endpoint) as policy,
    ):
        channel.send(owner._s3_publication_target_id())
        assert channel.poll(45)
        manifest = channel.recv()
        transport = _LosePutAck(upload)
        reopen = partial(
            owner._reopen_s3_content,
            journal=journal,
            transport=transport,
            bucket=config["bucket"],
            key_provider=provider,
            allocation_policy=(config["issuer"], policy),
            register=register,
            baseline=baseline,
            manifest=manifest,
            tenant_connection=tenant,
            journal_connection=journal_admin,
            verifier=signer,
            deadline_ns=monotonic_ns() + 25_000_000_000,
            check_host_fence=check_fence,
        )
        activate_drained = register._activate_drained

        def lose_fence_before_commit(*args, **kwargs):
            host_fence.clear()
            try:
                return activate_drained(*args, **kwargs)
            finally:
                host_fence.set()

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(register, "_activate_drained", lose_fence_before_commit)
            with pytest.raises(ContentUnavailable, match="lost storage writer exclusion"):
                reopen()
        assert register.seal_ticket() == baseline.ticket
        objects, active = reopen(deadline_ns=monotonic_ns() + 25_000_000_000)
        with PostgresStore.s3_tenant_standalone(config["tenant"], objects=objects, key_provider=provider) as store:
            store.configure_input_admission(signer)
            with closing(SessionDriver(store=store)) as driver:
                assert store.verify_ledger("root", expected_head=config["head"]) == config["head"]
                (old,) = store.peek_inbox("root")
                ref = ContentRef.from_dict(old.item.payload["content"])
                assert driver.read_input_content("root", "old", ref) == "retained before process restart"
                assert driver.push("root", InboxItem("old", "user", {"content": "retained before process restart"})).replayed
                assert not driver.push("root", InboxItem("new", "user", {"content": "published after process restart"})).replayed
                store.verify_ledger("root", expected_head=config["head"])
                assert [(item.input_seq, item.item.input_id) for item in store.peek_inbox("root")] == [(1, "old"), (2, "new")]
                proof = store.peek_inbox("root")[1].item.admission_proof
                assert proof is not None and proof["admission_key_id"] == "reopen-ledger"

                transport.fail = True
                with pytest.raises(CiphertextTemporarilyUnavailable) as failure:
                    driver.push("root", InboxItem("unknown", "user", {"content": "unconfirmed after restart"}))
                assert failure.value.may_have_dispatched
                assert store.read_input("root", "unknown") is None
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    owner._drain_s3_for_reopen(
                        objects=objects,
                        key_provider=provider,
                        register=register,
                        active=active,
                        check_host_fence=check_fence,
                    )
        channel.send(active)
        channel.close()


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_planned_postgres_owner_process_restart_reuses_verified_original_storage(object_primary, publication_authority):
    import psycopg

    owner, dsn, _, provider, objects, transport, _, bucket = object_primary
    register, active = publication_authority["generation"]
    authority_key = publication_authority["signing_key"]
    ledger_key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("reopen-ledger", ledger_key)
    verifier = Ed25519LedgerVerifier({"reopen-ledger": ledger_key.public_key()})
    context = get_context("spawn")
    host_fence = context.Event()
    host_fence.set()

    def check_fence():
        if not host_fence.is_set():
            raise ContentUnavailable("test host lost storage writer exclusion")

    def sign(manifest):
        return replace(manifest, signature=authority_key.sign(manifest.signing_bytes()))

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/retained")
            assert not driver.push("root", InboxItem("old", "user", {"content": "retained before process restart"})).replayed
            head = store.verify_ledger("root")

    config = {
        "owner": owner._conninfo,
        "tenant": dsn,
        "journal": publication_authority["journal_dsn"],
        "register": publication_authority["path"],
        "provider": provider._state_path,
        "issuer": publication_authority["issuer_path"],
        "bucket": bucket,
        "endpoint": transport.endpoint_url,
        "authority_key": authority_key.public_key().public_bytes_raw(),
        "ledger_key": ledger_key.private_bytes_raw(),
        "head": head,
    }
    initial = publication_authority["manifest"]
    with (
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(config["journal"], autocommit=True) as journal,
        PostgresStore.schema_admin_standalone(config["owner"]) as premature,
    ):
        reopen = partial(
            premature._reopen_s3_content,
            journal=objects.journal,
            transport=transport,
            bucket=bucket,
            key_provider=provider,
            allocation_policy=(config["issuer"], publication_authority["policy"]),
            register=register,
            tenant_connection=tenant,
            journal_connection=journal,
            verifier=verifier,
            deadline_ns=monotonic_ns() + 25_000_000_000,
            check_host_fence=check_fence,
        )
        with pytest.raises(ContentUnavailable, match="not drained"):
            reopen(baseline=initial, manifest=initial)
        drain = partial(
            owner._drain_s3_for_reopen,
            objects=objects,
            key_provider=provider,
            register=register,
            active=active,
            check_host_fence=check_fence,
        )
        ticket = drain()
        collect = partial(
            owner._s3_reopen_baseline,
            objects=objects,
            key_provider=provider,
            register=register,
            ticket=ticket,
            tenant_connection=tenant,
            journal_connection=journal,
            verifier=verifier,
            deadline_ns=monotonic_ns() + 25_000_000_000,
            check_host_fence=check_fence,
        )
        host_fence.clear()
        with pytest.raises(ContentUnavailable, match="lost storage writer exclusion"):
            collect()
        host_fence.set()
        with pytest.raises(ContentUnavailable, match="generation is no longer active"):
            drain()
        baseline = sign(collect())
        with pytest.raises(ContentUnavailable, match="baseline or target"):
            reopen(baseline=baseline, manifest=sign(replace(baseline, target_id=active.target_id)))
        target = premature._s3_publication_target_id()
        desired = sign(replace(baseline, target_id=target))
        with pytest.raises(ContentUnavailable, match="baseline or target"):
            reopen(baseline=sign(replace(baseline, target_id="planned-postgres:other")), manifest=desired)
        host_fence.clear()
        with pytest.raises(ContentUnavailable, match="lost storage writer exclusion"):
            reopen(baseline=baseline, manifest=desired)
        host_fence.set()
        with pytest.raises(ContentUnavailable, match="old owner to exit"):
            reopen(baseline=baseline, manifest=desired)
    with (
        pytest.raises(ContentUnavailable, match="generation is no longer active"),
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider),
    ):
        pytest.fail("the drained activation stayed available")
    owner.connection.close()
    provider.close()

    parent, child = context.Pipe()
    process = context.Process(
        target=_planned_reopen_child,
        args=(child, config, objects.journal, publication_authority["publisher"], baseline, host_fence),
    )
    process.start()
    child.close()
    try:
        assert parent.poll(45)
        target = parent.recv()
        assert target != active.target_id
        parent.send(sign(replace(baseline, target_id=target)))
        assert parent.poll(60)
        successor = parent.recv()
        process.join(10)
        assert process.exitcode == 0
        assert successor.generation > active.generation and successor.target_id == target
        assert _pending_publication(config["register"]) == '["session/input","root","unknown"]'
        with pytest.raises(ContentUnavailable, match="still owns publication"):
            register.drain(successor)
    finally:
        parent.close()
        if process.is_alive():
            process.kill()
            process.join(10)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_sealed_postgres_backup_requires_current_storage_evidence(
    object_primary, publication_authority, postgres_admin_dsn, monkeypatch, tmp_path
):
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    owner, dsn, foreign_dsn, provider, objects, transport, _, _ = object_primary
    register, active = publication_authority["generation"]
    signing_key = publication_authority["signing_key"]
    ledger_key = Ed25519PrivateKey.generate()
    input_key = Ed25519PrivateKey.generate()
    deletion_key = Ed25519PrivateKey.generate()
    ledger_public = {"retained-ledger": ledger_key.public_key()}
    input_public = {"input-ledger": input_key.public_key()}
    deletion_public = {"deletion-ledger": deletion_key.public_key()}
    verifier = Ed25519LedgerVerifier({**ledger_public, **input_public, **deletion_public})
    open_store = partial(PostgresStore.s3_tenant_standalone, objects=objects, key_provider=provider)
    ticket = None

    def check_fence():
        if ticket is None:
            register._require_active(active, scope=(objects.journal.identity.database_id, TENANT), target_id=active.target_id)
        else:
            assert register.seal_ticket() == ticket

    def observe_objects(primary, snapshot, key_provider=provider):
        return PostgresStore._restore_object_evidence(
            primary,
            objects=objects,
            provider=key_provider,
            snapshot=snapshot,
            verifier=verifier,
            deadline_ns=monotonic_ns() + 20_000_000_000,
            check_fence=check_fence,
        )

    def observe(candidate_dsn):
        with (
            psycopg.connect(candidate_dsn, autocommit=True) as primary,
            psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal,
        ):
            snapshot = _restore_journal_snapshot(journal, identity=objects.journal.identity, tenant_id=TENANT)
            objects_digest, provider_digest = observe_objects(primary, snapshot)
            return _RestoreEvidence(
                primary=PostgresStore._restore_primary_digest(primary, objects=objects, verifier=verifier),
                journal=snapshot.digest,
                provider=provider_digest,
                objects=objects_digest,
            )

    stale_key_path = tmp_path / "unretired-provider.sqlite"
    with open_store(dsn) as store, closing(SessionDriver(store=store)) as driver:
        store.configure_input_admission(Ed25519LedgerSigner("retained-ledger", ledger_key))
        driver.create("retained", "/retained")
        stale = observe(dsn)
        store.configure_input_admission(Ed25519LedgerSigner("input-ledger", input_key, retired_keys=ledger_public))
        assert not driver.push("retained", InboxItem("durable", "user", {"content": "retained after backup"})).replayed
        (retained_input,) = store.peek_inbox("retained")
        ref = ContentRef.from_dict(retained_input.item.payload["content"])
        assert driver.read_input_content("retained", "durable", ref) == "retained after backup"
        driver.create("purged", "/purged")
        (purged_key,) = objects.journal.key_intents_for_admission(TENANT, "purged", "purged", "session/create")
        with closing(sqlite3.connect(stale_key_path)) as backup:
            provider._state_connection().backup(backup)
        actor = Principal.from_dict(store.read("purged").records[0].record.payload["principal"])
        store.configure_input_admission(
            Ed25519LedgerSigner("deletion-ledger", deletion_key, retired_keys={**ledger_public, **input_public})
        )
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        assert deletion.purge_session(TENANT, "purged", actor=actor).authenticity == "signed"
        assert not store._rows("SELECT 1 FROM sk_session WHERE session_id='purged'")
        assert not objects.journal.key_intents_for_admission(TENANT, "purged", "purged", "session/create")
        retirement = provider._verify_exact_retirement(purged_key.intent)
        assert retirement is not None

    ticket = register.drain(active)
    current = observe(dsn)
    with (
        psycopg.connect(dsn, autocommit=True) as primary,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal,
    ):
        for incomplete_keys in ({**ledger_public, **deletion_public}, {**ledger_public, **input_public}):
            with pytest.raises(ContentUnavailable, match="primary evidence could not be verified"):
                PostgresStore._restore_primary_digest(primary, objects=objects, verifier=Ed25519LedgerVerifier(incomplete_keys))
        with primary.transaction(), pytest.raises(ContentUnavailable, match="idle tenant connection"):
            PostgresStore._restore_primary_digest(primary, objects=objects, verifier=verifier)
        snapshot = _restore_journal_snapshot(journal, identity=objects.journal.identity, tenant_id=TENANT)
        allocations = snapshot.allocations
        with pytest.raises(ContentUnavailable, match="independent owner evidence"):
            observe_objects(primary, replace(snapshot, allocations=allocations[1:]))
        with pytest.raises(ContentUnavailable, match="unconfirmed object"):
            observe_objects(
                primary, replace(snapshot, allocations=(replace(allocations[0], put_confirmed=False), *allocations[1:]))
            )
        with (
            closing(LocalKeyProvider(b"p" * 32, state_path=stale_key_path)) as stale_provider,
            pytest.raises(ContentUnavailable, match="owner or retirement receipt does not match"),
        ):
            observe_objects(primary, snapshot, stale_provider)
        retired = replace(purged_key, state="retired", evidence_id=retirement)
        assert observe_objects(primary, replace(snapshot, key_intents=(*snapshot.key_intents, retired))) == (
            current.objects,
            current.provider,
        )
        for invalid in (purged_key, replace(retired, evidence_id="different-terminal-receipt")):
            with pytest.raises(ContentUnavailable, match="retirement is unresolved"):
                observe_objects(primary, replace(snapshot, key_intents=(*snapshot.key_intents, invalid)))

        execute = transport.execute

        def fault_read(request, *, lost, **kwargs):
            reply = execute(request, **kwargs)
            if request.operation == "get_object":
                if lost:
                    raise _S3TransportTimeout(may_have_dispatched=True)
                assert reply.body
                reply = replace(reply, body=bytes([reply.body[0] ^ 1]) + reply.body[1:])
            return reply

        with monkeypatch.context() as patch:
            for lost, error in ((True, CiphertextTemporarilyUnavailable), (False, ContentIntegrityError)):
                patch.setattr(transport, "execute", partial(fault_read, lost=lost))
                with pytest.raises(error):
                    observe_objects(primary, snapshot)
    with (
        psycopg.connect(foreign_dsn, autocommit=True) as foreign,
        pytest.raises(ContentUnavailable, match="primary evidence could not be verified"),
    ):
        PostgresStore._restore_primary_digest(foreign, objects=objects, verifier=verifier)

    source_database = owner.connection.info.dbname
    owner.connection.close()
    backup = f"vvsk_backup_{uuid4().hex}"
    backup_admin = make_conninfo(postgres_admin_dsn, dbname=backup)
    backup_tenant = make_conninfo(dsn, dbname=backup)
    with psycopg.connect(postgres_admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {} TEMPLATE {}").format(sql.Identifier(backup), sql.Identifier(source_database)))
        try:
            with PostgresStore.schema_admin_standalone(backup_admin) as candidate:
                observed = observe(backup_tenant)
                assert observed == current
                assert register.seal_ticket() == ticket
                target_id = candidate._s3_publication_target_id()
                manifest = _RestoreManifest(objects.journal.identity.database_id, TENANT, ticket, target_id, current, b"")
                manifest = replace(manifest, signature=signing_key.sign(manifest.signing_bytes()))
                register.seal(manifest)
                for component in ("primary", "journal", "provider", "objects"):
                    with pytest.raises(ContentUnavailable, match="component evidence"):
                        register.activate(
                            manifest, target_id=target_id, observed=replace(observed, **{component: getattr(stale, component)})
                        )
                with pytest.raises(ContentUnavailable, match="target or component evidence"):
                    register.activate(manifest, target_id=active.target_id, observed=observed)
                assert register.activate(manifest, target_id=target_id, observed=observed).generation > active.generation
                with pytest.raises(ContentUnavailable, match="original current primary"), open_store(backup_tenant):
                    pytest.fail("evidence for a backup granted its tenant the original live activation")
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(backup)))


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
def test_registered_postgres_holds_generation_between_acknowledged_deletion_commits(
    object_primary, publication_authority, monkeypatch
):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    open_store = partial(PostgresStore.s3_tenant_standalone, dsn, objects=objects, key_provider=provider)
    with (
        open_store() as store,
        open_store() as observer,
        closing(SessionDriver(store=store)) as driver,
        closing(SessionDriver(store=observer)) as competing_driver,
    ):
        store.configure_input_admission(signer)
        observer.configure_input_admission(signer)
        driver.create("root", "/fixture")
        actor = Principal.from_dict(store.read("root").records[0].record.payload["principal"])
        key_id = store._one("SELECT key_id FROM sk_session_key WHERE session_id='root'")[0]
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        with pytest.raises(ContentCleanupUnavailable, match="requires an isolated root"):
            deletion.forget_session(TENANT, "missing", actor=actor)
        assert _pending_publication(path) is None
        reserve = register._reserve_deletion_fence
        committed = []

        def probe_after_acknowledged_fence(activation, operation_id):
            after_commit = reserve(activation, operation_id)

            def observe():
                after_commit()
                tombstone = observer._tombstone("root")
                assert tombstone is not None and tombstone.state is TombstoneState.PENDING
                observer._verify_tombstone_object(tombstone, signer, allow_unsigned=False)
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    register.drain(active)
                assert _pending_publication(path) == operation_id
                with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                    competing_driver.create("blocked", "/blocked")
                assert observer._tombstone("root") == tombstone
                committed.append(tombstone)

            return observe

        monkeypatch.setattr(register, "_reserve_deletion_fence", probe_after_acknowledged_fence)
        with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
            deletion.forget_session(TENANT, "root", actor=actor)
        assert committed == [observer._tombstone("root")]
        retired = objects.journal.get_key_intent(objects.provider_instance_id, key_id)
        assert retired is not None and retired.state == "retired"
        assert provider._verify_exact_retirement(retired.intent) == retired.evidence_id
        assert _pending_publication(path) is None
        register.drain(active)


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
@pytest.mark.parametrize(("operation", "cut"), [("forget", "signing_timeout"), ("purge", "after_fence_commit")])
def test_registered_postgres_resumes_the_original_deletion_fence(
    object_primary, publication_authority, monkeypatch, operation, cut
):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    open_store = partial(PostgresStore.s3_tenant_standalone, dsn, objects=objects, key_provider=provider)
    with open_store() as store, open_store() as observer:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            actor = Principal.from_dict(store.read("root").records[0].record.payload["principal"])
            key_id = store._one("SELECT key_id FROM sk_session_key WHERE session_id='root'")[0]
            contents = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            request = deletion.forget_session if operation == "forget" else deletion.purge_session

            if cut == "signing_timeout":
                authority = deletion._authority

                class TimedOutSigner:
                    def __init__(self, bound):
                        self.key_id = bound.key_id
                        self.sign = bound.sign

                    def _sign_with_budget(self, _message, budget):
                        with budget(reserve_ns=250_000_000):
                            raise KeyUnavailable("fixture tombstone signing timed out")

                def use_timed_out_signer(scoped):
                    original = authority(scoped)
                    return replace(original, bound=TimedOutSigner(original.bound))

                with monkeypatch.context() as patch, pytest.raises(KeyUnavailable, match="tombstone signing timed out"):
                    patch.setattr(deletion, "_authority", use_timed_out_signer)
                    request(TENANT, "root", actor=actor)
                committed = observer._tombstone("root")
                assert committed is None
                assert observer._one("SELECT deletion_state FROM sk_session WHERE session_id='root'") == ("live",)
            else:
                reserve = register._reserve_deletion_fence

                def lose_fence_settlement(*args):
                    reserve(*args)

                    def interrupted():
                        assert observer._one("SELECT deletion_state FROM sk_session WHERE session_id='root'") == ("purging",)
                        raise ContentUnavailable("fixture interruption before deletion fence settlement")

                    return interrupted

                with (
                    monkeypatch.context() as patch,
                    pytest.raises(ContentUnavailable, match="interruption before deletion fence"),
                ):
                    patch.setattr(register, "_reserve_deletion_fence", lose_fence_settlement)
                    request(TENANT, "root", actor=actor)
                committed = observer._tombstone("root")
                assert committed is not None and committed.state is TombstoneState.PENDING
                observer._verify_tombstone_object(committed, signer, allow_unsigned=False)

            pending = _pending_publication(path)
            assert pending is not None and pending.startswith(f'["session/deletion-fence","{operation}","root",')
            with pytest.raises(ContentUnavailable, match="still owns publication"):
                register.drain(active)
            with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                driver.create("blocked", "/blocked")
            if committed is None:
                with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                    request(TENANT, "root", actor=replace(actor, subject_id="other"))
                assert observer._tombstone("root") is None
            else:
                with pytest.raises(ContentCleanupUnavailable, match="requires the original pending deletion"):
                    request(TENANT, "root", actor=replace(actor, subject_id="other"))
            assert _pending_publication(path) == pending

            with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
                request(TENANT, "root", actor=actor)
            tombstone = observer._tombstone("root")
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            observer._verify_tombstone_object(tombstone, signer, allow_unsigned=False)
            if committed is not None:
                assert tombstone == committed
            intent = objects.journal.get_key_intent(objects.provider_instance_id, key_id)
            assert intent is not None and intent.state == "retired"
            assert provider._verify_exact_retirement(intent.intent) == intent.evidence_id
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == contents
            assert _pending_publication(path) is None
            register.drain(active)


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
@pytest.mark.parametrize(
    ("operation", "cut"), [("forget", "none"), ("purge", "none"), ("forget", "provider_failure"), ("purge", "lost_reply")]
)
def test_registered_postgres_retires_only_the_exact_fenced_session_key(
    object_primary, publication_authority, monkeypatch, operation, cut
):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    session_id = "root"
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create(session_id, "/fixture")
            driver.create("neighbor", "/neighbor")
            record = store.read(session_id).records[0].record
            actor = Principal.from_dict(record.payload["principal"])
            key_id, wrapped_key = store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id=%s", (session_id,))
            old_key = WrappedDataKey(TENANT, session_id, key_id, wrapped_key)
            neighbor_key = WrappedDataKey(
                TENANT, "neighbor", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='neighbor'")
            )
            assert len(provider.unwrap(TENANT, session_id, old_key)) == 32
            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            object_rows = "SELECT content_id,object_locator FROM sk_content WHERE session_id=%s ORDER BY content_id"
            sql_objects = store._rows(object_rows, (session_id,))
            assert sql_objects
            scoped_allocations = objects.journal._key_retirement_journal.scoped_allocations(TENANT, (session_id,))
            assert {entry.owner.content_id for entry in scoped_allocations if entry.put_confirmed} == {
                content_id for content_id, _ in sql_objects
            }
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            request = deletion.forget_session if operation == "forget" else deletion.purge_session
            retire = provider._retire_exact_key

            def interrupt_retirement(intent):
                assert (intent.tenant_id, intent.session_id, intent.key_id) == (TENANT, session_id, key_id)
                if cut == "lost_reply":
                    retire(intent)
                    raise KeyUnavailable("fixture retirement reply lost")
                return KeyDestroyOutcome(False, KeyDestroyStatus.KEY_UNAVAILABLE, None, "fixture provider unavailable")

            if cut != "none":
                expected_error = (
                    pytest.raises(KeyUnavailable, match="fixture retirement reply lost")
                    if cut == "lost_reply"
                    else pytest.raises(ContentCleanupUnavailable, match="retirement is unconfirmed")
                )
                with monkeypatch.context() as patch:
                    patch.setattr(provider, "_retire_exact_key", interrupt_retirement)
                    with expected_error:
                        request(TENANT, session_id, actor=actor)
                pending = store._tombstone(session_id)
                assert pending is not None and pending.state is TombstoneState.PENDING
                key_intent = objects.journal.get_key_intent(objects.provider_instance_id, key_id)
                assert key_intent is not None and key_intent.state == "reaping"
                reserved = _pending_publication(path)
                assert reserved is not None
                with pytest.raises(ContentUnavailable, match="still owns publication"):
                    register.drain(active)
                with pytest.raises(ContentCleanupUnavailable, match="requires the original pending deletion"):
                    request(TENANT, session_id, actor=replace(actor, subject_id="other"))
                with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                    driver.create("blocked", "/blocked")
                assert _pending_publication(path) == reserved
                if cut == "provider_failure":
                    assert len(provider.unwrap(TENANT, session_id, old_key)) == 32
                else:
                    with pytest.raises(KeyUnavailable):
                        provider.unwrap(TENANT, session_id, old_key)

            for _ in range(2):
                with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
                    request(TENANT, session_id, actor=actor)
                assert _pending_publication(path) is None
                tombstone = store._tombstone(session_id)
                assert tombstone is not None and tombstone.state is TombstoneState.PENDING
                store._verify_tombstone_object(tombstone, signer, allow_unsigned=False)
                assert store._one("SELECT state FROM sk_session_key WHERE session_id=%s", (session_id,)) == ("destroying",)
                key_intent = objects.journal.get_key_intent(objects.provider_instance_id, key_id)
                assert key_intent is not None and key_intent.state == "retired"
                assert provider._verify_exact_retirement(key_intent.intent) == key_intent.evidence_id
                with pytest.raises(KeyUnavailable):
                    provider.unwrap(TENANT, session_id, old_key)
            assert len(provider.unwrap(TENANT, "neighbor", neighbor_key)) == 32
            assert store._rows(object_rows, (session_id,)) == sql_objects
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before
            register.drain(active)


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
@pytest.mark.parametrize("cut", ["grafted_locator", "unconfirmed_orphan"])
def test_signed_postgres_deletion_preserves_uncertain_object_inventory(object_primary, publication_authority, cut):
    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    journal = objects.journal
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            driver.create("neighbor", "/neighbor")
            actor = Principal.from_dict(store.read("root").records[0].record.payload["principal"])
            key = WrappedDataKey(
                TENANT, "root", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'")
            )
            locate = "SELECT content_id,object_locator FROM sk_content WHERE session_id=%s ORDER BY content_id LIMIT 1"
            content_id, original = store._one(locate, ("root",))
            graft = "UPDATE sk_content SET object_locator=%s WHERE tenant_id=%s AND session_id='root' AND content_id=%s"
            if cut == "grafted_locator":
                _, foreign_locator = store._one(locate, ("neighbor",))
                owner.connection.execute(graft, (foreign_locator, TENANT, content_id))
            else:
                (intent,) = journal.key_intents_for_admission(TENANT, "root", "root", "session/create")
                orphan_id = uuid4().bytes + uuid4().bytes
                assert journal.reserve(orphan_id, pin_until_ms=journal._pin_until_ms(5000))
                orphan_owner = objects._owner(intent.intent, "orphan")
                assert journal.bind(orphan_id, orphan_owner, reservation_etag='"uncertain-marker"')
                assert journal.get_owned(orphan_id, orphan_owner, published=True) is None

            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            for _ in range(2):
                expected = "missing a confirmed primary locator" if cut == "grafted_locator" else "unconfirmed ciphertext PUT"
                with pytest.raises(ContentCleanupUnavailable, match=expected):
                    deletion.forget_session(TENANT, "root", actor=actor)
                tombstone = store._tombstone("root")
                assert tombstone is not None and tombstone.state is TombstoneState.PENDING
                store._verify_tombstone_object(tombstone, signer, allow_unsigned=False)
                assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before
                pending = _pending_publication(path)
                if cut == "grafted_locator":
                    assert pending is not None and pending.startswith('["session/deletion-fence","forget","root",')
                    with pytest.raises(ContentUnavailable, match="still owns publication"):
                        register.drain(active)
                else:
                    assert pending is None
            if cut == "grafted_locator":
                assert len(provider.unwrap(TENANT, "root", key)) == 32
                owner.connection.execute(graft, (original, TENANT, content_id))
                with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
                    deletion.forget_session(TENANT, "root", actor=actor)
            else:
                orphan = journal.get_owned(orphan_id, orphan_owner)
                assert orphan is not None and not orphan.put_confirmed and not orphan.delete_confirmed
            with pytest.raises(KeyUnavailable):
                provider.unwrap(TENANT, "root", key)
            assert _pending_publication(path) is None


def _age_object_retention(driver, scoped, session_id):
    with _root_content_publication(driver.store, ("retention-fixture", session_id)) as tx:
        for consumer in ("events", "app_server", "traces"):
            batch = tx.consumer_batch(session_id, consumer)
            assert batch is not None
            tx.ack(batch)
        for table in ("sk_session", "sk_commit"):
            scoped._rows(f"UPDATE {table} SET created_ms=1 WHERE session_id=%s", (session_id,))


def _wait_for_retention_pins(journal, clock_ms, tenant_id, session_id):
    keys = journal.scoped_key_intents(tenant_id, (session_id,))
    allocations = journal.scoped_allocations(tenant_id, (session_id,))
    expires = max(item.pin_until_ms for item in (*keys, *allocations))
    Event().wait(max(0, expires - clock_ms(0) + 10) / 1_000)


def _object_retention(store, content, driver, storage, journal, clock_ms, inspector, bucket, *, erase=None):
    scoped = store._scoped(driver.tenant_id)
    driver.create("expired", "/expired")
    driver.create("neighbor", "/neighbor")
    _age_object_retention(driver, scoped, "expired")
    actor = Principal.from_dict(scoped.read("expired", limit=1).records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, content)
    sweep = partial(deletion.forget_expired_sessions, driver.tenant_id, retention_days=1, actor=actor, authorize=lambda *_: True)
    allocations = journal.scoped_allocations(driver.tenant_id, ("expired",))
    assert allocations and all(item.put_confirmed for item in allocations)
    root_objects = {storage._key(item.allocation_id) for item in allocations}
    assert sweep() == ((), None)
    assert scoped._tombstone("expired") is None
    _wait_for_retention_pins(journal, clock_ms, driver.tenant_id, "expired")
    receipts, after = sweep() if erase is None else erase(sweep)
    assert after is None and [(r.session_ids, r.authenticity) for r in receipts] == [(("expired",), "signed")]
    tombstone = deletion.read_skeleton(driver.tenant_id, "expired").tombstone
    assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
    assert not journal.scoped_allocations(driver.tenant_id, ("expired",))
    objects = {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]}
    assert objects and not objects.intersection(root_objects)
    assert scoped.read("neighbor", limit=1).records
    assert sweep() == ((), None)
    return sweep, scoped


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_public_postgres_object_thread_resume_rechecks_retained_content(object_primary, publication_authority, monkeypatch):
    from psycopg.pq import TransactionStatus

    _, dsn, _, provider, objects, _, _, _ = object_primary
    upload = objects.objects._transport
    register, active = publication_authority["generation"]
    params = {"threadId": "source"}
    metadata = {"title": "retained resume metadata"}
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("resume-fixture", Ed25519PrivateKey.generate()))
        server = AppServer(
            store=store,
            host=DefaultAppServerHost(agent=Agent("fixture", "Answer.", model="m")),
            transport=ChannelTransport(connection_id="test"),
        )
        with closing(server.kernel):
            send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
            server.processor.process_message("test", {"jsonrpc": "2.0", "method": "initialized"})
            send(server, "start", "thread/start", {"inputId": "source", "metadata": metadata})
            send(server, "unsubscribe", "thread/unsubscribe", params)
            expected = send(server, "read", "thread/read", params)
            assert expected["thread"]["metadata"] == metadata

            execute = upload.execute
            reads = []
            cut_activation = False

            def check_get(request, **kwargs):
                if request.operation != "get_object":
                    return execute(request, **kwargs)
                assert store.connection.info.transaction_status == TransactionStatus.IDLE
                response = execute(request, **kwargs)
                assert response.status == 200
                reads.append(request)
                if cut_activation:
                    register.drain(active)
                return response

            monkeypatch.setattr(upload, "execute", check_get)
            assert send(server, "resume", "thread/resume", params) == expected
            assert reads
            assert server.state_manager.is_subscribed("source", "test")
            send(server, "unsubscribe-again", "thread/unsubscribe", params)

            reads.clear()
            cut_activation = True
            rejected = request(server, "resume-with-revocation", "thread/resume", params)
            assert len(reads) == 1
            assert rejected["error"]["code"] == AppServerErrorCode.INTERNAL_ERROR
            assert "result" not in rejected
            assert not server.state_manager.is_subscribed("source", "test")
            assert store.connection.info.transaction_status == TransactionStatus.IDLE


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("erase", ["source", "destination"])
def test_public_postgres_object_fork_reencrypts_and_retains_either_side(
    object_primary, publication_authority, tmp_path, erase, monkeypatch
):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    register_path = publication_authority["path"]
    policy = publication_authority["policy"]
    clock = objects.clock_ns
    deadline_offset = 0
    objects = replace(objects, clock_ns=lambda: clock() + deadline_offset)
    agent = Agent("fixture", "Answer.", model="m")
    config = RunConfig(
        model_provider=ScriptedModelProvider.from_steps("fixture", "m", [LLMResponse("copied assistant output")]),
        workspace=tmp_path,
    )
    params = {"threadId": "source", "forkId": "copy"}
    destination = "fork/" + digest(["source", "copy"])
    turn_params = {
        "threadId": "source",
        "inputId": "message",
        "expectedTurnId": None,
        "input": [{"type": "text", "text": "copied user message"}],
    }
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        signer = Ed25519LedgerSigner("fork-fixture", Ed25519PrivateKey.generate())
        store.configure_input_admission(signer)
        transport = ChannelTransport(connection_id="test", outbound_capacity=1000)
        server = AppServer(
            store=store,
            host=DefaultAppServerHost(agent=agent, run_config=config),
            transport=transport,
        )
        with closing(server.kernel) as driver:
            send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
            server.processor.process_message("test", {"jsonrpc": "2.0", "method": "initialized"})
            send(server, "start", "thread/start", {"inputId": "source", "cwd": str(tmp_path)})
            server.processor.process_message(
                "test", {"jsonrpc": "2.0", "id": "turn-start", "method": "turn/start", "params": turn_params}
            )
            accepted, completed = None, None
            notices = []
            deadline = monotonic_ns() + 40_000_000_000
            try:
                while accepted is None or completed is None:
                    wire = transport.receive_outbound(timeout=max(0, (deadline - monotonic_ns()) / 1e9))
                    if wire.get("id") == "turn-start":
                        assert "result" in wire, wire
                        accepted = wire["result"]
                    elif wire.get("method") == "turn/completed":
                        completed = wire["params"]
                    elif wire.get("method") == "error/warning":
                        notices.append(wire["params"])
            except Empty:
                state, rows, _ = store.read_state("source")
                pytest.fail(
                    f"turn observation stopped at {state.phase}, last={rows[-1].record.kind}, warnings={notices}; "
                    f"publication={_pending_publication(register_path)!r}; worker={driver._worker.last_error!r}"
                )
            assert accepted["accepted"] and not accepted["replayed"]
            assert completed["turnId"] == accepted["turnId"]
            if completed.get("finalOutput") != "copied assistant output":
                _, rows, _ = store.read_state("source")
                pytest.fail(
                    f"unexpected completion {completed!r}; records={[row.record.kind for row in rows]!r}; "
                    f"warnings={notices!r}; worker={driver._worker.last_error!r}"
                )
            retained = store.read_input("source", "message")
            assert retained is not None and retained.consumed_seq is not None
            assert send(server, "turn-retry", "turn/start", turn_params) == accepted | {"replayed": True}
            assert store.read_input("source", "message") == retained
            assert list(store.read_state("source")[0].turns) == [accepted["turnId"]]
            driver._worker.wait_idle(timeout=15)
            for fork_attempt in range(3):
                submitted = request(server, f"fork-{fork_attempt}", "thread/fork", params)
                if "result" in submitted:
                    created = submitted["result"]
                    break
                pending = _pending_publication(register_path)
                sessions = store.list_sessions()
                staged = journal.scoped_allocations(TENANT, (destination,))
                staged_keys = journal.scoped_key_intents(TENANT, (destination,))
                assert pending is None and sessions == ("source",) and not staged and not staged_keys, (
                    submitted,
                    pending,
                    sessions,
                    [item.put_confirmed for item in staged],
                    [item.state for item in staged_keys],
                )
                assert submitted["error"]["code"] == AppServerErrorCode.INTERNAL_ERROR, submitted
                assert submitted["error"]["message"] == "external persistence deadline expired", submitted
            else:
                pytest.fail(f"fork publication exhausted its pre-admission retries: {submitted!r}")
            assert destination == created["threadId"]
            assert not created["replayed"]
            published = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            assert send(server, "same", "thread/fork", params) == created | {"replayed": True}
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == published
            assert set(store.list_sessions()) == {"source", destination}
            assert request(server, "changed", "thread/fork", params | {"workspace": {}})["error"]["code"] == (
                AppServerErrorCode.SUBMISSION_CONFLICT
            )

            keys, locators = {}, {}
            for sid in ("source", destination):
                row = store.read(sid, limit=1).records[0]
                workspace = ContentRef.from_dict(row.record._payload["workspace"])
                keys[sid] = workspace.key_id
                assert driver.read_record_content(sid, 1, workspace, slot=SESSION_WORKSPACE) == str(tmp_path)
                assert store._rows(
                    "SELECT DISTINCT c.key_id,c.ciphertext IS NULL FROM sk_content_link l JOIN sk_content c "
                    "USING (tenant_id,session_id,content_id) WHERE l.session_id=%s",
                    (sid,),
                ) == [(workspace.key_id, True)]
                locators[sid] = {objects.objects._key(item.allocation_id) for item in journal.scoped_allocations(TENANT, (sid,))}
                assert locators[sid]
            assert keys["source"] != keys[destination]
            assert locators["source"].isdisjoint(locators[destination])
            copied = json.dumps(driver.session_attributes(destination)["seed"]["messages"])
            assert "copied user message" in copied and "copied assistant output" in copied

            forgotten = "source" if erase == "source" else destination
            survivor = destination if erase == "source" else "source"
            root = store.read(forgotten, limit=1).records[0].record._payload
            actor = Principal.from_dict(root["principal"])
            key = WrappedDataKey(
                TENANT, forgotten, *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id=%s", (forgotten,))
            )
            forgotten_head = store.verify_ledger(forgotten)
            survivor_head = store.verify_ledger(survivor)
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            confirm = journal.confirm_bound_delete
            first_confirmed = None
            interruptions = []

            def expire_after_confirmation(claim):
                nonlocal deadline_offset, first_confirmed
                confirmed = confirm(claim)
                if first_confirmed is None:
                    first_confirmed = confirmed.allocation_id
                    deadline_offset += 5_000_000_000
                return confirmed

            with monkeypatch.context() as patch:
                patch.setattr(journal, "confirm_bound_delete", expire_after_confirmation)
                for _ in range(8):
                    try:
                        receipt = deletion.forget_session(TENANT, forgotten, actor=actor)
                        break
                    except KeyUnavailable as exc:
                        if str(exc) != "external persistence deadline expired":
                            raise
                    except ContentCleanupUnavailable as exc:
                        if str(exc.__cause__) != "external allocation policy request did not confirm success":
                            raise
                        policy.close()
                        policy.start()
                    pending = store._tombstone(forgotten)
                    confirmed = {
                        item.allocation_id for item in journal.scoped_allocations(TENANT, (forgotten,)) if item.delete_confirmed
                    }
                    interruptions.append((pending, confirmed, _pending_publication(register_path)))
                    assert store.verify_ledger(survivor) == survivor_head
                else:
                    pytest.fail(f"fork {erase} erasure did not converge: {interruptions!r}")
            assert first_confirmed is not None
            pending, _, operation = next(state for state in interruptions if first_confirmed in state[1])
            assert pending is not None and pending.state is TombstoneState.PENDING and pending.actor == actor
            assert json.loads(operation) == ["session/retire-key", forgotten, key.key_id, pending.signature]
            store._verify_tombstone_object(pending, signer, allow_unsigned=False)
            assert receipt.session_ids == (forgotten,) and receipt.authenticity == "signed"
            complete = store._tombstone(forgotten)
            assert complete is not None and complete.state is TombstoneState.COMPLETE
            assert complete.signature == pending.signature
            store._verify_tombstone_object(complete, signer, allow_unsigned=False)
            assert deletion.read_skeleton(TENANT, forgotten).chain_digest == forgotten_head[1]
            with pytest.raises(KeyUnavailable):
                provider.unwrap(TENANT, forgotten, key)
            assert _pending_publication(register_path) is None
            assert deletion.forget_session(TENANT, forgotten, actor=actor) == receipt
            assert not journal.scoped_allocations(TENANT, (forgotten,))
            present = {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]}
            assert locators[survivor] <= present and locators[forgotten].isdisjoint(present)
            assert store.verify_ledger(survivor) == survivor_head
            if survivor == destination:
                survivor_attributes = driver.session_attributes(survivor)
                assert survivor_attributes["app_server_fork"]["lineage"] == created["lineage"]
                assert json.dumps(survivor_attributes["seed"]["messages"]) == copied
                assert send(server, "after-forget", "thread/fork", params) == created | {"replayed": True}
            else:
                records = store.read(survivor).records
                hydration = hydration_for_session_store(store, survivor)
                terminals = [hydrate_record_payload(row, hydration) for row in records if row.record.kind == "turn_ended"]
                assert "copied assistant output" in json.dumps(terminals)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_public_postgres_object_fork_protects_source_during_retention(object_primary, tmp_path, monkeypatch):
    monkeypatch.setattr("vv_agent.kernel._external_content._ALLOCATION_PIN_MS", 8_000)
    _, dsn, _, provider, objects, _, _, _ = object_primary
    agent = Agent("fixture", "Answer.", model="m")
    host = DefaultAppServerHost(
        agent=agent, run_config=RunConfig(model_provider=ScriptedModelProvider.from_steps("fixture", "m", []), workspace=tmp_path)
    )
    open_store = partial(PostgresStore.s3_tenant_standalone, dsn, objects=objects, key_provider=provider)
    signer = Ed25519LedgerSigner("fork-retention", Ed25519PrivateKey.generate())
    with open_store() as store, open_store() as peer:
        store.configure_input_admission(signer)
        peer.configure_input_admission(signer)
        server = AppServer(store=store, host=host, transport=ChannelTransport(connection_id="test", outbound_capacity=1000))
        with closing(server.kernel) as driver:
            send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
            send(server, "start", "thread/start", {"inputId": "source"})
            actor = Principal.from_dict(store.read("source", limit=1).records[0].record._payload["principal"])
            _age_object_retention(driver, store._scoped(TENANT), "source")
            _wait_for_retention_pins(objects.journal._key_retirement_journal, objects.journal._pin_until_ms, TENANT, "source")
            deletion = SessionDeletionStore(peer, PostgresContentStore(peer, provider))
            sweep = partial(deletion.forget_expired_sessions, TENANT, retention_days=1, actor=actor, authorize=lambda *_: True)
            started, release = Event(), Event()
            original_read = driver.store.read

            def pause_before_source_read(session_id, *args, **kwargs):
                if session_id == "source" and not started.is_set():
                    started.set()
                    assert release.wait(15)
                return original_read(session_id, *args, **kwargs)

            with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as workers:
                patch.setattr(driver.store, "read", pause_before_source_read)
                fork = workers.submit(send, server, "fork", "thread/fork", {"threadId": "source", "forkId": "copy"})
                try:
                    assert started.wait(15)
                    assert sweep() == ((), None)
                    assert peer._tombstone("source") is None
                finally:
                    release.set()
                result = fork.result(20)
            receipts, after = sweep()
            assert after is None and [receipt.session_ids for receipt in receipts] == [("source",)]
            assert driver.session_attributes(result["threadId"])["app_server_fork"]["lineage"] == result["lineage"]


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_public_postgres_object_turn_start_keeps_an_unconfirmed_ingress_fenced(object_primary, publication_authority):
    _, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    params = {
        "threadId": "source",
        "inputId": "message",
        "expectedTurnId": None,
        "input": [{"type": "text", "text": "potentially dispatched"}],
    }
    model_calls = []

    def answer(request):
        model_calls.append(request)
        return LLMResponse("unexpected")

    agent = Agent("fixture", "Answer.", model="m")
    config = RunConfig(model_provider=ScriptedModelProvider.from_callback("fixture", "m", answer))
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("turn-fence", Ed25519PrivateKey.generate()))
        server = AppServer(
            store=store,
            host=DefaultAppServerHost(agent=agent, run_config=config),
            transport=ChannelTransport(connection_id="test", outbound_capacity=1000),
        )
        with closing(server.kernel):
            send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
            server.processor.process_message("test", {"jsonrpc": "2.0", "method": "initialized"})
            send(server, "thread", "thread/start", {"inputId": "source"})
            upload.fail = True
            try:
                assert "error" in request(server, "first", "turn/start", params)
            finally:
                upload.fail = False
            operation = '["session/input","source","message"]'
            path = publication_authority["path"]
            assert _pending_publication(path) == operation
            assert store.read_input("source", "message") is None
            assert "source" not in server.kernel._runtimes
            published = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            retry = request(server, "retry", "turn/start", params)
            assert "restore generation is unavailable" in retry["error"]["message"]
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == published
            assert _pending_publication(path) == operation
            assert store.verify_ledger("source")[0] == 1
            assert not model_calls


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", ["put", "confirmed_timeout", "after_commit"])
def test_public_postgres_object_fork_retries_without_duplicating_objects(object_primary, publication_authority, cut, monkeypatch):
    _, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    params = {"threadId": "source", "forkId": "copy"}
    destination = "fork/" + digest(["source", "copy"])
    operation = json.dumps(["session/fork", destination, digest(params)], separators=(",", ":"))
    original_reserve = objects.reserve_publication
    clock = objects.clock_ns
    offset = 0
    aborted_key = None
    create = SessionContentWriter.create_session

    def expire_after_confirmed_create(writer, *args, **kwargs):
        nonlocal aborted_key, offset
        receipt = create(writer, *args, **kwargs)
        if writer.session_id == destination and aborted_key is None:
            (key,) = journal.scoped_key_intents(TENANT, (destination,))
            allocations = journal.scoped_allocations(TENANT, (destination,))
            assert allocations and all(item.put_confirmed for item in allocations)
            assert writer.tx.store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", (destination,))
            aborted_key = key.intent
            offset += 5_000_000_000
        return receipt

    def reserve(operation_id):
        settle = original_reserve(operation_id)
        if operation_id == operation and cut == "after_commit":

            def lose_ack():
                raise ContentUnavailable("fixture lost acknowledgement after outer fork commit")

            return lose_ack
        return settle

    objects = replace(objects, reserve_publication=reserve, clock_ns=lambda: clock() + offset)
    agent = Agent("fixture", "Answer.", model="m")
    host = DefaultAppServerHost(
        agent=agent, run_config=RunConfig(model_provider=ScriptedModelProvider.from_steps("fixture", "m", []))
    )
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fork-retry", Ed25519PrivateKey.generate()))
        server = AppServer(store=store, host=host, transport=ChannelTransport(connection_id="test", outbound_capacity=1000))
        with closing(server.kernel):
            send(server, "init", "initialize", {"clientInfo": {"name": "test"}})
            send(server, "source", "thread/start", {"inputId": "source"})
            original_objects = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            if cut == "confirmed_timeout":
                monkeypatch.setattr(SessionContentWriter, "create_session", expire_after_confirmed_create)
            upload.fail = cut == "put"
            try:
                failed = request(server, "lost", "thread/fork", params)
                assert "error" in failed, failed
            finally:
                upload.fail = False
            if cut == "confirmed_timeout":
                assert failed["error"]["message"] == "external persistence deadline expired"
                assert aborted_key is not None
                assert not store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", (destination,))
                assert _pending_publication(publication_authority["path"]) is None
                assert not journal.scoped_allocations(TENANT, (destination,))
                assert not journal.scoped_key_intents(TENANT, (destination,))
                assert provider._verify_exact_retirement(aborted_key) is not None
                assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == original_objects
                retry = send(server, "retry", "thread/fork", params)
                assert retry["threadId"] == destination and retry["replayed"] is False
                published = inspector.list_objects_v2(Bucket=bucket)["Contents"]
                assert send(server, "same", "thread/fork", params) == retry | {"replayed": True}
                assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == published
                assert set(store.list_sessions()) == {"source", destination}
                return
            assert _pending_publication(publication_authority["path"]) == operation
            expected_rows = [(destination,)] if cut == "after_commit" else []
            assert store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", (destination,)) == expected_rows
            published = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            retry = request(server, "retry", "thread/fork", params)
            if cut == "after_commit":
                assert retry["result"]["threadId"] == destination and retry["result"]["replayed"] is True
            else:
                assert "restore generation is unavailable" in retry["error"]["message"]
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == published
            assert _pending_publication(publication_authority["path"]) == operation


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_retention_erases_only_a_stale_postgres_object_root(object_primary, publication_authority, monkeypatch):
    monkeypatch.setattr("vv_agent.kernel._external_content._ALLOCATION_PIN_MS", 8_000)
    _, dsn, _, provider, objects, upload, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    issuer = objects.objects._issuer
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("retention-fixture", Ed25519PrivateKey.generate()))

        def erase(sweep):
            release = issuer.release_erased_owners

            def lose_settlement(*args):
                release(*args)
                raise ContentUnavailable("fixture lost completion settlement")

            with monkeypatch.context() as patch:
                patch.setattr(issuer, "release_erased_owners", lose_settlement)
                with pytest.raises(ContentUnavailable, match="lost completion settlement"):
                    sweep()
            tombstone = store._tombstone("expired")
            assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
            assert objects.pending_key_retirement() == ("expired", tombstone.signature)
            receipts = sweep()
            assert store._tombstone("expired") == tombstone
            assert _pending_publication(publication_authority["path"]) is None
            return receipts

        sweep, scoped = _object_retention(
            store,
            PostgresContentStore(store, provider),
            driver,
            objects.objects,
            journal,
            objects.journal._pin_until_ms,
            inspector,
            bucket,
            erase=erase,
        )
        _age_object_retention(driver, scoped, "neighbor")
        driver.create("app-source", "/app-source", attributes={"app_server": {}})
        _age_object_retention(driver, scoped, "app-source")
        upload.fail = True
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("neighbor", InboxItem("unknown-put", "user", {"content": "unconfirmed fixture"}))
        upload.fail = False
        _wait_for_retention_pins(journal, objects.journal._pin_until_ms, TENANT, "neighbor")
        assert any(not item.put_confirmed for item in journal.scoped_allocations(TENANT, ("neighbor",)))
        pending = _pending_publication(publication_authority["path"])
        assert pending is not None
        assert sweep() == ((), None)
        assert _pending_publication(publication_authority["path"]) == pending
        assert scoped._tombstone("neighbor") is None
        assert scoped._tombstone("app-source") is None
        assert scoped.read("neighbor", limit=1).records


def test_retention_erases_only_a_stale_sqlite_object_root(rustfs, rustfs_policy, tmp_path, monkeypatch):
    monkeypatch.setattr("vv_agent.kernel._external_content._ALLOCATION_PIN_MS", 8_000)
    bucket, _, inspector = rustfs
    upload, policy, _ = rustfs_policy
    issuer_path = tmp_path / "authority" / "issuer.sqlite"
    issuer_path.parent.mkdir(mode=0o700)
    journal_path = tmp_path / "journal.sqlite"
    with (
        closing(LocalKeyProvider(b"r" * 32, state_path=tmp_path / "key.sqlite")) as provider,
        SQLiteStore.s3_standalone(
            str(tmp_path / "primary.sqlite"),
            journal_path=journal_path,
            namespace="retention-fixture",
            bucket=bucket,
            transport=upload,
            key_provider=provider,
            provision=True,
            allocation_issuer_path=issuer_path,
            allocation_policy_transport=policy,
        ) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("retention-fixture", Ed25519PrivateKey.generate()))
        binding = content_runtime_binding_for(store)
        assert binding is not None and isinstance(binding._object_content, _SQLiteObjectContent)
        objects = binding._object_content

        def erase(sweep):
            with fork_source_fence(driver.store, "expired") as still_live:
                assert still_live is not None
                assert sweep() == ((), None)
                assert store._tombstone("expired") is None
            prior = set(objects.journal.scoped_allocations(driver.tenant_id, ("expired",)))
            link_input = SessionContentWriter.link_input

            def cut_after_upload(*args, **kwargs):
                link_input(*args, **kwargs)
                raise ValueError("after confirmed upload")

            with monkeypatch.context() as patch:
                patch.setattr(SessionContentWriter, "link_input", cut_after_upload)
                with pytest.raises(ValueError, match="after confirmed upload"):
                    driver.push("expired", InboxItem("rolled-back", "user", {"content": "confirmed orphan"}))
            (orphan,) = set(objects.journal.scoped_allocations(driver.tenant_id, ("expired",))) - prior
            _wait_for_retention_pins(objects.journal, objects.journal._pin_until_ms, driver.tenant_id, "expired")
            assert store.collect_s3_orphan(driver.tenant_id, orphan.allocation_id)
            assert isinstance(objects.journal, SQLiteAllocationJournal)
            terminal = objects.journal.get(orphan.allocation_id)
            assert terminal is not None and terminal.state == "reaping" and terminal.delete_confirmed
            issuer = store._current_issuer
            assert issuer is not None
            require_inventory = issuer.require_retired_inventory
            with monkeypatch.context() as patch:
                patch.setattr(
                    issuer,
                    "require_retired_inventory",
                    lambda *args, **kwargs: require_inventory(*args, **kwargs) - {orphan.allocation_id},
                )
                assert sweep() == ((), None)
                assert store._tombstone("expired") is None
            return sweep()

        sweep, scoped = _object_retention(
            store,
            SQLiteContentStore(store, provider),
            driver,
            objects.objects,
            objects.journal,
            objects.journal._pin_until_ms,
            inspector,
            bucket,
            erase=erase,
        )
        _age_object_retention(driver, scoped, "neighbor")
        upload.fail = True
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("neighbor", InboxItem("unknown-put", "user", {"content": "unconfirmed fixture"}))
        upload.fail = False
        _wait_for_retention_pins(objects.journal, objects.journal._pin_until_ms, driver.tenant_id, "neighbor")
        assert any(not item.put_confirmed for item in objects.journal.scoped_allocations(driver.tenant_id, ("neighbor",)))
        assert sweep() == ((), None)
        assert scoped._tombstone("neighbor") is None
        assert scoped.read("neighbor", limit=1).records


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
def test_registered_postgres_rejects_key_retirement_without_current_generation(object_primary, publication_authority):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    register, active = publication_authority["generation"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            actor = Principal.from_dict(store.read("root").records[0].record.payload["principal"])
            key = WrappedDataKey(TENANT, "root", *store._one("SELECT key_id,wrapped_key FROM sk_session_key"))
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            register.drain(active)
            with pytest.raises(ContentUnavailable, match="generation is no longer active"):
                deletion.forget_session(TENANT, "root", actor=actor)
            assert store._tombstone("root") is None
            assert len(provider.unwrap(TENANT, "root", key)) == 32


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize(
    ("action", "cut"),
    [("forget", "none"), ("purge", "lost_delete"), ("forget", "rolled_back_sql"), ("purge", "after_sql_commit")],
)
def test_private_postgres_terminal_erasure_retires_only_the_signed_root(
    object_primary, publication_authority, monkeypatch, action, cut
):
    from botocore.exceptions import ClientError

    _, dsn, foreign_dsn, provider, objects, _, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    issuer = objects.objects._issuer
    access = publication_authority["publisher"]
    policy = publication_authority["policy"]
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    open_store = partial(PostgresStore.s3_tenant_standalone, objects=objects, key_provider=provider)
    with open_store(dsn) as store, closing(SessionDriver(store=store)) as driver:
        store.configure_input_admission(signer)
        driver.create("root", "/root")
        driver.create("neighbor", "/neighbor")
        assert not driver.push("root", InboxItem("erase", "user", {"content": "sensitive root fixture"})).replayed
        record = store.read("root").records[0].record
        actor = Principal.from_dict(record.payload["principal"])
        key = WrappedDataKey(TENANT, "root", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'"))
        root_objects = {
            objects.objects._key(entry.allocation_id): entry.reservation_etag
            for entry in journal.scoped_allocations(TENANT, ("root",))
        }
        assert len(root_objects) >= 2
        neighbor_objects = {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]} - root_objects.keys()
        assert neighbor_objects
        with pytest.raises((ContentUnavailable, ValueError)), open_store(foreign_dsn):
            pytest.fail("foreign tenant acquired the policy-managed binding")

        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        request = deletion.forget_session if action == "forget" else deletion.purge_session
        erase_owners = issuer.release_erased_owners
        complete_forget = SQLStore.complete_forget
        execute = policy.execute
        removed = []

        def lose_delete_reply(storage_request, **kwargs):
            reply = execute(storage_request, **kwargs)
            if storage_request.operation == "delete_object":
                assert reply.status == 204
                removed.append(storage_request.key)
                raise _S3TransportTimeout(may_have_dispatched=True)
            return reply

        def roll_back_after_erasure(scoped, session_id):
            complete_forget(scoped, session_id)
            raise RuntimeError("fixture rolled back SQL completion")

        def lose_issuer_release(*args):
            erase_owners(*args)
            raise ContentUnavailable("fixture lost completion settlement")

        if cut != "none":
            with monkeypatch.context() as patch:
                if cut == "lost_delete":
                    patch.setattr(policy, "execute", lose_delete_reply)
                    failure = pytest.raises(ContentCleanupUnavailable, match="erasure is unconfirmed")
                elif cut == "rolled_back_sql":
                    patch.setattr(SQLStore, "complete_forget", roll_back_after_erasure)
                    failure = pytest.raises(RuntimeError, match="rolled back SQL completion")
                else:
                    patch.setattr(issuer, "release_erased_owners", lose_issuer_release)
                    failure = pytest.raises(ContentUnavailable, match="lost completion settlement")
                with failure:
                    request(TENANT, "root", actor=actor)
            assert _pending_publication(path).startswith('["session/retire-key","root",')
            pending = store._tombstone("root")
            assert pending.state is (TombstoneState.COMPLETE if cut == "after_sql_commit" else TombstoneState.PENDING)
            if cut == "lost_delete":
                assert len(removed) == 1 and removed[0] in root_objects
                assert not any(entry.delete_confirmed for entry in journal.scoped_allocations(TENANT, ("root",)))
            else:
                assert not journal.scoped_allocations(TENANT, ("root",))
            with pytest.raises(ContentCleanupUnavailable, match="original"):
                request(TENANT, "root", actor=replace(actor, subject_id="foreign-actor"))
            with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                driver.push("neighbor", InboxItem("blocked", "user", {"content": "pending root erasure"}))

        for _ in range(2):
            receipt = request(TENANT, "root", actor=actor)
            assert receipt.authenticity == "signed" and receipt.session_ids == ("root",)
            assert _pending_publication(path) is None
        complete = store._tombstone("root")
        assert complete.state is TombstoneState.COMPLETE
        store._verify_tombstone_object(complete, signer, allow_unsigned=False)
        assert not journal.scoped_allocations(TENANT, ("root",)) and not journal.scoped_key_intents(TENANT, ("root",))
        for table in ("sk_session_key", "sk_content", "sk_content_link"):
            assert not store._rows(f"SELECT 1 FROM {table} WHERE session_id='root'")
        assert bool(store._rows("SELECT 1 FROM sk_session WHERE session_id='root'")) is (action == "forget")
        with pytest.raises(KeyUnavailable):
            provider.unwrap(TENANT, "root", key)
        with closing(access()) as publisher:
            for name, etag in root_objects.items():
                with pytest.raises(ClientError, match="AccessDenied"):
                    publisher.put_object(Bucket=bucket, Key=name, Body=b"late write", IfMatch=etag)
                with pytest.raises(ClientError, match="AccessDenied"):
                    publisher.put_object(Bucket=bucket, Key=name, Body=b"late reservation", IfNoneMatch="*")
        assert {entry["Key"] for entry in inspector.list_objects_v2(Bucket=bucket)["Contents"]} == neighbor_objects
        assert not driver.push("neighbor", InboxItem("available", "user", {"content": "still live"})).replayed
        if action == "forget" and cut == "none":
            assert deletion.purge_session(TENANT, "root", actor=actor).authenticity == "signed"
            assert not store._rows("SELECT 1 FROM sk_session WHERE session_id='root'")


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_private_postgres_erasure_resumes_after_two_budget_exhaustions(object_primary, publication_authority, monkeypatch):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    journal = objects.journal._key_retirement_journal
    policy = publication_authority["policy"]
    path = publication_authority["path"]
    clock = objects.clock_ns
    offset = 0
    interruptions = 2
    objects = replace(objects, clock_ns=lambda: clock() + offset)
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    confirm = journal.confirm_bound_delete
    execute = policy.execute
    outcomes = []
    probes = []

    def expire_after_confirmation(claim):
        nonlocal offset, interruptions
        confirmed = confirm(claim)
        outcomes.append(claim.allocation_id)
        if interruptions:
            interruptions -= 1
            offset += 5_000_000_000
        return confirmed

    def record_probe(request, **kwargs):
        if request.operation == "get_object":
            probes.append(request.key)
        return execute(request, **kwargs)

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(signer)
        driver.create("root", "/root")
        actor = Principal.from_dict(store.read("root").records[0].record.payload["principal"])
        inventory = journal.scoped_allocations(TENANT, ("root",))
        assert len(inventory) >= 3
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        monkeypatch.setattr(journal, "confirm_bound_delete", expire_after_confirmation)
        monkeypatch.setattr(policy, "execute", record_probe)

        for completed in (1, 2):
            with pytest.raises(KeyUnavailable, match="external persistence deadline expired"):
                deletion.purge_session(TENANT, "root", actor=actor)
            tombstone = store._tombstone("root")
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            assert _pending_publication(path).startswith('["session/retire-key","root",')
            assert sum(entry.delete_confirmed for entry in journal.scoped_allocations(TENANT, ("root",))) == completed
            assert len(outcomes) == completed

        receipt = deletion.purge_session(TENANT, "root", actor=actor)
        assert receipt.authenticity == "signed"
        tombstone = store._tombstone("root")
        assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
        assert _pending_publication(path) is None
        assert outcomes == [entry.allocation_id for entry in inventory]
        assert probes == [objects.objects._key(entry.allocation_id) for entry in inventory for _ in range(2)]


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
@pytest.mark.parametrize("cut", ["lost_put", "policy_changed", "issuer_replaced"])
def test_private_postgres_requires_current_provider_and_issuer_evidence(object_primary, publication_authority, cut):
    _, dsn, _, provider, objects, transport, inspector, bucket = object_primary
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(signer)
        driver.create("root", "/root")
        record = store.read("root").records[0].record
        actor = Principal.from_dict(record.payload["principal"])
        key = WrappedDataKey(TENANT, "root", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='root'"))
        assert _pending_publication(path) is None
        if cut == "lost_put":
            transport.fail = True
            with pytest.raises(CiphertextTemporarilyUnavailable):
                driver.push("root", InboxItem("unacknowledged", "user", {"content": "fixture"}))
            transport.fail = False
            assert _pending_publication(path) == '["session/input","root","unacknowledged"]'
            failure = pytest.raises(ContentUnavailable, match="unavailable for publication")
        elif cut == "policy_changed":
            inspector.delete_bucket_policy(Bucket=bucket)
            failure = pytest.raises(ContentCleanupUnavailable, match="retirement is unconfirmed")
        else:
            issuer_path = publication_authority["issuer_path"]
            replacement = issuer_path.with_suffix(".copy")
            replacement.write_bytes(issuer_path.read_bytes())
            replacement.chmod(0o600)
            replacement.replace(issuer_path)
            failure = pytest.raises(ContentUnavailable, match="issuer file changed")
        before = inspector.list_objects_v2(Bucket=bucket)["Contents"]
        pending_before = _pending_publication(path)
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        with failure:
            deletion.forget_session(TENANT, "root", actor=actor)
        tombstone = store._tombstone("root")
        pending = _pending_publication(path)
        if cut == "policy_changed":
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            store._verify_tombstone_object(tombstone, signer, allow_unsigned=False)
            assert pending is not None
            assert json.loads(pending) == ["session/retire-key", "root", key.key_id, tombstone.signature]
            expected_state = "forgetting"
        else:
            assert tombstone is None
            assert pending == pending_before
            expected_state = "live"
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='root'") == (expected_state,)
        assert len(provider.unwrap(TENANT, "root", key)) == 32
        assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
def test_registered_postgres_local_rejections_leave_retry_available(object_primary, publication_authority, monkeypatch):
    from psycopg import Rollback

    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    path = publication_authority["path"]
    item = InboxItem("retry", "user", {"content": "signed fixture content"})
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            with pytest.raises(Conflict, match="session or cursor not found"):
                driver.push("root", item)
            assert _pending_publication(path) is None
            assert inspector.list_objects_v2(Bucket=bucket)["KeyCount"] == 0

            driver.create("root", "/fixture")
            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]

            def rollback_before_external_work(*args, **kwargs):
                raise Rollback()

            with monkeypatch.context() as rejection:
                rejection.setattr(driver, "_push_in_transaction", rollback_before_external_work)
                with pytest.raises(ContentUnavailable, match="outer commit could not be confirmed"):
                    driver.push("root", item)
            assert _pending_publication(path) is None
            assert not store.peek_inbox("root")
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before

            assert not driver.push("root", item).replayed
            assert _pending_publication(path) is None


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
def test_registered_postgres_rechecks_generation_before_external_work(object_primary, publication_authority, monkeypatch):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            before = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            push = driver._push_in_transaction

            def drain_after_sql_preflight(*args, **kwargs):
                register.drain(active)
                return push(*args, **kwargs)

            monkeypatch.setattr(driver, "_push_in_transaction", drain_after_sql_preflight)
            with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                driver.push("root", InboxItem("superseded", "user", {"content": "must stay fenced"}))
            assert _pending_publication(path) is None
            assert not store.peek_inbox("root")
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
def test_registered_postgres_rechecks_external_cutoff_after_reservation(object_primary, publication_authority):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    operation_id = '["session/input","root","expired"]'
    reserve = objects.reserve_publication
    assert reserve is not None
    now = 0
    deadline = 1_000_000_000
    commit_reserve = 250_000_000

    def reserve_at_cutoff():
        nonlocal now
        settle = reserve(operation_id)
        now = deadline - commit_reserve
        return settle

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        pytest.raises(KeyUnavailable, match="external persistence deadline expired"),
        store._object_publication_atomic(
            objects.journal,
            content_digest=objects._binding_digest(),
            deadline_ns=deadline,
            clock_ns=lambda: now,
            check_activation=lambda: objects.check_activation(store, provider),
            reserve_publication=reserve_at_cutoff,
        ) as (tx, _),
        tx._external_call_budget(reserve_ns=commit_reserve),
    ):
        pytest.fail("external work started inside the commit reserve")
    assert _pending_publication(path) == operation_id
    with pytest.raises(ContentUnavailable, match="still owns publication"):
        register.drain(active)


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
def test_registered_postgres_publication_settles_only_after_owning_commit(object_primary, publication_authority, monkeypatch):
    _, dsn, foreign_dsn, provider, objects, _, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    open_store = partial(PostgresStore.s3_tenant_standalone, objects=objects, key_provider=provider)
    with pytest.raises((ContentUnavailable, ValueError)), open_store(foreign_dsn):
        pytest.fail("a foreign role acquired the registered tenant's publication capability")

    with open_store(dsn) as store, closing(SessionDriver(store=store)) as driver:
        store.configure_input_admission(signer)
        driver.create("root", "/fixture")
        assert store.verify_ledger("root")[0] == 1
        assert _pending_publication(path) is None
        push = driver._push_in_transaction

        def stage_in_savepoint(*args, **kwargs):
            with store.connection.transaction():
                receipt = push(*args, **kwargs)
            assert _pending_publication(path) == '["session/input","root","signed"]'
            with pytest.raises(ContentUnavailable, match="still owns publication"):
                register.drain(active)
            return receipt

        monkeypatch.setattr(driver, "_push_in_transaction", stage_in_savepoint)
        item = InboxItem("signed", "user", {"content": "signed fixture content"})
        with store.connection.transaction(), pytest.raises(ContentUnavailable, match="store-owned outer"):
            driver.push("root", item)
        assert _pending_publication(path) is None
        assert not driver.push("root", item).replayed
        assert _pending_publication(path) is None
        (stored,) = store.peek_inbox("root")
        ref = ContentRef.from_dict(stored.item.payload["content"])
        assert driver.read_input_content("root", "signed", ref) == "signed fixture content"
        before = inspector.list_objects_v2(Bucket=bucket)["Contents"]

        register.drain(active)
        with pytest.raises(ContentUnavailable, match="generation is no longer active"):
            driver.push("root", InboxItem("late", "user", {"content": "must stay fenced"}))
        assert _pending_publication(path) is None
        assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == before


@pytest.mark.parametrize("object_primary", ["retirement"], indirect=True)
@pytest.mark.parametrize("cut", ["confirmed", "unconfirmed", "changed_claim", "unreadable", "expired", "binder_expired"])
def test_registered_postgres_recovers_lost_put_receipt_commit_reply(object_primary, publication_authority, monkeypatch, cut):
    import psycopg

    _, dsn, _, provider, objects, transport, _, _ = object_primary
    path = publication_authority["path"]
    journal = objects.journal
    complete = journal._binder._complete_put
    observe = journal._scope._live_allocation_ms
    execute = transport.execute
    original_transaction = psycopg.Connection.transaction
    verify_definition = _postgres_allocation_journal._verify_journal_definition
    writes = []
    receipts = []
    checks = []
    clock_offset = 0
    host_clock = objects.clock_ns
    objects = replace(objects, clock_ns=lambda: host_clock() + clock_offset)

    def capture_put(request, **kwargs):
        response = execute(request, **kwargs)
        if request.operation == "put_object":
            assert response.status == 200
            writes.append((request.key, request.if_match))
        return response

    @contextmanager
    def lose_commit_reply(connection, *args, **kwargs):
        with original_transaction(connection, *args, **kwargs):
            yield
            if cut == "unconfirmed":
                raise psycopg.errors.ConnectionFailure("fixture interrupted the commit")
        raise psycopg.errors.ConnectionFailure("fixture lost the commit response")

    def expire_after_binder_verification(*args):
        nonlocal clock_offset
        checked = verify_definition(*args)
        clock_offset = 10_000_000_000
        return checked

    def interrupt_confirmation(expected, *, check_deadline):
        nonlocal clock_offset
        assert len(writes) == 2 and writes[-1][1] == expected.reservation_etag
        receipts.append((expected, check_deadline))
        with monkeypatch.context() as patch, pytest.raises(ContentUnavailable) as interrupted:
            if cut == "binder_expired":
                patch.setattr(_postgres_allocation_journal, "_verify_journal_definition", expire_after_binder_verification)
            else:
                patch.setattr(psycopg.Connection, "transaction", lose_commit_reply)
            complete(expected, check_deadline=check_deadline)
        readback = journal._scope.get(expected.allocation_id)
        assert readback == replace(expected, put_confirmed=cut not in {"unconfirmed", "binder_expired"})
        if cut == "changed_claim":
            assert journal._key_retirement_journal.claim_bound(readback) is not None
        if cut == "expired":
            clock_offset = 10_000_000_000
        raise interrupted.value

    def observe_confirmation(expected, *, check_deadline=None):
        if expected.put_confirmed:
            checks.append((expected, check_deadline))
            if cut == "unreadable":
                raise ContentUnavailable("fixture scope connection unavailable")
        return observe(expected, check_deadline=check_deadline)

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        driver.create("root", "/fixture")
        item = InboxItem("lost-journal-reply", "user", {"content": "already acknowledged by S3"})
        with monkeypatch.context() as patch:
            patch.setattr(transport, "execute", capture_put)
            patch.setattr(journal._binder, "_complete_put", interrupt_confirmation)
            patch.setattr(journal._scope, "_live_allocation_ms", observe_confirmation)
            if cut == "confirmed":
                assert not driver.push("root", item).replayed
            else:
                with pytest.raises(CiphertextTemporarilyUnavailable) as unavailable:
                    driver.push("root", item)
                assert unavailable.value.may_have_dispatched is True

        ((expected, deadline_guard),) = receipts
        if cut in {"binder_expired", "expired"}:
            assert checks == []
        else:
            assert checks == [(replace(expected, put_confirmed=True), deadline_guard)]
        assert len(writes) == 2 and writes[0] == (writes[1][0], None)
        if cut == "confirmed":
            assert _pending_publication(path) is None
            (stored,) = store.peek_inbox("root")
            ref = ContentRef.from_dict(stored.item.payload["content"])
            assert driver.read_input_content("root", item.input_id, ref) == item.payload["content"]
        else:
            assert not store.peek_inbox("root")
            assert _pending_publication(path) == '["session/input","root","lost-journal-reply"]'


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
@pytest.mark.parametrize("cut", ["lost_ack", "savepoint_then_rollback", "commit_rejected", "owner_exit"])
def test_registered_postgres_publication_keeps_unconfirmed_operation_pending(
    object_primary, publication_authority, monkeypatch, cut
):
    import psycopg

    owner, dsn, _, provider, objects, transport, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            driver.create("root", "/fixture")
            retained = inspector.list_objects_v2(Bucket=bucket)["KeyCount"]
            item = InboxItem("interrupted", "user", {"content": "staged fixture content"})
            push = driver._push_in_transaction

            def cut_after_staging(*args, **kwargs):
                with store.connection.transaction():
                    receipt = push(*args, **kwargs)
                if cut == "savepoint_then_rollback":
                    raise psycopg.Rollback()
                if cut == "commit_rejected":
                    store.connection.execute(
                        "CREATE TEMP TABLE fixture_late_failure (id integer UNIQUE DEFERRABLE INITIALLY DEFERRED) ON COMMIT DROP"
                    )
                    store.connection.execute("INSERT INTO fixture_late_failure VALUES (1),(1)")
                if cut == "owner_exit":
                    owner.connection.close()
                return receipt

            expected_error = {
                "lost_ack": CiphertextTemporarilyUnavailable,
                "savepoint_then_rollback": ContentUnavailable,
                "commit_rejected": psycopg.errors.UniqueViolation,
                "owner_exit": ContentUnavailable,
            }[cut]
            if cut == "lost_ack":
                transport.fail = True
            else:
                monkeypatch.setattr(driver, "_push_in_transaction", cut_after_staging)
            with pytest.raises(expected_error) as rejected:
                driver.push("root", item)
            if cut == "savepoint_then_rollback":
                assert str(rejected.value) == "restore publication outer commit could not be confirmed"
            assert _pending_publication(path) == '["session/input","root","interrupted"]'
            assert not store.peek_inbox("root")
            assert inspector.list_objects_v2(Bucket=bucket)["KeyCount"] > retained
            scope = objects.journal._scope.scoped_allocations(TENANT, ("root",))
            assert sum(not entry.put_confirmed for entry in scope) == int(cut == "lost_ack")
            with pytest.raises(ContentUnavailable, match="still owns publication"):
                register.drain(active)
            if cut != "owner_exit":
                transport.fail = False
                with pytest.raises(ContentUnavailable, match="unavailable for publication"):
                    driver.push("root", item)
            assert _pending_publication(path) == '["session/input","root","interrupted"]'


@pytest.mark.parametrize("object_primary", ["generation"], indirect=True)
def test_registered_postgres_root_creation_keeps_failed_object_publication_pending(object_primary, publication_authority):
    _, dsn, _, provider, objects, transport, inspector, bucket = object_primary
    register, active = publication_authority["generation"]
    path = publication_authority["path"]
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            transport.fail = True
            with pytest.raises(CiphertextTemporarilyUnavailable):
                driver.create("unconfirmed-root", "/fixture")
            assert _pending_publication(path) == '["session/create","unconfirmed-root"]'
            assert not store._rows("SELECT 1 FROM sk_session WHERE session_id='unconfirmed-root'")
            assert inspector.list_objects_v2(Bucket=bucket)["KeyCount"] > 0
            with pytest.raises(ContentUnavailable, match="still owns publication"):
                register.drain(active)


@pytest.mark.parametrize("after_object_write", [False, True])
def test_postgres_s3_witnessed_root_rollback_keeps_intent_for_separate_cleanup(object_primary, monkeypatch, after_object_write):
    _, dsn, _, provider, objects, transport, inspector, bucket = object_primary
    journal = objects.journal
    admission = (TENANT, "failed-root", "failed-root", "session/create")
    link_records = SessionContentWriter.link_records

    def fail_before_dispatch(*args, **kwargs):
        raise ValueError("root creation interrupted")

    def fail_after_link(writer, links):
        link_records(writer, links)
        if writer.session_id == admission[1]:
            assert store._rows("SELECT 1 FROM sk_content_link WHERE session_id=%s", (writer.session_id,))
            raise ValueError("root creation interrupted")

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store)) as driver:
            with monkeypatch.context() as cut:
                if after_object_write:
                    cut.setattr(SessionContentWriter, "link_records", fail_after_link)
                else:
                    cut.setattr(transport, "execute", fail_before_dispatch)
                with pytest.raises(ValueError, match="root creation interrupted"):
                    driver.create(admission[1], "/interrupted")

            for table in ("sk_session", "sk_session_key", "sk_content", "sk_content_link"):
                assert not store._rows(f"SELECT 1 FROM {table} WHERE session_id=%s", (admission[1],))
            (intent,) = journal.key_intents_for_admission(*admission)
            assert intent.state == "allocating"
            assert provider._verify_exact_retirement(intent.intent) is None
            assert journal._keys.claim_key_intent(intent, require_expired_pin=False) is None

            before = inspector.list_objects_v2(Bucket=bucket).get("Contents", [])
            assert bool(before) is after_object_write
            if after_object_write:
                allocations = journal._scope.scoped_allocations(TENANT, (admission[1],))
                assert all(row.state == "bound" and row.put_confirmed for row in allocations)
                assert {objects.objects._key(row.allocation_id) for row in allocations} == {entry["Key"] for entry in before}

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as reopened:
        reopened.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=reopened)) as driver, pytest.raises(KeyUnavailable, match="requires reconciliation"):
            driver.create(admission[1], "/retry")
    assert journal.key_intents_for_admission(*admission) == (intent,)
    assert inspector.list_objects_v2(Bucket=bucket).get("Contents", []) == before


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_s3_witnessed_root_rollback_releases_only_failed_creation(
    object_primary, publication_authority, monkeypatch
):
    import psycopg

    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    journal = objects.journal._key_retirement_journal
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    staged = []
    link_records = SessionContentWriter.link_records

    def fail_after_link(writer, links):
        link_records(writer, links)
        if writer.session_id == "failed-root":
            assert store._rows("SELECT 1 FROM sk_content_link WHERE session_id=%s", (writer.session_id,))
            scope = (writer.session_id,)
            allocations = journal.scoped_allocations(TENANT, scope)
            assert allocations and all(row.state == "bound" and row.put_confirmed for row in allocations)
            staged.extend(journal.scoped_key_intents(TENANT, scope))
            raise ValueError("root creation interrupted")

    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver:
            driver.create("kept-root", "/kept")
            retained = inspector.list_objects_v2(Bucket=bucket)["Contents"]
            with monkeypatch.context() as cut:
                cut.setattr(SessionContentWriter, "link_records", fail_after_link)
                with pytest.raises(ValueError, match="root creation interrupted"):
                    driver.create("failed-root", "/interrupted")

            (intent,) = staged
            assert provider._verify_exact_retirement(intent.intent, require_owned=True)
            assert not journal.scoped_key_intents(TENANT, ("failed-root",))
            assert not journal.scoped_allocations(TENANT, ("failed-root",))
            assert store.list_sessions() == ("kept-root",)
            assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == retained
            assert _pending_publication(publication_authority["path"]) is None
            driver.create("failed-root", "/retry")
            (replacement,) = journal.scoped_key_intents(TENANT, ("failed-root",))
            assert replacement.intent.key_id != intent.intent.key_id
            committed_head = store.verify_ledger("failed-root")

    with (
        closing(sqlite3.connect(publication_authority["issuer_path"])) as issuer_db,
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal_admin,
    ):
        (saved_receipt,) = issuer_db.execute("SELECT * FROM postgres_rollback_erasure").fetchall()
        assert saved_receipt[0] == intent.intent.key_id
        with issuer_db:
            issuer_db.execute("DELETE FROM postgres_rollback_erasure")
        with pytest.raises(ContentUnavailable, match="exact key inventory does not match"):
            owner._s3_reopen_evidence(
                tenant,
                journal_admin,
                objects=objects,
                key_provider=provider,
                verifier=signer,
                deadline_ns=monotonic_ns() + 25_000_000_000,
                check_fence=lambda: None,
            )
        with issuer_db:
            issuer_db.execute("INSERT INTO postgres_rollback_erasure VALUES (?,?,?,?,?,?,?,?)", saved_receipt)
    with _reopen_fixture_primary(object_primary, publication_authority, signer) as reopened:
        assert reopened.list_sessions() == ("failed-root", "kept-root")
        assert reopened.verify_ledger("failed-root") == committed_head
