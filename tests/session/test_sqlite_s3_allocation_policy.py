from __future__ import annotations

import json
import multiprocessing
import os
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent.kernel._content import ContentCleanupUnavailable, ContentRef, ContentUnavailable, KeyUnavailable, Principal
from vv_agent.kernel._content_runtime import SessionContentWriter, content_runtime_binding_for
from vv_agent.kernel._sql import SessionNotLive
from vv_agent.session import _sqlite_allocation_journal
from vv_agent.session._s3_transport import _S3Request, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_issuer import _SQLiteAllocationIssuer
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import SESSION_WORKSPACE
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3CiphertextStore, S3ProcessTransport
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore, _primary_image_digest
from vv_agent.session.surfaces import SessionDriver

from .test_postgres_s3_content import _client


class _ObservePolicy:
    def __init__(self, transport):
        self.transport = transport
        self.endpoint_url = transport.endpoint_url
        self.replacements = []
        self.lose = None

    def execute(self, request, *, deadline_ns, authorize=None):
        reply = self.transport.execute(request, deadline_ns=deadline_ns, authorize=authorize)
        if request.operation == "delete_object" and self.lose == "delete":
            assert reply.status == 204
            self.lose = None
            raise _S3TransportTimeout(may_have_dispatched=True)
        if request.operation == "put_bucket_policy":
            assert reply.status == 204
            (rule,) = json.loads(request.body)["Statement"]
            self.replacements.append(rule)
            state = "opening" if "NotResource" in rule else "closing"
            if state == self.lose:
                raise _S3TransportTimeout(may_have_dispatched=True)
        return reply


@pytest.fixture
def enrolled_bucket(tmp_path, monkeypatch):
    port = os.environ.get("VV_AGENT_TEST_LOOPBACK_RUSTFS_PORT")
    if port is None:
        pytest.skip("a disposable loopback RustFS server is required")
    monkeypatch.setattr("vv_agent.session._s3_transport._STARTUP_NS", 20_000_000_000)
    endpoint = f"http://127.0.0.1:{int(port)}"
    access, secret = os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    factory = partial(_client, endpoint, access, secret)
    bucket = f"w2d-issued-policy-{uuid4().hex}"
    bucket_arn = f"arn:aws:s3:::{bucket}"
    issuer_path = tmp_path / "authority" / "issuer.sqlite"
    issuer_path.parent.mkdir(mode=0o700)
    journal_path = tmp_path / "allocation.sqlite"
    signer = Ed25519LedgerSigner("issued-policy-fixture", Ed25519PrivateKey.generate())
    boto3 = pytest.importorskip("boto3")

    with closing(factory()) as admin:
        admin.create_bucket(Bucket=bucket)
        sts = boto3.client(
            "sts",
            endpoint_url=endpoint,
            region_name=admin.meta.region_name,
            config=admin.meta.config,
            aws_access_key_id=access,
            aws_secret_access_key=secret,
        )

        def rule():
            (current,) = json.loads(admin.get_bucket_policy(Bucket=bucket)["Policy"])["Statement"]
            assert current["Effect"] == "Deny" and current["Action"] == "s3:PutObject"
            return current

        @contextmanager
        def open_store(*, provision=False, lose=None):
            permissions = [
                {"Effect": "Allow", "Action": ["s3:PutObject", "s3:GetObject"], "Resource": f"{bucket_arn}/*"},
                {"Effect": "Allow", "Action": ["s3:GetBucketVersioning", "s3:ListBucket"], "Resource": bucket_arn},
            ]
            credentials = sts.assume_role(
                RoleArn="arn:aws:iam::123456789012:role/publisher",
                RoleSessionName=f"publisher-{uuid4().hex[:8]}",
                DurationSeconds=900,
                Policy=json.dumps({"Version": "2012-10-17", "Statement": permissions}),
            )["Credentials"]
            tenant_factory = partial(
                _client, endpoint, credentials["AccessKeyId"], credentials["SecretAccessKey"], credentials["SessionToken"]
            )
            with (
                S3ProcessTransport(tenant_factory, endpoint_url=endpoint) as publisher,
                S3ProcessTransport(factory, endpoint_url=endpoint) as policy_transport,
                closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as provider,
            ):
                policy = _ObservePolicy(policy_transport)
                policy.lose = lose
                requests = []
                execute = publisher.execute

                def observe_grant(request, *, deadline_ns, authorize=None):
                    if request.operation == "put_object":
                        assert rule()["NotResource"] == f"{bucket_arn}/{request.key}"
                        requests.append(request.key)
                    reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
                    if lose == "ciphertext" and request.operation == "put_object" and request.if_match is not None:
                        assert reply.status == 200
                        raise _S3TransportTimeout(may_have_dispatched=True)
                    return reply

                monkeypatch.setattr(publisher, "execute", observe_grant)
                with SQLiteStore.s3_standalone(
                    str(tmp_path / "primary.sqlite"),
                    journal_path=journal_path,
                    namespace="issued-policy",
                    bucket=bucket,
                    transport=publisher,
                    key_provider=provider,
                    provision=provision,
                    allocation_issuer_path=issuer_path,
                    allocation_policy_transport=policy,
                ) as store:
                    store.configure_input_admission(signer)
                    with closing(SessionDriver(store=store)) as driver:
                        yield store, driver, requests, policy.replacements

        try:
            with closing(sts):
                yield open_store, issuer_path, journal_path, rule
        finally:
            for entry in admin.list_objects_v2(Bucket=bucket).get("Contents", ()):
                admin.delete_object(Bucket=bucket, Key=entry["Key"])
            admin.delete_bucket(Bucket=bucket)


def test_rustfs_issued_policy_grants_one_address_then_closes_and_restarts(enrolled_bucket):
    open_store, _, _, rule = enrolled_bucket
    with open_store(provision=True) as (store, driver, requests, replacements):
        closed = rule()
        assert closed["Resource"].endswith("/*")
        driver.create("root", "/outside")
        root = store.read("root", limit=1).records[0].record
        workspace = ContentRef.from_dict(root.payload["workspace"])
        assert rule() == closed
        previous = set(requests)
        assert previous and set(Counter(requests).values()) == {2}
        assert len(replacements) == 1 + 2 * len(previous)
        assert replacements[::2] == [closed] * (1 + len(previous))

    with open_store() as (_, driver, requests, replacements):
        assert rule() == closed
        assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
        driver.push("root", InboxItem("new", "user", {"content": "fresh ciphertext"}))
        assert len(set(requests)) == 1 and len(requests) == len(replacements) == 2
        assert previous.isdisjoint(requests)
        assert "NotResource" in replacements[0] and replacements[1] == rule() == closed


@pytest.mark.parametrize("lost", ["opening", "closing"])
def test_rustfs_policy_reply_loss_keeps_exact_durable_update_pending(enrolled_bucket, lost):
    open_store, issuer_path, journal_path, rule = enrolled_bucket
    with open_store(provision=True) as (_, driver, _, _):
        driver.create("root", "/outside")
    with open_store(lose=lost) as (store, driver, requests, replacements):
        assert not store.peek_inbox("root")
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("root", InboxItem("cut", "user", {"content": "candidate ciphertext"}))
        assert not store.peek_inbox("root")
        assert len(requests) == (0 if lost == "opening" else 2)
        assert rule() == replacements[-1]
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("root", InboxItem("retry", "user", {"content": "later ciphertext"}))

    def issuer_state():
        with closing(sqlite3.connect(issuer_path)) as connection:
            return connection.execute("SELECT high_water,state,send_stage FROM issuer,policy").fetchone()

    pending = issuer_state()
    assert pending[1:] == (lost, 0 if lost == "opening" else 2)
    with pytest.raises(ContentUnavailable, match="pending authoritative settlement"), open_store():
        pytest.fail("the issuer reopened with an unsettled policy update")
    assert issuer_state() == pending and len(replacements) == (1 if lost == "opening" else 2)
    journal = SQLiteAllocationJournal.open(journal_path)
    latest = max(journal.scoped_allocations("default", ("root",)), key=lambda item: item.allocation_id)
    assert latest.put_confirmed
    assert (int.from_bytes(latest.allocation_id[-8:], "big") == pending[0]) == (lost == "closing")


def test_rustfs_rotation_preserves_the_exact_unconfirmed_ciphertext(enrolled_bucket):
    open_store, _, journal_path, rule = enrolled_bucket
    with open_store(provision=True) as (_, driver, _, _):
        driver.create("root", "/outside")
    journal = SQLiteAllocationJournal.open(journal_path)
    before = set(journal.scoped_allocations("default", ("root",)))
    with open_store(lose="ciphertext") as (store, driver, requests, replacements):
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("root", InboxItem("lost", "user", {"content": "unconfirmed ciphertext"}))
        assert not store.peek_inbox("root")
        assert len(requests) == 2 and len(replacements) == 1
        assert rule() == replacements[0]
    (unconfirmed,) = set(journal.scoped_allocations("default", ("root",))) - before
    assert unconfirmed.owner is not None and not unconfirmed.put_confirmed

    with open_store() as (store, driver, requests, replacements):
        driver.push("root", InboxItem("next", "user", {"content": "fresh ciphertext"}))
        assert len(set(requests)) == 1 and len(replacements) == 2
        assert requests[0].rsplit("/", 1)[1] != unconfirmed.allocation_id.hex()
        assert rule() == replacements[-1]
        assert journal.get(unconfirmed.allocation_id) == unconfirmed
        root = store.read("root", limit=1).records[0].record
        actor = Principal.from_dict(root.payload["principal"])
        binding = content_runtime_binding_for(store)
        assert binding is not None
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
        with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence") as pending:
            deletion.forget_session("default", "root", actor=actor)
        assert "unconfirmed write retirement" in str(pending.value.__cause__)
        assert journal.get(unconfirmed.allocation_id) == unconfirmed


def test_current_primary_reopens_after_lost_checkpoint_settlement(enrolled_bucket, monkeypatch):
    open_store, issuer_path, _, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        earlier_primary = store._primary_digest()
        with pytest.raises(ContentUnavailable, match="activation is unavailable"), open_store():
            pytest.fail("the live primary acquired a second activation")

        def lose_settlement(issuer, previous, prepared):
            raise ContentUnavailable("cut after primary commit")

        with monkeypatch.context() as patch:
            patch.setattr(_SQLiteAllocationIssuer, "settle_primary", lose_settlement)
            with pytest.raises(ContentUnavailable, match="cut after primary commit"):
                driver.push("root", InboxItem("stored", "user", {"content": "confirmed SQL commit"}))
        assert tuple(entry.item.input_id for entry in store.peek_inbox("root")) == ("stored",)
    with open_store() as (reopened, restarted, _, _):
        assert tuple(entry.item.input_id for entry in reopened.peek_inbox("root")) == ("stored",)
        assert reopened._current_issuer is not None
        with pytest.raises(ContentUnavailable, match="checkpoint does not match"):
            reopened._current_issuer.verify_primary(Path(reopened.path), earlier_primary)
        restarted.push("root", InboxItem("later", "user", {"content": "continued after restart"}))
        with closing(sqlite3.connect(issuer_path)) as authority:
            assert authority.execute("SELECT prepared_digest FROM current_primary").fetchone() == (None,)


def test_primary_image_digest_keeps_page_geometry_schema_and_content(tmp_path):
    with closing(sqlite3.connect(tmp_path / "primary.sqlite")) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("CREATE TABLE events(payload BLOB)")
        connection.execute("INSERT INTO events VALUES (zeroblob(8192))")
        image = connection.serialize()
    digest = _primary_image_digest(image)
    changed = bytearray(image)
    counter = (int.from_bytes(changed[24:28], "big") + 1) % (1 << 32)
    changed[24:28] = changed[92:96] = counter.to_bytes(4, "big")
    changed[96:100] = (3_037_002).to_bytes(4, "big")
    assert _primary_image_digest(bytes(changed)) == digest

    for offset in (40, len(image) - 1):
        changed = bytearray(image)
        changed[offset] ^= 1
        assert _primary_image_digest(bytes(changed)) != digest
    for offset in (17, 27, 31, 95):
        changed = bytearray(image)
        changed[offset] ^= 1
        with pytest.raises(ContentUnavailable, match="SQLite image header is invalid"):
            _primary_image_digest(bytes(changed))
    changed = bytearray(image)
    changed[96:100] = b"\x00" * 4
    with pytest.raises(ContentUnavailable, match="SQLite image header is invalid"):
        _primary_image_digest(bytes(changed))


def test_enrolled_primary_checkpoint_accepts_page_growth_on_other_connections(enrolled_bucket):
    open_store, issuer_path, _, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        lease = store.acquire("root", owner="growth", ttl_ms=60_000)
        assert lease is not None
        pages = store._one("PRAGMA page_count")[0]
        with store.atomic():
            store._rows("CREATE TABLE host_payload(value BLOB)")
            store._rows("INSERT INTO host_payload VALUES (zeroblob(65536))")
        assert store._one("PRAGMA page_count")[0] > pages
        with store.heartbeat_store() as heartbeat:
            renewed = heartbeat.renew(lease, ttl_ms=60_000).lease
            assert renewed.owner == lease.owner and renewed.epoch == lease.epoch
        open_worker = store.drive_store_factory()
        with open_worker() as worker, worker.atomic():
            assert worker._one("SELECT length(value) FROM host_payload") == (65536,)
        assert store.release(renewed)
    with open_store() as (store, _, _, _), closing(sqlite3.connect(issuer_path)) as authority:
        assert authority.execute("SELECT current_digest,prepared_digest,commit_dispatched FROM current_primary").fetchone() == (
            store._primary_digest(),
            None,
            0,
        )


@pytest.mark.parametrize("state", ["current", "confirmed", "ambiguous"])
def test_enrolled_primary_upgrades_only_verified_historical_checkpoints(enrolled_bucket, state):
    open_store, issuer_path, _, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        path = store.path
    with closing(sqlite3.connect(path)) as original:
        image = original.serialize()
    historical = sha256(image).digest()
    current = _primary_image_digest(image)
    assert historical != current
    other = sha256(b"an unverified primary image").digest()
    row = {
        "current": (historical, None, 0),
        "confirmed": (other, historical, 1),
        "ambiguous": (historical, other, 1),
    }[state]
    with closing(sqlite3.connect(issuer_path, autocommit=True)) as authority:
        authority.execute("UPDATE current_primary SET current_digest=?,prepared_digest=?,commit_dispatched=?", row)
        if state == "ambiguous":
            with pytest.raises(ContentUnavailable, match="checkpoint does not match"), open_store():
                pytest.fail("an unconfirmed historical dispatch reopened")
            assert (
                authority.execute("SELECT current_digest,prepared_digest,commit_dispatched FROM current_primary").fetchone()
                == row
            )
            return
        with open_store() as (reopened, _, _, _):
            assert reopened.list_sessions() == ("root",)
            assert authority.execute(
                "SELECT current_digest,prepared_digest,commit_dispatched FROM current_primary"
            ).fetchone() == (current, None, 0)
    with closing(sqlite3.connect(path, autocommit=True)) as stale:
        stale.execute("UPDATE sk_session SET drive_retry_at_ms=12345 WHERE session_id='root'")
    with pytest.raises(ContentUnavailable, match="checkpoint does not match"), open_store():
        pytest.fail("a primary changed outside the issuer reopened")


@pytest.mark.parametrize("cut", ["grant", "prepare", "dispatch"])
def test_enrolled_process_exit_preserves_the_exact_unfinished_boundary(enrolled_bucket, monkeypatch, cut):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (_, driver, _, _):
        driver.create("root", "/outside")
        driver.create("neighbor", "/available")
    journal = SQLiteAllocationJournal.open(journal_path)
    before = set(journal.scoped_allocations("default", ("root",)))
    method = {
        "grant": "close_confirmed_grant",
        "prepare": "prepare_primary",
        "dispatch": "mark_primary_commit",
    }[cut]

    def interrupted_write():
        with open_store() as (store, driver, _, _):
            issuer = store._current_issuer
            original = getattr(issuer, method)

            def exit_process(*args, **kwargs):
                if cut != "grant":
                    original(*args, **kwargs)
                os._exit(73)

            setattr(issuer, method, exit_process)
            driver.push("root", InboxItem("cut", "user", {"content": "candidate SQL publication"}))

    process = multiprocessing.get_context("fork").Process(target=interrupted_write)
    process.start()
    try:
        process.join(30)
        assert process.exitcode == 73
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()

    (orphan,) = set(journal.scoped_allocations("default", ("root",))) - before
    assert orphan.put_confirmed
    with closing(sqlite3.connect(issuer_path)) as authority:
        confirmed = authority.execute(
            "SELECT put_confirmed FROM allocation_owner WHERE allocation_id=?", (orphan.allocation_id,)
        ).fetchone()
        checkpoint = authority.execute("SELECT prepared_digest IS NOT NULL,commit_dispatched FROM current_primary").fetchone()
    assert confirmed == (int(cut != "grant"),)
    assert checkpoint == (int(cut != "grant"), int(cut == "dispatch"))
    if cut == "dispatch":
        with pytest.raises(ContentUnavailable, match="checkpoint does not match"), open_store():
            pytest.fail("an ambiguous primary dispatch unexpectedly reopened")
        return

    with open_store() as (store, driver, _, _):
        assert not store.peek_inbox("root")
        if cut == "grant":
            with monkeypatch.context() as patch:
                patch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(orphan.pin_until_ms))
                with pytest.raises(ContentCleanupUnavailable, match="retired write grant"):
                    store.collect_s3_orphan("default", orphan.allocation_id)
            assert journal.get(orphan.allocation_id) == orphan
        driver.push("neighbor", InboxItem("new", "user", {"content": "fresh ciphertext"}))
        with closing(sqlite3.connect(issuer_path)) as authority:
            assert authority.execute(
                "SELECT put_confirmed FROM allocation_owner WHERE allocation_id=?", (orphan.allocation_id,)
            ).fetchone() == (1,)
            assert authority.execute("SELECT prepared_digest,commit_dispatched FROM current_primary").fetchone() == (None, 0)
        root = store.read("root", limit=1).records[0].record
        actor = Principal.from_dict(root.payload["principal"])
        binding = content_runtime_binding_for(store)
        assert binding is not None
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
        assert deletion.forget_session("default", "root", actor=actor).operation == "forget"


def test_enrolled_commit_rejection_and_expired_fence_settle_observed_rollbacks(enrolled_bucket, monkeypatch):
    open_store, issuer_path, _, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        driver.create("neighbor", "/available")

        def reject_commit(action, operation, *_):
            if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(reject_commit)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                driver.push("root", InboxItem("cut", "user", {"content": "rejected SQL commit"}))
        finally:
            store.connection.set_authorizer(None)
        assert not store.peek_inbox("root")

        before = store._one("SELECT drive_retry_at_ms FROM sk_session WHERE session_id='root'")
        now = 0
        mark = _SQLiteAllocationIssuer.mark_primary_commit

        def slow_dispatch(issuer, current, prepared):
            nonlocal now
            mark(issuer, current, prepared)
            now = 5

        with monkeypatch.context() as patch:
            patch.setattr(_SQLiteAllocationIssuer, "mark_primary_commit", slow_dispatch)
            with pytest.raises(KeyUnavailable, match="deadline expired"), store.atomic() as tx:
                tx._bind_persistence_deadline(5, lambda: now)
                with tx._external_call_budget(reserve_ns=1):
                    store._rows("UPDATE sk_session SET drive_retry_at_ms=37 WHERE session_id='root'")
        assert store._one("SELECT drive_retry_at_ms FROM sk_session WHERE session_id='root'") == before
        with closing(sqlite3.connect(issuer_path)) as authority:
            assert authority.execute("SELECT prepared_digest,commit_dispatched FROM current_primary").fetchone() == (None, 0)

    with open_store() as (store, driver, _, _):
        assert not store.peek_inbox("root")
        driver.push("neighbor", InboxItem("ok", "user", {"content": "after observed rollbacks"}))
        assert tuple(entry.item.input_id for entry in store.peek_inbox("neighbor")) == ("ok",)
        hashes = 0
        primary_digest = store._primary_digest

        def count_image():
            nonlocal hashes
            hashes += 1
            return primary_digest()

        with monkeypatch.context() as patch:
            patch.setattr(store, "_primary_digest", count_image)
            with store.atomic():
                store._rows("UPDATE sk_session SET drive_retry_at_ms=41 WHERE session_id='root'")
        assert hashes == 1


@pytest.mark.parametrize("lost_delete_reply", [False, True])
def test_rustfs_collects_only_an_expired_confirmed_upload_without_sql_ownership(
    enrolled_bucket,
    monkeypatch,
    lost_delete_reply,
):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        root = store.read("root", limit=1).records[0].record
        workspace = ContentRef.from_dict(root.payload["workspace"])
        journal = SQLiteAllocationJournal.open(journal_path)
        original = set(journal.scoped_allocations("default", ("root",)))
        live = next(
            allocation
            for allocation in original
            if allocation.owner is not None and allocation.owner.content_id == workspace.content_id
        )
        original_link = SessionContentWriter.link_input

        def fail_after_link(*args, **kwargs):
            original_link(*args, **kwargs)
            raise ValueError("cut after acknowledged upload")

        with monkeypatch.context() as patch:
            patch.setattr(SessionContentWriter, "link_input", fail_after_link)
            with pytest.raises(ValueError, match="after acknowledged upload"):
                driver.push("root", InboxItem("rollback", "user", {"content": "confirmed orphan"}))
        (orphan,) = set(journal.scoped_allocations("default", ("root",))) - original
        assert orphan.put_confirmed and orphan.owner is not None
        assert not store.peek_inbox("root")
        assert not store.collect_s3_orphan("default", orphan.allocation_id)
        assert journal.get(orphan.allocation_id) == orphan

    with open_store(lose="ciphertext") as (store, driver, _, _):
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.push("root", InboxItem("unconfirmed", "user", {"content": "unconfirmed orphan"}))
        (uncertain,) = set(journal.scoped_allocations("default", ("root",))) - {*original, orphan}
        assert not uncertain.put_confirmed

    def observe(transport, allocation):
        request = _S3Request("get_object", bucket, prefix + allocation.allocation_id.hex(), ciphertext_size=1)
        return transport.execute(request, deadline_ns=monotonic_ns() + 5_000_000_000)

    monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(uncertain.pin_until_ms))
    with open_store(lose="delete" if lost_delete_reply else None) as (store, driver, _, _):
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        adapter = binding._object_content.objects
        assert isinstance(adapter, S3CiphertextStore)
        _, bucket, prefix = adapter._storage_identity
        assert observe(adapter._transport, orphan).status == 200
        assert not store.collect_s3_orphan("another-tenant", orphan.allocation_id)
        assert not store.collect_s3_orphan("default", live.allocation_id)
        assert not store.collect_s3_orphan("default", uncertain.allocation_id)
        if lost_delete_reply:
            with pytest.raises(ContentCleanupUnavailable, match="could not verify terminal storage evidence"):
                store.collect_s3_orphan("default", orphan.allocation_id)
            claim = journal.get(orphan.allocation_id)
            assert claim is not None and claim.state == "reaping" and not claim.delete_confirmed
        else:
            assert store.collect_s3_orphan("default", orphan.allocation_id)
        assert observe(adapter._transport, orphan).error == "missing"
        assert observe(adapter._transport, uncertain).status == 200
        assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"

    with open_store() as (store, driver, _, _):
        assert store.collect_s3_orphan("default", orphan.allocation_id)
        assert store.collect_s3_orphan("default", orphan.allocation_id)
        claim = journal.get(orphan.allocation_id)
        assert claim is not None and claim.state == "reaping" and claim.delete_confirmed
        with closing(sqlite3.connect(issuer_path)) as issuer:
            assert issuer.execute(
                "SELECT absence_confirmed FROM allocation_owner WHERE allocation_id=?", (orphan.allocation_id,)
            ).fetchone() == (1,)
        assert not store.peek_inbox("root")
        driver.push("root", InboxItem("next", "user", {"content": "admissions still work"}))
        assert tuple(row.item.input_id for row in store.peek_inbox("root")) == ("next",)


@pytest.mark.parametrize("operation", ["forget", "purge"])
def test_rustfs_terminal_erasure_includes_acknowledged_primary_rollback(enrolled_bucket, tmp_path, monkeypatch, operation):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    journal_snapshot = tmp_path / "earlier-journal.sqlite"
    journal_snapshot.touch(mode=0o600)
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("root", "/outside")
        driver.create("neighbor", "/available")
        with closing(sqlite3.connect(journal_path)) as source, closing(sqlite3.connect(journal_snapshot)) as target:
            source.backup(target)
        link = SessionContentWriter.link_input

        def fail_after_link(*args, **kwargs):
            link(*args, **kwargs)
            raise ValueError("cut after the acknowledgement")

        with monkeypatch.context() as patch:
            patch.setattr(SessionContentWriter, "link_input", fail_after_link)
            with pytest.raises(ValueError, match="after the acknowledgement"):
                driver.push("root", InboxItem("rollback", "user", {"content": "acknowledged ciphertext"}))
        assert not store.peek_inbox("root")

    earlier = SQLiteAllocationJournal.open(journal_snapshot).scoped_allocations("default", ("root",))
    current = SQLiteAllocationJournal.open(journal_path).scoped_allocations("default", ("root",))
    (rolled_back,) = set(current) - set(earlier)
    assert rolled_back.owner is not None and rolled_back.put_confirmed
    with open_store(lose="delete") as (store, _, _, _):
        assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (rolled_back.owner.content_id,))
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        objects = binding._object_content.objects
        assert isinstance(objects, S3CiphertextStore) and objects._issuer is not None
        deadline_ns = monotonic_ns() + 5_000_000_000
        with pytest.raises(ContentUnavailable, match="independent owner evidence"):
            objects._issuer.require_retired_inventory("default", "root", earlier, deadline_ns=deadline_ns)
        objects._issuer.require_retired_inventory("default", "root", current, deadline_ns=deadline_ns)
        root = store.read("root", limit=1).records[0].record
        actor = Principal.from_dict(root.payload["principal"])
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
        erase = getattr(deletion, f"{operation}_session")
        with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence") as pending:
            erase("default", "root", actor=actor)
        assert pending.value.__cause__ is not None
        first = store._tombstone("root")
        assert first is not None and first.state.value == "pending"
        assert len(SQLiteAllocationJournal.open(journal_path).scoped_allocations("default", ("root",))) == len(current)

    with open_store() as (store, _, _, _):
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        objects = binding._object_content.objects
        assert isinstance(objects, S3CiphertextStore) and objects._issuer is not None
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
        erase = getattr(deletion, f"{operation}_session")

        def lose_owner_release(*args, **kwargs):
            raise ContentCleanupUnavailable("cut after journal release")

        with monkeypatch.context() as patch:
            patch.setattr(objects._issuer, "release_erased_scope", lose_owner_release)
            with pytest.raises(ContentCleanupUnavailable, match="after journal release"):
                erase("default", "root", actor=actor)
        assert store._tombstone("root") == first
        assert not store._rows("SELECT 1 FROM sk_session_key WHERE session_id='root'")
        assert not SQLiteAllocationJournal.open(journal_path).scoped_allocations("default", ("root",))
        assert objects._issuer.has_scope("default", "root")

    with open_store() as (store, driver, _, _):
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        objects = binding._object_content.objects
        assert isinstance(objects, S3CiphertextStore) and objects._issuer is not None
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
        erase = getattr(deletion, f"{operation}_session")
        receipt = erase("default", "root", actor=actor)
        assert receipt == erase("default", "root", actor=actor)
        completed = store._tombstone("root")
        assert completed is not None and completed.state.value == "complete" and completed.signature == first.signature
        _, bucket, prefix = objects._storage_identity
        for allocation in current:
            request = _S3Request("get_object", bucket, prefix + allocation.allocation_id.hex(), ciphertext_size=1)
            assert objects._transport.execute(request, deadline_ns=monotonic_ns() + 5_000_000_000).error == "missing"
        journal = SQLiteAllocationJournal.open(journal_path)
        assert not journal.scoped_allocations("default", ("root",))
        assert not journal.scoped_key_intents("default", ("root",))
        assert not objects._issuer.has_scope("default", "root")
        with closing(sqlite3.connect(issuer_path)) as authority:
            assert authority.execute("SELECT count(*) FROM scoped_erasure").fetchone() == (0,)
        if operation == "forget":
            assert deletion.read_skeleton("default", "root").records
        else:
            assert not store._rows("SELECT 1 FROM sk_session WHERE session_id='root'")
        with pytest.raises((SessionNotLive, ContentUnavailable), match=r"cannot be reused|fenced for deletion"):
            driver.create("root", "/outside")
        neighbor = store.read("neighbor", limit=1).records[0].record
        workspace = ContentRef.from_dict(neighbor.payload["workspace"])
        assert driver.read_record_content("neighbor", 1, workspace, slot=SESSION_WORKSPACE) == "/available"
        driver.push("neighbor", InboxItem("next", "user", {"content": "new content"}))
        issued = journal.scoped_allocations("default", ("neighbor",))
        assert max(item.allocation_id for item in issued) > max(item.allocation_id for item in current)
