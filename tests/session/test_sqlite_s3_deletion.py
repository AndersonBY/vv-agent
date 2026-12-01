from __future__ import annotations

import json
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
from threading import Barrier
from time import monotonic_ns
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent.kernel._content import ContentCleanupUnavailable, ContentRef, ContentUnavailable, KeyUnavailable, Principal
from vv_agent.kernel._content_runtime import ContentRuntimeUnavailable, SessionContentWriter, content_runtime_binding_for
from vv_agent.session import _sqlite_allocation_journal
from vv_agent.session._s3_transport import _S3Request, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import SESSION_WORKSPACE
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3ProcessTransport
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import SessionDriver

from .test_postgres_s3_content import _client


class _ObjectRequestCut:
    def __init__(self, transport):
        self.transport = transport
        self.endpoint_url = transport.endpoint_url
        self.delay_ciphertext = False
        self.lose_delete_ack = False
        self.lose_ciphertext_ack = False
        self.lose_retirement_ack = False
        self.lose_retirement_read = False
        self.retirement_puts = 0
        self.ciphertext = None
        self.after_marker = None
        self.after_ciphertext = None

    def execute(self, request, *, deadline_ns, authorize=None):
        if self.lose_retirement_read and self.retirement_puts and request.operation == "get_object":
            self.lose_retirement_read = False
            raise _S3TransportTimeout(may_have_dispatched=False)
        publishes_ciphertext = request.operation == "put_object" and request.if_match is not None and request.body != b"\x00"
        if self.delay_ciphertext and publishes_ciphertext:
            assert authorize is not None
            authorize()
            self.ciphertext = request
            raise _S3TransportTimeout(may_have_dispatched=True)
        reply = self.transport.execute(request, deadline_ns=deadline_ns, authorize=authorize)
        if publishes_ciphertext:
            self.ciphertext = request
            if self.after_ciphertext is not None:
                self.after_ciphertext()
            if self.lose_ciphertext_ack:
                assert reply.status == 200
                raise _S3TransportTimeout(may_have_dispatched=True)
        if self.after_marker is not None and request.operation == "put_object" and request.if_none_match == "*":
            self.after_marker()
        if self.lose_delete_ack and request.operation == "delete_object":
            assert reply.status == 204
            raise _S3TransportTimeout(may_have_dispatched=True)
        if request.operation == "put_object" and request.body == b"\x00":
            self.retirement_puts += 1
            if self.lose_retirement_ack:
                assert reply.status == 200
                raise _S3TransportTimeout(may_have_dispatched=True)
        return reply


@pytest.fixture
def object_sqlite(tmp_path, monkeypatch, request):
    port = os.environ.get("VV_AGENT_TEST_LOOPBACK_RUSTFS_PORT")
    if port is None:
        pytest.skip("a disposable loopback RustFS server is required")
    # Allow Python worker imports under test load before exercising storage deadlines.
    monkeypatch.setattr("vv_agent.session._s3_transport._STARTUP_NS", 20_000_000_000)
    endpoint = f"http://127.0.0.1:{int(port)}"
    factory = partial(_client, endpoint, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"])
    bucket = f"w2d-sqlite-erase-{uuid4().hex}"
    journal_path = tmp_path / "allocation.sqlite"
    issuer_path = None
    if getattr(request, "param", False):
        issuer_path = tmp_path / "authority" / "issuer.sqlite"
        issuer_path.parent.mkdir(mode=0o700)
    with (
        closing(factory()) as inspector,
        S3ProcessTransport(factory, endpoint_url=endpoint) as transport,
        closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as provider,
    ):
        inspector.create_bucket(Bucket=bucket)
        cut = _ObjectRequestCut(transport)
        try:
            with SQLiteStore.s3_standalone(
                str(tmp_path / "primary.sqlite"),
                journal_path=journal_path,
                namespace="deletion",
                bucket=bucket,
                transport=cut,
                key_provider=provider,
                provision=True,
                allocation_issuer_path=issuer_path,
            ) as store:
                signer = Ed25519LedgerSigner("deletion-fixture", Ed25519PrivateKey.generate())
                store.configure_input_admission(signer)
                journal = SQLiteAllocationJournal.open(journal_path)
                binding = content_runtime_binding_for(store)
                assert binding is not None and binding._object_content is not None
                objects = binding._object_content.objects
                with closing(SessionDriver(store=store)) as driver:
                    yield store, driver, provider, journal, objects, cut
        finally:
            for entry in inspector.list_objects_v2(Bucket=bucket).get("Contents", ()):
                inspector.delete_object(Bucket=bucket, Key=entry["Key"])
            inspector.delete_bucket(Bucket=bucket)


def _deadline() -> int:
    return monotonic_ns() + 5_000_000_000


@pytest.mark.parametrize("cut_point", ["sql_rollback", "lost_put_reply", "journal_busy"])
def test_rustfs_put_confirmation_is_durable_and_precedes_sql_publication(object_sqlite, tmp_path, monkeypatch, cut_point):
    store, driver, provider, journal, objects, cut = object_sqlite
    driver.create("root", "/outside")
    record = store.read("root", limit=1).records[0].record
    workspace = ContentRef.from_dict(record.payload["workspace"])
    committed = journal.scoped_allocations("default", ("root",))
    assert committed and all(item.put_confirmed for item in committed)
    assert set(store._rows("SELECT object_locator FROM sk_content")) == {(b"\x01" + item.allocation_id,) for item in committed}

    journal_path = tmp_path / "allocation.sqlite"
    original_link = SessionContentWriter.link_input

    def fail_after_link(*args, **kwargs):
        original_link(*args, **kwargs)
        (allocation,) = set(journal.scoped_allocations("default", ("root",))) - set(committed)
        assert allocation.put_confirmed
        assert store._rows("SELECT 1 FROM sk_inbox WHERE session_id='root'")
        raise ValueError("cut after content link")

    with closing(sqlite3.connect(journal_path)) as blocker, monkeypatch.context() as patch:
        if cut_point == "sql_rollback":
            patch.setattr(SessionContentWriter, "link_input", fail_after_link)
        elif cut_point == "lost_put_reply":
            cut.lose_ciphertext_ack = True
        else:
            cut.after_ciphertext = lambda: blocker.execute("BEGIN IMMEDIATE")
        error = ValueError if cut_point == "sql_rollback" else CiphertextTemporarilyUnavailable
        with pytest.raises(error):
            driver.push("root", InboxItem("cut", "user", {"content": "candidate ciphertext"}))
        blocker.rollback()
    cut.after_ciphertext = None
    cut.lose_ciphertext_ack = False

    request = cut.ciphertext
    assert request is not None and request.key is not None and request.body is not None
    (orphan,) = set(journal.scoped_allocations("default", ("root",))) - set(committed)
    assert orphan.owner is not None and orphan.put_confirmed == (cut_point == "sql_rollback")
    assert orphan.allocation_id == bytes.fromhex(request.key.rsplit("/", 1)[1])
    assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (orphan.owner.content_id,))
    assert not store._rows("SELECT 1 FROM sk_inbox WHERE session_id='root'")
    if not orphan.put_confirmed:
        with pytest.raises(ContentUnavailable):
            objects._bound_allocation(orphan.owner, b"\x01" + orphan.allocation_id)

    cut.transport.close()
    cut.transport.start()
    probe = _S3Request("get_object", request.bucket, request.key, ciphertext_size=len(request.body))
    assert cut.transport.execute(probe, deadline_ns=_deadline()).body == request.body
    assert SQLiteAllocationJournal.open(journal_path).get(orphan.allocation_id) == orphan
    with SQLiteStore.s3_standalone(
        store.path,
        journal_path=journal_path,
        namespace="deletion",
        bucket=request.bucket,
        transport=cut,
        key_provider=provider,
    ) as reopened:
        reopened.configure_input_admission(store._input_admission_policy()[2])
        with closing(SessionDriver(store=reopened)) as restarted:
            assert restarted.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
            assert reopened.peek_inbox("root") == ()


def test_rustfs_historical_unbound_reservation_preserves_current_bound_marker(object_sqlite, tmp_path, monkeypatch):
    store, driver, provider, journal, _, cut = object_sqlite
    driver.create("root", "/outside")
    historical_primary = tmp_path / "historical-primary.sqlite"
    historical_journal = tmp_path / "historical-allocation.sqlite"

    def snapshot_before_bind():
        for path, snapshot in ((store.path, historical_primary), (tmp_path / "allocation.sqlite", historical_journal)):
            snapshot.touch(mode=0o600)
            with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(snapshot)) as destination:
                source.backup(destination)

    cut.after_marker = snapshot_before_bind
    cut.delay_ciphertext = True
    with pytest.raises(CiphertextTemporarilyUnavailable):
        driver.push("root", InboxItem("late", "user", {"content": "unconfirmed ciphertext publication"}))
    ciphertext = cut.ciphertext
    assert ciphertext is not None and ciphertext.key is not None and ciphertext.body is not None
    allocation_id = bytes.fromhex(ciphertext.key.rsplit("/", 1)[1])
    bound = journal.get(allocation_id)
    assert bound is not None and bound.state == "bound" and bound.owner is not None
    assert store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (bound.owner.content_id,)) == []
    marker = _S3Request("get_object", ciphertext.bucket, ciphertext.key, ciphertext_size=8)
    current_marker = cut.transport.execute(marker, deadline_ns=_deadline())
    assert current_marker.status == 200 and current_marker.etag == bound.reservation_etag == ciphertext.if_match
    assert current_marker.etag is not None and current_marker.body is not None

    historical = SQLiteAllocationJournal.open(historical_journal)
    candidate = historical.get(allocation_id)
    assert candidate is not None and candidate.state == "unbound" and candidate.reservation_etag is None
    with (
        SQLiteStore.s3_standalone(
            str(historical_primary),
            journal_path=historical_journal,
            namespace="deletion",
            bucket=ciphertext.bucket,
            transport=cut,
            key_provider=provider,
        ) as reopened,
        monkeypatch.context() as expiry,
    ):
        expiry.setattr(_sqlite_allocation_journal, "_NOW_MS", str(candidate.pin_until_ms))
        assert historical.anonymous_candidates(limit=1) == (candidate,)
        with pytest.raises(ContentCleanupUnavailable, match="independent current ownership evidence"):
            reopened.collect_unbound_s3_reservations(limit=1)
        assert historical.get(allocation_id) == candidate
        assert cut.transport.execute(marker, deadline_ns=_deadline()) == current_marker
        assert cut.transport.execute(ciphertext, deadline_ns=_deadline()).status == 200
        with pytest.raises(ContentCleanupUnavailable, match="independent current ownership evidence"):
            reopened.collect_unbound_s3_reservations(limit=1)
    probe = _S3Request("get_object", ciphertext.bucket, ciphertext.key, ciphertext_size=len(ciphertext.body))
    assert cut.transport.execute(probe, deadline_ns=_deadline()).body == ciphertext.body
    assert journal.get(allocation_id) == bound


def _assert_pending(store, deletion, operation, actor) -> None:
    action = getattr(deletion, f"{operation}_session")
    with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
        action("default", "root", actor=actor)
    state = {"forget": "forgetting", "purge": "purging"}[operation]
    assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='root'") == (state,)
    assert store._one("SELECT state FROM sk_session_key WHERE session_id='root'") == ("destroying",)
    tombstone = store._tombstone("root")
    assert tombstone is not None and tombstone.state.value == "pending"
    assert tombstone.actor == actor and tombstone.signature is not None
    if operation == "forget":
        assert deletion.read_skeleton("default", "root").tombstone == tombstone
    else:
        # Pending purge tombstones are authenticated on every retry.
        with pytest.raises(Conflict, match="still pending"):
            deletion.verify_tombstones("default", "root")


@pytest.mark.parametrize("object_sqlite", [True], ids=["independent-issuer"], indirect=True)
def test_rustfs_issued_addresses_survive_restart_and_keep_unconfirmed_put_pending(object_sqlite, tmp_path, monkeypatch):
    store, driver, provider, journal, objects, cut = object_sqlite
    driver.create("root", "/outside")
    driver.create("neighbor", "/neighbor")
    original = journal.scoped_allocations("default", ("root",))
    assert original and all(item.put_confirmed for item in original)
    root = store.read("root", limit=1).records[0].record
    actor = Principal.from_dict(root.payload["principal"])

    link = SessionContentWriter.link_input

    def fail_after_link(*args, **kwargs):
        link(*args, **kwargs)
        raise ValueError("cut after content publication")

    with monkeypatch.context() as patch:
        patch.setattr(SessionContentWriter, "link_input", fail_after_link)
        with pytest.raises(ValueError, match="cut after content publication"):
            driver.push("root", InboxItem("rollback", "user", {"content": "acknowledged ciphertext"}))

    (orphan,) = set(journal.scoped_allocations("default", ("root",))) - set(original)
    assert orphan.owner is not None and orphan.put_confirmed
    assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (orphan.owner.content_id,))
    cut.lose_ciphertext_ack = True
    with pytest.raises(CiphertextTemporarilyUnavailable):
        driver.push("root", InboxItem("lost", "user", {"content": "unconfirmed ciphertext"}))
    cut.lose_ciphertext_ack = False
    (uncertain,) = set(journal.scoped_allocations("default", ("root",))) - {*original, orphan}
    assert uncertain.owner is not None and not uncertain.put_confirmed
    assert not store._rows("SELECT 1 FROM sk_inbox WHERE session_id='root'")

    deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
    _assert_pending(store, deletion, "forget", actor)
    pending = store._tombstone("root")
    claim = journal.claim_bound(orphan)
    assert claim is not None and claim.put_confirmed
    cut.lose_delete_ack = True
    with pytest.raises(ContentCleanupUnavailable, match="deletion did not confirm success"):
        objects.delete_claimed(claim, check_fence=lambda: None)
    cut.lose_delete_ack = False
    _, bucket, prefix = objects._storage_identity
    probe = _S3Request("get_object", bucket, prefix + orphan.allocation_id.hex(), ciphertext_size=20)
    assert cut.transport.execute(probe, deadline_ns=_deadline()).error == "missing"

    cut.transport.close()
    cut.transport.start()
    with (
        pytest.raises(ContentRuntimeUnavailable, match="binding does not match"),
        SQLiteStore.s3_standalone(
            store.path,
            journal_path=tmp_path / "allocation.sqlite",
            namespace="deletion",
            bucket=bucket,
            transport=cut,
            key_provider=provider,
        ),
    ):
        pytest.fail("an issuer-enrolled installation opened without its issuer")
    with (
        closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as reopened_provider,
        SQLiteStore.s3_standalone(
            store.path,
            journal_path=tmp_path / "allocation.sqlite",
            namespace="deletion",
            bucket=bucket,
            transport=cut,
            key_provider=reopened_provider,
            allocation_issuer_path=tmp_path / "authority" / "issuer.sqlite",
        ) as reopened,
    ):
        reopened.configure_input_admission(store._input_admission_policy()[2])
        restarted_deletion = SessionDeletionStore(reopened, SQLiteContentStore(reopened, reopened_provider))
        _assert_pending(reopened, restarted_deletion, "forget", actor)
        assert reopened._tombstone("root") == pending
        assert journal.get(uncertain.allocation_id) == uncertain
        assert journal.get(claim.allocation_id) == claim

        before = set(journal.scoped_allocations("default", ("neighbor",)))
        with closing(SessionDriver(store=reopened)) as restarted:
            neighbor = reopened.read("neighbor", limit=1).records[0].record
            workspace = ContentRef.from_dict(neighbor.payload["workspace"])
            assert restarted.read_record_content("neighbor", 1, workspace, slot=SESSION_WORKSPACE) == "/neighbor"
            restarted.push("neighbor", InboxItem("new", "user", {"content": "fresh ciphertext"}))
        (new,) = set(journal.scoped_allocations("default", ("neighbor",))) - before
        assert new.put_confirmed
        assert new.allocation_id[:24] == uncertain.allocation_id[:24]
        assert new.allocation_id > uncertain.allocation_id > orphan.allocation_id
        assert cut.transport.execute(probe, deadline_ns=_deadline()).error == "missing"


@pytest.mark.parametrize("operation", ["forget", "purge"])
def test_rustfs_delayed_put_and_acknowledged_delete_keep_erasure_pending(object_sqlite, operation):
    store, driver, provider, journal, objects, cut = object_sqlite
    driver.create("root", "/outside")
    record = store.read("root", limit=1).records[0].record
    workspace = ContentRef.from_dict(record.payload["workspace"])
    actor = Principal.from_dict(record.payload["principal"])
    content = SQLiteContentStore(store, provider)
    wrapped = content._wrapped_key(content._session_key("default", "root"))
    deletion = SessionDeletionStore(store, content)

    cut.delay_ciphertext = True
    with pytest.raises(CiphertextTemporarilyUnavailable) as interrupted:
        driver.push("root", InboxItem("late", "user", {"content": "unconfirmed ciphertext publication"}))
    assert interrupted.value.may_have_dispatched
    ciphertext = cut.ciphertext
    assert ciphertext is not None and ciphertext.key is not None and ciphertext.body is not None
    allocation_id = bytes.fromhex(ciphertext.key.rsplit("/", 1)[1])
    bound = journal.get(allocation_id)
    assert bound is not None and bound.state == "bound" and bound.owner is not None
    assert bound.reservation_etag == ciphertext.if_match
    assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (bound.owner.content_id,))
    assert not store._rows("SELECT 1 FROM sk_inbox WHERE session_id='root'")

    _assert_pending(store, deletion, operation, actor)
    with pytest.raises(KeyUnavailable):
        provider.unwrap("default", "root", wrapped)
    with pytest.raises(ContentUnavailable):
        driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)

    # Deliver the provider request held by the cut after the application fenced
    # the session. Its real response can no longer authorize SQL publication.
    probe = _S3Request("get_object", ciphertext.bucket, ciphertext.key, ciphertext_size=len(ciphertext.body))
    late = cut.transport.execute(ciphertext, deadline_ns=_deadline())
    assert late.status == 200
    assert cut.transport.execute(probe, deadline_ns=_deadline()).body == ciphertext.body
    _assert_pending(store, deletion, operation, actor)
    assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (bound.owner.content_id,))

    # Observe the exact S3 DELETE in isolation. Its receipt has no write fence.
    claim = journal.claim_bound(bound)
    assert claim is not None
    objects.delete_claimed(claim, check_fence=lambda: None)
    assert cut.transport.execute(probe, deadline_ns=_deadline()).error == "missing"
    _assert_pending(store, deletion, operation, actor)
    assert journal.get(allocation_id) == claim and not claim.delete_confirmed


def test_rustfs_delete_ack_loss_does_not_confirm_bound_deletion(object_sqlite):
    store, driver, provider, journal, objects, cut = object_sqlite
    driver.create("root", "/outside")
    actor = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
    deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
    _assert_pending(store, deletion, "forget", actor)

    allocation = journal.scoped_allocations("default", ("root",))[0]
    claim = journal.claim_bound(allocation)
    assert claim is not None
    cut.lose_delete_ack = True
    with pytest.raises(ContentCleanupUnavailable, match="deletion did not confirm success"):
        objects.delete_claimed(claim, check_fence=lambda: None)
    assert journal.get(claim.allocation_id) == claim and not claim.delete_confirmed
    _assert_pending(store, deletion, "forget", actor)


def test_rustfs_unversioned_retirement_value_wins_conditional_write_conflict(object_sqlite):
    store, driver, provider, journal, _, cut = object_sqlite
    client_error = pytest.importorskip("botocore.exceptions").ClientError
    factory = partial(
        _client, cut.endpoint_url, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    )
    driver.create("root", "/outside")
    actor = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
    cut.delay_ciphertext = True
    with pytest.raises(CiphertextTemporarilyUnavailable):
        driver.push("root", InboxItem("late", "user", {"content": "unconfirmed ciphertext publication"}))
    ciphertext = cut.ciphertext
    assert ciphertext is not None and ciphertext.key is not None
    assert ciphertext.body is not None and ciphertext.if_match is not None
    allocation = journal.get(bytes.fromhex(ciphertext.key.rsplit("/", 1)[1]))
    assert allocation is not None and allocation.reservation_etag == ciphertext.if_match

    target = {"Bucket": ciphertext.bucket, "Key": ciphertext.key}
    retired_value = b"\x00"
    competing = Barrier(2)

    def put(body: bytes) -> int:
        with closing(factory()) as client:
            competing.wait(timeout=5)
            try:
                return client.put_object(**target, Body=body, IfMatch=allocation.reservation_etag)["ResponseMetadata"][
                    "HTTPStatusCode"
                ]
            except client_error as exc:
                return exc.response["ResponseMetadata"]["HTTPStatusCode"]

    with ThreadPoolExecutor(max_workers=2) as pool:
        retirement = pool.submit(put, retired_value)
        publication = pool.submit(put, ciphertext.body)
        retirement_status, publication_status = retirement.result(timeout=10), publication.result(timeout=10)
    assert {retirement_status, publication_status} == {200, 412}

    with closing(factory()) as client:
        # Recover using the current object after the first writer's response.
        # The original ETag must never serve as the retirement evidence.
        current = client.get_object(**target)
        with closing(current["Body"]) as body:
            assert body.read() == (retired_value if retirement_status == 200 else ciphertext.body)
        if retirement_status != 200:
            client.put_object(**target, Body=retired_value, IfMatch=current["ETag"])

    with closing(factory()) as client:
        versioning = client.get_bucket_versioning(Bucket=ciphertext.bucket)
        assert "Status" not in versioning
        recovered = client.get_object(**target)
        assert "VersionId" not in recovered and recovered["ETag"] != allocation.reservation_etag
        with closing(recovered["Body"]) as body:
            assert body.read() == retired_value
        with pytest.raises(client_error) as stale_delete:
            client.delete_object(**target, IfMatch=allocation.reservation_etag)
        assert stale_delete.value.response["ResponseMetadata"]["HTTPStatusCode"] == 412
        with pytest.raises(client_error) as already_present:
            client.put_object(**target, Body=retired_value, IfNoneMatch="*")
        assert already_present.value.response["ResponseMetadata"]["HTTPStatusCode"] == 412
        assert client.head_object(**target)["ETag"] == recovered["ETag"]

    deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
    _assert_pending(store, deletion, "forget", actor)


def test_rustfs_tag_policy_protects_retirement_value_without_completing_forget(object_sqlite):
    store, driver, provider, journal, objects, cut = object_sqlite
    _, bucket, prefix = objects._storage_identity
    rule = {"Effect": "Deny", "Principal": "*", "Resource": f"arn:aws:s3:::{bucket}/{prefix}*"}
    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {**rule, "Action": "s3:PutObject", "Condition": {"StringEquals": {"s3:ExistingObjectTag/vv-retired": "true"}}},
            {**rule, "Action": ["s3:DeleteObject", "s3:PutObjectTagging", "s3:DeleteObjectTagging"]},
        ],
    }
    factory = partial(
        _client, cut.endpoint_url, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    )
    client_error = pytest.importorskip("botocore.exceptions").ClientError
    with closing(factory()) as inspector:
        inspector.put_bucket_policy(Bucket=bucket, Policy=json.dumps(policy))
        try:
            driver.create("root", "/outside")
            actor = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
            deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
            _assert_pending(store, deletion, "forget", actor)

            allocation = journal.scoped_allocations("default", ("root",))[0]
            assert allocation.put_confirmed
            target = {"Bucket": bucket, "Key": objects._key(allocation.allocation_id)}
            previous = inspector.head_object(**target)
            inspector.put_object(**target, Body=b"\x00", IfMatch=previous["ETag"], Tagging="vv-retired=true")
            retired = inspector.get_object(**target)
            with closing(retired["Body"]) as body:
                assert body.read() == b"\x00"
            assert inspector.get_object_tagging(**target)["TagSet"] == [{"Key": "vv-retired", "Value": "true"}]
            assert retired["ETag"] != allocation.reservation_etag

            with pytest.raises(client_error) as rejected_put:
                inspector.put_object(**target, Body=b"another value", IfMatch=retired["ETag"])
            with pytest.raises(client_error) as rejected_tag_removal:
                inspector.delete_object_tagging(**target)
            with pytest.raises(client_error) as rejected_delete:
                inspector.delete_object(**target)
            for rejection in (rejected_put, rejected_tag_removal, rejected_delete):
                assert rejection.value.response["ResponseMetadata"]["HTTPStatusCode"] == 403
            driver.create("neighbor", "/neighbor")
            assert store.read("neighbor", limit=1).records

            _assert_pending(store, deletion, "forget", actor)
            assert journal.get(allocation.allocation_id) == allocation
        finally:
            inspector.delete_bucket_policy(Bucket=bucket)


@pytest.mark.parametrize("remove_marker", [False, True], ids=["reservation", "absent"])
def test_rustfs_exact_claim_replacement_recovers_lost_put_ack(object_sqlite, tmp_path, remove_marker):
    store, driver, provider, journal, objects, cut = object_sqlite
    driver.create("root", "/outside")
    record = store.read("root", limit=1).records[0].record
    actor = Principal.from_dict(record.payload["principal"])
    workspace = ContentRef.from_dict(record.payload["workspace"])
    content = SQLiteContentStore(store, provider)
    deletion = SessionDeletionStore(store, content)
    committed = journal.scoped_allocations("default", ("root",))
    assert committed
    backup_path = tmp_path / "historical-primary.sqlite"
    with closing(sqlite3.connect(store.path)) as source, closing(sqlite3.connect(backup_path)) as backup:
        source.backup(backup)

    cut.delay_ciphertext = True
    with pytest.raises(CiphertextTemporarilyUnavailable):
        driver.push("root", InboxItem("late", "user", {"content": "unconfirmed ciphertext publication"}))
    delayed = cut.ciphertext
    assert delayed is not None and delayed.key is not None and delayed.body is not None
    allocation_id = bytes.fromhex(delayed.key.rsplit("/", 1)[1])
    orphan = journal.get(allocation_id)
    assert orphan is not None and orphan.owner is not None
    assert not store._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (orphan.owner.content_id,))
    _assert_pending(store, deletion, "forget", actor)

    cut.lose_retirement_ack = True
    cut.lose_retirement_read = True
    with store.for_tenant("default").atomic() as tx:

        def check_fence():
            store._require_content_write_fence(tx)

        assert set(journal.scoped_allocations("default", ("root",))) == {*committed, orphan}
        claims = tuple(journal.claim_bound(item) for item in (*committed, orphan))
        assert all(claim is not None for claim in claims)
        if remove_marker:
            objects.delete_claimed(claims[-1], check_fence=check_fence)
        with pytest.raises(ContentCleanupUnavailable, match="retirement value is unavailable"):
            objects._replace_claimed_ciphertext(
                claims[0], check_fence=check_fence, deadline_ns=_deadline(), clock_ns=monotonic_ns
            )
        assert journal.get(claims[0].allocation_id) == claims[0]
        assert cut.retirement_puts == 1
        for claim in claims:
            objects._replace_claimed_ciphertext(claim, check_fence=check_fence, deadline_ns=_deadline(), clock_ns=monotonic_ns)
    assert cut.retirement_puts == len(claims)

    cut.transport.close()
    cut.transport.start()
    factory = partial(
        _client, cut.endpoint_url, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"]
    )
    client_error = pytest.importorskip("botocore.exceptions").ClientError
    with closing(factory()) as client, pytest.raises(client_error) as replay:
        client.put_object(Bucket=delayed.bucket, Key=delayed.key, Body=delayed.body, IfMatch=delayed.if_match)
    assert replay.value.response["ResponseMetadata"]["HTTPStatusCode"] == 412
    with store.for_tenant("default").atomic() as tx:
        for claim in claims:
            objects._replace_claimed_ciphertext(
                claim,
                check_fence=lambda: store._require_content_write_fence(tx),
                deadline_ns=_deadline(),
                clock_ns=monotonic_ns,
            )
    assert cut.retirement_puts == len(claims)
    assert journal.scoped_allocations("default", ("root",)) == tuple(sorted(claims, key=lambda claim: claim.allocation_id))
    assert not store._rows("SELECT 1 FROM sk_inbox WHERE session_id='root'")
    _assert_pending(store, deletion, "forget", actor)
    with pytest.raises(ContentUnavailable):
        driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)
    with SQLiteStore.standalone(str(backup_path)) as restored:
        old_content = SQLiteContentStore(restored, provider)
        wrapped_from_backup = old_content._wrapped_key(old_content._session_key("default", "root"))
        with pytest.raises(KeyUnavailable):
            provider.unwrap("default", "root", wrapped_from_backup)
