from __future__ import annotations

import multiprocessing
import os
import sqlite3
from contextlib import closing
from time import monotonic_ns

import pytest

from vv_agent.kernel._content import (
    ContentBindingMismatch,
    ContentCleanupUnavailable,
    ContentRef,
    ContentUnavailable,
    KeyUnavailable,
)
from vv_agent.kernel._content_runtime import SessionContentWriter, content_runtime_binding_for, publish_session_created_content
from vv_agent.session import _sqlite_allocation_journal
from vv_agent.session._s3_transport import _S3Request
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import SESSION_WORKSPACE
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.records import SessionSpec
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3CiphertextStore

from . import test_sqlite_s3_allocation_policy as _rustfs_fixture

enrolled_bucket = _rustfs_fixture.enrolled_bucket


def _read_object(store, allocation_id):
    binding = content_runtime_binding_for(store)
    assert binding is not None and binding._object_content is not None
    adapter = binding._object_content.objects
    assert isinstance(adapter, S3CiphertextStore)
    _, bucket, prefix = adapter._storage_identity
    request = _S3Request("get_object", bucket, prefix + allocation_id.hex(), ciphertext_size=1)
    return adapter._transport.execute(request, deadline_ns=monotonic_ns() + 5_000_000_000)


@pytest.mark.parametrize("cut", ["allocated", "marker", "legacy", "provider_missing"])
def test_rustfs_root_process_exit_requires_exact_before_put_evidence(enrolled_bucket, monkeypatch, cut):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    scope = ("default", "root", "root", "session/create")
    with open_store(provision=True) as (_, driver, _, _):
        driver.create("neighbor", "/neighbor")
    journal = SQLiteAllocationJournal.open(journal_path)
    neighbor = journal.scoped_allocations("default", ("neighbor",))
    with closing(sqlite3.connect(issuer_path)) as authority:
        assert not authority.execute("SELECT 1 FROM rolled_back_admission").fetchall()
        (before_address,) = authority.execute("SELECT high_water FROM issuer").fetchone()
        (before_image,) = authority.execute("SELECT current_digest FROM current_primary").fetchone()

    def interrupted_create():
        with open_store() as (store, driver, _, _):
            binding = content_runtime_binding_for(store)
            assert binding is not None and binding._object_content is not None
            provider, adapter = binding.key_provider, binding._object_content.objects
            assert isinstance(provider, LocalKeyProvider) and isinstance(adapter, S3CiphertextStore)
            issuer = store._current_issuer
            assert issuer is not None
            if cut == "marker":
                transport = adapter._transport
                execute = transport.execute

                def exit_after_marker(request, *, deadline_ns, authorize=None):
                    reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
                    if request.operation == "put_object":
                        assert request.if_none_match == "*" and reply.status == 200
                        os._exit(73)
                    return reply

                monkeypatch.setattr(transport, "execute", exit_after_marker)
            else:
                allocate = provider._allocate_exact_key

                def exit_at_key_allocation(intent):
                    if cut != "provider_missing":
                        allocate(intent)
                    os._exit(73)

                monkeypatch.setattr(provider, "_allocate_exact_key", exit_at_key_allocation)
                if cut == "legacy":
                    monkeypatch.setattr(issuer, "observe_key_reservation", lambda *_: None)
            driver.create("root", "/interrupted")

    process = multiprocessing.get_context("fork").Process(target=interrupted_create)
    process.start()
    try:
        process.join(30)
        assert process.exitcode == 73
    finally:
        if process.is_alive():
            process.kill()
            process.join()
        process.close()

    (key,) = journal.key_intents_for_admission(*scope)
    assert key.state == "allocating"
    assert not journal.scoped_allocations("default", ("root",), owned_only=True)
    with closing(sqlite3.connect(issuer_path)) as authority:
        assert authority.execute("SELECT current_digest,prepared_digest,commit_dispatched FROM current_primary").fetchone() == (
            before_image,
            None,
            0,
        )
        issuer_identity, address = authority.execute("SELECT identity,high_water FROM issuer").fetchone()
        assert address == before_address + int(cut == "marker")
        before_put = authority.execute(
            "SELECT r.journal_file,r.key_id,r.pin,r.allocations FROM rolled_back_admission r JOIN root_before_put b USING(scope)"
        ).fetchall()
        expected = [(journal._file_identity(), key.intent.key_id, key.pin_until_ms, b"")]
        assert before_put == (expected if cut in {"allocated", "provider_missing"} else [])
    marker_id = issuer_identity + address.to_bytes(8, "big")
    with open_store() as (store, driver, _, _):
        assert store.list_sessions() == ("neighbor",)
        binding = content_runtime_binding_for(store)
        assert binding is not None and isinstance(binding.key_provider, LocalKeyProvider)
        provider = binding.key_provider
        if cut == "provider_missing":
            with pytest.raises(ContentBindingMismatch, match="owner is missing"):
                provider._verify_exact_retirement(key.intent, require_owned=True)
        else:
            assert provider._verify_exact_retirement(key.intent, require_owned=True) is None
        monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(key.pin_until_ms - 1))
        cursor = store.collect_unbound_s3_reservations(limit=1)
        assert (cursor is not None) == (cut in {"allocated", "provider_missing"})
        assert journal.key_intents_for_admission(*scope) == (key,)
        with pytest.raises(KeyUnavailable, match="key intent requires reconciliation"):
            driver.create("root", "/too-early")
        if cut == "allocated":
            driver.create("later", "/unrelated")

    monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(key.pin_until_ms))
    with open_store() as (store, driver, _, _):
        binding = content_runtime_binding_for(store)
        assert binding is not None and isinstance(binding.key_provider, LocalKeyProvider)
        provider = binding.key_provider
        if cut != "allocated":
            assert store.collect_unbound_s3_reservations(limit=1) == cursor
            assert provider._verify_exact_retirement(key.intent) is None
            assert journal.key_intents_for_admission(*scope) == (key,)
            with pytest.raises(KeyUnavailable, match="key intent requires reconciliation"):
                driver.create("root", "/still-fenced")
            if cut == "marker":
                marker = journal.get(marker_id)
                assert marker is not None and marker.state == "unbound" and not marker.put_confirmed
                assert _read_object(store, marker_id).status == 200
            assert journal.scoped_allocations("default", ("neighbor",)) == neighbor
            return
        issuer = store._current_issuer
        assert issuer is not None
        settle = issuer.settle_rolled_back_admission

        def interrupt_release(proof, journal_file, retirement, *, released=False):
            if released:
                raise ContentUnavailable("cut before releasing pre-PUT evidence")
            settle(proof, journal_file, retirement)

        with monkeypatch.context() as patch:
            patch.setattr(issuer, "settle_rolled_back_admission", interrupt_release)
            with pytest.raises(ContentCleanupUnavailable, match="terminal storage evidence") as pending:
                store.collect_unbound_s3_reservations()
            assert "cut before releasing pre-PUT evidence" in str(pending.value.__cause__)
        retired = provider._verify_exact_retirement(key.intent, require_owned=True)
        assert retired
        assert not journal.key_intents_for_admission(*scope)
        with pytest.raises(KeyUnavailable, match="could not confirm key allocation authority"):
            driver.create("root", "/before-settlement")

    with open_store() as (store, driver, _, _):
        assert store.collect_unbound_s3_reservations(limit=1) == cursor
        assert store.collect_unbound_s3_reservations() is None
        driver.create("root", "/successor")
        (successor,) = journal.key_intents_for_admission(*scope)
        assert successor.intent.key_id != key.intent.key_id
        record = store.read("root", limit=1).records[0].record
        workspace = ContentRef.from_dict(record.payload["workspace"])
        assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/successor"
        assert journal.scoped_allocations("default", ("neighbor",)) == neighbor
        assert all(_read_object(store, item.allocation_id).status == 200 for item in neighbor)
        with closing(sqlite3.connect(issuer_path)) as authority:
            assert not authority.execute("SELECT 1 FROM root_before_put").fetchall()
            assert not authority.execute("SELECT 1 FROM rolled_back_admission").fetchall()
    with open_store() as (store, _, _, _):
        binding = content_runtime_binding_for(store)
        assert binding is not None and isinstance(binding.key_provider, LocalKeyProvider)
        assert binding.key_provider._verify_exact_retirement(key.intent, require_owned=True) == retired
        assert set(store.list_sessions()) == {"later", "neighbor", "root"}


@pytest.mark.parametrize("cut", ["savepoint", "caught_savepoint", "commit"])
def test_rustfs_reclaims_confirmed_rolled_back_root_after_reopen(enrolled_bucket, monkeypatch, cut):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    scope = ("default", "root", "root", "session/create")
    with open_store(provision=True) as (store, driver, _, _):
        driver.create("neighbor", "/neighbor")
        journal = SQLiteAllocationJournal.open(journal_path)
        neighbor = journal.scoped_allocations("default", ("neighbor",))
        if cut in {"savepoint", "caught_savepoint"}:
            link_record = SessionContentWriter.link_record

            def fail_after_link(*args, **kwargs):
                link_record(*args, **kwargs)
                raise ValueError("cut after confirmed root upload")

            if cut == "savepoint":
                with monkeypatch.context() as patch, pytest.raises(ValueError, match="after confirmed root upload"):
                    patch.setattr(SessionContentWriter, "link_record", fail_after_link)
                    driver.create("root", "/aborted")
            else:

                def create(tx, session_id):
                    writer = SessionContentWriter.bind(tx, tenant_id="default", session_id=session_id)

                    def spec(content):
                        created = publish_session_created_content(
                            content,
                            principal=driver._bound_principal(None, subject_id="local", writer=content),
                            workspace=f"/{session_id}",
                            attributes={},
                        )
                        return SessionSpec(
                            session_id,
                            created.principal,
                            created.workspace.to_dict(),
                            attributes=created.attributes.to_dict(),
                        )

                    writer.create_session(spec, consumers=("events", "app_server", "traces"))

                with store.atomic() as tx:
                    with monkeypatch.context() as patch, pytest.raises(ValueError, match="after confirmed root upload"):
                        patch.setattr(SessionContentWriter, "link_record", fail_after_link)
                        create(tx, "root")
                    create(tx, "committed")
        else:

            def reject_commit(action, operation, *_):
                if action == sqlite3.SQLITE_TRANSACTION and operation == "COMMIT":
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            store.connection.set_authorizer(reject_commit)
            try:
                with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                    driver.create("root", "/aborted")
            finally:
                store.connection.set_authorizer(None)
        assert set(store.list_sessions()) == ({"neighbor", "committed"} if cut == "caught_savepoint" else {"neighbor"})
        (key,) = journal.key_intents_for_admission(*scope)
        allocations = journal.scoped_allocations("default", ("root",), owned_only=True)
        assert allocations and all(allocation.put_confirmed for allocation in allocations)
        assert all(_read_object(store, item.allocation_id).status == 200 for item in allocations)
        with monkeypatch.context() as patch:
            patch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(min(item.pin_until_ms for item in (key, *allocations)) - 1))
            cursor = store.collect_unbound_s3_reservations(limit=1)
        assert cursor is not None
        assert journal.scoped_allocations("default", ("root",), owned_only=True) == allocations

    pin_cutoff = max(item.pin_until_ms for item in (key, *allocations))
    with open_store() as (store, driver, _, _), monkeypatch.context() as patch:
        patch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(pin_cutoff))
        issuer = store._current_issuer
        assert issuer is not None
        settle = issuer.settle_rolled_back_admission

        def cut_after_journal_release(proof, journal_file, retirement, *, released=False):
            if released:
                assert not journal.key_intents_for_admission(*scope)
                assert not journal.scoped_allocations("default", ("root",), owned_only=True)
                raise ContentUnavailable("cut before releasing the issuer witness")
            settle(proof, journal_file, retirement)

        patch.setattr(issuer, "settle_rolled_back_admission", cut_after_journal_release)
        assert store.collect_unbound_s3_reservations(after=cursor) is None
        with pytest.raises(ContentCleanupUnavailable, match="terminal storage evidence") as pending:
            store.collect_unbound_s3_reservations()
        assert "cut before releasing the issuer witness" in str(pending.value.__cause__)
        with pytest.raises(KeyUnavailable, match="could not confirm key allocation authority"):
            driver.create("root", "/contender")

    with open_store() as (store, driver, _, _):
        assert store.collect_unbound_s3_reservations(limit=1) == cursor
        assert not journal.key_intents_for_admission(*scope)
        assert not journal.scoped_allocations("default", ("root",), owned_only=True)
        with closing(sqlite3.connect(issuer_path)) as issuer_db:
            assert not issuer_db.execute("SELECT 1 FROM rolled_back_admission").fetchall()
            for item in allocations:
                assert not issuer_db.execute(
                    "SELECT 1 FROM allocation_owner WHERE allocation_id=?", (item.allocation_id,)
                ).fetchall()
        binding = content_runtime_binding_for(store)
        assert binding is not None and isinstance(binding.key_provider, LocalKeyProvider)
        assert binding.key_provider._verify_exact_retirement(key.intent)
        assert all(_read_object(store, item.allocation_id).error == "missing" for item in allocations)
        driver.create("root", "/successor")
        (successor,) = journal.key_intents_for_admission(*scope)
        assert successor.intent.key_id != key.intent.key_id
        assert store.collect_unbound_s3_reservations() is None
        record = store.read("root", limit=1).records[0].record
        workspace = ContentRef.from_dict(record.payload["workspace"])
        assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/successor"
        assert journal.scoped_allocations("default", ("neighbor",)) == neighbor
        if cut == "caught_savepoint":
            record = store.read("committed", limit=1).records[0].record
            workspace = ContentRef.from_dict(record.payload["workspace"])
            assert driver.read_record_content("committed", 1, workspace, slot=SESSION_WORKSPACE) == "/committed"


def test_rustfs_rolled_back_root_with_lost_put_ack_stays_fenced(enrolled_bucket, monkeypatch):
    open_store, _, journal_path, _ = enrolled_bucket
    scope = ("default", "root", "root", "session/create")
    with open_store(provision=True, lose="ciphertext") as (store, driver, _, _):
        with pytest.raises(CiphertextTemporarilyUnavailable):
            driver.create("root", "/unknown")
        assert not store.list_sessions()
        journal = SQLiteAllocationJournal.open(journal_path)
        (key,) = journal.key_intents_for_admission(*scope)
        (allocation,) = journal.scoped_allocations("default", ("root",), owned_only=True)
        assert not allocation.put_confirmed
    monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(max(key.pin_until_ms, allocation.pin_until_ms)))
    with open_store() as (store, driver, _, _):
        assert store.collect_unbound_s3_reservations(limit=1) is None
        assert journal.get(allocation.allocation_id) == allocation
        assert journal.key_intents_for_admission(*scope) == (key,)
        assert _read_object(store, allocation.allocation_id).status == 200
        with pytest.raises(KeyUnavailable, match="key intent requires reconciliation"):
            driver.create("root", "/contender")


def test_rustfs_root_commit_without_confirmed_rollback_keeps_primary_fenced(enrolled_bucket):
    open_store, issuer_path, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        attempted = []

        def reject_outcome(action, operation, *_):
            if action == sqlite3.SQLITE_TRANSACTION and operation in {"COMMIT", "ROLLBACK"}:
                attempted.append(operation)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        store.connection.set_authorizer(reject_outcome)
        try:
            with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
                driver.create("root", "/unknown")
        finally:
            store.connection.set_authorizer(None)
        assert attempted == ["COMMIT", "ROLLBACK"]
        issuer = store._current_issuer
        assert issuer is not None and not issuer.rolled_back_candidates(1, (0, b""))
        with closing(sqlite3.connect(issuer_path)) as issuer_db:
            assert issuer_db.execute("SELECT commit_dispatched FROM current_primary").fetchone() == (1,)
        journal = SQLiteAllocationJournal.open(journal_path)
        allocations = journal.scoped_allocations("default", ("root",), owned_only=True)
        assert allocations and all(item.put_confirmed for item in allocations)
        assert all(_read_object(store, item.allocation_id).status == 200 for item in allocations)
    with pytest.raises(ContentUnavailable, match="current primary checkpoint does not match"), open_store():
        pytest.fail("the primary with unconfirmed rollback unexpectedly reopened")
