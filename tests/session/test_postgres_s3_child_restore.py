import secrets
import sqlite3
from contextlib import closing
from dataclasses import replace
from time import monotonic_ns

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig
from vv_agent.kernel._budget_values import RunBudgetLimits
from vv_agent.kernel._content import (
    ContentCleanupUnavailable,
    ContentRef,
    ContentUnavailable,
    KeyUnavailable,
    Principal,
    TombstoneState,
    WrappedDataKey,
    _ExactKeyIntent,
)
from vv_agent.kernel._content_publication import (
    link_declared_record_content,
    publish_record_content,
    resolve_record_content_links,
)
from vv_agent.kernel._content_runtime import SessionContentWriter, _ContentSessionStoreAdapter
from vv_agent.kernel._external_content import _child_admission_id, _PostgresObjectContent
from vv_agent.kernel._sql import SQLStore
from vv_agent.model import ScriptedModelProvider
from vv_agent.session._postgres_allocation_journal import _restore_journal_snapshot
from vv_agent.session._s3_transport import _S3TransportTimeout
from vv_agent.session._sqlite_allocation_issuer import _scope_digest, _subtree_erasure_digest
from vv_agent.session.content_runtime import SESSION_WORKSPACE
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner, Ed25519LedgerVerifier
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.records import InboxItem, SessionSpec, digest
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import ToolCall

from .fold_history import logical_record
from .test_postgres_s3_content import TENANT, _pending_publication
from .test_postgres_s3_content import object_primary as object_primary
from .test_postgres_s3_content import publication_authority as publication_authority
from .test_postgres_s3_content import rustfs as rustfs
from .test_postgres_s3_content import rustfs_policy as rustfs_policy

pytestmark = pytest.mark.postgres


def _seed_signed_child(driver, monkeypatch, *, parent_id="parent", child_id="child", create_parent=True):
    """Create a signed admission and child directly in the fixture."""
    from vv_agent.kernel._store import SessionTx

    store = driver.store
    assert isinstance(store, _ContentSessionStoreAdapter)
    item = InboxItem("fixture-input", "user", {"content": "start parent"})
    if create_parent:
        driver.create(parent_id, "/workspace")
        driver.push(parent_id, item)
    else:
        with store._root_publication(("session/input", parent_id, item.input_id)) as tx:
            driver._push_in_transaction(tx, parent_id, item)
    lease = store._claim_object_root(parent_id, owner="child-restore-fixture", ttl_ms=60_000)
    assert lease is not None
    runtime = driver.runtime(
        Agent("fixture", "Launch the child.", model="m"), RunConfig(model_provider=ScriptedModelProvider.new("scripted", "m", []))
    )
    turn_id = f"{parent_id}/turn/test"
    definition = runtime.definition(runtime.compile("start parent", turn_id))
    request = ToolCall("launch", "fixture", {}).to_dict()

    def append(tx: SessionTx, head, commit, *records):
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=parent_id)
        publication = publish_record_content(writer, records)
        receipt = tx.append(parent_id, lease=lease, expected_seq=head, commit_id=commit, records=publication.records)
        link_declared_record_content(writer, resolve_record_content_links(publication.links, receipt.record_sequences))

    with store._leased_object_publication(lease, 1, monotonic_ns() + 30_000_000_000, monotonic_ns) as tx:
        append(
            tx,
            1,
            "parent-plan",
            logical_record(
                "turn_started",
                sid=parent_id,
                tid=turn_id,
                definition=definition,
                definition_digest=digest(definition),
                budget=RunBudgetLimits().to_dict(),
            ),
            logical_record(
                "op_planned",
                sid=parent_id,
                tid=turn_id,
                oid="tool/test",
                op_kind="tool",
                purpose=None,
                request=request,
                request_digest=digest(request),
                budget_admission={},
            ),
        )
    page = store.read(parent_id)
    plan = page.records[-1].record
    admission_id = _child_admission_id(plan.record_id)
    original_allocate = _PostgresObjectContent.allocate
    original_guard = SessionContentWriter._require_supported_creation

    def fixture_creation(writer, parent_sid):
        if (writer.session_id, parent_sid) != (child_id, parent_id):
            original_guard(writer, parent_sid)

    def fixture_key(binding, selected_provider, tenant_id, sid, *, check_fence, child_admission):
        if sid != child_id:
            return original_allocate(
                binding, selected_provider, tenant_id, sid, check_fence=check_fence, child_admission=child_admission
            )
        assert child_admission is None
        check_fence()
        intent = _ExactKeyIntent(
            binding._key_prefix() + secrets.token_hex(16), binding.provider_instance_id, tenant_id, sid, parent_id, admission_id
        )
        reservation = binding.journal.reserve_key_intent(intent, pin_until_ms=binding.pin())
        assert reservation is not None
        assert binding.journal.claim_key_allocation(reservation) is not None
        check_fence()
        return selected_provider._allocate_exact_key(intent)

    with (
        monkeypatch.context() as patch,
        store._leased_object_publication(lease, page.head_seq, monotonic_ns() + 30_000_000_000, monotonic_ns) as tx,
    ):
        patch.setattr(SessionContentWriter, "_require_supported_creation", fixture_creation)
        patch.setattr(_PostgresObjectContent, "allocate", fixture_key)
        child = SessionContentWriter.bind(tx, tenant_id=TENANT, session_id=child_id)
        handle = {
            "kind": "child",
            "session_id": child_id,
            "turn_id": f"{child_id}/turn/start",
            "generation": 0,
            "background": False,
            "delivery_target": {
                "session_id": parent_id,
                "turn_id": turn_id,
                "generation": 1,
                "operation_id": "tool/test",
                "attempt": 1,
            },
        }

        def spec(writer):
            actor, _ = writer.service_principal("child-restore-fixture")
            return SessionSpec(
                child_id,
                actor,
                writer.put_json("/child").to_dict(),
                parent_session_id=parent_id,
                parent_operation_id="tool/test",
                attributes={"child_handle": handle},
            )

        child.create_session(spec, consumers=("child_delivery",), parent_session_id=parent_id)
        append(
            tx,
            page.head_seq,
            "parent-membership",
            logical_record("op_started", sid=parent_id, tid=turn_id, oid="tool/test", epoch=lease.epoch),
            logical_record("op_parked", sid=parent_id, tid=turn_id, oid="tool/test", handle=handle),
        )
    assert store.release(lease)
    return admission_id


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_restore_verifies_the_signed_child_object_owner(object_primary, publication_authority, monkeypatch):
    import psycopg

    owner, dsn, _, provider, objects, transport, _, bucket = object_primary
    key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("child-fixture", key)
    verifier = Ed25519LedgerVerifier({"child-fixture": key.public_key()})
    register, active = publication_authority["generation"]
    authority_key = publication_authority["signing_key"]

    def sign(manifest):
        return replace(manifest, signature=authority_key.sign(manifest.signing_bytes()))

    def isolated_host():
        # The test owns all backing services and runs one owner at a time.
        pass

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(signer)
        admission_id = _seed_signed_child(driver, monkeypatch)
        assert _pending_publication(publication_authority["path"]) is None
        child_head = store.verify_ledger("child")
        assert child_head[0] == 1
        creation = store.read("child", limit=1).records[0].record
        workspace = ContentRef.from_dict(creation.payload["workspace"])

    owner_dsn = owner._conninfo
    with (
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal,
    ):
        snapshot = _restore_journal_snapshot(journal, identity=objects.journal.identity, tenant_id=TENANT)
        child = next(entry for entry in snapshot.key_intents if entry.intent.session_id == "child")
        parent = next(entry for entry in snapshot.key_intents if entry.intent.session_id == "parent")
        assert child.intent.key_id != parent.intent.key_id
        assert (child.intent.admission_root_id, child.intent.admission_id) == ("parent", admission_id)
        wrong_plan = replace(child, intent=replace(child.intent, admission_id=_child_admission_id("unrelated-plan")))
        with pytest.raises(ContentUnavailable, match="does not match its signed admission"):
            owner._restore_object_evidence(
                tenant,
                objects=objects,
                provider=provider,
                snapshot=replace(snapshot, key_intents=(parent, wrong_plan)),
                verifier=verifier,
                deadline_ns=monotonic_ns() + 20_000_000_000,
                check_fence=isolated_host,
            )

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
            reopened_objects, _ = successor._reopen_s3_content(
                journal=objects.journal,
                transport=transport,
                bucket=bucket,
                key_provider=reopened_provider,
                allocation_policy=(publication_authority["issuer_path"], publication_authority["policy"]),
                register=register,
                baseline=baseline,
                manifest=sign(replace(baseline, target_id=successor._s3_publication_target_id())),
                tenant_connection=tenant,
                journal_connection=journal,
                verifier=verifier,
                deadline_ns=monotonic_ns() + 25_000_000_000,
                check_host_fence=isolated_host,
            )
            with (
                PostgresStore.s3_tenant_standalone(dsn, objects=reopened_objects, key_provider=reopened_provider) as reopened,
                closing(SessionDriver(store=reopened)) as driver,
            ):
                reopened.configure_input_admission(verifier)
                assert reopened.verify_ledger("child", expected_head=child_head) == child_head
                assert driver.read_record_content("child", 1, workspace, slot=SESSION_WORKSPACE) == "/child"


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_retention_cannot_resume_a_pending_manual_postgres_subtree_with_a_denied_member(
    object_primary, publication_authority, monkeypatch
):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    register, _ = publication_authority["generation"]
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("retention-fixture", Ed25519PrivateKey.generate()))
        _seed_signed_child(driver, monkeypatch)
        actor = Principal.from_dict(store.read("parent", limit=1).records[0].record.payload["principal"])
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))

        def stop_after_fence(*_args):
            raise ContentUnavailable("after signed fence")

        with monkeypatch.context() as patch:
            patch.setattr(register, "_reserve_subtree_retirement", stop_after_fence)
            with pytest.raises(ContentUnavailable, match="after signed fence"):
                deletion.forget_session(TENANT, "parent", actor=actor)
        pending = tuple(store._tombstone(sid) for sid in ("parent", "child"))
        assert all(tombstone is not None and tombstone.state is TombstoneState.PENDING for tombstone in pending)
        reservation = _pending_publication(publication_authority["path"])
        assert reservation is not None and reservation.startswith('["session/deletion-fence","forget","parent",')
        receipts, _ = deletion.forget_expired_sessions(
            TENANT, retention_days=1, actor=actor, authorize=lambda _, sid, __: sid == "parent"
        )
        assert receipts == ()
        assert tuple(store._tombstone(sid) for sid in ("parent", "child")) == pending
        assert _pending_publication(publication_authority["path"]) == reservation


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_restore_proves_child_ownership_after_subtree_purge(
    object_primary, publication_authority, monkeypatch
):
    import psycopg

    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    assert objects.supports_child_turns
    journal = objects.journal._key_retirement_journal
    issuer = objects.objects._issuer
    assert journal is not None and issuer is not None
    signing_key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("child-fixture", signing_key)
    verifier = Ed25519LedgerVerifier({"child-fixture": signing_key.public_key()})

    def isolated_host():
        # This fixture holds all backing services and keeps the purge and restore sequential.
        pass

    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
        psycopg.connect(dsn) as stale_sql,
    ):
        store.configure_input_admission(signer)
        admission_id = _seed_signed_child(driver, monkeypatch)
        parent_creation = store.read("parent", limit=1).records[0].record
        actor = Principal.from_dict(parent_creation.payload["principal"])
        child_owner = ("parent", admission_id)
        child_key = WrappedDataKey(
            TENANT, "child", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='child'")
        )
        stale_sql.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        stale_sql.execute("SELECT set_config('vv.tenant_id',%s,true)", (TENANT,))
        read_old_keys = "SELECT session_id,key_id,wrapped_key FROM sk_session_key ORDER BY session_id"
        owner_keys = tuple(WrappedDataKey(TENANT, *row) for row in stale_sql.execute(read_old_keys))
        assert tuple(key.session_id for key in owner_keys) == ("child", "parent")
        child_head = store.verify_ledger("child")
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        policy = publication_authority["policy"]
        execute = policy.execute
        retire = provider._retire_exact_key
        register, _ = publication_authority["generation"]

        def lose_delete_reply(request, **kwargs):
            reply = execute(request, **kwargs)
            if request.operation == "delete_object":
                assert reply.status == 204
                raise _S3TransportTimeout(may_have_dispatched=True)
            return reply

        def lose_provider_retirement_reply(intent):
            assert retire(intent).evidence_id
            raise ContentUnavailable("injected provider acknowledgement loss")

        def lose_after_fence(*_args):
            raise ContentUnavailable("injected stop after SQL fence")

        def assert_tombstones(expected: TombstoneState) -> None:
            for sid in ("child", "parent"):
                tombstone = store._tombstone(sid)
                assert tombstone is not None and tombstone.state is expected

        with monkeypatch.context() as patch:
            patch.setattr(register, "_reserve_subtree_retirement", lose_after_fence)
            with pytest.raises(ContentUnavailable, match="stop after SQL fence"):
                deletion.forget_session(TENANT, "parent", actor=actor)
        assert _pending_publication(publication_authority["path"]).startswith('["session/deletion-fence","forget","parent",')
        assert_tombstones(TombstoneState.PENDING)
        assert all(provider.unwrap(TENANT, key.session_id, key) for key in owner_keys)

        with monkeypatch.context() as patch:
            patch.setattr(provider, "_retire_exact_key", lose_provider_retirement_reply)
            with pytest.raises(ContentUnavailable, match="provider acknowledgement loss"):
                deletion.forget_session(TENANT, "parent", actor=actor)
        assert _pending_publication(publication_authority["path"]).startswith('["session/retire-subtree","parent",')
        assert_tombstones(TombstoneState.PENDING)

        with monkeypatch.context() as patch:
            patch.setattr(policy, "execute", lose_delete_reply)
            with pytest.raises(ContentUnavailable, match="policy request did not confirm success"):
                deletion.forget_session(TENANT, "parent", actor=actor)
        assert _pending_publication(publication_authority["path"]).startswith('["session/retire-subtree","parent",')
        assert_tombstones(TombstoneState.PENDING)
        with pytest.raises(KeyUnavailable):
            provider.unwrap(TENANT, "child", child_key)
        with pytest.raises(ContentCleanupUnavailable, match="original signed scope and actor"):
            deletion.forget_session(TENANT, "parent", actor=replace(actor, subject_id="different-actor"))
        complete_forget = SQLStore.complete_forget

        def roll_back_sql_completion(scoped, sid, **kwargs):
            complete_forget(scoped, sid, **kwargs)
            raise ContentUnavailable("injected rollback before SQL commit")

        with monkeypatch.context() as patch:
            patch.setattr(SQLStore, "complete_forget", roll_back_sql_completion)
            with pytest.raises(ContentUnavailable, match="rollback before SQL commit"):
                deletion.forget_session(TENANT, "parent", actor=actor)
        assert not journal.scoped_key_intents(TENANT, ("child", "parent"))
        assert_tombstones(TombstoneState.PENDING)
        assert deletion.forget_session(TENANT, "parent", actor=actor).session_ids == ("child", "parent")
        assert deletion.read_skeleton(TENANT, "child").chain_digest == child_head[1]
        with closing(LocalKeyProvider(b"p" * 32, state_path=provider._state_path)) as restarted_provider:
            stale_keys = tuple(WrappedDataKey(TENANT, *row) for row in stale_sql.execute(read_old_keys))
            assert stale_keys == owner_keys
            for key in stale_keys:
                with pytest.raises(KeyUnavailable):
                    restarted_provider.unwrap(TENANT, key.session_id, key)
        release = issuer.release_erased_owners

        def lose_purge_settlement(*args, **kwargs):
            release(*args, **kwargs)
            raise ContentUnavailable("injected lost settlement after SQL commit")

        with monkeypatch.context() as patch:
            patch.setattr(issuer, "release_erased_owners", lose_purge_settlement)
            with pytest.raises(ContentUnavailable, match="lost settlement after SQL commit"):
                deletion.purge_session(TENANT, "parent", actor=actor)
        assert not store._rows("SELECT session_id FROM sk_session")
        assert_tombstones(TombstoneState.COMPLETE)
        assert _pending_publication(publication_authority["path"]).startswith('["session/retire-subtree","parent",')
        first = deletion.purge_session(TENANT, "parent", actor=actor)
        assert first.session_ids == ("child", "parent")
        assert deletion.purge_session(TENANT, "parent", actor=actor) == first
        assert _pending_publication(publication_authority["path"]) is None
        assert not store._rows("SELECT session_id FROM sk_session")
        assert not store._rows("SELECT session_id FROM sk_session_key")
        assert not journal.scoped_key_intents(TENANT, ("child", "parent"))
        assert not inspector.list_objects_v2(Bucket=bucket).get("Contents")

    with (
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal_admin,
        closing(sqlite3.connect(publication_authority["issuer_path"])) as receipts,
    ):

        def collect():
            return owner._s3_reopen_evidence(
                tenant,
                journal_admin,
                objects=objects,
                key_provider=provider,
                verifier=verifier,
                deadline_ns=monotonic_ns() + 20_000_000_000,
                check_fence=isolated_host,
            )

        original = collect()
        (receipt,) = receipts.execute("SELECT * FROM scoped_child_erasure").fetchall()
        (scope_proof,) = receipts.execute("SELECT * FROM subtree_erasure").fetchall()
        assert receipt[1:] == child_owner
        with receipts:
            receipts.execute("DELETE FROM scoped_child_erasure")
        with pytest.raises(ContentUnavailable, match="subtree receipt does not match its signed scope"):
            collect()
        wrong_plan = _child_admission_id("unrelated")
        operations = dict(receipts.execute("SELECT scope,operation FROM scoped_erasure"))
        forged_scope = _subtree_erasure_digest(
            [
                (
                    key.session_id,
                    key.key_id,
                    "parent",
                    wrong_plan if key.session_id == "child" else "session/create",
                    operations[_scope_digest(TENANT, key.session_id)].hex(),
                )
                for key in owner_keys
            ]
        )
        with receipts:
            receipts.execute("INSERT INTO scoped_child_erasure VALUES (?,?,?)", (*receipt[:2], wrong_plan))
            receipts.execute("UPDATE subtree_erasure SET digest=?", (forged_scope,))
        with pytest.raises(ContentUnavailable, match="exact key owner or retirement receipt does not match"):
            collect()
        with receipts:
            receipts.execute("UPDATE scoped_child_erasure SET admission_id=?", (admission_id,))
            receipts.execute("UPDATE subtree_erasure SET digest=?", (scope_proof[2],))
        assert collect() == original


def test_restore_erasure_scope_validates_a_directly_purged_child_and_rejects_cycles():
    PostgresStore._verify_restore_erasure_scopes({"child": "child"}, {"child": "parent"}, {"parent": None})
    with pytest.raises(ContentUnavailable, match="ancestry contains a cycle"):
        PostgresStore._verify_restore_erasure_scopes(
            {"child": "child", "parent": "parent"}, {"child": "parent", "parent": "child"}, {}
        )


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_forget_parent_preserves_separately_forgotten_child(
    object_primary, publication_authority, monkeypatch
):
    _, dsn, _, provider, objects, _, inspector, bucket = object_primary
    signer = Ed25519LedgerSigner("cross-scope-forget", Ed25519PrivateKey.generate())
    register, _ = publication_authority["generation"]
    issuer = objects.objects._issuer
    assert issuer is not None
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
        closing(sqlite3.connect(publication_authority["issuer_path"])) as receipts,
    ):
        store.configure_input_admission(signer)
        _seed_signed_child(driver, monkeypatch)
        actor = Principal.from_dict(store.read("parent", limit=1).records[0].record.payload["principal"])
        parent_actor = replace(actor, subject_id="parent-deletion-service")
        parent_key = WrappedDataKey(
            TENANT, "parent", *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id='parent'")
        )
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        assert deletion.forget_session(TENANT, "child", actor=actor).session_ids == ("child",)
        child_skeleton = deletion.read_skeleton(TENANT, "child")
        child_tombstone = child_skeleton.tombstone
        assert child_tombstone is not None and child_tombstone.state is TombstoneState.COMPLETE
        assert child_tombstone.actor == actor and child_tombstone.scope_root_session_id == "child"
        child_scope = _scope_digest(TENANT, "child")
        (prior_digest,) = receipts.execute("SELECT digest FROM subtree_erasure WHERE scope=?", (child_scope,)).fetchone()
        with receipts:
            receipts.execute("UPDATE subtree_erasure SET digest=? WHERE scope=?", ("0" * 64, child_scope))
        objects_before = inspector.list_objects_v2(Bucket=bucket)["Contents"]
        with pytest.raises(ContentUnavailable, match="does not match its signed scope receipt"):
            deletion.forget_session(TENANT, "parent", actor=parent_actor)
        assert store._tombstone("parent") is None
        assert store._tombstone("child") == child_tombstone
        assert _pending_publication(publication_authority["path"]) is None
        assert len(provider.unwrap(TENANT, "parent", parent_key)) == 32
        assert inspector.list_objects_v2(Bucket=bucket)["Contents"] == objects_before
        with receipts:
            receipts.execute("UPDATE subtree_erasure SET digest=? WHERE scope=?", (prior_digest, child_scope))

        def stop_after_parent_fence(*_args):
            raise ContentUnavailable("injected stop after parent forget fence")

        with monkeypatch.context() as patch:
            patch.setattr(register, "_reserve_subtree_retirement", stop_after_parent_fence)
            with pytest.raises(ContentUnavailable, match="stop after parent forget fence"):
                deletion.forget_session(TENANT, "parent", actor=parent_actor)
        pending_parent = store._tombstone("parent")
        assert pending_parent is not None and pending_parent.state is TombstoneState.PENDING
        assert pending_parent.actor == parent_actor and pending_parent.scope_root_session_id == "parent"
        assert store._tombstone("child") == child_tombstone
        assert _pending_publication(publication_authority["path"]).startswith('["session/deletion-fence","forget","parent",')
        with pytest.raises(ContentCleanupUnavailable, match="original signed scope and actor"):
            deletion.forget_session(TENANT, "parent", actor=actor)
        assert store._tombstone("parent") == pending_parent

        retire = provider._retire_exact_key
        retired = []

        def retire_parent(intent):
            assert intent.session_id == "parent"
            retired.append(intent.session_id)
            return retire(intent)

        with monkeypatch.context() as patch:
            patch.setattr(provider, "_retire_exact_key", retire_parent)
            forgotten = deletion.forget_session(TENANT, "parent", actor=parent_actor)
            assert forgotten.session_ids == ("child", "parent")
            assert deletion.forget_session(TENANT, "parent", actor=parent_actor) == forgotten
        assert retired == ["parent"]
        assert deletion.read_skeleton(TENANT, "child") == child_skeleton
        completed_parent = replace(pending_parent, state=TombstoneState.COMPLETE)
        assert deletion.read_skeleton(TENANT, "parent").tombstone == completed_parent
        assert deletion.verify_tombstones(TENANT, "parent") == (child_tombstone, completed_parent)
        assert issuer.inherited_erasure_members(TENANT, "parent") == ("child",)
        with pytest.raises(KeyUnavailable):
            provider.unwrap(TENANT, "parent", parent_key)
        assert not inspector.list_objects_v2(Bucket=bucket).get("Contents")
        assert _pending_publication(publication_authority["path"]) is None
        assert deletion.purge_session(TENANT, "parent", actor=parent_actor).session_ids == ("child", "parent")
        assert deletion.verify_tombstones(TENANT, "parent") == (child_tombstone, completed_parent)


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_forget_parent_preserves_inherited_forget_scopes(object_primary, monkeypatch):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("nested-forget", Ed25519PrivateKey.generate())
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
    ):
        store.configure_input_admission(signer)
        _seed_signed_child(driver, monkeypatch)
        _seed_signed_child(driver, monkeypatch, parent_id="child", child_id="grandchild", create_parent=False)
        actor = Principal.from_dict(store.read("parent", limit=1).records[0].record.payload["principal"])
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        originals = {}
        for sid in ("grandchild", "child", "parent"):
            deletion.forget_session(TENANT, sid, actor=replace(actor, subject_id=sid))
            tombstone = store._tombstone(sid)
            assert tombstone is not None and tombstone.scope_root_session_id == sid
            assert tombstone.state is TombstoneState.COMPLETE
            originals[sid] = tombstone
        assert {tombstone.session_id: tombstone for tombstone in deletion.verify_tombstones(TENANT, "parent")} == originals


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_postgres_purge_parent_preserves_separately_forgotten_child(
    object_primary, publication_authority, monkeypatch
):
    import psycopg

    owner, dsn, _, provider, objects, _, inspector, bucket = object_primary
    assert objects.supports_child_turns
    key = Ed25519PrivateKey.generate()
    signer = Ed25519LedgerSigner("cross-scope-deletion", key)
    verifier = Ed25519LedgerVerifier({"cross-scope-deletion": key.public_key()})
    issuer = objects.objects._issuer
    assert issuer is not None
    register, _ = publication_authority["generation"]
    with (
        PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store,
        closing(SessionDriver(store=store)) as driver,
        closing(sqlite3.connect(publication_authority["issuer_path"])) as receipts,
    ):
        store.configure_input_admission(signer)
        _seed_signed_child(driver, monkeypatch)
        actor = Principal.from_dict(store.read("parent", limit=1).records[0].record.payload["principal"])
        parent_actor = replace(actor, subject_id="parent-deletion-service")
        deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
        assert deletion.forget_session(TENANT, "child", actor=actor).session_ids == ("child",)
        skeleton = deletion.read_skeleton(TENANT, "child")
        child_tombstone = skeleton.tombstone
        assert child_tombstone is not None and child_tombstone.scope_root_session_id == "child"
        assert child_tombstone.state is TombstoneState.COMPLETE
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='parent'") == ("live",)
        child_scope = _scope_digest(TENANT, "child")
        (prior_digest,) = receipts.execute("SELECT digest FROM subtree_erasure WHERE scope=?", (child_scope,)).fetchone()
        with receipts:
            receipts.execute("UPDATE subtree_erasure SET digest=? WHERE scope=?", ("0" * 64, child_scope))
        with pytest.raises(ContentUnavailable, match="does not match its signed scope receipt"):
            deletion.purge_session(TENANT, "parent", actor=parent_actor)
        assert store._tombstone("parent") is None
        assert _pending_publication(publication_authority["path"]) is None
        with receipts:
            receipts.execute("UPDATE subtree_erasure SET digest=? WHERE scope=?", (prior_digest, child_scope))

        def stop_after_parent_fence(*_args):
            raise ContentUnavailable("injected stop after parent fence")

        with monkeypatch.context() as patch:
            patch.setattr(register, "_reserve_subtree_retirement", stop_after_parent_fence)
            with pytest.raises(ContentUnavailable, match="stop after parent fence"):
                deletion.purge_session(TENANT, "parent", actor=parent_actor)
        pending_parent = store._tombstone("parent")
        assert pending_parent is not None and pending_parent.state is TombstoneState.PENDING
        assert store._tombstone("child") == child_tombstone
        assert _pending_publication(publication_authority["path"]).startswith('["session/deletion-fence","purge","parent",')

        retire = provider._retire_exact_key
        release = issuer.release_erased_owners

        def retire_parent(intent):
            assert intent.session_id == "parent"
            return retire(intent)

        def stop_after_parent_commit(*args, **kwargs):
            release(*args, **kwargs)
            raise ContentUnavailable("injected stop after parent SQL commit")

        with monkeypatch.context() as patch:
            patch.setattr(provider, "_retire_exact_key", retire_parent)
            patch.setattr(issuer, "release_erased_owners", stop_after_parent_commit)
            with pytest.raises(ContentUnavailable, match="stop after parent SQL commit"):
                deletion.purge_session(TENANT, "parent", actor=parent_actor)
        assert not store._rows("SELECT 1 FROM sk_session")
        assert store._tombstone("child") == child_tombstone

        purged = deletion.purge_session(TENANT, "parent", actor=parent_actor)
        assert purged.session_ids == ("child", "parent")
        assert deletion.purge_session(TENANT, "parent", actor=parent_actor) == purged
        assert store._tombstone("child") == child_tombstone
        completed_parent = store._tombstone("parent")
        assert completed_parent is not None and completed_parent.actor == parent_actor
        assert deletion.verify_tombstones(TENANT, "parent") == (child_tombstone, completed_parent)
        assert deletion.verify_tombstones(TENANT, "child") == (child_tombstone,)
        parent_scope = _scope_digest(TENANT, "parent")
        with receipts:
            receipts.execute("DELETE FROM subtree_inherited_erasure WHERE scope=?", (parent_scope,))
        with pytest.raises(ContentUnavailable, match="does not match its signed scope receipt"):
            deletion.purge_session(TENANT, "parent", actor=parent_actor)
        assert _pending_publication(publication_authority["path"]) is None
        with receipts:
            receipts.execute("INSERT INTO subtree_inherited_erasure VALUES (?,?)", (parent_scope, "child"))
        assert not store._rows("SELECT 1 FROM sk_session")
        assert not inspector.list_objects_v2(Bucket=bucket).get("Contents")
        assert _pending_publication(publication_authority["path"]) is None

    with (
        psycopg.connect(dsn, autocommit=True) as tenant,
        psycopg.connect(publication_authority["journal_dsn"], autocommit=True) as journal,
    ):
        owner._s3_reopen_evidence(
            tenant,
            journal,
            objects=objects,
            key_provider=provider,
            verifier=verifier,
            deadline_ns=monotonic_ns() + 20_000_000_000,
            check_fence=lambda: None,
        )
