"""Signed manual deletion scopes on a registered SQLite/RustFS primary."""

from __future__ import annotations

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._content import (
    ContentCleanupUnavailable,
    ContentRef,
    KeyUnavailable,
    Principal,
    TombstoneState,
    WrappedDataKey,
)
from vv_agent.kernel._content_runtime import content_runtime_binding_for
from vv_agent.kernel._sql import SQLStore
from vv_agent.model import ScriptStep
from vv_agent.session._s3_transport import _S3Request
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import CHILD_RESULT, SESSION_WORKSPACE
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3CiphertextStore
from vv_agent.session.sqlite import SQLiteContentStore
from vv_agent.types import AgentStatus, LLMResponse, ToolCall

from .test_postgres_s3_content import _wait_for_retention_pins
from .test_sqlite_s3_allocation_policy import _ObservePolicy
from .test_sqlite_s3_allocation_policy import enrolled_bucket as enrolled_bucket

TENANT = "default"
ROOT = "parent"


def _family(store, driver, *, siblings=False, nested=False):
    worker = Agent(
        "worker",
        "Return the child result.",
        model="m",
        tools=[Agent("leaf", "Return the grandchild result.", model="m").as_tool()] if nested else [],
    )
    parent = Agent("parent", "Delegate and complete.", model="m", tools=[worker.as_tool()])
    steps: list[ScriptStep] = [LLMResponse("", [ToolCall("first-call", "worker", {"task_description": "first child"})])]
    if nested:
        steps.extend(
            [
                LLMResponse("", [ToolCall("nested-call", "leaf", {"task_description": "nested child"})]),
                LLMResponse("leaf"),
            ]
        )
    steps.append(LLMResponse("first"))
    if siblings:
        steps += [
            LLMResponse("", [ToolCall("second-call", "worker", {"task_description": "second child"})]),
            LLMResponse("second"),
        ]
    steps.append(LLMResponse("finished"))
    model = ScriptedModelProvider.from_steps("scripted", "m", steps)
    with store.atomic():
        store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    driver.create(ROOT, "/parent")
    driver.create("neighbor", "/available")
    result = driver.start(ROOT, parent, RunConfig(model_provider=model), "go", input_id="go").result(timeout=120)
    assert result.status is AgentStatus.COMPLETED and result.final_output == "finished"
    ids = tuple(
        row[0] for row in store._rows("SELECT session_id FROM sk_session WHERE parent_session_id=%s ORDER BY session_id", (ROOT,))
    )
    assert len(ids) == (2 if siblings else 1)
    return ids


def _erase_fixture(store):
    binding = content_runtime_binding_for(store)
    assert binding is not None and binding._object_content is not None
    storage = binding._object_content.objects
    assert isinstance(storage, S3CiphertextStore) and storage._issuer is not None
    deletion = SessionDeletionStore(store, SQLiteContentStore(store, binding.key_provider))
    return binding.key_provider, storage, deletion


def _wrapped(store, sid):
    return WrappedDataKey(TENANT, sid, *store._one("SELECT key_id,wrapped_key FROM sk_session_key WHERE session_id=%s", (sid,)))


def _actor(store, sid):
    return Principal.from_dict(store.read(sid, limit=1).records[0].record._payload["principal"])


def _resume_erasure(erase, sid, actor, storage):
    issuer = storage._issuer
    assert issuer is not None and issuer._policy is not None and isinstance(issuer._policy._transport, _ObservePolicy)
    transport = issuer._policy._transport.transport
    for _ in range(12):
        try:
            return erase(TENANT, sid, actor=actor)
        except KeyUnavailable as exc:
            if str(exc) != "external persistence deadline expired":
                raise
        except ContentCleanupUnavailable as exc:
            if str(exc.__cause__) != "external allocation policy request did not confirm success":
                raise
        # A deadline can invalidate the host-owned process. Restart outside the primary transaction.
        transport.close()
        transport.start()
    pytest.fail("erasure did not converge across its bounded persistence windows")


def test_retention_recovers_the_signed_sqlite_object_subtree_after_reopen(enrolled_bucket, monkeypatch):
    open_store, _, journal_path, _ = enrolled_bucket
    now = SQLStore._now
    with open_store(provision=True) as (store, driver, _, _):
        journal = SQLiteAllocationJournal.open(journal_path)
        (child,) = _family(store, driver)
        actor = _actor(store, ROOT)
        _, _, deletion = _erase_fixture(store)
        with store.atomic() as tx:
            for consumer in ("events", "app_server", "traces"):
                batch = tx.consumer_batch(ROOT, consumer)
                assert batch is not None
                tx.ack(batch)
        _wait_for_retention_pins(journal, journal._pin_until_ms, TENANT, ROOT)

        def cut_after_fence(*_args):
            raise ContentCleanupUnavailable("test stopped after the signed subtree fence")

        with monkeypatch.context() as patch:
            patch.setattr(SQLStore, "_now", lambda scoped: now(scoped) + 172_800_000)
            denied, _ = deletion.forget_expired_sessions(
                TENANT, retention_days=1, actor=actor, authorize=lambda _, sid, __: sid == ROOT
            )
            assert denied == () and store._tombstone(child) is None and store._tombstone(ROOT) is None
            patch.setattr(deletion, "_finish_forget", cut_after_fence)
            with pytest.raises(ContentCleanupUnavailable, match="stopped after the signed subtree fence"):
                deletion.forget_expired_sessions(
                    TENANT, retention_days=1, actor=actor, authorize=lambda _, sid, __: sid in {ROOT, child}
                )
        pending = {sid: store._tombstone(sid) for sid in (ROOT, child)}
        assert all(item is not None and item.state is TombstoneState.PENDING for item in pending.values())

    with open_store() as (store, _, _, _):
        _, storage, deletion = _erase_fixture(store)

        def sweep(tenant_id, _sid, *, actor):
            receipts, _ = deletion.forget_expired_sessions(
                tenant_id, retention_days=1, actor=actor, authorize=lambda _, sid, __: sid in {ROOT, child}
            )
            (receipt,) = receipts
            return receipt

        assert _resume_erasure(sweep, ROOT, actor, storage).session_ids == (child, ROOT)
        for sid, original in pending.items():
            current = deletion.read_skeleton(TENANT, sid).tombstone
            assert current is not None and original is not None
            assert current.state is TombstoneState.COMPLETE and current.signature == original.signature
        assert not journal.scoped_allocations(TENANT, (ROOT, child))
        assert not journal.scoped_key_intents(TENANT, (ROOT, child))
        assert store.read("neighbor").records


@pytest.mark.parametrize("operation", ["forget", "purge"])
def test_registered_rustfs_erases_the_signed_subtree_after_lost_delete_reply(enrolled_bucket, operation, monkeypatch):
    open_store, _, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        (child,) = _family(store, driver)
        actor = _actor(store, ROOT)
        keys = {sid: _wrapped(store, sid) for sid in (child, ROOT, "neighbor")}
        inventory = SQLiteAllocationJournal.open(journal_path).scoped_allocations(TENANT, (ROOT, child))
        assert inventory and {entry.owner.session_id for entry in inventory if entry.owner} == {ROOT, child}

    with open_store(lose="delete") as (store, _, _, _):
        provider, _, deletion = _erase_fixture(store)
        erase = getattr(deletion, f"{operation}_session")
        with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
            erase(TENANT, ROOT, actor=actor)
        original = {sid: store._tombstone(sid) for sid in (child, ROOT)}
        assert all(t is not None and t.state is TombstoneState.PENDING for t in original.values())
        with pytest.raises(KeyUnavailable):
            provider.unwrap(TENANT, child, keys[child])
        assert len(provider.unwrap(TENANT, ROOT, keys[ROOT])) == 32

    with open_store() as (store, driver, _, _):
        provider, storage, deletion = _erase_fixture(store)
        erase = getattr(deletion, f"{operation}_session")
        if operation == "forget":
            issuer = storage._issuer
            assert issuer is not None

            def lose_owner_release(tenant_id, session_id, _operation):
                assert (tenant_id, session_id) == (TENANT, child)
                raise ContentCleanupUnavailable("fixture lost child owner release")

            with monkeypatch.context() as patch:
                patch.setattr(issuer, "release_erased_scope", lose_owner_release)
                with pytest.raises(ContentCleanupUnavailable, match="lost child owner release"):
                    _resume_erasure(erase, ROOT, actor, storage)
            assert issuer.has_scope(TENANT, child, owned_only=True)
            assert not SQLiteAllocationJournal.open(journal_path).scoped_allocations(TENANT, (child,), owned_only=True)
            assert len(provider.unwrap(TENANT, ROOT, keys[ROOT])) == 32
        receipt = _resume_erasure(erase, ROOT, actor, storage)
        assert set(receipt.session_ids) == {ROOT, child}
        assert set(erase(TENANT, ROOT, actor=actor).session_ids) == {ROOT, child}
        for sid in (ROOT, child):
            terminal = store._tombstone(sid)
            assert terminal is not None and terminal.state is TombstoneState.COMPLETE
            assert original[sid] is not None and terminal.signature == original[sid].signature
            assert terminal.scope_root_session_id == ROOT
            with pytest.raises(KeyUnavailable):
                provider.unwrap(TENANT, sid, keys[sid])
            if operation == "forget":
                assert deletion.read_skeleton(TENANT, sid).records
            else:
                assert not store._rows("SELECT 1 FROM sk_session WHERE session_id=%s", (sid,))
        assert len(provider.unwrap(TENANT, "neighbor", keys["neighbor"])) == 32
        journal = SQLiteAllocationJournal.open(journal_path)
        assert not journal.scoped_allocations(TENANT, (ROOT, child))
        assert not journal.scoped_key_intents(TENANT, (ROOT, child))
        for entry in inventory:
            request = _S3Request("get_object", storage._bucket, storage._key(entry.allocation_id), ciphertext_size=1)
            assert storage._transport.execute(request, deadline_ns=store.clock.monotonic_ns() + 5_000_000_000).error == "missing"
        ref = ContentRef.from_dict(store.read("neighbor", limit=1).records[0].record._payload["workspace"])
        assert driver.read_record_content("neighbor", 1, ref, slot=SESSION_WORKSPACE) == "/available"


def test_registered_rustfs_unconfirmed_sibling_blocks_every_key_retirement(enrolled_bucket):
    open_store, _, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        early, late = _family(store, driver, siblings=True)
        ids = (early, late, ROOT)
        keys = {sid: _wrapped(store, sid) for sid in ids}
        actor = _actor(store, ROOT)
    with open_store(lose="ciphertext") as (_, driver, _, _), pytest.raises(CiphertextTemporarilyUnavailable):
        driver.push(late, InboxItem("late-put", "user", {"content": "unknown ciphertext publication"}))
    with open_store() as (store, _, _, _):
        provider, _, deletion = _erase_fixture(store)
        with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence") as pending:
            deletion.forget_session(TENANT, ROOT, actor=actor)
        assert "unconfirmed write retirement" in str(pending.value.__cause__)
        for sid in ids:
            tombstone = store._tombstone(sid)
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            assert len(provider.unwrap(TENANT, sid, keys[sid])) == 32
        journal = SQLiteAllocationJournal.open(journal_path)
        assert any(not entry.put_confirmed for entry in journal.scoped_allocations(TENANT, (late,), owned_only=True))
        assert all(key.state == "allocating" for key in journal.scoped_key_intents(TENANT, ids))


def test_registered_rustfs_child_forget_preserves_parent_owned_result_and_later_purge(enrolled_bucket):
    open_store, _, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        (child,) = _family(store, driver)
        parent_actor, child_actor = _actor(store, ROOT), _actor(store, child)
        parent_key = _wrapped(store, ROOT)
        (delivery,) = [
            record._payload["input"]
            for record in store.read_state(ROOT)[0].applied_inputs.values()
            if record._payload["input"]["kind"] == "child_result"
        ]
        provider, storage, deletion = _erase_fixture(store)
        assert _resume_erasure(deletion.forget_session, child, child_actor, storage).session_ids == (child,)
        assert len(provider.unwrap(TENANT, ROOT, parent_key)) == 32
        assert driver.read_input_content(ROOT, delivery["input_id"], delivery["payload"]["result"], slot=CHILD_RESULT) == "first"
        journal = SQLiteAllocationJournal.open(journal_path)
        assert not journal.scoped_allocations(TENANT, (child,))
        assert all(
            entry.owner is not None and entry.owner.session_id == ROOT for entry in journal.scoped_allocations(TENANT, (ROOT,))
        )
        assert set(_resume_erasure(deletion.purge_session, ROOT, parent_actor, storage).session_ids) == {ROOT, child}


def test_registered_rustfs_purge_covers_three_generations(enrolled_bucket):
    open_store, _, journal_path, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        (child,) = _family(store, driver, nested=True)
        (grandchild,) = store._one("SELECT session_id FROM sk_session WHERE parent_session_id=%s", (child,))
        ids = (ROOT, child, grandchild)
        actor = _actor(store, ROOT)
        scopes = {sid: _wrapped(store, sid) for sid in ids}
        journal = SQLiteAllocationJournal.open(journal_path)
        inventory = journal.scoped_allocations(TENANT, ids)
        assert {entry.owner.session_id for entry in inventory if entry.owner} == set(ids)
        intents = {key.intent.session_id: key.intent.admission_root_id for key in journal.scoped_key_intents(TENANT, ids)}
        assert intents == {ROOT: ROOT, child: ROOT, grandchild: child}
        provider, storage, deletion = _erase_fixture(store)
        receipt = _resume_erasure(deletion.purge_session, ROOT, actor, storage)
        assert receipt.session_ids == ids
        assert deletion.purge_session(TENANT, ROOT, actor=actor) == receipt
        for sid in ids:
            tombstone = store._tombstone(sid)
            assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
            assert tombstone.scope_root_session_id == ROOT
            with pytest.raises(KeyUnavailable):
                provider.unwrap(TENANT, sid, scopes[sid])
            assert not store._rows("SELECT 1 FROM sk_session WHERE session_id=%s", (sid,))
        assert not journal.scoped_allocations(TENANT, ids)
        assert not journal.scoped_key_intents(TENANT, ids)
        for entry in inventory:
            request = _S3Request("get_object", storage._bucket, storage._key(entry.allocation_id), ciphertext_size=1)
            assert storage._transport.execute(request, deadline_ns=store.clock.monotonic_ns() + 5_000_000_000).error == "missing"
