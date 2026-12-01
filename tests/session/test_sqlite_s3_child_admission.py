"""Signed child admission on a registered SQLite/RustFS primary."""

import sqlite3
from contextlib import closing
from time import monotonic_ns

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._child_store import ChildSession, create_child
from vv_agent.kernel._content import ContentRef, KeyUnavailable
from vv_agent.kernel._content_runtime import ContentRuntimeUnavailable, content_runtime_binding_for
from vv_agent.kernel._external_content import _child_admission_id
from vv_agent.kernel._sql import SQLSessionTx
from vv_agent.session._s3_transport import _S3Request, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.deletion import SESSION_DELETION_TABLES
from vv_agent.session.kernel import drive
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import S3CiphertextStore
from vv_agent.tools.function import function_tool
from vv_agent.types import AgentStatus, LLMResponse, ToolCall

from .helpers import fixture_child_spec
from .test_sqlite_s3_allocation_policy import enrolled_bucket as enrolled_bucket


def drive_registered_child(store, driver, parent_id="parent"):
    child = Agent("worker", "Return the child result.", model="m")
    parent = Agent("parent", "Delegate and complete.", model="m", tools=[child.as_tool()])
    model = ScriptedModelProvider.from_steps(
        "scripted",
        "m",
        [
            LLMResponse("", [ToolCall("child-call", "worker", {"task_description": "work"})]),
            LLMResponse("child done"),
            LLMResponse("parent done"),
        ],
    )
    with store.atomic():
        store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    driver.create(parent_id, "/fixture")
    return driver.start(parent_id, parent, RunConfig(model_provider=model), "go", input_id="go").result(timeout=90)


def test_registered_rustfs_public_child_uses_the_signed_parent_admission(enrolled_bucket, monkeypatch):
    open_store, _, journal_path, _ = enrolled_bucket
    parent_id = "parent"
    append = SQLSessionTx.append
    admissions = []

    def observe_parent_append(self, session_id, *, records, **kwargs):
        for record in records:
            if session_id == parent_id and record.kind == "op_parked" and record._payload["handle"]["kind"] == "child":
                child_id = record._payload["handle"]["session_id"]
                assert self.store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", (child_id,)) == [(child_id,)]
                with closing(sqlite3.connect(store.path)) as observer:
                    assert not observer.execute("SELECT 1 FROM sk_session WHERE session_id=?", (child_id,)).fetchall()
                    assert not observer.execute(
                        "SELECT 1 FROM sk_record WHERE session_id=? AND kind='op_parked'", (parent_id,)
                    ).fetchall()
                admissions.append((child_id, record.operation_id, record.attempt))
        return append(self, session_id, records=records, **kwargs)

    monkeypatch.setattr(SQLSessionTx, "append", observe_parent_append)
    with open_store(provision=True) as (store, driver, _, _):
        result = drive_registered_child(store, driver, parent_id)
        assert result.status is AgentStatus.COMPLETED
        assert result.final_output == "parent done"
        ((child_id, operation_id, attempt),) = admissions
        head = driver.store.read(parent_id, limit=100).records
        (plan,) = [
            stored.record
            for stored in head
            if stored.record.kind == "op_planned"
            and (stored.record.operation_id, stored.record.attempt) == (operation_id, attempt)
        ]
        owner = _child_admission_id(plan.record_id)
        assert store.verify_ledger(parent_id)[0] >= len(head)
        assert store.verify_ledger(child_id)[0] > 1
        assert store.read(child_id, limit=1).records[0].record._payload["parent_operation_id"] == operation_id
        key_ids = dict(store._rows("SELECT session_id,key_id FROM sk_session_key"))
        assert key_ids[parent_id] != key_ids[child_id]
        journal = SQLiteAllocationJournal.open(journal_path)
        (intent,) = journal.key_intents_for_admission("default", child_id, parent_id, owner)
        assert intent.intent.key_id == key_ids[child_id]
        allocations = [
            entry
            for entry in journal.scoped_allocations("default", (parent_id,))
            if entry.owner is not None and entry.owner.session_id == child_id
        ]
        assert allocations
        assert all(entry.put_confirmed and entry.owner is not None and entry.owner.admission_id == owner for entry in allocations)
        (delivery,) = [
            record._payload["input"]
            for record in store.read_state(parent_id)[0].applied_inputs.values()
            if record._payload["input"]["kind"] == "child_result" and record._payload["disposition"] == "applied"
        ]
        assert ContentRef.from_dict(delivery["payload"]["result"]).key_id == key_ids[parent_id]


@pytest.mark.parametrize("fault", ["after_parent_append", "lost_second_put"])
def test_registered_rustfs_child_batch_rolls_back_sql_and_keeps_exact_allocations(enrolled_bucket, monkeypatch, fault):
    open_store, _, journal_path, _ = enrolled_bucket
    parent_id = "parent"
    child_ids = ("child-first", "child-second")
    parent_prefixes = []
    children = []
    cuts = []
    lost_requests = []

    @function_tool
    def batch() -> str:
        raise AssertionError("expected the host's atomic child admission callback")

    with open_store(provision=True) as (store, driver, _, _):
        driver.create(parent_id, "/fixture")
        with store.atomic():
            store._rows("CREATE TABLE host_child (session_id TEXT PRIMARY KEY)")
        journal = SQLiteAllocationJournal.open(journal_path)
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        adapter = binding._object_content.objects
        assert isinstance(adapter, S3CiphertextStore)
        transport = adapter._transport
        _, bucket, prefix = adapter._storage_identity
        execute = transport.execute
        append = SQLSessionTx.append

        def admit(_plan):
            parent_prefixes.append(store.read(parent_id).records)
            for child_id in child_ids:
                store._rows("INSERT INTO host_child VALUES (%s)", (child_id,))
                children.append(ChildSession(fixture_child_spec(driver.store, parent_id, child_id), "work"))
            return tuple(children)

        def cut_after_append(tx, session_id, *, records, **kwargs):
            receipt = append(tx, session_id, records=records, **kwargs)
            if session_id == parent_id and any(record.kind == "op_parked" for record in records):
                assert store.list_sessions() == (*child_ids, parent_id)
                assert store._rows("SELECT session_id FROM host_child ORDER BY session_id") == [(sid,) for sid in child_ids]
                assert {entry[0] for entry in store._rows("SELECT DISTINCT session_id FROM sk_content_link")} == {
                    parent_id,
                    *child_ids,
                }
                cuts.append("after_parent_append")
                raise RuntimeError("cut after the parent append")
            return receipt

        def lose_second_put(request, *, deadline_ns, authorize=None):
            reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
            if request.operation == "put_object" and request.if_match is not None:
                assert request.key is not None and request.key.startswith(prefix)
                allocation = journal.get(bytes.fromhex(request.key.removeprefix(prefix)))
                assert allocation is not None and allocation.owner is not None
                if allocation.owner.session_id == child_ids[1]:
                    assert reply.status == 200
                    assert store.list_sessions() == (child_ids[0], parent_id)
                    cuts.append("lost_second_put")
                    lost_requests.append((request.key, allocation.allocation_id))
                    raise _S3TransportTimeout(may_have_dispatched=True)
            return reply

        if fault == "after_parent_append":
            monkeypatch.setattr(SQLSessionTx, "append", cut_after_append)
        else:
            monkeypatch.setattr(transport, "execute", lose_second_put)

        parent = Agent("parent", "Admit a batch.", model="m", tools=[batch])
        model = ScriptedModelProvider.from_steps("scripted", "m", [LLMResponse("", [ToolCall("batch-call", "batch", {})])])
        runtime = driver.runtime(parent, RunConfig(model_provider=model), session_id=parent_id, store=driver.store)
        runtime.children["batch"] = admit
        runtime.ttl_ms = 60_000
        driver.push(parent_id, InboxItem("go", "user", {"content": "go"}))
        if fault == "after_parent_append":
            with pytest.raises(RuntimeError, match="cut after the parent append"):
                drive(driver.store, parent_id, runtime=runtime)
        else:
            assert drive(driver.store, parent_id, runtime=runtime, failure_backoff_ms=300_000)
            assert not store.is_runnable(parent_id)
        assert cuts == [fault]
        assert store.list_sessions() == (parent_id,)
        assert store._rows("SELECT * FROM host_child") == []
        for table in SESSION_DELETION_TABLES:
            assert not store._rows(f"SELECT 1 FROM {table} WHERE session_id IN (%s,%s)", child_ids)
        (parent_prefix,) = parent_prefixes
        assert store.read(parent_id).records == parent_prefix
        plan = parent_prefix[-1].record
        assert plan.kind == "op_planned"
        owner = _child_admission_id(plan.record_id)
        intents = journal.scoped_key_intents("default", (parent_id,))
        child_intents = [row for row in intents if row.intent.session_id in child_ids]
        assert {row.intent.session_id for row in child_intents} == set(child_ids)
        assert len(child_intents) == 2
        assert all((row.intent.admission_root_id, row.intent.admission_id) == (parent_id, owner) for row in child_intents)
        attempts = [
            row for row in journal.scoped_allocations("default", (parent_id,)) if row.owner and row.owner.session_id in child_ids
        ]
        assert {row.owner.session_id for row in attempts if row.owner} == set(child_ids)
        assert all(
            row.owner and (row.owner.admission_session_id, row.owner.admission_id) == (parent_id, owner) for row in attempts
        )
        with (
            pytest.raises(ContentRuntimeUnavailable, match="external content child admission is unavailable"),
            driver.store.atomic() as tx,
        ):
            create_child(tx, children[0], plan, 0)
        assert journal.scoped_key_intents("default", (parent_id,)) == intents
        if fault == "lost_second_put":
            ((object_key, allocation_id),) = lost_requests
            assert [row.allocation_id for row in attempts if not row.put_confirmed] == [allocation_id]
            reply = execute(
                _S3Request("get_object", bucket, object_key, ciphertext_size=1),
                deadline_ns=monotonic_ns() + 5_000_000_000,
            )
            assert reply.status == 200
        else:
            assert all(row.put_confirmed for row in attempts)

    with open_store() as (store, driver, _, _):
        assert store.read(parent_id).records == parent_prefix
        assert store.list_sessions() == (parent_id,)
        with pytest.raises(KeyUnavailable, match="key intent requires reconciliation"):
            driver.create(child_ids[1], "/reuse")
        assert journal.scoped_key_intents("default", (parent_id,)) == intents
        assert all(journal.get(row.allocation_id) == row for row in attempts)
