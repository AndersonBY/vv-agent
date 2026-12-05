"""Signed child admission on a registered SQLite/RustFS primary."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing
from itertools import groupby
from threading import Event, local
from time import monotonic_ns

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.kernel._child_store import ChildSession, create_child
from vv_agent.kernel._content import ContentCleanupUnavailable, ContentRef, ContentUnavailable, KeyUnavailable, Principal
from vv_agent.kernel._content_runtime import ContentRuntimeUnavailable, content_runtime_binding_for
from vv_agent.kernel._external_content import _child_admission_id
from vv_agent.kernel._sql import SQLSessionTx
from vv_agent.session import _sqlite_allocation_journal
from vv_agent.session._s3_transport import _S3Request, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SESSION_DELETION_TABLES, SessionDeletionStore
from vv_agent.session.kernel import drive
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import S3CiphertextStore
from vv_agent.session.sqlite import SQLiteContentStore
from vv_agent.session.surfaces import _tenant_bound_sql_store
from vv_agent.tools.function import function_tool
from vv_agent.types import AgentStatus, LLMResponse, ToolCall

from .helpers import fixture_child_spec
from .test_app_server_fork import send
from .test_sqlite_s3_allocation_policy import enrolled_bucket as enrolled_bucket
from .test_sqlite_s3_subtree_deletion import _resume_erasure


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
        assert store.collect_unbound_s3_reservations() is None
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


def test_registered_rustfs_app_server_foreground_child_wait_keeps_notification_pair(enrolled_bucket, monkeypatch):
    open_store, _, _, _ = enrolled_bucket
    child_model, parent_model = "fixture-child", "fixture-parent"
    child = Agent("worker", "Ask the user.", model=child_model)
    parent = Agent("parent", "Delegate to the worker.", model=parent_model, tools=[child.as_tool()])
    question = "Foreground child question"
    model_calls = []

    def respond(request):
        # The retry of an unrecorded model response keeps its original phase.
        metadata = request.metadata
        phase = (request.model, metadata["vv_session"]["cycle_index"])
        model_calls.append((phase, metadata["operation_id"], metadata["attempt"]))
        if phase == (parent_model, 1):
            return LLMResponse("", [ToolCall("delegate", "worker", {"task_description": "Ask once"})])
        assert phase == (child_model, 1)
        return LLMResponse("", [ToolCall("ask", "ask_user", {"question": question})])

    model = ScriptedModelProvider.from_callback("scripted", parent_model, respond)
    first_status, release_status, published = Event(), Event(), Event()
    observation = local()
    notifications = []
    gets = []

    with open_store(provision=True) as (store, _, _, _):
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        server = AppServer(
            transport=ChannelTransport(connection_id="test", outbound_capacity=1000),
            host=DefaultAppServerHost(agent=parent, run_config=RunConfig(model_provider=model)),
            store=store,
        )
        observer = ChannelTransport(connection_id="observer")
        server.router.register_transport(observer)

        def observer_rpc(identity, method, params):
            server.processor.process_message(
                observer.connection_id, {"jsonrpc": "2.0", "id": identity, "method": method, "params": params}
            )
            response = observer.receive_outbound(timeout=10)
            assert response.get("id") == identity and "result" in response, response
            return response["result"]

        publish = server.run_adapter._publish_child_wait
        notify = server.router.send_notification
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        objects = binding._object_content.objects
        assert isinstance(objects, S3CiphertextStore)
        transport = objects._transport
        execute = transport.execute

        def track_publish(session_id, read_store, position):
            observation.store = _tenant_bound_sql_store(read_store)
            try:
                result = publish(session_id, read_store, position)
                if result:
                    published.set()
                return result
            finally:
                observation.store = None

        def track_get(request, **kwargs):
            active = getattr(observation, "store", None)
            if active is not None and request.operation == "get_object":
                assert not active.connection.in_transaction
                gets.append(request.key)
            return execute(request, **kwargs)

        def pause_between_notifications(connection_id, method, params):
            notify(connection_id, method, params)
            if getattr(observation, "store", None) is not None:
                notifications.append((connection_id, method, params))
                if connection_id == "test" and method == "thread/status/changed":
                    first_status.set()
                    assert release_status.wait(30)

        monkeypatch.setattr(server.run_adapter, "_publish_child_wait", track_publish)
        monkeypatch.setattr(transport, "execute", track_get)
        monkeypatch.setattr(server.router, "send_notification", pause_between_notifications)
        with closing(server.kernel):
            send(server, "init", "initialize", {"clientInfo": {"name": "owner"}})
            server.processor.process_message("test", {"jsonrpc": "2.0", "method": "initialized"})
            observer_rpc("init", "initialize", {"clientInfo": {"name": "observer"}})
            server.processor.process_message(observer.connection_id, {"jsonrpc": "2.0", "method": "initialized"})
            send(server, "thread", "thread/start", {"inputId": "parent"})
            receipt = send(
                server,
                "turn",
                "turn/start",
                {"threadId": "parent", "inputId": "ask", "expectedTurnId": None, "input": [{"type": "text", "text": "Ask"}]},
            )
            try:
                assert first_status.wait(60), {"model_calls": model_calls, "wait_content_reads": len(gets)}
                resumed = observer_rpc("resume", "thread/resume", {"threadId": "parent"})
                assert server.state_manager.is_subscribed("parent", observer.connection_id)
                status = notifications[0][2]
                form = resumed["state"]["pendingInteraction"]
                assert form == status["pendingInteraction"]
                assert form["sessionId"] != "parent" and form["prompt"] == question
            finally:
                release_status.set()
            assert published.wait(10)
            assert gets
            assert [(connection, method) for connection, method, _ in notifications] == [
                ("test", "thread/status/changed"),
                ("test", "turn/completed"),
            ]
            completion = notifications[-1][2]
            assert completion["turnId"] == receipt["turnId"] and completion["status"] == "interrupted"
            phases = [(phase, list(calls)) for phase, calls in groupby(model_calls, key=lambda call: call[0])]
            assert [phase for phase, _ in phases] == [(parent_model, 1), (child_model, 1)]
            for ((model_name, _), calls), sid in zip(phases, ("parent", form["sessionId"]), strict=True):
                (operation_id,) = {operation_id for _, operation_id, _ in calls}
                attempts = [attempt for _, _, attempt in calls]
                assert attempts in ([1], [2], [1, 2]), (model_name, attempts)
                if attempts[-1] == 2:
                    _, records, _ = store.read_state(sid)
                    (unknown,) = (
                        row.record
                        for row in records
                        if row.record.kind == "op_unknown" and row.record.operation_id == operation_id and row.record.attempt == 1
                    )
                    assert unknown._payload["retry"] == "retry" and unknown._payload["duplicate_cost_risk"] is True


@pytest.mark.parametrize(
    "fault", ["after_parent_append", "lost_second_put", "without_witness", "key_only", "before_journal_bind"]
)
def test_registered_rustfs_child_batch_rolls_back_sql_and_keeps_exact_allocations(enrolled_bucket, monkeypatch, tmp_path, fault):
    open_store, _, journal_path, _ = enrolled_bucket
    parent_id = "parent"
    child_ids = ("child-first", "child-second")
    parent_prefixes = []
    children = []
    cuts = []
    lost_requests = []
    unbound = []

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
        provider = binding.key_provider
        assert isinstance(provider, LocalKeyProvider)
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
                cuts.append(fault)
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

        def cut_after_key(intent):
            wrapped = allocate_key(intent)
            if intent.session_id == child_ids[1]:
                cuts.append("key_only")
                raise RuntimeError("cut after the child key allocation")
            return wrapped

        def cut_journal_binding(journal, allocation_id, owner, *, reservation_etag):
            if owner.session_id == child_ids[1]:
                cuts.append("before_journal_bind")
                marker = journal.get(allocation_id)
                assert marker is not None and marker.state == "unbound"
                unbound.append(marker)
                raise RuntimeError("cut before the child journal binding")
            return bind(journal, allocation_id, owner, reservation_etag=reservation_etag)

        if fault == "key_only":
            allocate_key = provider._allocate_exact_key
            monkeypatch.setattr(provider, "_allocate_exact_key", cut_after_key)
        elif fault == "before_journal_bind":
            bind = SQLiteAllocationJournal.bind
            monkeypatch.setattr(SQLiteAllocationJournal, "bind", cut_journal_binding)
        elif fault != "lost_second_put":
            monkeypatch.setattr(SQLSessionTx, "append", cut_after_append)
            if fault == "without_witness":
                assert store._current_issuer is not None
                monkeypatch.setattr(store._current_issuer, "record_rolled_back_admissions", lambda *_args: None)
        else:
            monkeypatch.setattr(transport, "execute", lose_second_put)

        parent = Agent("parent", "Admit a batch.", model="m", tools=[batch])
        model = ScriptedModelProvider.from_steps("scripted", "m", [LLMResponse("", [ToolCall("batch-call", "batch", {})])])
        runtime = driver.runtime(parent, RunConfig(model_provider=model), session_id=parent_id, store=driver.store)
        runtime.children["batch"] = admit
        runtime.ttl_ms = 60_000
        driver.push(parent_id, InboxItem("go", "user", {"content": "go"}))
        if fault != "lost_second_put":
            with pytest.raises(RuntimeError, match=r"cut (after|before) the"):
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
        allocated_children = child_ids[:1] if fault in {"key_only", "before_journal_bind"} else child_ids
        assert {row.owner.session_id for row in attempts if row.owner} == set(allocated_children)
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
        binding = content_runtime_binding_for(store)
        assert binding is not None
        provider = binding.key_provider
        assert isinstance(provider, LocalKeyProvider)
        blocked = child_ids[1]
        key = next(row for row in child_intents if row.intent.session_id == blocked)
        if fault in {"without_witness", "lost_second_put", "before_journal_bind"}:
            if fault == "without_witness":
                assert store.collect_unbound_s3_reservations() is None
            else:
                pin_cutoff = max(row.pin_until_ms for row in [*child_intents, *attempts, *unbound])
                monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(pin_cutoff))
                cursor = store.collect_unbound_s3_reservations(limit=1)
                assert cursor is not None
                assert store.collect_unbound_s3_reservations(after=cursor) is None
                assert not journal.scoped_key_intents("default", (child_ids[0],), owned_only=True)
                assert all(journal.get(marker.allocation_id) == marker for marker in unbound)
            assert provider._verify_exact_retirement(key.intent) is None
            assert journal.scoped_key_intents("default", (blocked,), owned_only=True) == (key,)
            for allocation in attempts:
                assert allocation.owner is not None
                if allocation.owner.session_id == blocked:
                    assert journal.get(allocation.allocation_id) == allocation
            if lost_requests:
                assert binding._object_content is not None
                adapter = binding._object_content.objects
                assert isinstance(adapter, S3CiphertextStore)
                request = _S3Request("get_object", bucket, lost_requests[0][0], ciphertext_size=1)
                assert adapter._transport.execute(request, deadline_ns=monotonic_ns() + 5_000_000_000).status == 200
            return
        with monkeypatch.context() as patch:
            patch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(min(row.pin_until_ms for row in child_intents) - 1))
            assert binding._object_content is not None
            patch.setattr(
                binding._object_content.objects,
                "_require_unversioned",
                lambda *_args: pytest.fail("a live pin should prevent storage calls"),
            )
            assert store.collect_unbound_s3_reservations() is None
        assert provider._verify_exact_retirement(key.intent) is None

    pin_cutoff = max(row.pin_until_ms for row in [*child_intents, *attempts])
    monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(pin_cutoff))

    if fault == "after_parent_append":
        replacement = tmp_path / "replacement.sqlite"
        replacement.touch(mode=0o600)
        with closing(sqlite3.connect(journal_path)) as source, closing(sqlite3.connect(replacement)) as target:
            source.backup(target)
        original_journal = tmp_path / "original-journal.sqlite"
        journal_path.rename(original_journal)
        replacement.rename(journal_path)
        try:
            with open_store() as (store, _, _, _), pytest.raises(ContentUnavailable, match="original allocation journal file"):
                store.collect_unbound_s3_reservations()
        finally:
            journal_path.unlink()
            original_journal.rename(journal_path)

    if fault == "after_parent_append":
        with open_store() as (store, driver, _, _):
            _interrupt_cleanup_after_journal_release(store, driver, blocked, parent_id, journal, monkeypatch)

    with open_store() as (store, driver, _, _):
        cursor = (0, b"")
        pages = 0
        while cursor is not None:
            cursor = store.collect_unbound_s3_reservations(limit=1, after=cursor)
            pages += 1
            assert pages <= 3
        assert pages > 1
        assert store.collect_unbound_s3_reservations() is None
        for child_id in child_ids:
            assert not journal.scoped_key_intents("default", (child_id,), owned_only=True)
        assert store.read(parent_id).records == parent_prefix
        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        provider = binding.key_provider
        assert isinstance(provider, LocalKeyProvider)
        assert all(provider._verify_exact_retirement(key.intent) for key in child_intents)
        adapter = binding._object_content.objects
        assert isinstance(adapter, S3CiphertextStore)
        for attempt in attempts:
            request = _S3Request("get_object", bucket, prefix + attempt.allocation_id.hex(), ciphertext_size=1)
            assert adapter._transport.execute(request, deadline_ns=monotonic_ns() + 5_000_000_000).error == "missing"
        actor = Principal.from_dict(parent_prefix[0].record.payload["principal"])
        deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
        assert _resume_erasure(deletion.forget_session, parent_id, actor, adapter).session_ids == (parent_id,)
        driver.create(blocked, "/reuse")
        assert store.list_sessions() == (blocked,)
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id=%s", (parent_id,)) == ("forgotten",)


def _interrupt_cleanup_after_journal_release(store, driver, blocked, parent_id, journal, monkeypatch):
    issuer = store._current_issuer
    assert issuer is not None
    settle = issuer.settle_rolled_back_admission
    released = Event()
    proceed = Event()
    contender_started = Event()

    def stop_after_journal_release(proof, *args, **kwargs):
        if kwargs.get("released") and proof.intent.session_id == blocked:
            assert not journal.scoped_key_intents("default", (blocked,), owned_only=True)
            released.set()
            assert proceed.wait(10)
            raise ContentUnavailable("cut after releasing the original journal")
        return settle(proof, *args, **kwargs)

    def try_reuse():
        contender_started.set()
        with pytest.raises(KeyUnavailable, match="could not confirm key allocation authority"):
            driver.create(blocked, "/competing")

    with (
        monkeypatch.context() as patch,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        patch.setattr(issuer, "settle_rolled_back_admission", stop_after_journal_release)
        cleanup = pool.submit(store.collect_unbound_s3_reservations)
        try:
            assert released.wait(20)
            contender = pool.submit(try_reuse)
            assert contender_started.wait(10)
            with pytest.raises(FutureTimeoutError):
                contender.result(timeout=0.25)
        finally:
            proceed.set()
        with pytest.raises(ContentCleanupUnavailable) as pending:
            cleanup.result(timeout=20)
        assert "cut after releasing the original journal" in str(pending.value.__cause__)
        contender.result(timeout=20)
    assert store.list_sessions() == (parent_id,)
