from __future__ import annotations

import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from threading import Event
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig
from vv_agent.kernel._content import (
    SESSION_ATTRIBUTES,
    SESSION_PRINCIPAL_ATTRIBUTES,
    ContentCleanupUnavailable,
    ContentRef,
    ContentUnavailable,
    KeyUnavailable,
    Principal,
)
from vv_agent.kernel._content_runtime import SessionContentWriter, content_runtime_binding_for, durable_content_reader
from vv_agent.kernel._hydration import HydrationError
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import SQLSessionTx
from vv_agent.model import ScriptedModelProvider
from vv_agent.session import _sqlite_allocation_journal, kernel, s3_content
from vv_agent.session._s3_transport import _S3Reply, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.app_server import _KernelThreadStore
from vv_agent.session.children import ChildSession
from vv_agent.session.content_runtime import SESSION_WORKSPACE, ContentRuntimeUnavailable, content_key_provider_for
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SESSION_DELETION_TABLES, SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem, SessionSpec
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools.function import function_tool
from vv_agent.types import LLMResponse, ToolCall

from . import test_s3_reservation_adapter as _s3_fixture
from .test_recovery_matrix import runtime
from .test_sim_injection import ManualClock


class JournalTransport(_s3_fixture._Client):
    def __init__(self, path: Path) -> None:
        super().__init__(lambda allocation: SQLiteAllocationJournal.open(path).get(allocation))

    def put_object(self, **request: Any) -> dict[str, Any]:
        if "IfMatch" not in request:
            return super().put_object(**request)
        key = request["Key"]
        row = self.lookup(bytes.fromhex(key.rsplit("/", maxsplit=1)[1]))
        assert row is not None and row.owner is not None
        assert row.state == "bound" and row.reservation_etag == request["IfMatch"]
        self.calls.append(request)
        self.objects[key] = request["Body"]
        if self.fail == "ciphertext":
            raise TimeoutError
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}


@pytest.fixture
def object_store_with_clock(tmp_path: Path):
    journal_path = tmp_path / "journal.sqlite"
    transport = JournalTransport(journal_path)
    clock = ManualClock()
    with (
        closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as key_provider,
        SQLiteStore.s3_standalone(
            str(tmp_path / "primary.sqlite"),
            journal_path=journal_path,
            namespace="fixture",
            bucket="fixture",
            transport=transport,
            key_provider=key_provider,
            provision=True,
            clock=clock,
        ) as store,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        yield store, transport, clock


def test_sqlite_s3_root_create_links_fresh_content_without_reading_it_back(object_store_with_clock, monkeypatch):
    store, transport, _clock = object_store_with_clock
    binding = content_runtime_binding_for(store)
    assert binding is not None
    execute, decrypt = transport.execute, binding.cipher.decrypt
    gets = decryptions = 0

    def count_get(request, **kwargs):
        nonlocal gets
        gets += int(request.operation == "get_object")
        return execute(request, **kwargs)

    def count_decrypt(*args):
        nonlocal decryptions
        decryptions += 1
        return decrypt(*args)

    session_seed = {"role": "user", "content": "session seed"}
    principal_seed = {"role": "user", "content": "principal seed"}
    with closing(SessionDriver(store=store)) as driver:
        with monkeypatch.context() as patch:
            patch.setattr(transport, "execute", count_get)
            patch.setattr(binding.cipher, "decrypt", count_decrypt)
            driver.create(
                "root",
                "/workspace",
                {"seed": {"messages": [session_seed]}},
                principal={
                    "tenant_id": "default",
                    "subject_id": "host",
                    "subject_kind": "user",
                    "attributes": {"seed": {"messages": [principal_seed]}},
                },
            )
        assert (gets, decryptions) == (0, 0)

        created = store.read("root", limit=1).records[0].record.payload
        for slot, ref, expected in (
            (SESSION_ATTRIBUTES, created["attributes"], session_seed),
            (SESSION_PRINCIPAL_ATTRIBUTES, created["principal"]["attributes"], principal_seed),
        ):
            outer = driver.read_record_content("root", 1, ref, slot=slot)
            nested = outer["seed"]["messages"][0]
            assert driver.read_record_content("root", 1, nested, slot=f"{slot}.seed.messages[0]") == expected


def test_sqlite_s3_managed_host_rejects_level_four_before_admission(object_store_with_clock):
    store, transport, _clock = object_store_with_clock
    store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
    with closing(SessionDriver(store=store)) as driver:
        driver.create("s", "/fixture")
        before = store.lease_status("s")
        writes = tuple(transport.calls)
        with pytest.raises(ContentRuntimeUnavailable, match="requires inline SQL"):
            SessionDriver(store=store, worker_level=4)
        with pytest.raises(ContentRuntimeUnavailable, match="requires inline SQL"):
            driver.push(
                "s",
                InboxItem("bound", "user", {"content": "go"}, feature_level=2, requirements=SessionRequirements(4, "1", ())),
            )
        assert store.lease_status("s") == before and before[1:] == (0, 0)
        assert store.peek_inbox("s") == ()
        assert tuple(transport.calls) == writes

        agent = Agent("host", "Be precise.", model="deepseek-chat")
        config = RunConfig(model_provider=ScriptedModelProvider.new("deepseek", "deepseek-chat", [LLMResponse("legacy")]))
        assert driver.start("s", agent, config, "go", input_id="normal").result(timeout=15).final_output == "legacy"
        item = store.read_input("s", "normal")
        assert item is not None and item.item.requirements is None


@pytest.mark.parametrize("entry", ["support", "session", "thread"])
def test_sqlite_s3_managed_host_rejects_level_four_static_requirements(object_store_with_clock, tmp_path, entry):
    store, transport, _clock = object_store_with_clock
    store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
    bootstrap = SessionRequirements(4, "1", ())
    with closing(SessionDriver(store=store)) as driver:
        changes = store.connection.total_changes
        writes = tuple(transport.calls)
        with pytest.raises(ContentRuntimeUnavailable, match="requires inline SQL"):
            if entry == "support":
                driver._configure_static_worker(level=4, capabilities=(), requirements=SessionRequirements(2, "1", ()))
            elif entry == "session":
                driver._configure_static_worker(level=1, capabilities=(), requirements=bootstrap)
                driver.create("root", "/fixture")
            else:
                _KernelThreadStore(driver).create_thread_receipt(input_id="root", agent_key="fixture", bootstrap=bootstrap)
        assert driver._worker.support.level == 1
        assert store.connection.total_changes == changes
        assert tuple(transport.calls) == writes
        with closing(sqlite3.connect(tmp_path / "journal.sqlite")) as journal:
            assert journal.execute("SELECT count(*) FROM allocation").fetchone() == (0,)
            assert journal.execute("SELECT count(*) FROM key_intent").fetchone() == (0,)


@pytest.mark.parametrize("already_open", [False, True])
def test_sqlite_s3_custom_drive_rejects_level_four_before_worker_configuration(object_store_with_clock, already_open):
    store, transport, _clock = object_store_with_clock
    with closing(
        SessionDriver(
            worker_level=1 if already_open else 4,
            open_store=lambda: nullcontext(store),
            content_key_provider=content_key_provider_for(store),
        )
    ) as driver:
        changes = store.connection.total_changes
        writes = tuple(transport.calls)
        if already_open:
            with driver._open_drive_store() as drive_store:
                driver._ensure_static_worker_support(level=4, capabilities=())
                with pytest.raises(ContentRuntimeUnavailable, match="requires inline SQL"):
                    driver._worker._periodic_scan(drive_store)
        else:
            with pytest.raises(ContentRuntimeUnavailable, match="requires inline SQL"):
                driver._worker._scan()
        assert store._worker_supports.max_level == 1
        assert store.connection.total_changes == changes
        assert tuple(transport.calls) == writes


@pytest.mark.parametrize("failure", ["missing", "permission", "corrupt", "unconfirmed"])
def test_cold_receipt_recovery_verifies_external_history(object_store_with_clock, monkeypatch, failure):
    store, transport, clock = object_store_with_clock
    sid = "s"
    # Faults target retained reads after dispatch. Use the fixture clocks for publication too.
    binding = content_runtime_binding_for(store)
    assert binding is not None and binding._object_content is not None
    monkeypatch.setattr(_sqlite_allocation_journal, "_NOW_MS", str(clock.ms))
    monkeypatch.setattr(binding._object_content.objects, "_monotonic_ns", clock.monotonic_ns)
    monkeypatch.setattr(s3_content, "time", clock)
    monkeypatch.setattr(_s3_fixture, "time", clock)

    class ReceiptCut(BaseException):
        pass

    def cut_after_receipt(point, record):
        if point == "after_commit" and record is not None and record.kind == "op_completed":
            raise ReceiptCut

    def selected(source, steps, **kwargs):
        result = runtime(store.path, steps, clock=clock, **kwargs)
        result.content_reader = durable_content_reader(source, tenant_id="default", session_id=sid)
        result.heartbeat_store = source.heartbeat_store
        return result

    with closing(SessionDriver(store=store)) as surface:
        surface.create(sid, "/fixture", {"seed": {"messages": [], "shared_state": {}, "unseen_input_protection": False}})
        surface.push(sid, InboxItem("first", "user", {"content": "first question"}))
        assert kernel.drive(surface.store, sid, runtime=selected(surface.store, [LLMResponse("first answer")]))
        (first_receipt,) = [row for row in store.read(sid).records if row.record.kind == "op_completed"]
        ref = first_receipt.record._payload["result"]
        (locator,) = store._one("SELECT object_locator FROM sk_content WHERE content_id=%s", (ref["content_id"],))
        allocation_id = locator[1:]
        object_key = next(key for key in transport.objects if key.endswith(allocation_id.hex()))
        surface.push(sid, InboxItem("second", "user", {"content": "second question"}))
        with pytest.raises(ReceiptCut):
            kernel.drive(
                surface.store, sid, runtime=selected(surface.store, [LLMResponse("second answer")], hook=cut_after_receipt)
            )
        head = store.verify_ledger(sid)
        factory = getattr(surface.store, "drive_store_factory", None)
        assert callable(factory)
        reopen = factory()

    execute = transport.execute
    get_owned = SQLiteAllocationJournal.get_owned
    fault_injected = False

    def unconfirmed(journal, candidate, owner, *, published=False):
        nonlocal fault_injected
        if candidate == allocation_id and published:
            fault_injected = True
            return None
        return get_owned(journal, candidate, owner, published=published)

    def get_failed(request, **kwargs):
        nonlocal fault_injected
        if request.operation == "get_object" and request.key == object_key:
            fault_injected = True
            if failure == "missing":
                return _S3Reply(status=404, error="missing")
            if failure == "permission":
                return _S3Reply(status=403)
            reply = execute(request, **kwargs)
            body = reply.body
            assert body
            return _S3Reply(status=200, body=bytes([body[0] ^ 1]) + body[1:])
        return execute(request, **kwargs)

    with monkeypatch.context() as patch, reopen() as successor:
        if failure == "unconfirmed":
            patch.setattr(SQLiteAllocationJournal, "get_owned", unconfirmed)
        else:
            patch.setattr(transport, "execute", get_failed)
        if failure == "permission":
            assert kernel.drive(successor, sid, runtime=selected(successor, []), expected_head=head)
            assert successor._one("SELECT drive_retry_at_ms FROM sk_session WHERE session_id=%s", (sid,))[0] > clock.ms
            clock.advance(1_000)
        else:
            with pytest.raises(HydrationError):
                kernel.drive(successor, sid, runtime=selected(successor, []), expected_head=head)
        assert fault_injected
        assert successor.verify_ledger(sid) == head

    with reopen() as successor:
        assert kernel.drive(successor, sid, runtime=selected(successor, []), expected_head=head)
        assert successor.read(sid).records[-1].record._payload["status"] == "completed"


@pytest.mark.parametrize("read_kind", ["record", "input"])
def test_retained_sqlite_s3_read_allows_renewal_during_get(object_store_with_clock, monkeypatch, read_kind):
    store, transport, _clock = object_store_with_clock
    with closing(SessionDriver(store=store)) as driver, store.heartbeat_store() as heartbeat:
        driver.create("root", "/workspace")
        if read_kind == "record":
            created = store.read("root", limit=1).records[0].record
            ref = ContentRef.from_dict(created.payload["workspace"])
            read = partial(driver.read_record_content, "root", 1, ref, slot=SESSION_WORKSPACE)
            expected = "/workspace"
        else:
            driver.push("root", InboxItem("input", "user", {"content": "retained input"}))
            item = store.peek_inbox("root")[0].item
            ref = ContentRef.from_dict(item.payload["content"])
            read = partial(driver.read_input_content, "root", item.input_id, ref)
            expected = "retained input"

        lease = store.acquire("root", owner="driver", ttl_ms=60_000)
        assert lease is not None
        assert heartbeat.connection is not store.connection
        execute = transport.execute
        getting, release = Event(), Event()

        def delay_get(request, **kwargs):
            reply = execute(request, **kwargs)
            if request.operation == "get_object":
                getting.set()
                assert release.wait(timeout=3)
            return reply

        monkeypatch.setattr(transport, "execute", delay_get)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(read)
            try:
                assert getting.wait(timeout=3)
                renewed = heartbeat.renew(lease, ttl_ms=120_000).lease
                assert renewed.expires_at_ms > lease.expires_at_ms
                assert not pending.done()
            finally:
                release.set()
            assert pending.result(timeout=3) == expected


def test_retained_sqlite_s3_read_rechecks_deletion_fence_after_get(object_store_with_clock, monkeypatch):
    store, transport, _clock = object_store_with_clock
    with closing(SessionDriver(store=store)) as driver, store.heartbeat_store() as deleting:
        driver.create("root", "/workspace")
        created = store.read("root", limit=1).records[0].record
        ref = ContentRef.from_dict(created.payload["workspace"])
        actor = Principal.from_dict(created.payload["principal"])
        _, _, signer = store._input_admission_policy()
        execute = transport.execute
        gets = []

        def fence_during_get(request, **kwargs):
            reply = execute(request, **kwargs)
            if request.operation == "get_object":
                gets.append(request.key)
                deleting.begin_forget("root", actor, bound_signer=signer.bind_key(), verifier=signer, allow_unsigned=False)
            return reply

        monkeypatch.setattr(transport, "execute", fence_during_get)
        with pytest.raises(ContentUnavailable):
            driver.read_record_content("root", 2, ref, slot=SESSION_WORKSPACE)
        with driver.store.atomic(), pytest.raises(RuntimeError, match="outside a caller transaction"):
            driver.read_record_content("root", 1, ref, slot=SESSION_WORKSPACE)
        assert gets == []
        with pytest.raises(ContentUnavailable, match="fenced for deletion"):
            driver.read_record_content("root", 1, ref, slot=SESSION_WORKSPACE)
        assert len(gets) == 1
        assert store._one("SELECT deletion_state FROM sk_session WHERE session_id='root'") == ("forgetting",)


@pytest.mark.parametrize("cut", ["before_dispatch", "timeout", "late_reply"])
def test_root_input_object_read_shares_transaction_deadline(object_store_with_clock, monkeypatch, cut):
    store, transport, clock = object_store_with_clock
    execute = transport.execute
    dispatched_gets = []

    def cut_get(request, *, deadline_ns, authorize=None):
        if request.operation != "get_object":
            reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
            if request.operation == "put_object" and request.if_match is not None:
                clock.advance(3_000)
            return reply

        assert 0 < deadline_ns - time.monotonic_ns() <= 1_750_000_000
        assert authorize is not None
        if cut == "before_dispatch":
            clock.advance(1_750)
        assert time.monotonic_ns() < authorize()
        dispatched_gets.append(request.key)
        if cut == "timeout":
            raise _S3TransportTimeout(may_have_dispatched=True)
        reply = execute(request, deadline_ns=deadline_ns, authorize=authorize)
        clock.advance(1_750)
        return reply

    with closing(SessionDriver(store=store)) as driver:
        driver.create("root", "/fixture")
        item = InboxItem("input", "user", {"content": "bounded root input"})
        rows_before = store._rows("SELECT content_id,ciphertext,object_locator FROM sk_content ORDER BY content_id")
        head_before = driver.store.read("root").head_seq
        error = CiphertextTemporarilyUnavailable if cut == "timeout" else KeyUnavailable
        with monkeypatch.context() as patch, pytest.raises(error):
            patch.setattr(transport, "execute", cut_get)
            driver.push("root", item)

        assert len(dispatched_gets) == int(cut != "before_dispatch")
        assert store._rows("SELECT 1 FROM sk_inbox") == []
        assert store._rows("SELECT 1 FROM sk_content_link WHERE input_id IS NOT NULL") == []
        assert store._rows("SELECT content_id,ciphertext,object_locator FROM sk_content ORDER BY content_id") == rows_before
        assert driver.store.read("root").head_seq == head_before

        assert not driver.push("root", item).replayed
        (body,) = store._one("SELECT body FROM sk_inbox WHERE input_id=%s", (item.input_id,))
        ref = ContentRef.from_dict(InboxItem.parse(body).payload["content"])
        assert driver.read_input_content("root", item.input_id, ref) == "bounded root input"
        assert store._one(
            "SELECT ciphertext IS NULL, length(object_locator) FROM sk_content WHERE content_id=%s", (ref.content_id,)
        ) == (
            1,
            33,
        )


def test_sqlite_transactional_object_read_preserves_frozen_lease_deadline(object_store_with_clock, monkeypatch):
    store, _, clock = object_store_with_clock
    with closing(SessionDriver(store=store)) as surface:
        surface.create("root", "/fixture")
        created = surface.store.read("root", limit=1).records[0].record
        ref = ContentRef.from_dict(created.payload["workspace"])
        selected = runtime(store.path, [], ttl_ms=4_000)
        selected.clock = clock
        selected.content_reader = durable_content_reader(surface.store, tenant_id="default", session_id="root")
        lease = surface.store.acquire("root", owner="driver", ttl_ms=4_000)
        assert lease is not None
        scope = kernel._Scope(lease, selected, now_ms=store._now())
        scope.poll(surface.store)
        deadline = scope.safety_deadline
        driver = kernel._Driver(surface.store, "root", selected, scope)
        record = driver.record(
            "usage_observed",
            dict(meter_id="host", observation=1, mode="cumulative", usage={"elapsed_ms": 7}, source="host"),
        )

        def prepare(tx):
            writer = SessionContentWriter.bind(tx, tenant_id="default", session_id="root")
            checked = writer.assert_record(1, ref, SESSION_WORKSPACE)
            assert not tx._tx._external_budget_used
            assert writer.get_json(checked) == "/fixture"
            assert tx._tx._external_budget_used
            return []

        finalize = SQLSessionTx._finalize_lease_fence
        lock = type(store)._lock

        def slow_fence(tx):
            def cross_deadline(sql_store, session_id):
                row = lock(sql_store, session_id)
                clock.advance(round((deadline - clock.monotonic()) * 1_000))
                assert clock.monotonic() < scope.expires_deadline
                return row

            with monkeypatch.context() as patch:
                patch.setattr(type(store), "_lock", cross_deadline)
                finalize(tx)

        monkeypatch.setattr(SQLSessionTx, "_finalize_lease_fence", slow_fence)
        with pytest.raises(KeyUnavailable, match="external persistence deadline expired"):
            driver.commit([record], prepare=prepare)
        assert surface.store.read("root").head_seq == 1


def test_sqlite_s3_child_admission_rejects_before_allocating_external_content(tmp_path: Path) -> None:
    journal_path = tmp_path / "journal.sqlite"
    transport = JournalTransport(journal_path)

    @function_tool
    def child_task() -> str:
        raise AssertionError("the worker must use the child admission callback")

    with (
        closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as key_provider,
        SQLiteStore.s3_standalone(
            str(tmp_path / "primary.sqlite"),
            journal_path=journal_path,
            namespace="fixture",
            bucket="fixture",
            transport=transport,
            key_provider=key_provider,
            provision=True,
        ) as store,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        journal = SQLiteAllocationJournal.open(journal_path)
        scope = ("default", ("parent", "child"))

        def inventory():
            with journal._transaction() as connection:
                allocations = connection.execute("SELECT * FROM allocation ORDER BY allocation_id").fetchall()
            return allocations, journal.scoped_key_intents(*scope), transport.objects.copy()

        admission_snapshots = []

        def runtime_factory(drive_store, agent, config, task, session_id):
            def admit(_plan):
                admission_snapshots.append(inventory())
                return child

            runtime = driver.runtime(agent, config, task, session_id=session_id, store=drive_store)
            runtime.children["child_task"] = admit
            return runtime

        with closing(SessionDriver(store=store, runtime_factory=runtime_factory)) as driver:
            driver.create("parent", str(tmp_path))
            created = driver.store.read("parent", limit=1).records[0].record
            child = ChildSession(SessionSpec("child", created.payload["principal"], created.payload["workspace"]), "work")
            model = ScriptedModelProvider.new("scripted", "m", [LLMResponse("", [ToolCall("child-call", "child_task", {})])])
            agent = Agent("parent", "Use the child tool.", model="m", tools=[child_task])

            handle = driver.start("parent", agent, RunConfig(model_provider=model), "go", input_id="go")
            with pytest.raises(ContentRuntimeUnavailable, match="external content child admission is unavailable"):
                handle.result()

            assert admission_snapshots == [inventory()]
            for table in SESSION_DELETION_TABLES:
                assert store._rows(f"SELECT 1 FROM {table} WHERE session_id=%s", ("child",)) == []
            assert store._one("SELECT kind FROM sk_record WHERE session_id=%s ORDER BY seq DESC LIMIT 1", ("parent",)) == (
                "op_planned",
            )


def test_host_sqlite_s3_store_publishes_and_preserves_pending_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    journal_path = tmp_path / "journal.sqlite"
    transport = JournalTransport(journal_path)
    with closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as provider:
        open_store = partial(
            SQLiteStore.s3_standalone,
            journal_path=journal_path,
            transport=transport,
            namespace="fixture",
            bucket="fixture",
            key_provider=provider,
        )
        primary = str(tmp_path / "primary.sqlite")
        restored_primary = str(tmp_path / "restored.sqlite")
        with SQLiteStore.standalone(primary) as inline_store:
            inline_store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=inline_store, content_key_provider=provider)) as driver:
                driver.create("inline", "/inline")
                inline_record = driver.store.read("inline", limit=1).records[0].record
                inline_workspace = ContentRef.from_dict(inline_record.payload["workspace"])
        with open_store(primary, provision=True) as store:
            store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=store)) as driver:
                assert driver.read_record_content("inline", 1, inline_workspace, slot=SESSION_WORKSPACE) == "/inline"
                driver.create("root", "/outside")
                record = driver.store.read("root", limit=1).records[0].record
                workspace = ContentRef.from_dict(record.payload["workspace"])
                assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
                item = InboxItem("input", "user", {"content": "external payload"})
                assert not driver.push("root", item).replayed
                assert driver.push("root", item).replayed
                [(body,)] = store._rows("SELECT body FROM sk_inbox WHERE session_id=%s", ("root",))
                stored_input = InboxItem.parse(body)
                input_ref = ContentRef.from_dict(stored_input.payload["content"])
                assert driver.read_input_content("root", "input", input_ref) == "external payload"
                assert store._rows("SELECT 1 FROM sk_content WHERE session_id=%s AND ciphertext IS NOT NULL", ("root",)) == []
                assert all(b"external payload" not in value for value in transport.objects.values())
                with closing(sqlite3.connect(restored_primary)) as restored:
                    store.connection.backup(restored)

                driver.create("after-backup", "/current")
                current_record = driver.store.read("after-backup", limit=1).records[0].record
                current_workspace = ContentRef.from_dict(current_record.payload["workspace"])

                transport.fail = "ciphertext"
                with pytest.raises(CiphertextTemporarilyUnavailable):
                    driver.create("failed", "/outside")
                assert store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", ("failed",)) == []
                assert store._rows("SELECT content_id FROM sk_content WHERE session_id=%s", ("failed",)) == []
                reopened = SQLiteAllocationJournal.open(journal_path)
                (orphan,) = reopened.scoped_allocations("default", ("failed",))
                assert orphan.state == "bound" and not orphan.delete_confirmed
                (bound_key,) = reopened.key_intents_for_admission("default", "failed", "failed", "session/create")
                assert bound_key.state == "retired"
                assert provider._verify_exact_retirement(bound_key.intent) == bound_key.evidence_id
                with pytest.raises(KeyUnavailable, match="requires reconciliation"):
                    driver.create("failed", "/outside")
                transport.fail = "marker"
                with pytest.raises(CiphertextTemporarilyUnavailable):
                    driver.create("unbound", "/outside")
                with monkeypatch.context() as scope:
                    scope.setattr(_sqlite_allocation_journal, "_NOW_MS", str(reopened._pin_until_ms(10_000)))
                    (candidate,) = reopened.anonymous_candidates(limit=1)
                    assert candidate.state == "unbound" and not candidate.delete_confirmed
                    before_cleanup = transport.objects.copy()
                    with pytest.raises(ContentCleanupUnavailable, match="independent current ownership evidence"):
                        store.collect_unbound_s3_reservations(limit=1)
                    assert reopened.anonymous_candidates(limit=1) == (candidate,)
                    assert transport.objects == before_cleanup
                assert reopened.get(orphan.allocation_id) == orphan
                transport.fail = ""

        with open_store(primary) as store:
            store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=store)) as driver:
                assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
                actor = Principal.from_dict(record.payload["principal"])
                content = SQLiteContentStore(store, provider)
                wrapped = content._wrapped_key(content._session_key("default", "root"))
                deletion = SessionDeletionStore(store, content)
                for _ in range(2):
                    with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
                        deletion.forget_session("default", "root", actor=actor)
                assert store._one("SELECT deletion_state FROM sk_session WHERE session_id=%s", ("root",)) == ("forgetting",)
                assert store._one("SELECT state FROM sk_tombstone WHERE session_id=%s", ("root",)) == ("pending",)
                assert store._one("SELECT state FROM sk_session_key WHERE session_id=%s", ("root",)) == ("destroying",)
                assert store._one("SELECT COUNT(*) FROM sk_content WHERE session_id=%s", ("root",))[0] > 0
                with pytest.raises(KeyUnavailable):
                    provider.unwrap("default", "root", wrapped)
                with pytest.raises(ContentUnavailable):
                    driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)

        with open_store(restored_primary) as restored:
            restored.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=restored)) as driver:
                with pytest.raises(KeyUnavailable):
                    driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)
                with pytest.raises(KeyUnavailable, match="requires reconciliation"):
                    driver.create("after-backup", "/stale")
        with open_store(primary) as store, closing(SessionDriver(store=store)) as driver:
            assert driver.read_record_content("after-backup", 1, current_workspace, slot=SESSION_WORKSPACE) == "/current"

        with SQLiteStore.standalone(primary) as raw, pytest.raises(ContentRuntimeUnavailable, match="external content binding"):
            SessionDriver(store=raw, content_key_provider=provider)


@pytest.mark.parametrize("witnessed_failure", [True, False])
def test_sqlite_s3_root_retry_requires_local_rollback_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, witnessed_failure: bool
) -> None:
    journal_path = tmp_path / "journal.sqlite"
    journal_scope = ("default", "root", "root", "session/create")
    transport = JournalTransport(journal_path)
    with closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as provider:
        open_store = partial(
            SQLiteStore.s3_standalone,
            str(tmp_path / "primary.sqlite"),
            journal_path=journal_path,
            transport=transport,
            namespace="fixture",
            bucket="fixture",
            key_provider=provider,
        )
        with open_store(provision=True) as store:
            store.configure_input_admission(allow_unsigned=True)
            journal = SQLiteAllocationJournal.open(journal_path)
            original_put = transport.put_object
            attempts = []

            def capture_failed_marker(**request: Any) -> dict[str, Any]:
                (key,) = journal.key_intents_for_admission(*journal_scope)
                assert key.state == "allocating"
                attempts.append(key.intent)
                try:
                    return original_put(**request)
                except TimeoutError:
                    if not witnessed_failure:
                        raise KeyboardInterrupt from None
                    raise

            with closing(SessionDriver(store=store)) as driver, monkeypatch.context() as cut:
                cut.setattr(transport, "put_object", capture_failed_marker)
                transport.fail = "marker"
                with pytest.raises(CiphertextTemporarilyUnavailable if witnessed_failure else KeyboardInterrupt):
                    driver.create("root", "/outside")
                transport.fail = ""

        (old_intent,) = attempts
        (marker_key,) = transport.objects
        marker = journal.get(bytes.fromhex(marker_key.rsplit("/", 1)[1]))
        assert marker is not None and marker.state == "unbound" and not marker.delete_confirmed

        with open_store() as store:
            store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=store)) as driver:
                if not witnessed_failure:
                    with pytest.raises(KeyUnavailable, match="requires reconciliation"):
                        driver.create("root", "/retry")
                    assert provider._verify_exact_retirement(old_intent) is None
                    (pending,) = journal.key_intents_for_admission(*journal_scope)
                    assert pending.intent == old_intent and pending.state == "allocating"
                    return

                assert journal.key_intents_for_admission(*journal_scope) == ()
                assert provider._verify_exact_retirement(old_intent)
                with pytest.raises(KeyUnavailable, match="already been used"):
                    provider._allocate_exact_key(old_intent)
                driver.create("root", "/retry")
                (new_key,) = journal.key_intents_for_admission(*journal_scope)
                assert new_key.intent.key_id != old_intent.key_id
                record = driver.store.read("root", limit=1).records[0].record
                workspace = ContentRef.from_dict(record.payload["workspace"])
                assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/retry"
        assert marker_key in transport.objects


@pytest.mark.parametrize("provider_busy", [False, True])
def test_sqlite_s3_failure_after_link_staging_rolls_back_sql_before_key_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, provider_busy: bool
) -> None:
    journal_path = tmp_path / "journal.sqlite"
    provider_path = tmp_path / "provider.sqlite"
    primary = str(tmp_path / "primary.sqlite")
    transport = JournalTransport(journal_path)
    with (
        closing(LocalKeyProvider(b"s" * 32, state_path=provider_path)) as provider,
        closing(sqlite3.connect(provider_path)) as competing_provider,
        SQLiteStore.s3_standalone(
            primary,
            journal_path=journal_path,
            transport=transport,
            namespace="fixture",
            bucket="fixture",
            key_provider=provider,
            provision=True,
        ) as store,
    ):
        store.configure_input_admission(allow_unsigned=True)
        original_link = SessionContentWriter.link_record
        original_retire = provider._retire_exact_key

        def fail_after_link(*args: Any, **kwargs: Any) -> None:
            original_link(*args, **kwargs)
            assert store._rows("SELECT 1 FROM sk_content_link WHERE session_id=%s", ("root",))
            if provider_busy:
                competing_provider.execute("BEGIN IMMEDIATE")
            raise ValueError("creation link interrupted")

        def retire_after_rollback(intent):
            assert store.connection.in_transaction
            assert provider._state_connection().execute("PRAGMA busy_timeout").fetchone() == (0,)
            with (
                closing(sqlite3.connect(primary, timeout=0)) as contender,
                pytest.raises(sqlite3.OperationalError, match="locked"),
            ):
                contender.execute("BEGIN IMMEDIATE")
            for table in ("sk_session", "sk_session_key", "sk_content", "sk_content_link"):
                assert not store._rows(f"SELECT 1 FROM {table} WHERE session_id=%s", ("root",))
            return original_retire(intent)

        monkeypatch.setattr(SessionContentWriter, "link_record", fail_after_link)
        monkeypatch.setattr(provider, "_retire_exact_key", retire_after_rollback)
        with closing(SessionDriver(store=store)) as driver, pytest.raises(ValueError, match="creation link interrupted"):
            driver.create("root", "/outside")
        competing_provider.rollback()
        journal = SQLiteAllocationJournal.open(journal_path)
        (key,) = journal.key_intents_for_admission("default", "root", "root", "session/create")
        assert key.state == ("reaping" if provider_busy else "retired")
        assert provider._verify_exact_retirement(key.intent) == key.evidence_id
        assert (key.evidence_id is None) == provider_busy
        assert provider._state_connection().execute("PRAGMA busy_timeout").fetchone() == (30_000,)
        allocations = journal.scoped_allocations("default", ("root",))
        assert allocations and all(row.state == "bound" and not row.delete_confirmed for row in allocations)
