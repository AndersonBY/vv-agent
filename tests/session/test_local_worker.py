"""Local workers own scans, drives, and ephemeral SQLite lifecycles."""

from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from threading import enumerate as thread_enumerate
from time import monotonic
from typing import cast
from uuid import UUID

import pytest

from vv_agent import Agent, RunConfig
from vv_agent.model import ScriptedModelProvider
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.records import InboxItem
from vv_agent.session.runtime import Runtime
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.store import Lease, SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.worker import DriveCallback, LocalWorker, WorkerSupport
from vv_agent.types import LLMResponse


def _wait_for(predicate, timeout=3.0):
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if predicate():
            return
        Event().wait(0.01)
    raise AssertionError("condition was not met before timeout")


def _driver(tmp_path: Path) -> tuple[SessionDriver, Path]:
    database = tmp_path / "worker.sqlite3"
    provider = LocalKeyProvider(b"w" * 32, state_path=tmp_path / "keys.sqlite3")
    driver = SessionDriver(str(database), content_key_provider=provider)
    store = driver._root_store
    assert isinstance(store, SQLiteStore)
    store.configure_input_admission(allow_unsigned=True)
    return driver, database


def _start_session(driver: SessionDriver, session_id: str) -> None:
    driver.create(session_id, ".")
    driver.push(session_id, InboxItem("initial", "user", {"content": "go"}))


def _defer_for_test(processed: set[str]) -> DriveCallback:
    def drive(store: SessionStore, session_id: str, *, lease: Lease) -> None:
        try:
            store.defer_drive(lease, retry_after_ms=60_000)
        finally:
            assert store.release(lease)
        processed.add(session_id)

    return drive


def _support(database: Path, drive: DriveCallback, opened: list[SQLiteStore] | None = None) -> WorkerSupport:
    @contextmanager
    def open_store():
        with SQLiteStore.standalone(str(database)) as store:
            store.configure_input_admission(allow_unsigned=True)
            if opened is not None:
                opened.append(store)
            yield store

    return WorkerSupport(open_store=open_store, drive=drive)


def test_default_session_driver_owns_temporary_sqlite_file():
    driver = SessionDriver()
    assert driver.path is not None
    path = Path(driver.path)
    assert path.name == "sessions.sqlite3"
    assert path.is_file()
    driver.create("temporary", ".")
    driver.close()
    assert not path.exists()
    assert not path.parent.exists()


def test_explicit_memory_store_is_rejected():
    with pytest.raises(ValueError, match="file path"):
        SessionDriver(":memory:")


@pytest.mark.parametrize("claim_owner", [None, "supervisor/issued-worker"], ids=["random", "supervised"])
def test_session_driver_claim_owner_reaches_the_due_work_binder(claim_owner):
    owners = []
    tenant_id = "claim-owner-test"

    def bind_claim(store: SessionStore, _runtime: Runtime, lease: Lease) -> None:
        assert lease.session_id == "claimed"
        assert lease.tenant_id == tenant_id
        _, epoch, remaining_ms = store.lease_status(lease.session_id)
        assert epoch == lease.epoch and remaining_ms > 0
        owners.append(lease.owner)

    agent = Agent("claim-owner", "Answer.", model="m")
    model = ScriptedModelProvider.new("claim-owner", "m", [LLMResponse("done")])
    with closing(SessionDriver(tenant_id=tenant_id, claim_owner=claim_owner, bind_runtime_claim=bind_claim)) as driver:
        driver.create("claimed", ".")
        handle = driver.start("claimed", agent, RunConfig(model_provider=model), "go")
        assert handle.result(timeout=10).final_output == "done"

    (owner,) = set(owners)
    if claim_owner is not None:
        assert owner == claim_owner
    else:
        prefix, suffix = owner.split("/")
        assert prefix == "local-worker"
        assert UUID(hex=suffix).version == 4


@pytest.mark.parametrize(
    "claim_owner", ["", "worker\x00owner", "é" * 257, "\ud800"], ids=["empty", "nul", "over-limit", "invalid-utf8"]
)
def test_session_driver_rejects_invalid_claim_owner(claim_owner):
    with pytest.raises(ValueError, match="claim_owner"):
        SessionDriver(claim_owner=claim_owner)


def test_one_worker_handles_two_runnable_sessions(tmp_path):
    driver, database = _driver(tmp_path)
    processed: set[str] = set()
    try:
        _start_session(driver, "a")
        _start_session(driver, "b")
        worker = LocalWorker(_support(database, _defer_for_test(processed)), scan_interval=0.02)
        try:
            worker.start()
            _wait_for(lambda: processed == {"a", "b"})
            assert worker.last_error is None
        finally:
            assert worker.close(timeout=2)
    finally:
        driver.close()


def test_scan_and_drive_use_different_store_instances(tmp_path):
    driver, database = _driver(tmp_path)
    opened: list[SQLiteStore] = []
    drive_stores: list[SessionStore] = []
    processed: set[str] = set()
    defer = _defer_for_test(processed)

    def drive(store: SessionStore, session_id: str, *, lease: Lease) -> None:
        drive_stores.append(store)
        defer(store, session_id, lease=lease)

    try:
        _start_session(driver, "isolated")
        worker = LocalWorker(_support(database, drive, opened), scan_interval=0.02)
        try:
            worker.start()
            _wait_for(lambda: processed == {"isolated"})
        finally:
            assert worker.close(timeout=2)
        assert len(opened) >= 2
        assert drive_stores[0] is not opened[0]
    finally:
        driver.close()


def test_periodic_scan_recovers_after_wake_is_not_sent(tmp_path):
    driver, database = _driver(tmp_path)
    processed: set[str] = set()
    try:
        worker = LocalWorker(_support(database, _defer_for_test(processed)), scan_interval=0.02)
        try:
            worker.start()
            Event().wait(0.08)  # Let the initial wake-only scan observe an empty queue.
            _start_session(driver, "lost-wake")
            _wait_for(lambda: processed == {"lost-wake"})
        finally:
            assert worker.close(timeout=2)
    finally:
        driver.close()


def test_worker_stop_and_join_leave_no_background_thread(tmp_path):
    driver, database = _driver(tmp_path)
    try:
        worker = LocalWorker(_support(database, _defer_for_test(set())), scan_interval=0.02, name="test-session-worker")
        worker.start()
        _wait_for(lambda: worker.running)
        worker.stop()
        assert worker.join(2)
        assert not worker.running
        assert not any(thread.name == "test-session-worker" for thread in thread_enumerate())
    finally:
        driver.close()


def test_session_driver_schedules_run_handle_on_worker(tmp_path, monkeypatch):
    driver, _database = _driver(tmp_path)
    called = Event()
    try:
        driver.create("scheduled", ".")
        provider = ScriptedModelProvider.new("test", "m", [])
        handle = driver.start(
            "scheduled",
            Agent("test", "Answer.", model="m"),
            RunConfig(model_provider=provider, session_memory_enabled=False),
            "go",
            autostart=False,
        )

        def run_on_worker(*_args):
            called.set()

        monkeypatch.setattr(driver._worker, "_periodic_scan", run_on_worker)
        handle.start()
        assert called.wait(3)
        assert driver._worker.started
        assert not any(thread.name == "session-surface-driver" for thread in thread_enumerate())
    finally:
        driver.close()


def test_local_worker_declares_compatibility_support(tmp_path):
    driver, database = _driver(tmp_path)
    seen = []

    def drive(store: SessionStore, session_id: str, *, lease: Lease) -> None:
        sqlite_store = cast(SQLiteStore, store)
        seen.append(
            (
                sqlite_store.worker_level,
                sqlite_store.worker_supports.handler_versions,
                sqlite_store.worker_supports.capabilities,
            )
        )
        store.defer_drive(lease, retry_after_ms=60_000)
        assert store.release(lease)

    support = replace(
        _support(database, drive),
        level=2,
        handler_versions=("handler/v2",),
        capabilities=("env:remote",),
    )
    try:
        _start_session(driver, "support")
        worker = LocalWorker(support, scan_interval=0.02)
        try:
            worker.start()
            _wait_for(lambda: bool(seen))
        finally:
            assert worker.close(timeout=2)
        assert seen == [(2, ("handler/v2",), ("env:remote",))]
    finally:
        driver.close()
