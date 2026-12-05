"""Local child discovery wake and deleted-session observer regressions."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

import vv_agent.session.surfaces as surface_module
from vv_agent import RunConfig
from vv_agent.kernel._sql import SessionNotLive
from vv_agent.kernel._state import Attempt, ExecutionState, Operation
from vv_agent.session.bindings import MissingHostBinding
from vv_agent.session.store import Conflict, ReadPage, SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.timing import SystemClock

from .helpers import record


class _ObserverReads:
    def __init__(self, store: SessionStore, monkeypatch: pytest.MonkeyPatch) -> None:
        self.states: dict[str, ExecutionState] = {}
        self.heads: dict[str, int] = {}
        self.deleted: set[str] = set()
        self.read_errors: dict[str, Conflict] = {}
        self.runnable: set[str] = set()
        monkeypatch.setattr(store, "read_state", self.read_state)
        monkeypatch.setattr(store, "read", self.read)
        monkeypatch.setattr(store, "is_runnable", self.is_runnable)
        monkeypatch.setattr(store, "lease_status", self.lease_status)

    def read_state(self, session_id: str):
        if session_id in self.read_errors:
            raise self.read_errors[session_id]
        if session_id in self.deleted:
            raise SessionNotLive("session is fenced for deletion")
        return self.states[session_id], (), 0

    def read(self, session_id: str, *, limit: int = 1024) -> ReadPage:
        del limit
        if session_id in self.read_errors:
            raise self.read_errors[session_id]
        if session_id in self.deleted:
            raise SessionNotLive("session is fenced for deletion")
        return ReadPage(self.heads[session_id], 0, ())

    def is_runnable(self, session_id: str) -> bool:
        return session_id in self.runnable

    def lease_status(self, session_id: str) -> tuple[int, int, int]:
        return self.heads[session_id], 0, 0


def _registration() -> Any:
    return SimpleNamespace(
        agent=None,
        config=RunConfig(stream=lambda _event: None),
        resolved=None,
        handler_version="1",
    )


def _child_handle(session_id: str) -> dict[str, Any]:
    return {
        "kind": "child",
        "session_id": session_id,
        "turn_id": f"{session_id}/turn/start",
        "generation": 1,
        "background": True,
        "delivery_target": {
            "session_id": "root",
            "turn_id": "root/turn/main",
            "generation": 1,
            "operation_id": "op",
            "attempt": 1,
        },
    }


def _state(*child_sessions: str) -> ExecutionState:
    operations = {}
    for child_session in child_sessions:
        operation_id = f"op-{child_session}"
        plan = record("op_planned", oid=operation_id)
        operations[operation_id] = Operation("t", "model", {1: Attempt(plan, child_handle=_child_handle(child_session))})
    return ExecutionState(operations=operations)


@pytest.mark.parametrize("can_drive", [False, True], ids=["observer-only", "drive-capable"])
def test_join_accepts_unbound_wake_left_after_unsubscribe(monkeypatch, can_drive) -> None:
    driver = SessionDriver()
    try:
        driver.create("root", "/fixture")
        state = _state("child")
        monkeypatch.setattr(driver.store, "read_state", lambda _sid: (state, (), 0))
        worker = driver._worker
        if not can_drive:
            worker.support = replace(worker.support, drive=None, project=None, projection_consumers=())
        assert driver._can_drive_client_sessions is can_drive
        # Freeze the pending wake until join captures it after the subscription is gone.
        monkeypatch.setattr(worker, "post_observation", lambda _observe: None)
        worker.wake("root")
        driver._join_client(consumer="app_server", observed_sessions=tuple, observe=lambda _store: None, clock=SystemClock())
    finally:
        driver.close()


def test_join_propagates_lost_binding_for_local_wake(monkeypatch) -> None:
    driver = SessionDriver()
    try:
        driver.create("root", "/fixture")
        driver._runtimes["root"] = _registration()
        state = _state("child")
        monkeypatch.setattr(driver.store, "read_state", lambda _sid: (state, (), 0))
        monkeypatch.setattr(driver, "_join_session", lambda sid, _clock: driver._runtimes.pop(sid))
        worker = driver._worker
        monkeypatch.setattr(worker, "post_observation", lambda _observe: None)
        worker.wake("root")
        with pytest.raises(MissingHostBinding, match="'root' has no trusted root runtime configuration"):
            driver._join_client(consumer="app_server", observed_sessions=tuple, observe=lambda _store: None, clock=SystemClock())
    finally:
        driver.close()


def test_observer_wakes_known_child_only_for_new_head_or_first_discovery(monkeypatch) -> None:
    driver = SessionDriver()
    store = driver.store
    reads = _ObserverReads(store, monkeypatch)
    root = _registration()
    wakes: list[str] = []
    try:
        driver._runtimes["root"] = _registration()
        reads.states["root"] = _state("child-one")
        reads.heads["child-one"] = 4
        monkeypatch.setattr(driver, "_runtime_lineage", lambda _store, _sid: (root, ()))
        monkeypatch.setattr(driver, "_registration_for_cursor", lambda _sid, store=None: None)
        monkeypatch.setattr(driver._worker, "wake", wakes.append)

        driver._observe_registered_handles(store)
        assert wakes == ["child-one"]
        assert driver._observer_cursors["child-one"] == 4

        driver._observe_registered_handles(store)
        assert wakes == ["child-one"]

        reads.runnable.add("child-one")
        for _ in range(3):
            driver._observe_registered_handles(store)
        assert wakes == ["child-one"], "Unchanged runnable child discovery must not wake another scan."

        reads.heads["child-one"] = 5
        driver._observe_registered_handles(store)
        assert wakes == ["child-one", "child-one"]

        driver._observer_cursors["child-one"] = 5  # projection drained the new prefix
        reads.states["root"] = _state("child-one", "child-two")
        reads.heads["child-two"] = 2
        driver._observe_registered_handles(store)
        assert wakes == ["child-one", "child-one", "child-two"]
    finally:
        driver.close()


def test_join_quiesces_when_unchanged_child_is_runnable_but_unclaimable(monkeypatch) -> None:
    driver = SessionDriver()
    store, worker = driver.store, driver._worker
    reads = _ObserverReads(store, monkeypatch)
    root = _registration()
    joined: list[str] = []
    passes = 0
    try:
        driver._runtimes["root"] = root
        driver._observer_cursors["child"] = reads.heads["child"] = 4
        reads.states.update(root=_state("child"), child=_state())
        reads.runnable.add("child")
        monkeypatch.setattr(driver, "_runtime_lineage", lambda _store, _sid: (root, ()))
        monkeypatch.setattr(driver, "_registration_for_cursor", lambda _sid, store=None: None)
        monkeypatch.setattr(driver, "_join_session", lambda sid, _clock: joined.append(sid))
        due = SimpleNamespace(state=surface_module._JoinDriveState.DUE)
        monkeypatch.setattr(driver, "_join_drive_plan", lambda _sid: due)
        monkeypatch.setattr(worker, "_periodic_scan", driver._observe_registered_handles)

        def post_observation(_observe):
            nonlocal passes
            passes += 1
            assert passes <= 3, "Unclaimable child discovery must not keep join busy."
            worker._scan_pass(store)

        monkeypatch.setattr(worker, "post_observation", post_observation)
        driver._join_client(
            consumer="app_server", observed_sessions=lambda: ("root",), observe=lambda _store: None, clock=SystemClock()
        )
        assert joined == ["root", "child"]
        assert passes == 3 and not worker.active_wake_sessions
    finally:
        driver.close()


@pytest.mark.parametrize(
    "deletion_error",
    [
        SessionNotLive("session is fenced for deletion"),
        Conflict("session or cursor not found"),
    ],
)
def test_deleted_child_is_pruned_without_stopping_live_child_observation(monkeypatch, deletion_error) -> None:
    driver = SessionDriver()
    store = driver.store
    reads = _ObserverReads(store, monkeypatch)
    root = _registration()
    observed: list[str] = []
    try:
        driver._runtimes.update(
            {
                "root": _registration(),
                "other-root": _registration(),
                "deleted-child": _registration(),
            }
        )
        reads.states["root"] = _state("deleted-child", "live-child")
        reads.states["other-root"] = _state()
        reads.states["live-child"] = _state()
        reads.heads["live-child"] = 3
        reads.read_errors["deleted-child"] = deletion_error
        driver._observer_cursors.update({"deleted-child": 2, "live-child": 2})
        surface_module._DRIVERS[(driver.tenant_id, "deleted-child")] = driver
        surface_module._DRIVERS[(driver.tenant_id, "live-child")] = driver

        def registration(session_id: str, store=None):
            del store
            if session_id != "live-child":
                return None
            return _registration()

        monkeypatch.setattr(driver, "_runtime_lineage", lambda _store, _sid: (root, ()))
        monkeypatch.setattr(driver, "_registration_for_cursor", registration)
        monkeypatch.setattr(driver, "_deliver_projected_events", lambda _store, sid, _runtime: observed.append(sid))
        monkeypatch.setattr(driver._worker, "wake", lambda _sid: None)

        driver._observe_registered_handles(store)

        assert observed == ["live-child"]
        assert "deleted-child" not in driver._runtimes
        assert "deleted-child" not in driver._observer_cursors
        assert (driver.tenant_id, "deleted-child") not in surface_module._DRIVERS
        assert {"root", "other-root"} <= set(driver._runtimes)
        assert driver._observer_cursors["live-child"] == 2
        assert surface_module._DRIVERS[(driver.tenant_id, "live-child")] is driver
    finally:
        driver.close()


def test_observer_propagates_non_deletion_conflicts(monkeypatch) -> None:
    driver = SessionDriver()
    store = driver.store
    reads = _ObserverReads(store, monkeypatch)
    root = _registration()
    try:
        driver._runtimes["root"] = _registration()
        reads.states["root"] = _state("broken-child")
        reads.heads["broken-child"] = 1
        driver._observer_cursors["broken-child"] = 1
        surface_module._DRIVERS[(driver.tenant_id, "broken-child")] = driver
        monkeypatch.setattr(driver, "_runtime_lineage", lambda _store, _sid: (root, ()))
        monkeypatch.setattr(driver, "_registration_for_cursor", lambda _sid, store=None: None)
        monkeypatch.setattr(
            store,
            "read",
            lambda session_id, **_kwargs: (_ for _ in ()).throw(Conflict("database invariant failed")),
        )

        with pytest.raises(Conflict, match="database invariant failed"):
            driver._observe_registered_handles(store)
        assert "root" in driver._runtimes
        assert driver._observer_cursors["broken-child"] == 1
        assert surface_module._DRIVERS[(driver.tenant_id, "broken-child")] is driver
    finally:
        driver.close()
