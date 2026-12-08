import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from vv_agent.kernel._postgres import PostgresStore as CorePostgresStore
from vv_agent.kernel._postgres import RuntimeBinding
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel, _RoutingCache
from vv_agent.kernel._store import WorkerSupports
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.records import SessionSpec

from .helpers import content_ref, item, principal, record


def create(
    store,
    session_id: str,
    *,
    consumers: tuple[str, ...] = (),
    bootstrap: SessionRequirements | None = None,
) -> None:
    spec = SessionSpec(
        session_id,
        principal(),
        content_ref("workspace"),
        attributes=content_ref(f"attributes/{session_id}"),
        feature_level=2 if bootstrap is not None else 1,
        bootstrap=bootstrap,
    )
    with store.atomic() as tx:
        tx.create(spec, consumers=consumers)


def append_turn(store, session_id: str, *, level: int, handler_version: str, capabilities: tuple[str, ...]) -> None:
    lease = store.acquire(session_id, owner=f"upgrade/{session_id}", ttl_ms=10_000)
    assert lease is not None
    requirements = {
        "level": level,
        "handler_version": handler_version,
        "capabilities": list(capabilities),
    }
    turn = record(
        "turn_started",
        sid=session_id,
        handler_version=handler_version,
        requirements=requirements,
    )
    with store.atomic() as tx:
        tx.append(
            session_id,
            lease=lease,
            expected_seq=store.read(session_id).head_seq,
            commit_id=f"turn/{session_id}",
            records=(turn,),
        )
    assert store.release(lease)


def required_session(
    store,
    session_id: str,
    *,
    level: int,
    handler_version: str,
    capabilities: tuple[str, ...],
) -> None:
    store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (max(2, level),))
    requirements = SessionRequirements.normalized(
        level=level,
        handler_version=handler_version,
        capabilities=capabilities,
    )
    store.configure_worker(
        level=max(2, level),
        handler_versions=(handler_version,),
        capabilities=capabilities,
    )
    create(store, session_id, consumers=("host",), bootstrap=requirements)
    append_turn(
        store,
        session_id,
        level=level,
        handler_version=handler_version,
        capabilities=capabilities,
    )


def configure(store, *, level: int, handler_version: str, capabilities: tuple[str, ...] = ()) -> None:
    store.configure_worker(
        level=level,
        handler_versions=(handler_version,),
        capabilities=capabilities,
    )


def assert_skipped_but_claimable(store, session_id: str, *, visible: bool = True) -> None:
    assert store.acquire(session_id, owner="incompatible", ttl_ms=10_000) is None
    assert (session_id in {work.session_id for work in store.list_runnable()}) is visible
    assert session_id not in {
        work.work.session_id for work in store.claim_runnable(owner="incompatible", ttl_ms=10_000) if work.lease is not None
    }
    assert store._one(
        "SELECT deletion_state,lease_epoch,lease_owner,lease_until_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s",
        (store.tenant_id, session_id),
    ) == ("live", 1, None, None)


def test_worker_support_serialization_is_stable() -> None:
    supports = WorkerSupports(
        max_level=3,
        handler_versions=("handler/v2", "handler/v1", "handler/v1"),
        capabilities=("toolset:b", "env:remote", "toolset:b"),
    )

    assert supports.to_dict() == {
        "storage_major": "S1",
        "max_level": 3,
        "handler_versions": ["handler/v1", "handler/v2"],
        "capabilities": ["env:remote", "toolset:b"],
    }
    assert json.dumps(supports.to_dict(), sort_keys=True) == (
        '{"capabilities": ["env:remote", "toolset:b"], "handler_versions": '
        '["handler/v1", "handler/v2"], "max_level": 3, "storage_major": "S1"}'
    )


def test_old_worker_skips_higher_level_and_upgraded_worker_claims(store) -> None:
    required_session(store, "high", level=2, handler_version="1", capabilities=())
    configure(store, level=1, handler_version="1")

    assert_skipped_but_claimable(store, "high")

    configure(store, level=2, handler_version="1")
    lease = store.acquire("high", owner="upgraded", ttl_ms=10_000)
    assert lease is not None
    store.release(lease)


def test_handler_version_mismatch_skips_session(store) -> None:
    required_session(store, "handler", level=1, handler_version="2", capabilities=())
    configure(store, level=2, handler_version="1")

    assert_skipped_but_claimable(store, "handler")

    configure(store, level=2, handler_version="2")
    lease = store.acquire("handler", owner="matching", ttl_ms=10_000)
    assert lease is not None
    store.release(lease)


def test_missing_required_capability_skips_session(store) -> None:
    required_session(
        store,
        "capability",
        level=1,
        handler_version="1",
        capabilities=("env:remote", "toolset:digest"),
    )
    configure(store, level=2, handler_version="1", capabilities=("env:remote",))

    assert_skipped_but_claimable(store, "capability")

    configure(store, level=2, handler_version="1", capabilities=("env:remote", "toolset:digest"))
    lease = store.acquire("capability", owner="matching", ttl_ms=10_000)
    assert lease is not None
    store.release(lease)


def test_fully_matching_worker_claims_and_scans_session(store) -> None:
    required_session(
        store,
        "match",
        level=2,
        handler_version="handler/v2",
        capabilities=("env:remote", "toolset:digest"),
    )
    configure(
        store,
        level=2,
        handler_version="handler/v2",
        capabilities=("env:remote", "toolset:digest"),
    )

    assert "match" in {work.session_id for work in store.list_runnable()}
    lease = store.acquire("match", owner="matching", ttl_ms=10_000)
    assert lease is not None
    store.release(lease)


def test_level_six_worker_compatibility_skips_level_five_and_claims_at_six(store) -> None:
    store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (6,))
    spec = SessionSpec(
        "level-six",
        principal(),
        content_ref("workspace-level-six"),
        attributes=content_ref("attributes-level-six"),
        feature_level=6,
        bootstrap=SessionRequirements(2, "level6-handler", ("cap:level6",)),
    )
    store.configure_worker(level=5, handler_versions=("level6-handler",), capabilities=("cap:level6",))
    with pytest.raises(UnsupportedFeatureLevel, match="level-6 worker"), store.atomic() as tx:
        tx.create(spec, consumers=("host",))

    store.configure_worker(level=6, handler_versions=("level6-handler",), capabilities=("cap:level6",))
    with store.atomic() as tx:
        tx.create(spec, consumers=("host",))
    level, handler, capabilities = store._one(
        "SELECT level,handler_version,required_capabilities FROM sk_session "
        "WHERE tenant_id=%s AND session_id=%s",
        (store.tenant_id, "level-six"),
    )
    assert level == 6
    assert handler == "level6-handler"
    assert json.loads(capabilities) == ["cap:level6"]
    for write_level in (5, 4):
        store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (write_level,))
        assert "level-six" not in {work.session_id for work in store.list_runnable(work_kinds=("drive",))}
        assert store.acquire("level-six", owner="blocked", ttl_ms=10_000) is None
        assert store.next_drive_delay_ms("level-six") is None
    store._rows("UPDATE sk_settings SET write_level=%s WHERE singleton=1", (6,))
    lease = store.acquire("level-six", owner="level-six-worker", ttl_ms=10_000)
    assert lease is not None
    assert store.release(lease)


def test_unmatched_workers_leave_session_for_upgraded_worker(store) -> None:
    required_session(
        store,
        "later",
        level=2,
        handler_version="handler/v2",
        capabilities=("env:remote", "toolset:digest"),
    )

    configure(store, level=1, handler_version="handler/v2", capabilities=("env:remote", "toolset:digest"))
    assert_skipped_but_claimable(store, "later")
    configure(store, level=2, handler_version="handler/v1", capabilities=("env:remote", "toolset:digest"))
    assert_skipped_but_claimable(store, "later")
    configure(store, level=2, handler_version="handler/v2", capabilities=("env:remote",))
    assert_skipped_but_claimable(store, "later")

    configure(
        store,
        level=2,
        handler_version="handler/v2",
        capabilities=("env:remote", "toolset:digest"),
    )
    lease = store.acquire("later", owner="upgraded", ttl_ms=10_000)
    assert lease is not None
    store.release(lease)


@pytest.mark.parametrize(
    "binding",
    [
        RuntimeBinding("worker"),
        RuntimeBinding("tenant", "tenant-a"),
        RuntimeBinding("shared-gateway"),
    ],
)
def test_runnable_candidates_are_unlocked_and_shared_claim_requires_worker(binding: RuntimeBinding) -> None:
    store = object.__new__(CorePostgresStore)
    store._runtime_binding = binding
    store._root_store = None
    store._all_tenants = False
    store._worker_supports = WorkerSupports()
    store._reader_level = 2
    store._input_admission_configured = True
    store._input_admission_allow_unsigned = True
    store._tenant_id = "default"
    queries: list[str] = []
    store._rows = lambda query, params=(): queries.append(query) or []  # type: ignore[method-assign]

    assert (
        store._runnable_work(
            limit=1,
            after=None,
            apply_worker_filter=True,
            work_kinds=None,
            projection_consumers=None,
        )
        == ()
    )
    assert len(queries) == 1
    assert "FOR NO KEY UPDATE" not in queries[0]
    assert "FOR UPDATE" not in queries[0]
    assert store.lock_clause == " FOR NO KEY UPDATE"
    if binding.mode != "worker":
        with pytest.raises(PermissionError, match="worker binding"):
            store.claim_runnable(owner="forbidden", ttl_ms=10_000)
        assert len(queries) == 1


@pytest.mark.parametrize(
    ("floor", "route_level", "accepted"),
    [(1, 1, True), (5, 4, False)],
    ids=["legacy-lease", "strict-rejects-counting"],
)
def test_claim_drive_locks_only_the_selected_session(floor: int, route_level: int, accepted: bool) -> None:
    store = object.__new__(CorePostgresStore)
    store._runtime_binding = RuntimeBinding("worker")
    store._root_store = None
    store._all_tenants = False
    store._worker_supports = WorkerSupports(max_level=floor)
    store._reader_level = max(2, floor)
    store._tenant_id = "default"
    queries: list[tuple[str, tuple[object, ...]]] = []

    def rows(query: str, params=()):
        queries.append((query, params))
        return (
            [(0, 0, 0, None, None, 0, floor, "live", "1", b"[]", None, 1_000)]
            if query.lstrip().startswith("WITH")
            else [("selected",)]
        )

    store._rows = rows  # type: ignore[method-assign]
    store._write_ceiling = lambda: 5  # type: ignore[method-assign]
    route = _RoutingCache(SessionRequirements(floor, "1", ()), active_turn_id=None, route_level=route_level)
    store._require_routing_cache = lambda *_args, **_kwargs: route  # type: ignore[method-assign]
    lease = store._claim_drive("selected", owner="worker", ttl_ms=10_000)

    locking_query, locking_params = queries[0]
    assert locking_query.count(" FOR NO KEY UPDATE OF s SKIP LOCKED") == 1
    assert "session_id=%s" in locking_query
    assert locking_params[:2] == ("default", "selected")
    if accepted:
        assert lease is not None and (lease.session_id, lease.owner, lease.epoch, lease.expires_at_ms) == (
            "selected",
            "worker",
            1,
            11_000,
        )
        assert len(queries) == 2
        assert queries[1][0].startswith("UPDATE sk_session")
        assert queries[1][1] == (1, "worker", 11_000, "default", "selected", 0)
    else:
        assert lease is None and len(queries) == 1


@pytest.mark.postgres
def test_postgres_worker_claim_skips_locked_session(store, database: str) -> None:
    create(store, "a-locked")
    create(store, "b-available")
    with store.atomic() as tx:
        tx.push("a-locked", item("locked-input"))
        tx.push("b-available", item("available-input"))

    with store._transaction():
        store._rows(
            "SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id='a-locked' FOR UPDATE",
            (store.tenant_id,),
        )
        with PostgresStore.standalone(database) as scanner:
            scanner._runtime_binding = RuntimeBinding("worker")
            scanner.configure_input_admission(allow_unsigned=True)
            scanner.configure_worker(level=1, handler_versions=("1",), capabilities=())
            claimed = scanner.claim_runnable(owner="scanner", ttl_ms=10_000, limit=1)

    assert [(entry.work.kind, entry.work.session_id) for entry in claimed if entry.work.kind == "drive"] == [
        ("drive", "b-available")
    ]
    assert claimed[0].lease is not None
    with PostgresStore.standalone(database) as releaser:
        releaser._runtime_binding = RuntimeBinding("worker")
        releaser.configure_input_admission(allow_unsigned=True)
        assert releaser.release(claimed[0].lease)


@pytest.mark.postgres
def test_parallel_postgres_workers_never_hold_the_same_lease(store, database: str) -> None:
    create(store, "shared")
    barrier = Barrier(2)

    def claim(owner: str) -> str | None:
        with PostgresStore.standalone(database) as worker:
            worker.configure_input_admission(allow_unsigned=True)
            worker.configure_worker(level=1, handler_versions=("1",), capabilities=())
            barrier.wait(timeout=10)
            lease = worker.acquire("shared", owner=owner, ttl_ms=10_000)
            return None if lease is None else lease.owner

    with ThreadPoolExecutor(max_workers=2) as executor:
        owners = list(executor.map(claim, ("worker-a", "worker-b")))

    assert sum(owner is not None for owner in owners) == 1
    owner = next(owner for owner in owners if owner is not None)
    assert store._one(
        "SELECT lease_epoch,lease_owner FROM sk_session WHERE tenant_id=%s AND session_id=%s",
        (store.tenant_id, "shared"),
    ) == (1, owner)


def test_thin_reader_can_read_session_state_without_execution_supports(store) -> None:
    required_session(store, "read-blocked", level=1, handler_version="handler/v2", capabilities=("env:remote",))
    configure(store, level=1, handler_version="handler/v1", capabilities=())
    store.configure_reader(level=2)

    assert store.read_state("read-blocked")[0].session_id == "read-blocked"
    assert store.peek_inbox("read-blocked") == ()
    assert store.acquire("read-blocked", owner="incompatible", ttl_ms=10_000) is None
