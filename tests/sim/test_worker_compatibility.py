"""SQL worker compatibility, preclaimed core drive and tenant-page acceptance."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from logging import WARNING
from pathlib import Path

import pytest

from scripts.s1_fixture_values import create_fixture_session, push_fixture_input
from vv_agent.kernel._child_store import ChildSession
from vv_agent.kernel._records import InboxItem
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.session.worker import LocalWorker, UnmatchedWorkObserver, WorkerSupport, WorkerSupports

from .scenarios import _create_level_two_work, run_scenario
from .world import SimWorld


def _assert_worker_compatibility_evidence(world, summary):
    assert summary["scenario"] == "worker_compatibility"
    assert summary["pending"] == {}
    assert "I11" in summary["covered"]
    assert summary["calls"] and all(call[3] == "model" for call in summary["calls"])
    assert [event["unmatched_work_observation"] for event in summary["events"] if "unmatched_work_observation" in event] == [
        {"samples": [(1, 0), (1, 1), (1, 2), (1, 3)], "warnings": [(1, 2)]}
    ]

    incompatible = {"level-1", "handler-other", "capability-missing", "tool-schema-other", "tool-metadata-other", "model-other"}
    claims = {item["owner"]: item for item in summary["worker_claims"] if item.get("owner") in incompatible}
    assert set(claims) == incompatible
    for claim in claims.values():
        assert claim["matched"] is False
        assert claim["lease_epoch_after"] == claim["lease_epoch_before"]
        assert claim["decrypts_before"] == claim["decrypts_after"]

    extra = next(item for item in summary["worker_claims"] if item.get("owner") == "extra-capability")
    exact = next(item for item in summary["worker_claims"] if item.get("owner") == "compatible")
    assert extra["matched"] is True and exact["matched"] is True
    assert any(event.get("preclaimed_core_drive") == "worker-compatible" for event in summary["events"])
    root = next(item for item in summary["worker_claims"] if item.get("owner") == "root")
    assert root["same_session_id"] is True and root["paged"] is True and root["tenant_fenced"] is True
    assert root["tenant_ids"] == ["tenant-a", "tenant-b"]
    assert any(item.get("owner") == "cache-tamper" and item.get("cache_rejected") for item in summary["worker_claims"])

    store = world.connection("worker/assertions")
    store.configure_reader(level=2)
    target = store.read("worker-compatible")
    assert target.records[0].record.feature_level == 2
    assert target.records[0].record._payload["bootstrap"]["level"] == 2
    assert store.read_input("worker-compatible", "start").consumed_seq is not None
    target_terminal = [row.record for row in target.records if row.record.kind == "turn_ended"]
    assert len(target_terminal) == 1 and target_terminal[0].payload["status"] == "completed"
    pending = store.read_input("worker-unmatched", "start")
    assert pending is not None and pending.consumed_seq is None
    unmatched = store.read("worker-unmatched")
    assert not any(row.record.kind in {"turn_started", "turn_ended"} for row in unmatched.records)
    assert "worker-unmatched" in {work.session_id for work in store.list_runnable()}
    for tenant_id in ("tenant-a", "tenant-b"):
        scoped = store.for_tenant(tenant_id)
        shared = scoped.read("worker-shared")
        assert shared.records[0].record.feature_level == 2
        assert scoped.read_input("worker-shared", "start").consumed_seq is None


@pytest.mark.parametrize(("seed", "signed"), [(17, False), (43, True)])
def test_worker_compatibility_real_sql_claims(tmp_path, seed, signed):
    with SimWorld(tmp_path / f"worker-compatibility-{seed}.sqlite", seed=seed, signed=signed) as world:
        summary = run_scenario(world, "worker_compatibility")
        world.check(every_prefix=True)
        _assert_worker_compatibility_evidence(world, summary)
        if signed:
            assert "I9" in summary["covered"]


def test_worker_compatibility_replay_is_fixed_by_seed(tmp_path):
    with SimWorld(tmp_path / "worker-compatibility-original.sqlite", seed=17) as world:
        original = run_scenario(world, "worker_compatibility")
    with SimWorld(
        tmp_path / "worker-compatibility-replay.sqlite",
        seed=999,
        replay=original["decisions"],
    ) as world:
        replayed = run_scenario(world, "worker_compatibility")
        assert world.choices.used == set(world.choices.overrides)
    assert original["events"] == replayed["events"]
    assert original["calls"] == replayed["calls"]
    assert original["worker_claims"] == replayed["worker_claims"]


def test_worker_compatibility_reports_only_aged_unmatched_work(sim_database, caplog):
    with SimWorld(sim_database, seed=17) as world:
        store = world.connection("host")
        store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        sid = "private-unmatched-session"
        requirements = SessionRequirements.normalized(level=2, handler_version="handler", capabilities=("private:route",))
        _create_level_two_work(world, store, sid, requirements)
        _create_level_two_work(world, store.for_tenant("other-tenant"), sid, requirements)
        create_fixture_session(store, "future", consumers=(), feature_level=2, bootstrap=requirements)
        push_fixture_input(
            store,
            "future",
            InboxItem(
                "start",
                "user",
                {"content": "future"},
                available_ms=store._now() + 600_000,
                feature_level=2,
                requirements=requirements,
            ),
        )
        split_support = (
            WorkerSupports(max_level=2, handler_versions=("handler",)),
            WorkerSupports(handler_versions=("handler",), capabilities=("private:route",)),
        )
        compatible = WorkerSupports(max_level=2, handler_versions=("handler",), capabilities=("private:route",))
        now = 0
        generation = 1
        profiles = None
        samples = []
        observer = UnmatchedWorkObserver(
            lambda: (generation, profiles) if profiles is not None else None,
            lambda count, age: samples.append((count, age)),
            interval_seconds=1,
            alert_after_seconds=10,
            monotonic=lambda: now,
        )

        def unexpected_drive(*args, **kwargs):
            pytest.fail("a locally incompatible worker claimed the session")

        worker = LocalWorker(WorkerSupport(open_store=lambda: nullcontext(store), drive=unexpected_drive, observe=observer))

        def sample(seconds, expected):
            nonlocal now
            now += seconds
            worker._scan()
            assert samples[-1] == expected

        def warnings():
            return [
                record.message
                for record in caplog.records
                if record.name == "vv_agent.session.worker" and record.levelno == WARNING
            ]

        initial_lease = store.lease_status(sid)
        initial_decrypts = world.content_cipher.decrypts
        sample(0, (None, None))
        profiles = (*split_support, compatible)
        sample(1, (0, 0))
        if not isinstance(sim_database, Path):
            locker = world.connection("worker/locked")
            with locker.atomic():
                locker._rows(
                    "SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s FOR UPDATE", (store.tenant_id, sid)
                )
                sample(20, (0, 0))
        profiles = split_support
        sample(1, (1, 0))
        sample(0, (1, 0))
        assert samples.count((1, 0)) == 1
        sample(9, (1, 9))
        assert warnings() == []
        sample(1, (1, 10))
        assert len(warnings()) == 1
        sample(1, (1, 11))
        assert len(warnings()) == 1
        assert all(sid not in warning and "private:route" not in warning for warning in warnings())
        assert store.lease_status(sid) == initial_lease
        assert world.content_cipher.decrypts == initial_decrypts

        takeover = world.connection("worker/takeover")
        takeover.configure_worker(level=2, handler_versions=("handler",), capabilities=("private:route",))
        (claim,) = takeover.claim_runnable(owner="compatible", ttl_ms=30_000)
        assert claim.work.session_id == sid and claim.lease is not None
        sample(1, (0, 0))
        takeover.defer_drive(claim.lease, retry_after_ms=30_000)
        assert takeover.release(claim.lease)
        sample(20, (0, 0))
        store._rows("UPDATE sk_session SET drive_retry_at_ms=0 WHERE tenant_id=%s AND session_id=%s", (store.tenant_id, sid))
        sample(1, (1, 0))
        profiles = None
        sample(1, (None, None))
        profiles = split_support
        sample(20, (1, 0))
        generation += 1
        sample(9, (1, 0))
        assert store.read_input(sid, "start").consumed_seq is None
        assert len(warnings()) == 1


def test_named_worker_observation_requires_signed_child_scope(sim_database, caplog):
    with SimWorld(sim_database, seed=43, signed=True) as world:
        host = world.connection("host")
        host._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        world.create()
        child_id = "private-observed-child"
        requirements = SessionRequirements.normalized(level=2, handler_version="private:child-route", capabilities=())

        def admit(_plan):
            spec = replace(world.child_spec("s", child_id), feature_level=2, bootstrap=requirements)
            return ChildSession(spec, "child work")

        world.drive(children={"effect": admit})
        store = world.connection("observer")
        assert [work.session_id for work in store.list_runnable() if work.kind == "drive"] == [child_id]
        before = {sid: (store._head(sid), store.lease_status(sid)) for sid in ("s", child_id)}
        decrypts = world.content_cipher.decrypts
        root_profiles = (WorkerSupports(max_level=2, handler_versions=("private:child-route",)),)
        child_profiles = (WorkerSupports(),)
        scope = child_profiles
        now = 0
        samples = []
        observer = UnmatchedWorkObserver(
            lambda: (1, scope),
            lambda count, age: samples.append((count, age)),
            interval_seconds=1,
            alert_after_seconds=10,
            monotonic=lambda: now,
        )

        def sample(at, profiles, expected, *, scoped_store=store):
            nonlocal now, scope
            now, scope = at, profiles
            LocalWorker(WorkerSupport(open_store=lambda: nullcontext(scoped_store), observe=observer))._scan()
            assert samples[-1] == expected

        sample(0, child_profiles, (1, 0))
        sample(1, {"s": root_profiles}, (0, 0))
        named = {"s": root_profiles, child_id: child_profiles}
        sample(2, named, (1, 0))
        sample(12, named, (1, 10))
        sample(13, {child_id: child_profiles}, (None, None))
        sample(14, named, (None, None), scoped_store=store.for_tenant("other-tenant"))
        unsigned = world.connection("unsigned-observer")
        unsigned.configure_input_admission(allow_unsigned=True)
        sample(15, named, (None, None), scoped_store=unsigned)
        head = before["s"][0][0]
        store._rows(
            "UPDATE sk_checkpoint SET signature=%s WHERE tenant_id=%s AND session_id=%s AND seq=%s",
            (b"invalid-signature", store.tenant_id, "s", head),
        )
        sample(16, named, (None, None))

        warnings = [record.message for record in caplog.records if record.name == "vv_agent.session.worker"]
        assert warnings == ["Runnable session work has no compatible declared worker (1 unmatched, oldest 10.0s)"]
        assert {sid: (store._head(sid), store.lease_status(sid)) for sid in before} == before
        assert world.content_cipher.decrypts == decrypts
