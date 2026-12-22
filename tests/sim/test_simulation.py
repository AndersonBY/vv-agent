"""Bounded real-driver recovery, reproducibility and replay oracles."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from concurrent.futures import Executor, Future, wait
from pathlib import Path
from textwrap import dedent
from time import monotonic_ns
from unittest.mock import Mock

import pytest
from support.colab_timing import COLAB_041_TIMING, COLAB_042_TIMING, COLAB_TIMING_PROFILES, require_colab_runtime
from support.performance import performance_report, record_performance

from vv_agent.kernel._boundary_hydration import hydrate_session_records
from vv_agent.kernel._content import ContentRef

from .report import DEFAULT_WORKERS, MAX_WORKERS, run_campaign, seed_results, versions
from .scenarios import (
    POSTGRES_FUTURE_DELAYS_MS,
    POSTGRES_FUTURE_WAIT_LIMIT_SECONDS,
    SCENARIOS,
    run_scenario,
)
from .world import SimWorld

SMOKE_INVARIANTS = tuple(f"I{i}" for i in range(1, 12))
COLAB_041_CAMPAIGN_LIMIT_SECONDS = 510


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_real_driver_recovery(sim_database, scenario):
    with SimWorld(sim_database, seed=17) as world:
        result = run_scenario(world, scenario)
        assert result["calls"]
        world.check(quiescent=scenario != "worker_compatibility", every_prefix=True)
        if scenario == "unknown_idempotent":
            state, rows, _ = world.read_state("s")
            operation = next(op for op in state.operations.values() if op.kind == "tool")
            raw_retry = next(
                row.record
                for row in rows
                if row.record.kind == "op_planned"
                and row.record.operation_id == operation.attempts[1].plan.operation_id
                and row.record.attempt == 2
            )
            assert ContentRef.from_dict(raw_retry._payload["request"]).content_id
            assert ContentRef.from_dict(raw_retry._payload["budget_admission"]).content_id
            assert operation.attempts[2].plan.payload["request"]["id"] == "job"
            assert raw_retry._payload["idempotency_key"] == operation.attempts[1].plan.payload["idempotency_key"]


def test_postgres_observer_keeps_its_own_statement_timeout(sim_database):
    if not isinstance(sim_database, str):
        pytest.skip("PostgreSQL uses a separate timeout for observer proof reads")
    settings = "SELECT current_setting('statement_timeout'),current_setting('lock_timeout')"
    with SimWorld(sim_database, seed=17) as world:
        world.create()
        observer = world.connection("observer")
        worker = world.connection("worker/timeout-check")
        assert observer._one(settings) == ("1s", "10ms")
        assert worker._one(settings) == ("100ms", "10ms")

        lease = worker.acquire("s", owner="timeout-check", ttl_ms=15_000)
        assert lease is not None
        with worker._bound_append(lease):
            assert worker._one(settings) != ("100ms", "10ms")
            assert observer._one(settings) == ("1s", "10ms")
            world.check_ledger("s")
        assert "I9" in world.covered
        assert worker._one(settings) == ("100ms", "10ms")


def test_future_input_postgres_wait_uses_bounded_budget(sim_database):
    if not isinstance(sim_database, str):
        pytest.skip("PostgreSQL keeps the production wall clock")
    with SimWorld(sim_database, seed=17) as world:
        summary = run_scenario(world, "future_input")
    wait = next(event["future_input_wait"] for event in summary["events"] if "future_input_wait" in event)
    assert wait["delay_ms"] in POSTGRES_FUTURE_DELAYS_MS
    assert 0 <= wait["elapsed_ms"] <= wait["budget_ms"] == round(POSTGRES_FUTURE_WAIT_LIMIT_SECONDS * 1000)


def test_worker_compatibility_releases_one_shot_probe_connections(sim_database):
    retained = {
        "compatible/heartbeat",
        "host",
        "observer",
        "worker/cache-mutator",
        "worker/cache-tamper",
        "worker/creator",
        "worker/exact",
        "worker/root",
    }
    with SimWorld(sim_database, seed=17) as world:
        original_connection = world.connection
        peak = len(world.connections)

        def observe_connection(participant):
            nonlocal peak
            store = original_connection(participant)
            peak = max(peak, len(world.connections))
            return store

        world.connection = observe_connection
        run_scenario(world, "worker_compatibility")
        assert peak <= len(retained)
        assert set(world.connections) == retained


@pytest.mark.parametrize("scenario", ["accepted", "unknown_idempotent", "late_result"])
def test_sim_driver_receipts_restore_published_raw_records(sim_database, scenario):
    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, scenario)
        world.check(quiescent=True, every_prefix=True)
        _, rows, _ = world.read_state("s")
        stored = {row.record.record_id: row for row in rows}
        completed = [row.record for row in rows if row.record.kind == "op_completed"]
        assert completed
        assert all(ContentRef.from_dict(record._payload["result"]).content_id for record in completed)

        drivers = {id(driver): driver for runtime in world.runtimes.values() if (driver := runtime._active_driver) is not None}
        assert any(len(driver.records) == len(rows) for driver in drivers.values())
        for driver in drivers.values():
            for held in driver.records:
                persisted = stored[held.record.record_id]
                assert held == persisted
                assert held.record.encode() == persisted.record.encode()
                assert held.record.digest == persisted.record.digest


def test_seed_replay(tmp_path):
    with SimWorld(tmp_path / "first.sqlite", seed=17) as first:
        original = run_scenario(first, "tools")
    with SimWorld(tmp_path / "replay.sqlite", seed=999, replay=original["decisions"]) as second:
        replayed = run_scenario(second, "tools")
        assert second.choices.used == set(second.choices.overrides)
    assert original["events"] == replayed["events"]
    assert original["calls"] == replayed["calls"]


def _run_simulation_smoke(monkeypatch):
    timing = os.environ.get("VV_AGENT_SIM_TIMING", "enforce")
    assert timing in {"enforce", "report", *COLAB_TIMING_PROFILES}, f"invalid simulation timing mode: {timing!r}"
    count = int(os.environ.get("VV_AGENT_SIM_SEEDS", "1000"))
    assert count > 0, "simulation smoke requires a positive seed count"
    colab_timing = timing in COLAB_TIMING_PROFILES
    fixed_workload = timing == "report" or colab_timing
    workers = int(os.environ.get("VV_AGENT_SIM_WORKERS", str(20 if fixed_workload else DEFAULT_WORKERS)))
    summary_path = None
    if timing == "report":
        assert os.environ.get("GITHUB_ACTIONS") == "true", "simulation timing report requires GitHub Actions"
        summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
        assert summary_path, "simulation timing report requires GITHUB_STEP_SUMMARY"
    elif colab_timing:
        require_colab_runtime(__file__, "simulation", timing)
    if fixed_workload:
        assert count == 1000, f"simulation timing {timing} requires exactly 1000 seeds"
        assert workers == 20, f"simulation timing {timing} requires 20 workers"
    if os.environ.get("TMPDIR") is None and Path("/dev/shm").is_dir():
        monkeypatch.setenv("TMPDIR", "/dev/shm")
        monkeypatch.setattr(tempfile, "tempdir", None)

    started_ns = monotonic_ns() if colab_timing else None
    result = run_campaign(backend="sqlite", seeds=count, workers=workers)
    elapsed_ns = None
    if started_ns is not None:
        finished_ns = monotonic_ns()
        elapsed_ns = finished_ns - started_ns
        result["smoke_timing"] = {
            "mode": timing,
            "clock": "monotonic_ns",
            "started_ns": started_ns,
            "finished_ns": finished_ns,
        }
    assert "error" not in result, f"simulation campaign failed: {result!r}"
    assert result["backend"] == "sqlite", "simulation smoke requires SQLite"
    scenarios = result["scenarios"]
    assert result["seeds"] == sum(scenarios.values()) == count, f"simulation smoke did not complete exactly {count} seeds"
    if count >= 1000:
        assert set(scenarios) == set(SCENARIOS) and all(hits > 0 for hits in scenarios.values()), (
            "incomplete simulation scenario coverage"
        )
        assert set(result["covered"]) == set(SMOKE_INVARIANTS), "simulation smoke must cover I1 through I11"
    elapsed = result["elapsed_seconds"]
    assert math.isfinite(elapsed) and elapsed > 0, "invalid simulation elapsed time"

    if fixed_workload:
        assert result["workers"] == result["environment"]["postgres_worker_plan"]["effective_workers"] == 20, (
            f"simulation timing {timing} requires 20 effective workers"
        )
    monotonic_elapsed = None
    if elapsed_ns is not None:
        assert elapsed_ns > 0, "invalid simulation monotonic interval"
        monotonic_elapsed = elapsed_ns / 1_000_000_000
    target = COLAB_041_CAMPAIGN_LIMIT_SECONDS if timing == COLAB_041_TIMING else count * 0.06
    actual = elapsed if monotonic_elapsed is None else max(elapsed, monotonic_elapsed)
    report = performance_report(
        "simulation_smoke",
        backend="sqlite",
        profile=timing,
        actual_seconds=actual,
        target_seconds=target,
        inclusive=False,
        identity=result,
        resources=result["environment"],
        workload={
            "seeds": count,
            "workers": result["workers"],
            "scenario_count": len(scenarios),
            "invariants": sorted(result["covered"]),
        },
    )
    target_rate = count * 60 / target
    actual_rate = count * 60 / actual
    report.update(
        campaign_elapsed_seconds=elapsed,
        monotonic_elapsed_seconds=monotonic_elapsed,
        throughput={"unit": "seeds/minute", "target": target_rate, "actual": actual_rate, "gap": actual_rate - target_rate},
    )
    result["performance_report"] = report
    if summary_path is not None:
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            summary.write(
                f"### Seeded SQLite simulation\n\n"
                f"- Campaign duration: {elapsed:.2f} s (target under {target:g} s, gap {elapsed - target:+.2f} s)\n"
                f"- Coverage: 1,000 seeds, {len(scenarios)} scenarios, I1 through I11\n"
                f"- Workers: 20\n\n"
            )
    return result


def test_simulation_smoke(monkeypatch, record_property):
    result = _run_simulation_smoke(monkeypatch)
    print(result)
    record_performance(result["performance_report"], record_property)


@pytest.fixture
def mocked_campaign(monkeypatch):
    for name in ("VV_AGENT_SIM_TIMING", "VV_AGENT_SIM_SEEDS", "VV_AGENT_SIM_WORKERS", "GITHUB_ACTIONS", "GITHUB_STEP_SUMMARY"):
        monkeypatch.delenv(name, raising=False)
    per_scenario, extra = divmod(1000, len(SCENARIOS))
    campaign = Mock(
        return_value={
            "backend": "sqlite",
            "elapsed_seconds": 78.25,
            "seeds": 1000,
            "scenarios": {name: per_scenario + (index < extra) for index, name in enumerate(SCENARIOS)},
            "covered": list(SMOKE_INVARIANTS),
            "workers": 20,
            "environment": {"postgres_worker_plan": {"effective_workers": 20}},
        }
    )
    monkeypatch.setattr(f"{__name__}.run_campaign", campaign)
    return campaign


@pytest.fixture
def actions_campaign_summary(monkeypatch, tmp_path, mocked_campaign):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("VV_AGENT_SIM_TIMING", "report")
    return summary


def test_simulation_smoke_report_records_slow_success(monkeypatch, mocked_campaign, actions_campaign_summary, capsys):
    actions_campaign_summary.write_text("Existing summary\n", encoding="utf-8")
    report = _run_simulation_smoke(monkeypatch)["performance_report"]
    mocked_campaign.assert_called_once_with(backend="sqlite", seeds=1000, workers=20)
    assert report["profile"] == "report" and report["policy"] == "report-only"
    assert report["actual_seconds"] == 78.25 and report["target_seconds"] == 60
    assert not report["target_met"] and report["gap_seconds"] == 18.25
    assert report["throughput"]["actual"] == 60_000 / 78.25
    record_property = Mock()
    record_performance(report, record_property)
    property_name, encoded = record_property.call_args.args
    assert property_name == "performance_report" and json.loads(encoded) == report
    assert capsys.readouterr().out.strip() == f"VV_AGENT_PERFORMANCE_REPORT {encoded}"
    text = actions_campaign_summary.read_text(encoding="utf-8")
    assert text.startswith("Existing summary\n")
    assert "78.25 s" in text
    assert f"1,000 seeds, {len(SCENARIOS)} scenarios, I1 through I11" in text
    assert f"```json\n{encoded}\n```" in text


@pytest.mark.parametrize("timing", [None, "enforce"])
def test_simulation_smoke_enforce_keeps_sixty_second_limit(monkeypatch, mocked_campaign, timing):
    if timing is not None:
        monkeypatch.setenv("VV_AGENT_SIM_TIMING", timing)
    mocked_campaign.return_value["elapsed_seconds"] = 60.0
    boundary = _run_simulation_smoke(monkeypatch)["performance_report"]
    assert boundary["target_seconds"] == 60.0 and boundary["gap_seconds"] == 0
    assert not boundary["target_met"]
    mocked_campaign.return_value["elapsed_seconds"] = 59.99
    assert _run_simulation_smoke(monkeypatch)["performance_report"]["target_met"]


def test_simulation_smoke_report_refuses_local_override(monkeypatch, mocked_campaign):
    monkeypatch.setenv("VV_AGENT_SIM_TIMING", "report")
    with pytest.raises(AssertionError, match="requires GitHub Actions"):
        _run_simulation_smoke(monkeypatch)
    mocked_campaign.assert_not_called()


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("error", "invariant violation", "invariant violation"),
        ("backend", "postgres", "requires SQLite"),
        ("environment", {"postgres_worker_plan": {"effective_workers": 4}}, "requires 20 effective workers"),
        ("seeds", 999, "did not complete exactly 1000 seeds"),
        ("covered", SMOKE_INVARIANTS[:-1], "must cover I1"),
        ("scenarios", {SCENARIOS[0]: 1000}, "scenario coverage"),
        ("scenarios", dict.fromkeys(SCENARIOS, 1), "did not complete exactly 1000 seeds"),
        ("elapsed_seconds", math.inf, "invalid simulation elapsed time"),
    ],
)
def test_simulation_smoke_report_rejects_incorrect_campaign(
    monkeypatch, mocked_campaign, actions_campaign_summary, field, value, message
):
    mocked_campaign.return_value[field] = value
    with pytest.raises(AssertionError, match=message):
        _run_simulation_smoke(monkeypatch)
    assert not actions_campaign_summary.exists()


@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("VV_AGENT_SIM_SEEDS", "100", "requires exactly 1000 seeds"),
        ("VV_AGENT_SIM_SEEDS", "1001", "requires exactly 1000 seeds"),
        ("VV_AGENT_SIM_WORKERS", "4", "requires 20 workers"),
    ],
)
def test_simulation_smoke_report_refuses_altered_workload(
    monkeypatch, mocked_campaign, actions_campaign_summary, name, value, message
):
    monkeypatch.setenv(name, value)
    with pytest.raises(AssertionError, match=message):
        _run_simulation_smoke(monkeypatch)
    mocked_campaign.assert_not_called()


def test_simulation_smoke_enforce_allows_developer_sample(monkeypatch, mocked_campaign):
    monkeypatch.setenv("VV_AGENT_SIM_TIMING", "enforce")
    monkeypatch.setenv("VV_AGENT_SIM_SEEDS", "1")
    monkeypatch.setenv("VV_AGENT_SIM_WORKERS", "1")
    mocked_campaign.return_value.update(seeds=1, workers=1, scenarios={SCENARIOS[0]: 1}, covered=["I1"])
    mocked_campaign.return_value["environment"]["postgres_worker_plan"]["effective_workers"] = 1
    report = _run_simulation_smoke(monkeypatch)["performance_report"]
    assert report["workload"] == {"seeds": 1, "workers": 1, "scenario_count": 1, "invariants": ["I1"]}
    mocked_campaign.assert_called_once_with(backend="sqlite", seeds=1, workers=1)


@pytest.mark.parametrize("count", [1000, 2000])
def test_simulation_smoke_enforce_allows_custom_full_workloads(monkeypatch, mocked_campaign, count):
    monkeypatch.setenv("VV_AGENT_SIM_SEEDS", str(count))
    monkeypatch.setenv("VV_AGENT_SIM_WORKERS", "4")
    result = mocked_campaign.return_value
    result["seeds"] = count
    result["workers"] = 4
    result["environment"]["postgres_worker_plan"]["effective_workers"] = 4
    result["scenarios"][SCENARIOS[0]] += count - 1000
    result["elapsed_seconds"] = count * 0.06
    boundary = _run_simulation_smoke(monkeypatch)["performance_report"]
    assert boundary["target_seconds"] == count * 0.06
    assert not boundary["target_met"]
    result["elapsed_seconds"] -= 0.01
    assert _run_simulation_smoke(monkeypatch)["performance_report"]["target_met"]
    assert mocked_campaign.call_count == 2
    mocked_campaign.assert_called_with(backend="sqlite", seeds=count, workers=4)


@pytest.fixture
def colab_041_runtime(monkeypatch, tmp_path, mocked_campaign):
    monkeypatch.setenv("VV_AGENT_SIM_TIMING", COLAB_041_TIMING)
    monkeypatch.setenv("COLAB_RELEASE_TAG", "fixture")
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1}, raising=False)
    monkeypatch.setattr(f"{__name__}.__file__", str(tmp_path / "tests/sim/test_simulation.py"))
    config = tmp_path / "pyproject.toml"
    config.write_text('[project]\nname = "vv-agent"\nversion = "0.41.0"\n')
    return config


def test_colab_041_timing_enforces_strict_limit(monkeypatch, colab_041_runtime, mocked_campaign):
    started_ns = 10_000
    finish_ns = started_ns + 509_999_999_999
    ticks = iter((started_ns, finish_ns, started_ns, finish_ns + 1))
    monkeypatch.setattr(f"{__name__}.monotonic_ns", lambda: next(ticks))
    assert _run_simulation_smoke(monkeypatch)["performance_report"]["target_met"]
    mocked_campaign.assert_called_once_with(backend="sqlite", seeds=1000, workers=20)
    assert mocked_campaign.return_value["smoke_timing"] == {
        "mode": COLAB_041_TIMING,
        "clock": "monotonic_ns",
        "started_ns": started_ns,
        "finished_ns": finish_ns,
    }
    boundary = _run_simulation_smoke(monkeypatch)["performance_report"]
    assert boundary["monotonic_elapsed_seconds"] == 510 and boundary["actual_seconds"] == 510
    assert boundary["campaign_elapsed_seconds"] == 78.25 and not boundary["target_met"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("github", "cannot run in GitHub Actions"),
        ("missing-marker", "requires a Colab runtime"),
        ("cpu-count", "two logical CPUs and two allowed CPUs"),
        ("affinity", "two logical CPUs and two allowed CPUs"),
        ("missing-affinity", "two logical CPUs and two allowed CPUs"),
        ("version", "requires the vv-agent 0.41.0 source"),
        ("seed-count", "requires exactly 1000 seeds"),
        ("worker-count", "requires 20 workers"),
    ],
)
def test_colab_041_timing_rejects_wrong_runtime_or_workload(monkeypatch, colab_041_runtime, mocked_campaign, change, message):
    if change == "github":
        monkeypatch.setenv("GITHUB_ACTIONS", "true")
    elif change == "missing-marker":
        monkeypatch.delenv("COLAB_RELEASE_TAG")
    elif change == "cpu-count":
        monkeypatch.setattr(os, "cpu_count", lambda: 4)
    elif change == "affinity":
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0})
    elif change == "missing-affinity":
        monkeypatch.delattr(os, "sched_getaffinity")
    elif change == "version":
        colab_041_runtime.write_text('[project]\nname = "vv-agent"\nversion = "0.40.0"\n')
    elif change == "seed-count":
        monkeypatch.setenv("VV_AGENT_SIM_SEEDS", "999")
    elif change == "worker-count":
        monkeypatch.setenv("VV_AGENT_SIM_WORKERS", "2")
    with pytest.raises(AssertionError, match=message):
        _run_simulation_smoke(monkeypatch)
    mocked_campaign.assert_not_called()


def test_colab_041_timing_requires_twenty_effective_workers(monkeypatch, colab_041_runtime, mocked_campaign):
    mocked_campaign.return_value["environment"]["postgres_worker_plan"]["effective_workers"] = 2
    with pytest.raises(AssertionError, match="requires 20 effective workers"):
        _run_simulation_smoke(monkeypatch)


@pytest.fixture
def colab_042_runtime(monkeypatch, colab_041_runtime):
    monkeypatch.setenv("VV_AGENT_SIM_TIMING", COLAB_042_TIMING)
    colab_041_runtime.write_text('[project]\nname = "vv-agent"\nversion = "0.42.0"\n')


def test_colab_042_timing_records_slow_success(monkeypatch, colab_042_runtime, mocked_campaign):
    ticks = iter((10_000, 81_000_010_000))
    monkeypatch.setattr(f"{__name__}.monotonic_ns", lambda: next(ticks))
    result = _run_simulation_smoke(monkeypatch)
    mocked_campaign.assert_called_once_with(backend="sqlite", seeds=1000, workers=20)
    assert result["smoke_timing"] == {
        "mode": COLAB_042_TIMING,
        "clock": "monotonic_ns",
        "started_ns": 10_000,
        "finished_ns": 81_000_010_000,
    }
    report = result["performance_report"]
    assert report["resources"]["runner"] == "colab"
    assert report["profile"] == COLAB_042_TIMING and report["policy"] == "report-only"
    assert report["target_seconds"] == 60.0 and report["actual_seconds"] == 81.0
    assert report["campaign_elapsed_seconds"] == 78.25 and report["monotonic_elapsed_seconds"] == 81.0
    assert report["gap_seconds"] == 21.0 and not report["target_met"]
    assert report["workload"] == {
        "seeds": 1000,
        "workers": 20,
        "scenario_count": 22,
        "invariants": sorted(SMOKE_INVARIANTS),
    }


def test_colab_042_timing_requires_complete_invariants(monkeypatch, colab_042_runtime, mocked_campaign):
    mocked_campaign.return_value["covered"] = SMOKE_INVARIANTS[:-1]
    with pytest.raises(AssertionError, match="must cover I1 through I11"):
        _run_simulation_smoke(monkeypatch)


def test_factory_not_ready_seed_zero_executes_real_core_on_sqlite(tmp_path, monkeypatch):
    from vv_agent.kernel import _driver_recovery

    observed_steps = []
    actual_step = _driver_recovery.step

    def observe_step(driver, *, one_turn):
        observed_steps.append(driver.sid)
        return (yield from actual_step(driver, one_turn=one_turn))

    monkeypatch.setattr(_driver_recovery, "step", observe_step)

    with SimWorld(tmp_path / "factory-not-ready-seed-0.sqlite", seed=0) as world:
        result = run_scenario(world)
        assert result["scenario"] == "factory_not_ready"
        assert result["backend"] == "sqlite"
        assert result["calls"]
        assert observed_steps
        assert all(runtime.config.cancellation_token is None for runtime in world.runtimes.values())


@pytest.mark.parametrize("fault,invariant", [("external", "I1"), ("inbox", "I3")])
def test_step_oracles_detect_changes_without_new_records(sim_database, fault, invariant):
    from .assembly import CallContext
    from .world import InvariantViolation

    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "tools")
        store = world.connection("observer")
        before = store._head("s")[:2]
        if fault == "inbox":
            host = world.connection("host")
            with host.atomic():
                host._rows("UPDATE sk_inbox SET consumed_seq=NULL WHERE session_id='s' AND input_id='initial'")
        else:
            rt = world.runtimes[("s", "worker-0")]
            state, rows, _ = store.read_state("s")
            operation = next(op for op in state.operations.values() if op.kind == "tool")
            raw_plan = operation.attempts[1].execution_plan
            hydrated = hydrate_session_records(rows, world.hydration("s"))
            plan = next(row.record for row in hydrated if row.record.record_id == raw_plan.record_id)
            context = CallContext(plan._payload["idempotency_key"], plan)
            rt.providers["effect"].submit(plan, context=context)
        assert store._head("s")[:2] == before
        with pytest.raises(InvariantViolation, match=invariant):
            world.check()


def test_cancel_child_delivery_keeps_null_result_and_actor_reference(sim_database):
    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "cancel")
        _, child_rows, _ = world.read_state("child")
        terminal = next(row.record for row in child_rows if row.record.kind == "turn_ended")
        assert terminal._payload["status"] == "cancelled"
        assert terminal._payload["result"] is None

        delivered = world.connection("observer").read_input("s", "child-redelivery")
        assert delivered is not None
        assert delivered.item.payload["result"] is None
        assert ContentRef.from_dict(delivered.item.actor["attributes"]).content_id


def test_empty_scan_cannot_claim_i4(sim_database):
    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "tools")
        world.covered.discard("I4")
        assert not world.scan()
        world.check(quiescent=True)
        assert "I4" not in world.summary()["covered"]


def test_accounting_oracle_rejects_lost_committed_measurement(sim_database, monkeypatch):
    from vv_agent.kernel import _usage

    from .world import InvariantViolation

    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "model_result_precommit")
        normalize = _usage.model_usage
        monkeypatch.setattr(_usage, "model_usage", lambda _usage: normalize(None))
        with pytest.raises(InvariantViolation, match="I5: provider usage"):
            world.check_accounting()


def test_successful_world_summary_does_not_hash_source(tmp_path, monkeypatch):
    from . import report

    def forbidden():
        raise AssertionError("per-world source hashing is forbidden")

    monkeypatch.setattr(report, "versions", forbidden)
    with SimWorld(tmp_path / "summary.sqlite", seed=17) as world:
        assert "code_digest" not in run_scenario(world, "tools")


def test_report_identity_carries_canonical_scenario_inventory():
    from . import report

    identity = report.versions()
    inventory = sorted(SCENARIOS)
    assert identity["scenario_inventory"] == inventory
    assert (
        identity["scenario_inventory_sha256"]
        == hashlib.sha256(json.dumps(inventory, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    )


def test_context_compaction_calls_real_normalizer_and_capacity_estimator(sim_database, monkeypatch):
    from . import assembly

    normalized, counted = [], []
    actual_normalize = assembly.normalize_memory_settings
    actual_count = assembly.estimate_message_pressure

    def normalize(settings, protected_start):
        result = actual_normalize(settings, protected_start)
        normalized.append(result)
        return result

    def count(messages, *, model):
        result = actual_count(messages, model=model)
        counted.append((len(messages), model, result))
        return result

    monkeypatch.setattr(assembly, "normalize_memory_settings", normalize)
    monkeypatch.setattr(assembly, "estimate_message_pressure", count)
    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "context_compacted")
    assert normalized and all(value["compact_threshold"] == 1 for value in normalized)
    assert counted and all(result > 0 for _messages, _model, result in counted)


def _run_process_probe(script):
    # Fork safety depends on all connections and threads in the process.
    imports = "import sys; sys.path.insert(0, sys.argv[1]); from sim import report\n"
    result = subprocess.run(
        [sys.executable, "-I", "-c", imports + dedent(script), str(Path(__file__).resolve().parents[1])],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_process_start_method_falls_back_to_spawn_for_open_sqlite_connection():
    _run_process_probe(
        """
        import gc
        import sqlite3
        import threading
        from unittest.mock import patch

        with patch.object(report.multiprocessing, "get_all_start_methods", return_value=["fork", "spawn"]):
            assert report._process_start_method("sqlite") == "fork"
            assert report._process_start_method("postgres") == "spawn"
            connection = sqlite3.connect(":memory:")
            try:
                assert not report._sqlite_handles_allow_fork()
                assert report._process_start_method("sqlite") == "spawn"
                gc.freeze()
                assert report._process_start_method("sqlite") == "spawn"
                assert gc.get_freeze_count() > 0
            finally:
                gc.unfreeze()
                connection.close()

            release = threading.Event()
            thread = threading.Thread(target=release.wait, daemon=True)
            thread.start()
            try:
                assert report._process_start_method("sqlite") == "spawn"
            finally:
                release.set()
                thread.join(timeout=5)
            assert not thread.is_alive()
            assert report._process_start_method("sqlite") == "fork"

        with patch.object(report.multiprocessing, "get_all_start_methods", return_value=["spawn"]):
            assert report._process_start_method("sqlite") == "spawn"
        """
    )


def test_fork_selection_rechecks_after_warmup():
    _run_process_probe(
        """
        import sqlite3
        from contextlib import ExitStack
        from unittest.mock import patch

        with ExitStack() as stack:
            def warm_and_open_connection():
                stack.callback(sqlite3.connect(":memory:").close)

            stack.enter_context(patch.object(report.multiprocessing, "get_all_start_methods", return_value=["fork", "spawn"]))
            warm = stack.enter_context(patch.object(report, "_warm_fork_worker_runtime", side_effect=warm_and_open_connection))
            start_method, mp_context = report._worker_process_context("sqlite", 2)
            warm.assert_called_once()
            assert start_method == "spawn"
            assert mp_context.get_start_method() == "spawn"
        """
    )


def test_spawn_fallback_worker_plan_is_affinity_bounded(monkeypatch):
    import multiprocessing

    from . import report

    spawn_context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(report, "_worker_process_context", lambda _backend, _workers: ("spawn", spawn_context))
    monkeypatch.setattr(report, "_spawn_worker_limit", lambda: 4)
    plan, start_method, mp_context = report._prepare_worker_execution(
        "sqlite", {"requested_workers": MAX_WORKERS, "effective_workers": MAX_WORKERS}
    )
    assert report.MAX_WORKERS == 20
    assert plan == {
        "requested_workers": 20,
        "effective_workers": 4,
        "spawn_worker_limit": 4,
        "resource_source": "process_affinity",
    }
    assert start_method == "spawn"
    assert mp_context is spawn_context


def test_spawned_or_forked_warmup_has_no_connection_or_thread_side_effect():
    _run_process_probe(
        """
        import threading

        threads = set(threading.enumerate())
        assert report._sqlite_handles_allow_fork()
        report._warm_fork_worker_runtime()
        assert report._sqlite_handles_allow_fork()
        assert set(threading.enumerate()) == threads
        """
    )


def test_forked_campaign_freezes_only_worker_heaps():
    _run_process_probe(
        """
        import gc
        import os
        from unittest.mock import patch

        if hasattr(gc, "freeze") and "fork" in report.multiprocessing.get_all_start_methods():
            sys.path.insert(0, str(report.ROOT))
            original = report._run_seed
            original_freeze = gc.freeze
            parent_pid = os.getpid()

            def freeze_worker_heap():
                assert os.getpid() != parent_pid
                original_freeze()

            def check_worker(job):
                assert gc.get_freeze_count() > parent_frozen_count
                return original(job)

            report._run_seed = check_worker

            def fail_submission(*args):
                raise RuntimeError("submission failed")

            with (
                patch.object(gc, "freeze", freeze_worker_heap),
                patch.object(gc, "unfreeze", side_effect=AssertionError("campaign unfroze the parent heap")),
            ):
                parent_frozen_count = gc.get_freeze_count()
                result = report.run_campaign(seeds=2, scenario="tools", workers=2)
                assert "error" not in result, result
                assert result["environment"]["worker_start_method"] == "fork"
                assert gc.get_freeze_count() == parent_frozen_count
                assert gc.isenabled()

                with patch.object(report.ProcessPoolExecutor, "submit", fail_submission):
                    try:
                        report.run_campaign(seeds=2, scenario="tools", workers=2)
                    except RuntimeError as error:
                        assert str(error) == "submission failed"
                    else:
                        raise AssertionError("the submission failure was swallowed")
                assert gc.isenabled()
        """
    )


def test_spawned_or_forked_parallel_seeds_match_serial_real_driver_traces():
    kwargs = {"seed": 17, "seeds": 5, "scenario": "model_result_precommit"}
    serial = list(seed_results(**kwargs, workers=1))
    parallel = list(seed_results(**kwargs, workers=2))
    assert all("error" not in result for result in serial + parallel), serial + parallel
    assert serial == parallel


def test_spawn_fallback_campaign_uses_real_independent_seed_processes():
    import sqlite3

    parent_connection = sqlite3.connect(":memory:")
    try:
        result = run_campaign(seed=23, seeds=2, scenario="tools", workers=2)
    finally:
        parent_connection.close()
    assert "error" not in result, result
    assert result["environment"]["worker_start_method"] == "spawn"
    assert result["environment"]["postgres_worker_plan"]["effective_workers"] == 2
    assert result["scenarios"] == {"tools": 2}


def test_campaign_reports_requested_and_effective_postgres_workers(monkeypatch):
    import multiprocessing

    from . import report

    executed_workers = []
    mp_context = multiprocessing.get_context("spawn")
    monkeypatch.setattr(report, "postgres_connection_counts", lambda _dsn: (96, 3, 4))
    monkeypatch.setattr(report, "_worker_process_context", lambda _backend, _workers: ("spawn", mp_context))
    monkeypatch.setattr(report, "_spawn_worker_limit", lambda: 4)

    def fake_seed_results(**kwargs):
        executed_workers.append(kwargs["workers"])
        yield {"seed": 0, "scenario": "tools", "decisions": [], "covered": []}

    monkeypatch.setattr(report, "_seed_results", fake_seed_results)
    result = report.run_campaign(backend="postgres", seeds=1, workers=8)
    plan = result["environment"]["postgres_worker_plan"]

    assert result["workers"] == plan["requested_workers"] == 8
    assert executed_workers == [plan["effective_workers"]] == [4]


def test_seed_parse_cache_preserves_results_scope_and_mutable_isolation(sim_database, monkeypatch):
    from vv_agent.kernel._records import InboxItem, Record, _MessageCache

    from . import report

    with SimWorld(sim_database, seed=17) as world:
        run_scenario(world, "tools")
        _, rows, _ = world.read_state("s")
    body = next(row.record.encode() for row in rows if row.record.kind == "turn_started")
    inbox_body = InboxItem(**next(row.record._payload["input"] for row in rows if row.record.kind == "input_applied")).encode()
    baseline = Record.parse(body)
    inbox_baseline = InboxItem.parse(inbox_body)
    descriptor = Record.__dict__["_parse"]
    inbox_descriptor = InboxItem.__dict__["parse"]

    with report._seed_record_parse_cache() as parse:
        parsed = Record.parse(body)
        repeated = Record.parse(body)
        inbox = InboxItem.parse(inbox_body)
        inbox_repeated = InboxItem.parse(inbox_body)
        first_messages, second_messages = _MessageCache(), _MessageCache()
        first_fold = Record._parse(body, first_messages)
        first_fold_repeated = Record._parse(body, first_messages)
        second_fold = Record._parse(body, second_messages)
        assert parse.cache_parameters()["maxsize"] == 4096
        assert parse.cache_info().misses == 1
        assert parse.cache_info().hits == 4
        assert len({id(candidate) for candidate in (parsed, repeated, first_fold, first_fold_repeated, second_fold)}) == 5
        assert len({id(candidate._payload) for candidate in (parsed, first_fold, second_fold)}) == 3
        assert first_fold._message_cache_id == id(first_messages)
        assert first_fold_repeated._message_cache_id == id(first_messages)
        assert second_fold._message_cache_id == id(second_messages)
        assert inbox is not inbox_repeated
        assert inbox.payload is not inbox_repeated.payload
        actor, repeated_actor = inbox.actor, inbox_repeated.actor
        assert actor is not None
        assert repeated_actor is not None
        assert actor is not repeated_actor

        original_digest = second_fold._payload["definition_digest"]
        original_content = inbox_repeated.payload["content"]
        original_actor = dict(repeated_actor)
        first_fold._payload["definition_digest"] = "polluted"
        inbox.payload["content"] = "polluted"
        actor.clear()
        assert second_fold._payload["definition_digest"] == original_digest
        assert repeated._payload["definition_digest"] == original_digest
        assert inbox_repeated.payload["content"] == original_content
        assert inbox_repeated.actor == original_actor

    assert Record.__dict__["_parse"] is descriptor
    assert InboxItem.__dict__["parse"] is inbox_descriptor
    assert parse.cache_info().currsize == 0
    for candidate in (parsed, repeated, second_fold):
        assert candidate == baseline
        assert candidate.to_dict() == baseline.to_dict()
        assert candidate.record_id == baseline.record_id
        assert candidate.digest == baseline.digest
        assert candidate.encode() == body
    assert first_fold.encode() == body
    assert inbox_repeated == inbox_baseline

    with report._seed_record_parse_cache() as next_parse:
        next_scope = Record.parse(body)
        next_inbox = InboxItem.parse(inbox_body)
        assert next_parse.cache_info().misses == 1
    assert next_scope == baseline
    assert next_inbox == inbox_baseline
    assert next_parse.cache_info().currsize == 0

    class CountingDescriptor:
        def __init__(self, descriptor):
            self.descriptor = descriptor
            self.resolutions = 0

        def __get__(self, instance, owner):
            self.resolutions += 1
            return self.descriptor.__get__(instance, owner)

    record_probe = CountingDescriptor(Record.__dict__["_parse"])
    inbox_probe = CountingDescriptor(InboxItem.__dict__["parse"])
    monkeypatch.setattr(Record, "_parse", record_probe)
    monkeypatch.setattr(InboxItem, "parse", inbox_probe)
    for _ in range(2):
        with report._seed_record_parse_cache() as scoped_parse:
            assert Record.parse(body) == baseline
            assert InboxItem.parse(inbox_body) == inbox_baseline
            assert scoped_parse.cache_info().misses == 1
    assert record_probe.resolutions == 2
    assert inbox_probe.resolutions == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("code_digest", "different"),
        ("contract_version", "0"),
        ("contract_revision", "different"),
        ("in_memory_mutations", [{"mutation": "retry_key"}]),
    ],
)
def test_campaign_rejects_unmatched_replay_before_execution(field, value):
    identity = versions()
    result = run_campaign(replay=identity | {field: value}, workers=1)
    assert "Replay provenance mismatch" in result["error"]
    assert field in result["replay_provenance"]["differences"]


def test_campaign_identity_once_and_matching_replay(tmp_path, monkeypatch):
    from . import report

    identity, calls = versions(), []

    def identify_once():
        calls.append(True)
        return identity

    monkeypatch.setattr(report, "versions", identify_once)
    with SimWorld(tmp_path / "original.sqlite", seed=17) as world:
        original = run_scenario(world, "model_result_precommit") | identity
    result = run_campaign(replay=original, workers=1)
    assert "error" not in result, result
    assert calls == [True]
    assert result["replay_provenance"]["matched"]
    assert result["code_digest"] == identity["code_digest"]
    assert result["decisions"] == len(original["decisions"])
    storage = report.temporary_storage()
    assert result["environment"]["sqlite_temporary_storage"] == {
        "verified": storage["filesystem"] is not None,
        "observations": [storage],
    }


@pytest.mark.parametrize("workers", [0, MAX_WORKERS + 1])
def test_worker_cap_rejects_invalid_counts_before_any_seed(workers):
    with pytest.raises(ValueError, match="workers"):
        next(seed_results(workers=workers))


def test_empty_accounting_cannot_claim_i5(tmp_path):
    with SimWorld(tmp_path / "unstarted.sqlite") as world:
        world.create()
        world.check_accounting()
        assert "I5" not in world.summary()["covered"]


@pytest.fixture
def controlled_seed_pool(monkeypatch, request):
    from . import report

    submitted, completed, closed, contexts = [], [], [], []
    failures = set()
    on_submit, on_read = getattr(request, "param", ({}, {}))
    release_on_read = dict(on_read)
    delayed = {seed for seeds in (*on_submit.values(), *on_read.values()) for seed in seeds}

    def complete(seed, pending):
        result = {"seed": seed, "scenario": "controlled", "decisions": [], "covered": []}
        if delayed:
            result["sqlite_temporary_storage"] = {
                "directory": f"/seed/{seed}",
                "filesystem": "tmpfs",
                "requested_TMPDIR": "/dev/shm",
            }
        if seed in failures:
            result["error"] = f"seed {seed} failed"
        pending.set_result(result)
        completed.append(seed)

    class ControlledFuture(Future):
        def __init__(self, seed):
            super().__init__()
            self.seed = seed

        def result(self, timeout=0):
            result = super().result(timeout=timeout)
            for seed in release_on_read.pop(self.seed, ()):
                complete(seed, dict(submitted)[seed])
            return result

        def exception(self, timeout=0):
            return super().exception(timeout=timeout)

    def wait_for_ready(futures, *, return_when):
        ready = wait(futures, timeout=0, return_when=return_when)
        assert ready.done, "controlled pool must have a completed future"
        return ready

    class Pool(Executor):
        def __init__(self, *, max_workers, mp_context, initializer=None):
            assert max_workers == 2
            contexts.append(mp_context)

        def __enter__(self):
            return self

        def submit(self, fn, /, *args, **kwargs):
            assert fn is report._run_seed and len(args) == 1 and not kwargs
            number = args[0][1]
            future = ControlledFuture(number)
            submitted.append((number, future))
            if delayed:
                if number not in delayed:
                    complete(number, future)
                for seed in on_submit.get(number, ()):
                    complete(seed, dict(submitted)[seed])
            elif len(submitted) == 4:
                # Complete the first window backwards to exercise ordered delivery.
                for seed, pending in reversed(submitted):
                    complete(seed, pending)
            elif len(submitted) > 4:
                complete(number, future)
            return future

        def __exit__(self, exc_type, exc_val, exc_tb):
            closed.append(True)

    monkeypatch.setattr(report, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(report, "wait", wait_for_ready)
    return submitted, completed, closed, failures, contexts


def test_seed_submission_is_bounded_and_preserves_input_order(controlled_seed_pool):
    submitted, completed, closed, _failures, contexts = controlled_seed_pool
    results = seed_results(seeds=9, workers=2)
    for yielded, expected in enumerate(range(9), start=1):
        assert next(results)["seed"] == expected
        assert [seed for seed, _future in submitted] == list(range(min(9, 4 + yielded)))
        assert len(submitted) - yielded <= 4
    assert completed[:4] == [3, 2, 1, 0]
    with pytest.raises(StopIteration):
        next(results)
    assert closed == [True]
    assert len(contexts) == 1
    assert contexts[0].get_start_method() in {"fork", "spawn"}


def test_campaign_stops_at_first_ordered_failure(controlled_seed_pool):
    submitted, completed, closed, failures, contexts = controlled_seed_pool
    failures.update({1, 2})
    result = run_campaign(seeds=9, workers=2)
    assert completed.index(2) < completed.index(1)
    assert result["seed"] == 1 and result["error"] == "seed 1 failed"
    assert result["environment"]["sqlite_temporary_storage"] == {"verified": False, "observations": []}
    assert [seed for seed, _future in submitted] == list(range(6))
    assert len(submitted) - 2 <= 4
    assert closed == [True]
    assert result["environment"]["worker_start_method"] == contexts[0].get_start_method()


@pytest.mark.parametrize("controlled_seed_pool", [({4: (3,)}, {3: (0, 1)})], indirect=True)
def test_sqlite_campaign_refills_past_blocked_seed_and_reports_earliest_failure(controlled_seed_pool):
    _submitted, completed, closed, failures, _contexts = controlled_seed_pool
    failures.update({1, 3})

    result = run_campaign(seeds=9, workers=2)

    # Seed 4 is outside the initial window and runs before seed 0 finishes.
    assert completed.index(4) < completed.index(0)
    # Reading the later failure releases the two older seeds.
    assert completed.index(3) < completed.index(1)
    assert result["seed"] == 1 and result["error"] == "seed 1 failed"
    storage = result["environment"]["sqlite_temporary_storage"]
    assert storage["verified"] is True
    assert [item["directory"] for item in storage["observations"]] == ["/seed/0", "/seed/1"]
    assert closed == [True]


def test_campaign_rejects_in_memory_mutants_before_parallel_execution(monkeypatch):
    from . import report

    monkeypatch.setattr(report, "mutation_identity", lambda: [{"mutation": "retry_key"}])

    def forbidden(_job):
        pytest.fail("in-memory mutant reached worker execution")

    monkeypatch.setattr(report, "_run_seed", forbidden)
    with pytest.raises(ValueError, match="in-memory mutants require workers=1"):
        run_campaign(seeds=1, workers=2)


@pytest.fixture
def local_contract(tmp_path):
    from .report import ROOT

    lock = json.loads((ROOT / "contract.lock.json").read_text())
    source = tmp_path / "canonical"
    fixtures = source / "fixtures"
    fixtures.mkdir(parents=True)
    body = b'{"vector": 1}\n'
    (fixtures / "sample.json").write_bytes(body)
    manifest = f"{hashlib.sha256(body).hexdigest()}  sample.json\n".encode()
    (fixtures / "SHA256SUMS").write_bytes(manifest)
    metadata = {
        "schema_version": 1,
        "name": "vv-agent-contract",
        "version": f"{int(lock['contract_version'].split('.')[0]) + 1}.0.0",
        "fixtures": {"path": "fixtures", "manifest_sha256": hashlib.sha256(manifest).hexdigest()},
    }
    (source / "contract.json").write_text(json.dumps(metadata))
    return source, metadata, lock


def test_released_contract_identity_matches_validated_pin(monkeypatch):
    from .report import ROOT

    monkeypatch.delenv("VV_AGENT_CONTRACT_SOURCE", raising=False)
    lock = json.loads((ROOT / "contract.lock.json").read_text())
    identity = versions()
    assert identity["contract_selection"] == "released"
    assert identity["contract_version"] == lock["contract_version"]
    assert identity["contract_revision"] == lock["contract_revision"]
    assert identity["contract_manifest_sha256"] == lock["fixture_manifest_sha256"]
    assert identity["pinned_contract"] == {key: lock[key] for key in identity["pinned_contract"]}


def test_local_contract_identity_keeps_effective_and_pinned_separate(local_contract, monkeypatch):
    from . import report

    source, metadata, lock = local_contract
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(source))
    actual_git = report._git

    def local_git(root, *args):
        if root == source:
            return {
                ("rev-parse", "--show-toplevel"): str(source),
                ("rev-parse", "HEAD"): "a" * 40,
                ("status", "--porcelain"): " M contract.json",
            }[args]
        return actual_git(root, *args)

    monkeypatch.setattr(report, "_git", local_git)
    identity = versions()
    assert identity["contract_selection"] == "local"
    assert identity["contract_version"] == metadata["version"] != lock["contract_version"]
    assert identity["contract_revision"] == "a" * 40
    assert identity["contract_dirty"] is True
    assert identity["contract_manifest_sha256"] == metadata["fixtures"]["manifest_sha256"]
    assert identity["pinned_contract"]["contract_version"] == lock["contract_version"]
    assert identity["pinned_contract"]["contract_revision"] == lock["contract_revision"]


def test_local_archive_does_not_inherit_parent_git_revision(local_contract, monkeypatch):
    from . import report

    source, metadata, _lock = local_contract
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(source))
    actual_git = report._git

    def parent_git(root, *args):
        if root == source:
            assert args == ("rev-parse", "--show-toplevel"), "must not read the parent repository's revision"
            return str(source.parent)
        return actual_git(root, *args)

    monkeypatch.setattr(report, "_git", parent_git)
    identity = versions()
    assert identity["contract_selection"] == "local" and identity["contract_version"] == metadata["version"]
    assert identity["contract_revision"] is None and identity["contract_dirty"] is None


def test_replay_rejects_effective_contract_selection_change(local_contract, monkeypatch):
    source, _metadata, _lock = local_contract
    monkeypatch.delenv("VV_AGENT_CONTRACT_SOURCE", raising=False)
    released = versions()
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(source))
    result = run_campaign(replay=released, workers=1)
    assert "Replay provenance mismatch" in result["error"]
    assert "contract_selection" in result["replay_provenance"]["differences"]
    assert result["pinned_contract"] == released["pinned_contract"]


def test_replay_rejects_changed_local_manifest(local_contract, monkeypatch):
    source, metadata, _lock = local_contract
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(source))
    recorded = versions()
    body = b'{"vector": 2}\n'
    (source / "fixtures/sample.json").write_bytes(body)
    manifest = f"{hashlib.sha256(body).hexdigest()}  sample.json\n".encode()
    (source / "fixtures/SHA256SUMS").write_bytes(manifest)
    metadata["fixtures"]["manifest_sha256"] = hashlib.sha256(manifest).hexdigest()
    (source / "contract.json").write_text(json.dumps(metadata))
    result = run_campaign(replay=recorded, workers=1)
    assert "Replay provenance mismatch" in result["error"]
    assert "contract_manifest_sha256" in result["replay_provenance"]["differences"]


@pytest.mark.parametrize(
    "invalid", ["missing", "empty", "bad_json", "bad_version", "bad_manifest", "missing_vector", "changed_vector"]
)
def test_invalid_explicit_contract_source_never_falls_back(local_contract, monkeypatch, invalid):
    from . import report

    SnapshotError = report._snapshot_tools().SnapshotError
    source, metadata, _lock = local_contract
    selected = str(source)
    if invalid == "missing":
        selected = str(source / "absent")
    elif invalid == "empty":
        selected = ""
    elif invalid == "bad_json":
        (source / "contract.json").write_text("not JSON")
    elif invalid in {"bad_version", "bad_manifest"}:
        if invalid == "bad_version":
            metadata["version"] = "unknown"
        else:
            metadata["fixtures"]["manifest_sha256"] = "0" * 64
        (source / "contract.json").write_text(json.dumps(metadata))
    elif invalid == "missing_vector":
        (source / "fixtures/sample.json").unlink()
    else:
        (source / "fixtures/sample.json").write_text("tampered")
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", selected)

    def forbidden(_job):
        pytest.fail("invalid contract source reached seed execution")

    monkeypatch.setattr(report, "_run_seed", forbidden)
    with pytest.raises(SnapshotError):
        run_campaign(seeds=1, workers=1)


@pytest.mark.parametrize("directory", ["/tmp", "/dev/shm"])
def test_report_identifies_actual_sqlite_file_filesystem(directory, monkeypatch):
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from vv_agent.kernel._sqlite import SQLiteStore

    from .assembly import fold_factory
    from .report import database, temporary_storage
    from .world import SystemClock

    if not Path(directory).is_dir() or shutil.which("stat") is None:
        pytest.skip("filesystem probe requires this temporary directory and stat")
    monkeypatch.setenv("TMPDIR", directory)
    monkeypatch.setattr(tempfile, "tempdir", None)
    metadata = temporary_storage()
    assert metadata["directory"] == str(Path(directory).resolve())
    assert metadata["requested_TMPDIR"] == directory
    with database("sqlite") as path, SQLiteStore.standalone(str(path), fold_factory=fold_factory, clock=SystemClock()) as store:
        store.install_schema()
        assert path.is_file() and path.parent.parent.resolve() == Path(metadata["directory"])
        actual = subprocess.run(["stat", "-f", "-c", "%T", "--", str(path)], capture_output=True, text=True, check=False)
        assert metadata["filesystem"] == (actual.stdout.strip() if actual.returncode == 0 else None)
        if directory == "/dev/shm" and actual.returncode == 0:
            assert metadata["filesystem"] == "tmpfs"
        assert store.connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert store.connection.execute("PRAGMA synchronous").fetchone() == (2,)


def test_unavailable_filesystem_probe_reports_unknown(monkeypatch):
    from . import report

    def unavailable(*_args, **_kwargs):
        raise FileNotFoundError("stat is unavailable")

    monkeypatch.setattr(report.subprocess, "run", unavailable)
    report._filesystem.cache_clear()
    try:
        assert report.temporary_storage()["filesystem"] is None
    finally:
        report._filesystem.cache_clear()


def test_campaign_reports_forked_or_spawned_worker_storage_not_parent_tempfile_cache(monkeypatch):
    import tempfile
    from pathlib import Path

    if not Path("/dev/shm").is_dir():
        pytest.skip("requires Linux shared-memory filesystem")
    monkeypatch.setattr(tempfile, "tempdir", "/tmp")
    monkeypatch.setenv("TMPDIR", "/dev/shm")
    assert tempfile.gettempdir() == "/tmp"
    result = run_campaign(seeds=1, workers=2, scenario="tools")
    assert "error" not in result, result
    assert tempfile.gettempdir() == "/tmp"
    assert result["environment"]["sqlite_temporary_storage"] == {
        "verified": True,
        "observations": [{"directory": "/dev/shm", "filesystem": "tmpfs", "requested_TMPDIR": "/dev/shm"}],
    }


def test_same_content_local_archive_replays_without_git_metadata(local_contract, tmp_path, monkeypatch):
    import shutil

    from . import report

    source, _metadata, _lock = local_contract
    actual_git = report._git

    def source_git(root, *args):
        if root == source:
            return {
                ("rev-parse", "--show-toplevel"): str(source),
                ("rev-parse", "HEAD"): "a" * 40,
                ("status", "--porcelain"): "",
            }[args]
        return actual_git(root, *args)

    monkeypatch.setattr(report, "_git", source_git)
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(source))
    with SimWorld(tmp_path / "original.sqlite", seed=17) as world:
        recorded = run_scenario(world, "tools") | versions()
    archive = tmp_path / "archive"
    shutil.copytree(source, archive)
    monkeypatch.setenv("VV_AGENT_CONTRACT_SOURCE", str(archive))
    current = versions()
    assert recorded["contract_revision"] == "a" * 40 and current["contract_revision"] is None
    assert current["contract_manifest_sha256"] == recorded["contract_manifest_sha256"]
    replayed = run_campaign(replay=recorded, workers=1)
    assert "error" not in replayed, replayed
    assert replayed["replay_provenance"]["matched"]
    assert replayed["replay_provenance"]["differences"]["contract_revision"] == {"recorded": "a" * 40, "current": None}
    for field in (
        "code_digest",
        "scenario_inventory",
        "scenario_inventory_sha256",
        "contract_selection",
        "contract_version",
        "contract_manifest_sha256",
        "in_memory_mutations",
    ):
        altered = recorded | {field: "changed"}
        assert not report.replay_provenance(altered, current)["matched"], field
    for field in ("scenario_inventory", "scenario_inventory_sha256"):
        missing = dict(recorded)
        missing.pop(field)
        assert not report.replay_provenance(missing, current)["matched"], field
    assert not report.replay_provenance(recorded, current | {"contract_revision": "b" * 40})["matched"]
