"""Directed W3 SDK schedules on real S1 stores with a scripted registry."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.session.conftest import open_store
from tests.session.test_w3_command_producer import (
    SESSION_ID,
    CommandProvider,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
)
from tests.session.test_w3_recovery import _read_registry, _RegistryLookupProvider
from vv_agent.session.environments import LookupStatus
from vv_agent.session.providers import Definitive

from .report import versions
from .world import Choices, FaultyStore, WorkerDeath, require

CUTS = {
    "prepared-committed": ("postcommit", "op_prepared", "tool"),
    "started-before-send": None,
    "result-rolled-back": ("precommit", "op_completed", "tool"),
    "result-committed": ("postcommit", "op_completed", "tool"),
    "parked-committed": ("postcommit", "op_parked", "tool"),
    "wrong-terminal-binding": ("precommit", "op_completed", "tool"),
}


@pytest.fixture(scope="module")
def w3_sim_identity():
    identity = versions()
    return {key: identity[key] for key in ("code_revision", "code_digest", "contract_version", "contract_revision")}


class _RecoveryProvider(_RegistryLookupProvider):
    def __init__(self, registry, status, *, parked=False, wrong_binding=False):
        super().__init__(registry, status, lose_receipt=parked)
        self.wrong_binding = wrong_binding

    def _submit_to_registry(self, plan):
        outcome = super()._submit_to_registry(plan)
        if isinstance(outcome, Definitive):
            return replace(outcome, result=outcome.result | {"content": "retained output"})
        return outcome

    def lookup(self, execution_id, binding):
        if not self.registry.exists():
            return CommandProvider.lookup(self, execution_id, binding)
        result = super().lookup(execution_id, binding)
        if self.wrong_binding:
            return replace(result, binding=replace(result.binding, generation=result.binding.generation + 1))
        return result


def _tool_prefix(store):
    return [
        {"kind": row.record.kind, "attempt": row.record.attempt, "epoch": row.writer_epoch, "id": row.record.record_id}
        for row in store.read(SESSION_ID).records
        if "/tool/" in (row.record.operation_id or "")
    ]


@pytest.mark.parametrize("cut", CUTS)
def test_w3_sdk_recovery_cut_on_real_store(sim_database, tmp_path, cut, w3_sim_identity, record_property):
    choices = Choices(17, replay=[{"at": "w3/cut#0", "value": cut}])
    selected = choices.choose("w3/cut", list(CUTS))
    schedule = SimpleNamespace(events=[])
    trace = {
        **w3_sim_identity,
        "seed": 17,
        "backend": "sqlite" if isinstance(sim_database, Path) else "postgres",
        "decisions": choices.trace,
        "events": schedule.events,
    }
    try:
        _run_cut(sim_database, tmp_path, selected, schedule, trace)
    finally:
        record_property("w3_recovery_trace", json.dumps(trace, sort_keys=True))


def _run_cut(database, tmp_path, cut, schedule, trace):
    install_w3_store(database)
    keys = tmp_path / "keys.sqlite"
    registry = tmp_path / "registry"
    parked = cut == "parked-committed"
    invalid = cut == "wrong-terminal-binding"
    before_send = cut == "started-before-send"
    status = LookupStatus.RUNNING if parked else LookupStatus.EXITED

    first = _RecoveryProvider(registry, status, parked=parked)
    with open_w3_driver(database, keys, first) as (driver, agent, config):
        original_factory = driver.runtime_factory
        assert original_factory is not None

        def faulted_factory(store, *args):
            runtime = original_factory(store, *args)
            fault = FaultyStore(store, schedule, "first-worker")
            fault.fault = CUTS[cut]
            if before_send:

                def stop_after_start(point, record):
                    if point == "before_external_call" and record is not None and record.payload.get("op_kind") == "tool":
                        schedule.events.append({"fault": "after-start-before-send", "participant": "first-worker"})
                        fault.die("before the external send")

                runtime.hook = stop_after_start
            return runtime

        driver.runtime_factory = faulted_factory
        with pytest.raises(WorkerDeath):
            driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
    assert len(schedule.events) == 1

    with open_w3_reader(database, keys) as observer:
        trace["before"] = before = _tool_prefix(observer)
        observer.verify_ledger(SESSION_ID)
        _, before_epoch, remaining_ms = observer.lease_status(SESSION_ID)
        assert remaining_ms > 0
    before_kinds = [entry["kind"] for entry in before]
    expected_before = ["op_planned", "op_prepared"]
    if cut != "prepared-committed":
        expected_before.append("op_started")
    if parked:
        expected_before.append("op_parked")
    elif cut == "result-committed":
        expected_before.append("op_completed")
    assert before_kinds == expected_before
    assert {entry["epoch"] for entry in before} == {before_epoch}
    assert len(first.submissions) == int("op_started" in before_kinds and not before_send)

    second = _RecoveryProvider(registry, status, wrong_binding=invalid)
    with open_w3_driver(database, keys, second, resume=True) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, None)
        worker = driver._worker
        assert worker.wait_for_coordinate_pass(worker.coordinate_pass, timeout=10)
        assert driver.store.lease_status(SESSION_ID)[1] == before_epoch
        assert not second.submissions and not second.lookups and not second.queries
        trace["events"].append({"excluded_at_epoch": before_epoch, "participant": "second-worker"})

        with open_store(database) as fault_writer, fault_writer.atomic():
            fault_writer._rows("UPDATE sk_session SET lease_until_ms=0 WHERE session_id=%s", (SESSION_ID,))
        trace["events"].append({"expired_epoch": before_epoch})
        if parked:
            assert second.queried.wait(20), "the resumed worker did not query the retained provider handle"
        result = handle.result(timeout=30)

    with open_w3_reader(database, keys) as observer:
        trace["after"] = after = _tool_prefix(observer)
        observer.verify_ledger(SESSION_ID)
        records = logical_records(observer)

    trace["external"] = external = _read_registry(registry) if registry.exists() else []
    trace["submissions"] = {"first-worker": len(first.submissions), "second-worker": len(second.submissions)}
    trace["lookups"] = [binding.to_dict() for _, binding in second.lookups]
    trace["queries"] = second.queries
    assert after[: len(before)] == before
    assert all(entry["attempt"] == 1 for entry in after)
    operation = next(record for record in records if record.kind == "op_planned" and record.feature_level == 3)
    identity = operation.payload["execution_identity"]
    (prepared,) = [record for record in records if record.operation_id == operation.operation_id and record.kind == "op_prepared"]
    require(len(first.submissions) + len(second.submissions) == len(external) <= 1, "I1", "duplicate send or hidden effect")
    if external:
        binding = external[0]["binding"]
        assert external[0]["effect_started"]
        assert binding["execution_id"] == identity["execution_id"]
        assert binding["idempotency_key"] == identity["operation_key"]
        assert binding["command_digest"] == prepared.payload["command_digest"]

    terminal = [record for record in records if record.kind == "turn_ended"]
    assert len(terminal) == 1
    if before_send or invalid:
        require(after[-1]["kind"] == "op_unknown", "I10", "absence or mismatched evidence settled the command")
        unknown = next(record for record in records if record.record_id == after[-1]["id"])
        assert unknown.payload["retry"] == "stop"
        assert terminal[0].payload["unconfirmed_operations"] == [operation.operation_id]
        assert not second.submissions
        assert unknown.payload["observation"]["lookup_status"] == ("invalid" if invalid else "unknown")
        assert not any(
            record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence" for record in records
        )
    else:
        assert after[-1]["kind"] == "op_completed"
        assert terminal[0].payload["unconfirmed_operations"] == []
        assert result.final_output == "done"
        assert len(external) == 1
        assert result.raw_result.cycles[0].tool_results[0].content == ("queried output" if parked else "retained output")

    if cut == "result-committed":
        assert after == before
    else:
        assert after[-1]["epoch"] > before_epoch
    assert len(second.lookups) == int(before_send or invalid or cut == "result-rolled-back")
    if parked:
        (handle,) = second.queries
        assert handle["execution_id"] == identity["execution_id"]
        assert handle["command_digest"] == prepared.payload["command_digest"]
    else:
        assert not second.queries
