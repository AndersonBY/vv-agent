"""Recover a managed W3 command after a process loss on real S1 stores."""

from __future__ import annotations

import json
import multiprocessing
import signal
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from vv_agent.session.environments import LookupBinding, LookupStatus, ProviderLookupResult
from vv_agent.session.providers import Accepted, Definitive, Outcome, Unknown
from vv_agent.session.records import Record
from vv_agent.session.runtime import Runtime
from vv_agent.types import ToolExecutionResult

from .conftest import Database, open_store
from .test_w3_command_producer import (
    SESSION_ID,
    TENANT_ID,
    CommandProvider,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
)


def _read_registry(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class _RegistryLookupProvider(CommandProvider):
    def __init__(self, registry: Path, status: LookupStatus, *, lose_receipt: bool = False) -> None:
        super().__init__(self._submit_to_registry)
        self.registry = registry
        self.status = status
        self.lose_receipt = lose_receipt
        self.queries: list[dict[str, Any]] = []
        self.queried = Event()

    @staticmethod
    def _handle(binding: LookupBinding) -> dict[str, Any]:
        return {
            "kind": "provider",
            "provider": binding.provider_id,
            "job_id": "test-registry-job",
            "operation_id": binding.operation_id,
            "attempt": binding.attempt,
            "request_digest": binding.request_digest,
            "evidence": ["test-registry:accepted"],
            "query_ref": "test-registry-query",
            "cancel_ref": None,
        }

    def _submit_to_registry(self, plan: Record) -> Outcome:
        payload = plan.payload
        identity = payload["execution_identity"]
        assert plan.operation_id is not None and plan.attempt is not None
        binding = LookupBinding(
            tenant_id=identity["tenant_id"],
            session_id=plan.session_id,
            operation_id=plan.operation_id,
            attempt=plan.attempt,
            request_digest=payload["request_digest"],
            idempotency_key=payload["idempotency_key"],
            execution_id=identity["execution_id"],
            command_digest=payload["command_digest"],
            environment_id=identity["environment_id"],
            generation=payload["request"]["_vv_command_binding"]["environment"]["generation"],
            provider_id=payload["provider_binding"],
        )
        effect_started = not (self.lose_receipt and self.status is LookupStatus.NOT_STARTED)
        with self.registry.open("a", encoding="utf-8") as entries:
            entries.write(json.dumps({"binding": binding.to_dict(), "effect_started": effect_started}) + "\n")
        if not effect_started:
            return Unknown("submission response was lost before the registry started the effect")
        if self.lose_receipt:
            return Accepted(self._handle(binding))
        return Definitive(
            ToolExecutionResult(tool_call_id=payload["request"]["id"], content="retried output").to_dict(),
            ("test-registry:retry-completed",),
        )

    def lookup(self, execution_id, binding):
        self.lookups.append((execution_id, binding))
        (entry,) = [row for row in _read_registry(self.registry) if row["binding"]["attempt"] == binding.attempt]
        assert execution_id == entry["binding"]["execution_id"] and binding.to_dict() == entry["binding"]
        evidence = (f"test-registry:{self.status.value}",)
        outcome: Outcome | None
        if self.status is LookupStatus.NOT_STARTED:
            assert not entry["effect_started"]
            outcome = None
        elif self.status is LookupStatus.RUNNING:
            assert entry["effect_started"]
            handle = self._handle(binding) | {
                "execution_id": binding.execution_id,
                "command_digest": binding.command_digest,
                "environment_id": binding.environment_id,
                "generation": binding.generation,
            }
            evidence += ("test-registry:accepted",)
            outcome = Accepted(handle)
        elif self.status is LookupStatus.EXITED:
            assert entry["effect_started"]
            outcome = Definitive(ToolExecutionResult(tool_call_id="bash-1", content="retained output").to_dict(), evidence)
        else:
            outcome = Unknown("registry cannot confirm execution state")
        return ProviderLookupResult(binding, self.status, outcome, evidence, feature_level=3)

    def query(self, handle):
        self.queries.append(handle)
        (entry,) = _read_registry(self.registry)
        assert self.status is LookupStatus.RUNNING and entry["effect_started"]
        assert handle["execution_id"] == entry["binding"]["execution_id"]
        outcome = Definitive(
            ToolExecutionResult(tool_call_id="bash-1", content="queried output").to_dict(),
            ("test-registry:accepted", "test-registry:queried"),
        )
        self.queried.set()
        return outcome


def _worker_at_receipt(
    database: Database, key_state: Path, registry: Path, status: LookupStatus, resume: bool, pipe: Connection
) -> None:
    provider = _RegistryLookupProvider(registry, status, lose_receipt=True)

    def crash_cut(_runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "after_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            (submitted,) = provider.submissions
            pipe.send(("receipt_before_commit", submitted.payload["execution_identity"]["execution_id"]))
            Event().wait(90)
            raise AssertionError("worker did not exit before committing the receipt")

    with pipe:
        try:
            with open_w3_driver(database, key_state, provider, resume=resume, on_hook=crash_cut) as (driver, agent, config):
                driver.start(SESSION_ID, agent, config, None if resume else "run", input_id="initial").result(timeout=75)
            pipe.send(("terminal_before_cut", None))
        except Exception as error:
            pipe.send(("worker_error", type(error).__name__))


def _kill_while_receipt_is_uncommitted(
    database: Database, key_state: Path, registry: Path, status: LookupStatus, *, resume: bool = False
) -> tuple[str, int]:
    context = multiprocessing.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=_worker_at_receipt, args=(database, key_state, registry, status, resume, write))
    with read, write:
        process.start()
        write.close()
        try:
            assert read.poll(45), "worker did not reach the provider receipt cut"
            marker, execution_id = read.recv()
            assert marker == "receipt_before_commit", (marker, execution_id)
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
    assert process.exitcode == -signal.SIGKILL
    process.close()

    # The process was killed with a live lease. Advance only the disposable DB's lease expiry.
    with open_store(database) as owner, owner.atomic():
        lease_owner, lease_epoch = owner._one("SELECT lease_owner,lease_epoch FROM sk_session")
        assert lease_owner is not None
        owner._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")
    return execution_id, lease_epoch


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    ("lookup_status", "lose_retry_receipt"),
    [
        pytest.param(LookupStatus.EXITED, False, id="exited"),
        pytest.param(LookupStatus.UNKNOWN, False, id="unknown"),
        pytest.param(LookupStatus.RUNNING, False, id="running"),
        pytest.param(LookupStatus.NOT_STARTED, False, id="not-started"),
        pytest.param(LookupStatus.NOT_STARTED, True, id="not-started-twice"),
    ],
)
def test_public_worker_recovers_original_execution_after_process_loss(
    database: Database, tmp_path: Path, lookup_status: LookupStatus, lose_retry_receipt: bool
) -> None:
    install_w3_store(database)
    key_state = tmp_path / "keys.sqlite"
    registry = tmp_path / "registry-receipt"
    execution_id, start_epoch = _kill_while_receipt_is_uncommitted(database, key_state, registry, lookup_status)

    with open_w3_reader(database, key_state) as before:
        source = before.read(SESSION_ID).records
        records = logical_records(before)
        turn = next(record for record in records if record.kind == "turn_started")
        (prepared,) = [record for record in records if record.kind == "op_prepared"]
        operation_id = prepared.operation_id
        assert operation_id is not None
        plan, prepared, started = [record for record in records if record.operation_id == operation_id]
        assert [plan.kind, prepared.kind, started.kind] == ["op_planned", "op_prepared", "op_started"]
        identity = plan.payload["execution_identity"]
        binding = prepared.payload["request"]["_vv_command_binding"]
        assert execution_id == identity["execution_id"]
        assert binding["execution_identity"] == identity
        assert prepared.payload["idempotency_key"] == plan.payload["idempotency_key"] == identity["operation_key"]
        assert binding["command_digest"] == prepared.payload["command_digest"] == plan.payload["command_digest"]
        assert start_epoch == next(
            row.writer_epoch for row in source if row.record.kind == "op_started" and row.record.operation_id == operation_id
        )

    expected = LookupBinding(
        tenant_id=TENANT_ID,
        session_id=SESSION_ID,
        operation_id=operation_id,
        attempt=1,
        request_digest=prepared.payload["request_digest"],
        idempotency_key=identity["operation_key"],
        execution_id=execution_id,
        command_digest=prepared.payload["command_digest"],
        environment_id=identity["environment_id"],
        generation=turn.payload["environment"]["generation"],
        provider_id=prepared.payload["provider_binding"],
    )
    latest_killed_epoch = start_epoch
    if lose_retry_receipt:
        retry_execution_id, latest_killed_epoch = _kill_while_receipt_is_uncommitted(
            database, key_state, registry, lookup_status, resume=True
        )
        assert retry_execution_id == execution_id
        assert latest_killed_epoch > start_epoch
        with open_w3_reader(database, key_state) as before:
            retry_records = [
                row
                for row in before.read(SESSION_ID).records
                if row.record.operation_id == operation_id and row.record.attempt == 2
            ]
            assert [row.record.kind for row in retry_records] == ["op_planned", "op_started"]
            assert retry_records[-1].writer_epoch == latest_killed_epoch

    provider = _RegistryLookupProvider(registry, lookup_status)
    with open_w3_driver(database, key_state, provider, resume=True) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, None)
        assert handle.run_id == turn.turn_id
        if lookup_status is LookupStatus.RUNNING:
            assert provider.queried.wait(20), "the worker did not query the retained provider handle when due"
        result = handle.result(timeout=30)
        source = driver.store.read(SESSION_ID).records
        records = logical_records(driver.store)

    retry = lookup_status is LookupStatus.NOT_STARTED
    latest_attempt = 2 if retry else 1
    expected_lookup = replace(expected, attempt=2) if lose_retry_receipt else expected
    assert provider.lookups == [(execution_id, expected_lookup)]
    assert [plan.attempt for plan in provider.submissions] == ([2] if retry and not lose_retry_receipt else [])
    assert _read_registry(registry) == [
        {
            "binding": replace(expected, attempt=attempt).to_dict(),
            "effect_started": not retry or (attempt == 2 and not lose_retry_receipt),
        }
        for attempt in range(1, latest_attempt + 1)
    ]

    op_records = [record for record in records if record.operation_id == operation_id]
    assert [record.attempt for record in op_records if record.kind == "op_planned"] == list(range(1, latest_attempt + 1))
    assert [record.attempt for record in op_records if record.kind == "op_started"] == list(range(1, latest_attempt + 1))
    assert [record.attempt for record in op_records if record.kind == "op_prepared"] == [1]
    receipt = op_records[-1]
    assert receipt.attempt == latest_attempt
    assert next(row.writer_epoch for row in source if row.record.record_id == receipt.record_id) > latest_killed_epoch
    (terminal,) = [record for record in records if record.kind == "turn_ended"]

    evidence_rows = [
        record for record in records if record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence"
    ]
    if lookup_status is not LookupStatus.RUNNING:
        assert not provider.queries
    if lookup_status is LookupStatus.UNKNOWN:
        assert not evidence_rows
    else:
        (applied,) = evidence_rows
        item = applied.payload["input"]
        evidence = item["payload"]["provider_lookup"]
        assert applied.payload["disposition"] == "applied"
        assert item["actor"]["subject_kind"] == "service" and item["actor"]["subject_id"] == "provider-recovery"
        assert evidence["schema_version"] == "vv-agent.provider-lookup.v1"
        assert evidence["status"] == lookup_status.value
        assert evidence["binding"] == expected.to_dict()
        retained = next(row.record for row in source if row.record.record_id == applied.record_id)
        assert retained.payload["input"]["payload"]["provider_lookup"]["content_id"]

        if lookup_status is LookupStatus.RUNNING:
            (parked,) = [record for record in op_records if record.kind == "op_parked"]
            assert parked.attempt == 1
            assert evidence["outcome"]["kind"] == "Accepted"
            assert provider.queries == [evidence["outcome"]["handle"]]
        elif lookup_status is LookupStatus.NOT_STARTED:
            assert evidence["outcome"] is None
            (previous_unknown,) = [record for record in op_records if record.attempt == 1 and record.kind == "op_unknown"]
            observation = previous_unknown.payload["observation"]
            assert previous_unknown.payload["retry"] == "retry"
            assert observation["code"] == "lookup_not_started"
            assert observation["lookup_evidence"] == evidence["evidence"] == ["test-registry:not_started"]
            assert observation["evidence_input_id"] == item["input_id"]
            assert observation["evidence_owner"] == f"input:{item['input_id']}"
            assert observation["evidence_slot"] == "provider_lookup"
            (retry_plan,) = [record for record in op_records if record.attempt == 2 and record.kind == "op_planned"]
            assert records.index(applied) < records.index(previous_unknown) < records.index(retry_plan)
            assert retry_plan.payload["execution_identity"] == identity
            assert retry_plan.payload["command_digest"] == expected.command_digest
            assert retry_plan.payload["idempotency_key"] == expected.idempotency_key

    if lookup_status is LookupStatus.UNKNOWN or lose_retry_receipt:
        assert receipt.kind == "op_unknown"
        assert receipt.payload["retry"] == "stop"
        assert receipt.payload["retry_at_ms"] is None
        assert receipt.payload["observation"]["lookup_status"] == lookup_status.value
        assert receipt.payload["observation"]["lookup_evidence"] == [f"test-registry:{lookup_status.value}"]
        assert terminal.payload["unconfirmed_operations"] == [operation_id]
    else:
        assert receipt.kind == "op_completed"
        assert receipt.payload["execution_started"] is True
        assert (
            receipt.payload["result"]["content"]
            == {
                LookupStatus.EXITED: "retained output",
                LookupStatus.RUNNING: "queried output",
                LookupStatus.NOT_STARTED: "retried output",
            }[lookup_status]
        )
        assert {"operation_id": operation_id, "attempt": latest_attempt} in terminal.payload["adopted_results"]
        if not retry:
            assert terminal.payload["unconfirmed_operations"] == []
        assert result.final_output == "done"
