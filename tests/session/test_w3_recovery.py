"""Recover a managed W3 command after a process loss on real S1 stores."""

from __future__ import annotations

import multiprocessing
import signal
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event

import pytest

from vv_agent.session.environments import LookupBinding, LookupStatus, ProviderLookupResult
from vv_agent.session.providers import Accepted, Definitive, Unknown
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


def _first_worker(database: Database, key_state: Path, registry: Path, pipe: Connection) -> None:
    def accept(plan: Record) -> Accepted:
        request = plan.payload
        registry.write_text(request["execution_identity"]["execution_id"], encoding="ascii")
        return Accepted(
            {
                "kind": "provider",
                "provider": request["provider_binding"],
                "job_id": "test-registry-job",
                "operation_id": plan.operation_id,
                "attempt": plan.attempt,
                "request_digest": request["request_digest"],
                "evidence": ["test-registry:accepted"],
                "query_ref": None,
                "cancel_ref": None,
            }
        )

    provider = CommandProvider(accept)

    def crash_cut(_runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "after_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            (submitted,) = provider.submissions
            pipe.send(("accepted_before_commit", submitted.payload["execution_identity"]["execution_id"]))
            Event().wait(90)
            raise AssertionError("worker did not exit before committing the receipt")

    with pipe:
        try:
            with open_w3_driver(database, key_state, provider, on_hook=crash_cut) as (driver, agent, config):
                driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=75)
            pipe.send(("terminal_before_cut", None))
        except Exception as error:
            pipe.send(("worker_error", type(error).__name__))


class _RegistryLookupProvider(CommandProvider):
    def __init__(self, registry: Path, status: LookupStatus) -> None:
        super().__init__()
        self.registry = registry
        self.status = status

    def lookup(self, execution_id, binding):
        self.lookups.append((execution_id, binding))
        assert execution_id == self.registry.read_text(encoding="ascii")
        evidence = (f"test-registry:{self.status.value}",)
        if self.status is LookupStatus.EXITED:
            outcome = Definitive(ToolExecutionResult(tool_call_id="bash-1", content="retained output").to_dict(), evidence)
        else:
            outcome = Unknown("registry cannot confirm execution state")
        return ProviderLookupResult(binding, self.status, outcome, evidence, feature_level=3)


@pytest.mark.persistent_store
@pytest.mark.parametrize("lookup_status", [LookupStatus.EXITED, LookupStatus.UNKNOWN])
def test_public_worker_recovers_original_execution_after_process_loss(
    database: Database, tmp_path: Path, lookup_status: LookupStatus
) -> None:
    install_w3_store(database)
    key_state = tmp_path / "keys.sqlite"
    registry = tmp_path / "registry-receipt"
    context = multiprocessing.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=_first_worker, args=(database, key_state, registry, write))
    with read, write:
        process.start()
        write.close()
        try:
            assert read.poll(45), "worker did not reach the provider receipt cut"
            marker, execution_id = read.recv()
            assert marker == "accepted_before_commit", (marker, execution_id)
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
    assert process.exitcode == -signal.SIGKILL
    process.close()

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
        start_epoch = next(
            row.writer_epoch for row in source if row.record.kind == "op_started" and row.record.operation_id == operation_id
        )

    # The process was killed with a live lease. Advance only the disposable DB's lease expiry.
    with open_store(database) as owner, owner.atomic():
        (lease_owner, lease_epoch) = owner._one("SELECT lease_owner,lease_epoch FROM sk_session")
        assert lease_owner is not None and lease_epoch == start_epoch
        owner._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")

    provider = _RegistryLookupProvider(registry, lookup_status)
    with open_w3_driver(database, key_state, provider, resume=True) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, None)
        assert handle.run_id == turn.turn_id
        result = handle.result(timeout=30)
        source = driver.store.read(SESSION_ID).records
        records = logical_records(driver.store)

    assert not provider.submissions
    assert provider.lookups == [
        (
            execution_id,
            LookupBinding(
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
            ),
        )
    ]

    op_records = [record for record in records if record.operation_id == operation_id]
    terminal_kind = "op_completed" if lookup_status is LookupStatus.EXITED else "op_unknown"
    assert [record.kind for record in op_records] == ["op_planned", "op_prepared", "op_started", terminal_kind]
    assert {record.attempt for record in op_records} == {1}
    receipt = op_records[-1]
    assert next(row.writer_epoch for row in source if row.record.record_id == receipt.record_id) > start_epoch
    (terminal,) = [record for record in records if record.kind == "turn_ended"]
    if lookup_status is LookupStatus.EXITED:
        assert receipt.payload["execution_started"] is True
        assert receipt.payload["result"]["content"] == "retained output"
        assert terminal.payload["unconfirmed_operations"] == []
        assert result.final_output == "done"
    else:
        assert receipt.payload["retry"] == "stop"
        assert receipt.payload["retry_at_ms"] is None
        assert receipt.payload["observation"]["lookup_status"] == "unknown"
        assert terminal.payload["unconfirmed_operations"] == [operation_id]
