"""Public W3 cancellation and trusted late evidence on real S1 SQL stores."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep

import pytest

from vv_agent.kernel._content_publication import declare_input_content, link_declared_input_content
from vv_agent.kernel._driver_inputs import provider_recovery_lookup_input_id
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.environments import LookupBinding, LookupStatus
from vv_agent.session.providers import Accepted, Outcome, Unknown
from vv_agent.session.records import InboxItem
from vv_agent.session.store import Conflict, SessionStore
from vv_agent.types import ToolExecutionResult

from .conftest import Database
from .test_w3_command_producer import SESSION_ID, TENANT_ID, install_w3_store, logical_records, open_w3_driver
from .test_w3_recovery import _read_registry, _RegistryLookupProvider


class _UnconfirmedCancelProvider(_RegistryLookupProvider):
    """File-backed registry double. The SDK owns all durable execution state."""

    def __init__(self, registry: Path, cancel_reply: str) -> None:
        super().__init__(registry, LookupStatus.RUNNING, lose_receipt=True)
        self.cancel_reply = cancel_reply
        self.cancellations: list[dict] = []

    def query(self, handle):
        self.queries.append(handle)
        self.queried.set()
        return Accepted(handle)

    def cancel(self, handle) -> Outcome:
        self.cancellations.append(handle)
        if self.cancel_reply == "accepted":
            return Accepted(handle)
        return Unknown("stop unconfirmed")


def _late_exit(turn_id: str, turn_generation: int, binding: LookupBinding, *, evidence: list[str]) -> InboxItem:
    lookup = {
        "schema_version": "vv-agent.provider-lookup.v1",
        "status": "exited",
        "binding": binding.to_dict(),
        "outcome": {
            "kind": "Definitive",
            "result": ToolExecutionResult(tool_call_id="bash-1", content="late command output").to_dict(),
            "usage": {},
            "shared_state": None,
            "evidence": evidence,
        },
        "evidence": evidence,
    }
    return InboxItem(
        provider_recovery_lookup_input_id(binding.operation_id, binding.attempt, binding.request_digest, lookup),
        "provider_evidence",
        {
            "operation_id": binding.operation_id,
            "attempt": binding.attempt,
            "request_digest": binding.request_digest,
            "provider_lookup": lookup,
        },
        target_turn_id=turn_id,
        generation=turn_generation,
        feature_level=3,
    )


def _publish_trusted_lookups(store: SessionStore, *items: InboxItem) -> None:
    # Stand in for completed provider lookup after the caller's turn has closed.
    # Use the same retained actor and content publication as recovery.
    with store.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)
        actor, _ = writer.service_principal("provider-recovery")
        for item in items:
            publication = declare_input_content(writer, replace(item, actor=actor))
            tx.push(SESSION_ID, publication.item)
            link_declared_input_content(writer, publication.item)


@pytest.mark.persistent_store
@pytest.mark.parametrize("cancel_reply", ["accepted", "unknown"])
def test_w3_unconfirmed_cancel_keeps_late_exit_audit_only(database: Database, tmp_path: Path, cancel_reply: str) -> None:
    install_w3_store(database)
    registry = tmp_path / "execution-registry"
    provider = _UnconfirmedCancelProvider(registry, cancel_reply)
    with open_w3_driver(database, tmp_path / "keys.sqlite", provider) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        assert provider.queried.wait(20), "the original accepted execution was not queried"
        (entry,) = _read_registry(registry)
        binding = LookupBinding.from_dict(entry["binding"])
        assert entry["effect_started"] is True
        assert handle.cancel()
        handle.result(timeout=30)

        closed = logical_records(driver.store)
        (turn,) = [record for record in closed if record.kind == "turn_started"]
        (terminal,) = [record for record in closed if record.kind == "turn_ended"]
        (unknown,) = [record for record in closed if record.operation_id == binding.operation_id and record.kind == "op_unknown"]
        (parked,) = [record for record in closed if record.operation_id == binding.operation_id and record.kind == "op_parked"]
        assert terminal.payload["status"] == "cancelled"
        assert terminal.payload["unconfirmed_operations"] == [binding.operation_id]
        assert unknown.payload["reason"] == "cancel_requested" and unknown.payload["retry"] == "stop"
        assert closed.index(parked) < closed.index(unknown) < closed.index(terminal)
        original_handle = parked.payload["handle"] | {
            "execution_id": binding.execution_id,
            "command_digest": binding.command_digest,
            "environment_id": binding.environment_id,
            "generation": binding.generation,
        }
        assert provider.cancellations == [original_handle]
        assert all(query == original_handle for query in provider.queries)

        turn_generation = turn.payload["generation"]
        exit_evidence = ["test-registry:exited"]
        late = _late_exit(handle.run_id, turn_generation, binding, evidence=original_handle["evidence"] + exit_evidence)
        missing_acceptance = _late_exit(handle.run_id, turn_generation, binding, evidence=exit_evidence)
        wrong_environment_generation = _late_exit(
            handle.run_id,
            turn_generation,
            replace(binding, generation=binding.generation + 1),
            evidence=original_handle["evidence"],
        )
        with pytest.raises(Conflict, match="requires trusted recovery ingress"):
            driver.push(SESSION_ID, late)
        _publish_trusted_lookups(driver.store, missing_acceptance, wrong_environment_generation, late)
        driver.start(SESSION_ID, agent, config, None)

        deadline = monotonic() + 20
        while late.input_id not in driver.store.read_state(SESSION_ID)[0].applied_inputs:
            assert monotonic() < deadline, "the worker did not consume the late lookup"
            sleep(0.02)
        after = logical_records(driver.store)
        receipts = {record.payload["input"]["input_id"]: record.payload for record in after if record.kind == "input_applied"}
        assert receipts[missing_acceptance.input_id]["disposition"] == "rejected"
        assert receipts[missing_acceptance.input_id]["reason"] == "provider_result_invalid"
        assert receipts[wrong_environment_generation.input_id]["disposition"] == "rejected"
        assert receipts[wrong_environment_generation.input_id]["reason"] == "provider_result_invalid"
        assert receipts[late.input_id]["disposition"] == "applied"
        (audit,) = [record for record in after if record.kind == "op_completed" and record.operation_id == binding.operation_id]
        assert audit.turn_id == handle.run_id and audit.attempt == 1
        assert audit.payload["context"] == "audit"
        assert audit.payload["result"]["content"] == "late command output"
        assert audit.payload["evidence"] == original_handle["evidence"] + exit_evidence
        assert after.index(terminal) < after.index(audit)
        assert [record for record in after if record.kind == "turn_ended"] == [terminal]
        assert [
            record.attempt for record in after if record.kind == "op_started" and record.operation_id == binding.operation_id
        ] == [1]
        assert driver.store.read_state(SESSION_ID)[0].active_turn_id is None

    assert len(provider.submissions) == 1 and provider.cancellations == [original_handle]
    assert not provider.lookups and _read_registry(registry) == [entry]
