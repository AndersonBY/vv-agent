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

from vv_agent.kernel._boundary_hydration import SessionHydration, hydrate_and_fold_records
from vv_agent.kernel._content import Principal
from vv_agent.kernel._content_publication import declare_input_content, link_declared_input_content
from vv_agent.kernel._context import TOOL_OUTCOME_UNKNOWN_CONTENT
from vv_agent.kernel._driver_inputs import provider_recovery_lookup_input_id
from vv_agent.kernel._hydration import MissingContentLink
from vv_agent.session.app_server import thread_status
from vv_agent.session.content_runtime import INPUT_ACTOR_ATTRIBUTES, INPUT_CONTENT, SessionContentWriter, read_input_json
from vv_agent.session.environments import LookupBinding, LookupStatus, ProviderLookupResult
from vv_agent.session.providers import Accepted, Definitive, Outcome, Unknown
from vv_agent.session.records import InboxItem, Record, RecordError, SessionSpec
from vv_agent.session.reducer import TransitionError, _fold_factory_for
from vv_agent.session.result import project_result
from vv_agent.session.runtime import Runtime, static_session_requirements
from vv_agent.session.store import Conflict
from vv_agent.types import ToolExecutionResult

from .conftest import Database
from .test_w3_command_producer import (
    HOST_CAPABILITIES,
    SESSION_ID,
    TENANT_ID,
    CommandProvider,
    _agent,
    command_run_config,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
    signed_w3_store,
)
from .test_w3_prepared_command_authority import _CommandPatch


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
    database: Database,
    key_state: Path,
    registry: Path,
    status: LookupStatus,
    resume: bool,
    signed: bool,
    prepublished: bool,
    prepared_command: str | None,
    pipe: Connection,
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
            with open_w3_driver(
                database, key_state, provider, resume=resume, signed=signed, prepublished=prepublished, on_hook=crash_cut
            ) as (
                driver,
                agent,
                config,
            ):
                if prepared_command is not None:
                    agent.hooks.append(_CommandPatch(prepared_command))
                if resume or prepublished:
                    driver.start(SESSION_ID, agent, config, None).result(timeout=75)
                else:
                    driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=75)
            pipe.send(("terminal_before_cut", None))
        except Exception as error:
            pipe.send(("worker_error", type(error).__name__))


def _kill_while_receipt_is_uncommitted(
    database: Database,
    key_state: Path,
    registry: Path,
    status: LookupStatus,
    *,
    signed: bool,
    resume: bool = False,
    prepublished: bool = False,
    prepared_command: str | None = None,
) -> tuple[str, int]:
    context = multiprocessing.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(
        target=_worker_at_receipt,
        args=(database, key_state, registry, status, resume, signed, prepublished, prepared_command, write),
    )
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
    with signed_w3_store(database, signed=signed) as owner, owner.atomic():
        lease_owner, lease_epoch = owner._one("SELECT lease_owner,lease_epoch FROM sk_session")
        assert lease_owner is not None
        owner._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")
    return execution_id, lease_epoch


@pytest.mark.persistent_store
def test_w3_signed_lookup_cold_read_requires_original_owner_slot_and_prepared_binding(database: Database, tmp_path: Path) -> None:
    install_w3_store(database, signed=True)
    key_state, registry = tmp_path / "keys.sqlite", tmp_path / "registry"
    execution_id, _ = _kill_while_receipt_is_uncommitted(
        database, key_state, registry, LookupStatus.EXITED, signed=True, prepared_command="printf 'prepared'"
    )
    (original,) = _read_registry(registry)
    binding = original["binding"]
    operation_id = binding["operation_id"]
    assert original["effect_started"] and binding["execution_id"] == execution_id

    with open_w3_reader(database, key_state, signed=True) as publisher:
        publisher.verify_ledger(SESSION_ID)
        records = logical_records(publisher)
        (turn,) = [record for record in records if record.kind == "turn_started"]
        turn_id = turn.turn_id
        assert turn_id is not None
        proposal, prepared, started = [record for record in records if record.operation_id == operation_id]
        assert (proposal.kind, prepared.kind, started.kind) == ("op_planned", "op_prepared", "op_started")
        assert binding["request_digest"] == prepared.payload["request_digest"] != proposal.payload["request_digest"]
        assert binding["command_digest"] == prepared.payload["command_digest"] != proposal.payload["command_digest"]

        # Give the lookup a valid signed envelope with the prepared request identity, but the proposal's command digest.
        lookup = {
            "schema_version": "vv-agent.provider-lookup.v1",
            "status": "not_started",
            "binding": binding | {"command_digest": proposal.payload["command_digest"]},
            "outcome": None,
            "evidence": ["test-registry:proposal-only"],
        }
        evidence_id = provider_recovery_lookup_input_id(operation_id, 1, binding["request_digest"], lookup)
        with publisher.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)
            actor, _ = writer.service_principal("provider-recovery")
            evidence = InboxItem(
                evidence_id,
                "provider_evidence",
                {
                    "operation_id": operation_id,
                    "attempt": 1,
                    "request_digest": binding["request_digest"],
                    "provider_lookup": lookup,
                },
                actor=actor,
                target_turn_id=turn_id,
                generation=turn.payload["generation"],
                feature_level=3,
            )
            publication = declare_input_content(writer, evidence)
            tx.push(SESSION_ID, publication.item)
            link_declared_input_content(writer, publication.item)

    provider = _RegistryLookupProvider(registry, LookupStatus.EXITED)
    with open_w3_driver(database, key_state, provider, signed=True, resume=True) as (driver, agent, config):
        assert driver.start(SESSION_ID, agent, config, None).result(timeout=30).final_output == "done"
    assert provider.lookups == [(execution_id, LookupBinding.from_dict(binding))]
    assert not provider.submissions and _read_registry(registry) == [original]

    with open_w3_reader(database, key_state, signed=True) as reader:
        head = reader.verify_ledger(SESSION_ID)
        state, source, _ = reader.read_state(SESSION_ID)
        records = logical_records(reader)
        rejected, accepted = [
            record
            for record in records
            if record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence"
        ]
        assert rejected.payload["input"]["input_id"] == evidence_id
        assert rejected.payload["disposition"] == "rejected" and rejected.payload["reason"] == "provider_result_invalid"
        assert rejected.payload["input"]["payload"]["provider_lookup"] == lookup
        assert accepted.payload["disposition"] == "applied"
        assert accepted.payload["input"]["payload"]["provider_lookup"]["binding"] == binding
        for applied in (rejected, accepted):
            retained = next(row.record for row in source if row.record.record_id == applied.record_id)
            assert retained.payload["input_proof"]["signature"]
        assert list(state.operations[operation_id].attempts) == [1]
        assert project_result(reader, SESSION_ID, turn_id).final_output == "done"

    input_id = accepted.payload["input"]["input_id"]
    for linked_input, linked_slot in (("initial", "provider_lookup"), (input_id, "provider.result")):
        with signed_w3_store(database, signed=True) as store, store.atomic():
            store._rows(
                "UPDATE sk_content_link SET input_id=%s,slot=%s WHERE tenant_id=%s AND session_id=%s AND input_id=%s AND slot=%s",
                (linked_input, linked_slot, TENANT_ID, SESSION_ID, input_id, "provider_lookup"),
            )
        with open_w3_reader(database, key_state, signed=True) as reader:
            assert reader.verify_ledger(SESSION_ID) == head
            with pytest.raises(MissingContentLink):
                project_result(reader, SESSION_ID, turn_id)
        with signed_w3_store(database, signed=True) as store, store.atomic():
            store._rows(
                "UPDATE sk_content_link SET input_id=%s,slot=%s WHERE tenant_id=%s AND session_id=%s AND input_id=%s AND slot=%s",
                (input_id, "provider_lookup", TENANT_ID, SESSION_ID, linked_input, linked_slot),
            )
    with open_w3_reader(database, key_state, signed=True) as reader:
        assert project_result(reader, SESSION_ID, turn_id).final_output == "done"


@pytest.mark.persistent_store
def test_independent_signed_first_input_drives_without_resubmission(database: Database, tmp_path: Path) -> None:
    install_w3_store(database, signed=True)
    key_state, registry = tmp_path / "keys.sqlite", tmp_path / "first-input-registry"
    input_id, text = "publisher-first", "Original signed instruction from the publisher."
    actor_attributes = {"channel": "fixture-publisher"}
    requirements = static_session_requirements(
        _agent(), command_run_config(None, []), level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES
    )

    with open_w3_reader(database, key_state, signed=True) as publisher, publisher.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)

        def session_spec(content):
            principal = Principal(TENANT_ID, "test-host", "user", content.put_json({"scope": "fixture"}))
            return SessionSpec(
                SESSION_ID,
                principal.to_dict(),
                content.put_json("/workspace").to_dict(),
                attributes=content.put_json({}).to_dict(),
                feature_level=2,
                bootstrap=requirements,
            )

        assert writer.create_session(session_spec, consumers=("events", "app_server", "traces")).record_seq == 1
        content_ref = writer.put_json(text)
        actor_ref = writer.put_json(actor_attributes)
        actor = Principal(TENANT_ID, "test-host", "user", actor_ref).to_dict()
        assert (
            tx.push(
                SESSION_ID,
                InboxItem(
                    input_id, "user", {"content": content_ref.to_dict()}, actor=actor, feature_level=2, requirements=requirements
                ),
            ).input_seq
            == 1
        )
        writer.link_input_content(input_id, content_ref)
        writer.link_input_actor(input_id, actor_ref)

    with open_w3_reader(database, key_state, signed=True) as reader:
        reader.verify_ledger(SESSION_ID)
        original = reader.read_input(SESSION_ID, input_id)
        assert original is not None and original.consumed_seq is None and original.item.admission_proof is not None
        assert original.item.actor == actor
        assert reader.read(SESSION_ID, limit=1).records[0].record.payload["bootstrap"] == requirements.to_dict()
        scope = {"tenant_id": TENANT_ID, "session_id": SESSION_ID, "input_id": input_id}
        assert read_input_json(reader, **scope, ref=content_ref, slot=INPUT_CONTENT) == text
        assert read_input_json(reader, **scope, ref=actor_ref, slot=INPUT_ACTOR_ATTRIBUTES) == actor_attributes

    wrong_provider = CommandProvider()
    with (
        open_w3_driver(database, key_state, wrong_provider, signed=True, prepublished=True, handler_version="other-handler") as (
            driver,
            agent,
            config,
        ),
        pytest.raises(Conflict, match="handler_version does not match"),
    ):
        driver.start(SESSION_ID, agent, config, None)
    assert not wrong_provider.submissions
    with open_w3_reader(database, key_state, signed=True) as reader:
        assert reader.read_input(SESSION_ID, input_id) == original

    execution_id, first_epoch = _kill_while_receipt_is_uncommitted(
        database, key_state, registry, LookupStatus.EXITED, signed=True, prepublished=True
    )
    provider = _RegistryLookupProvider(registry, LookupStatus.EXITED)
    turn_id = f"{SESSION_ID}/turn/{input_id}"
    with open_w3_driver(database, key_state, provider, signed=True, resume=True) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, None)
        repeated = driver.start(SESSION_ID, agent, config, None)
        assert handle.run_id == repeated.run_id == turn_id
        assert handle.result(timeout=30).final_output == repeated.result(timeout=30).final_output == "done"

    assert not provider.submissions
    (launched,) = _read_registry(registry)
    launch_binding = LookupBinding.from_dict(launched["binding"])
    assert launched["effect_started"] and launch_binding.execution_id == execution_id
    assert provider.lookups == [(execution_id, launch_binding)]

    cold_provider = CommandProvider()
    with open_w3_driver(database, key_state, cold_provider, signed=True, resume=True) as (driver, agent, config):
        with pytest.raises(Conflict, match="run handle has no registered session runtime"):
            driver.start(SESSION_ID, agent, config, None)
        observation = driver.start(SESSION_ID, agent, config, None, autostart=False)
        assert observation.run_id == turn_id
        assert project_result(driver.store, SESSION_ID, observation.run_id).final_output == "done"
    assert not cold_provider.submissions

    with open_w3_reader(database, key_state, signed=True) as reader:
        reader.verify_ledger(SESSION_ID)
        retained = reader.read_input(SESSION_ID, input_id)
        assert retained is not None and retained.consumed_seq is not None
        assert replace(retained, consumed_seq=None) == original
        records = reader.read(SESSION_ID).records
        command = [row for row in records if row.record.operation_id == launch_binding.operation_id]
        assert [row.record.kind for row in command] == ["op_planned", "op_prepared", "op_started", "op_completed"]
        assert all(row.record.turn_id == turn_id and row.record.attempt == launch_binding.attempt == 1 for row in command)
        plan, prepared, started, completed = command
        assert plan.record.payload["execution_identity"]["execution_id"] == execution_id
        assert all(row.record.payload["idempotency_key"] == launch_binding.idempotency_key for row in (plan, prepared))
        assert all(row.record.payload["request_digest"] == launch_binding.request_digest for row in (plan, prepared, completed))
        assert all(row.writer_epoch == first_epoch for row in (plan, prepared, started))
        assert completed.record.payload["execution_started"] is True

        (terminal,) = [row for row in records if row.record.kind == "turn_ended"]
        assert terminal.record.turn_id == turn_id and completed.seq < terminal.seq
        assert first_epoch < completed.writer_epoch <= terminal.writer_epoch
        (adopted,) = [
            result
            for result in terminal.record.payload["adopted_results"]
            if result["operation_id"] == launch_binding.operation_id
        ]
        assert adopted == {"operation_id": launch_binding.operation_id, "attempt": launch_binding.attempt}
    with signed_w3_store(database, signed=True) as store:
        assert store._rows(
            "SELECT input_id,input_seq FROM sk_inbox WHERE tenant_id=%s AND session_id=%s AND kind='user'",
            (TENANT_ID, SESSION_ID),
        ) == [(input_id, 1)]


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    ("lookup_status", "lose_retry_receipt", "signed"),
    [
        pytest.param(LookupStatus.EXITED, False, True, id="exited"),
        pytest.param(LookupStatus.UNKNOWN, False, True, id="unknown"),
        pytest.param(LookupStatus.RUNNING, False, True, id="running"),
        pytest.param(LookupStatus.NOT_STARTED, False, True, id="not-started"),
        pytest.param(LookupStatus.NOT_STARTED, True, True, id="not-started-twice"),
        pytest.param(LookupStatus.NOT_STARTED, False, False, id="not-started-hash-only"),
    ],
)
def test_public_worker_recovers_original_execution_after_process_loss(
    database: Database, tmp_path: Path, lookup_status: LookupStatus, lose_retry_receipt: bool, signed: bool
) -> None:
    install_w3_store(database, signed=signed)
    key_state = tmp_path / "keys.sqlite"
    registry = tmp_path / "registry-receipt"
    execution_id, start_epoch = _kill_while_receipt_is_uncommitted(database, key_state, registry, lookup_status, signed=signed)

    with open_w3_reader(database, key_state, signed=signed) as before:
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
            database, key_state, registry, lookup_status, signed=signed, resume=True
        )
        assert retry_execution_id == execution_id
        assert latest_killed_epoch > start_epoch
        with open_w3_reader(database, key_state, signed=signed) as before:
            retry_records = [
                row
                for row in before.read(SESSION_ID).records
                if row.record.operation_id == operation_id and row.record.attempt == 2
            ]
            assert [row.record.kind for row in retry_records] == ["op_planned", "op_started"]
            assert retry_records[-1].writer_epoch == latest_killed_epoch

    provider = _RegistryLookupProvider(registry, lookup_status)
    with open_w3_driver(database, key_state, provider, signed=signed, resume=True) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, None)
        assert handle.run_id == turn.turn_id
        if lookup_status is LookupStatus.RUNNING:
            assert provider.queried.wait(20), "the worker did not query the retained provider handle when due"
        result = handle.result(timeout=30)

    with open_w3_reader(database, key_state, signed=signed) as observer:
        observer.verify_ledger(SESSION_ID)
        state, source, _ = snapshot = observer.read_state(SESSION_ID)
        retained_count = thread_status(None, SESSION_ID, store=observer, snapshot=snapshot, pending=False)["unconfirmedCount"]
        hydration = SessionHydration.from_store(observer, tenant_id=TENANT_ID, session_id=SESSION_ID)
        logical = hydrate_and_fold_records(source, _fold_factory_for(observer), hydration)
        records = [row.record for row in logical.hydrated_records]
        if signed and lookup_status is LookupStatus.NOT_STARTED and not lose_retry_receipt:
            _assert_retry_terminal_replay(observer, snapshot, operation_id)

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
        proof = retained.payload["input_proof"]
        signed_admission = proof is not None and bool(proof["signature"])
        assert signed_admission is signed
        assert (retained.payload["input"]["admission_proof"] is not None) is signed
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
        assert retained_count == 1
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
        unconfirmed = [operation_id] if retry and not signed else []
        assert terminal.payload["unconfirmed_operations"] == unconfirmed
        assert retained_count == len(unconfirmed)
        assert result.final_output == "done"

    for replay in (state, logical.state):
        attempts = replay.operations[operation_id].attempts
        assert attempts[1].proved_not_started is (retry and signed)
        assert attempts[latest_attempt].unconfirmed is (lookup_status is LookupStatus.UNKNOWN or lose_retry_receipt)
    model_plans = [
        record
        for record in records
        if record.kind == "op_planned" and record.payload["op_kind"] == "model" and record.payload["purpose"] == "primary"
    ]
    model_payload = model_plans[-1].payload
    unknown = lookup_status is LookupStatus.UNKNOWN or lose_retry_receipt
    (tool_message,) = [message for message in model_payload["request"]["messages"] if message.get("tool_call_id") == "bash-1"]
    assert (tool_message["content"] == TOOL_OUTCOME_UNKNOWN_CONTENT) is unknown
    assert model_payload["consumed_unknowns"] == ([{"operation_id": operation_id, "attempt": latest_attempt}] if unknown else [])


def _assert_retry_terminal_replay(observer, snapshot, operation_id):
    state, source, inbox_seq = snapshot
    terminal = source[state.terminal_seq - 1].record

    def historical_rows(unconfirmed):
        return tuple(
            replace(row, record=replace(terminal, payload=terminal.payload | {"unconfirmed_operations": unconfirmed}))
            if row.record.record_id == terminal.record_id
            else row
            for row in source
        )

    def replay_rows(rows):
        consumed = [InboxItem(**row.record.payload["input"]) for row in rows if row.record.kind == "input_applied"]
        return _fold_factory_for(observer)().extend((row.record for row in rows), consumed_inputs=consumed)

    legacy = historical_rows([operation_id])
    historical_state = replay_rows(legacy)
    assert historical_state.operations[operation_id].attempts[1].proved_not_started
    historical_status = thread_status(
        None, SESSION_ID, store=observer, snapshot=(historical_state, legacy, inbox_seq), pending=False
    )
    assert historical_status["unconfirmedCount"] == 1
    with pytest.raises(TransitionError, match="terminal unresolved operations mismatch"):
        replay_rows(historical_rows([operation_id, "unrelated-operation"]))

    def with_lookup_fields(rows, fields):
        return tuple(
            replace(row, record=replace(row.record, payload=row.record.payload | fields))
            if row.record.kind == "input_applied" and row.record.payload["input"]["kind"] == "provider_evidence"
            else row
            for row in rows
        )

    rejected = {"disposition": "rejected"}
    unproved = replay_rows(with_lookup_fields(legacy, rejected))
    assert unproved.operations[operation_id].attempts[1].unconfirmed
    with pytest.raises(TransitionError, match="terminal unresolved operations mismatch"):
        replay_rows(with_lookup_fields(source, rejected))
    with pytest.raises(RecordError, match=r"^input proof admission mismatch$"):
        replay_rows(with_lookup_fields(source, {"input_proof": None}))
