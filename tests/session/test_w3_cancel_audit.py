"""Public W3 cancellation and trusted late evidence on real S1 SQL stores."""

from __future__ import annotations

import multiprocessing
import os
import signal
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from typing import cast

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider, ToolPolicy
from vv_agent.kernel._content_publication import declare_input_content, link_declared_input_content
from vv_agent.kernel._context import TOOL_OUTCOME_UNKNOWN_CONTENT
from vv_agent.kernel._driver_inputs import provider_recovery_lookup_input_id
from vv_agent.llm.base import LlmRequest
from vv_agent.session.app_server import thread_status
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.environments import LookupBinding, LookupStatus
from vv_agent.session.providers import Accepted, Outcome, Unknown
from vv_agent.session.records import InboxItem
from vv_agent.session.store import Conflict, SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry, build_default_registry
from vv_agent.types import LLMResponse, ToolCall, ToolExecutionResult

from .conftest import Database
from .test_w3_command_producer import (
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
    signed_w3_store,
)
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


def _local_command_agent() -> Agent:
    return Agent("local-command", "Run the local command.", model="scripted", tool_policy=ToolPolicy(allowed_tools=["bash"]))


def _local_command_config(workspace: Path, provider: ScriptedModelProvider) -> RunConfig:
    def local_tools() -> ToolRegistry:
        registry = ToolRegistry()
        registry.register_executor(build_default_registry().get_executor("bash"))
        return registry

    return RunConfig(
        workspace=workspace, model_provider=provider, session_memory_enabled=False, tool_registry_factory=local_tools
    )


def _local_worker_loses_manager(database: Path, workspace: Path, key_state: Path) -> None:
    launched = workspace / "launched"
    command = "printf 'started\\n' >> launched; while [ ! -e finish ]; do sleep .02; done"

    def plan_command(request: LlmRequest) -> LLMResponse:
        assert any(
            isinstance(function := schema.get("function"), dict) and cast(dict[str, object], function).get("name") == "bash"
            for schema in request.tools or ()
        )
        return LLMResponse("", [ToolCall("local-bash", "bash", {"command": command, "yield_time_ms": 0, "timeout_seconds": 15})])

    provider = ScriptedModelProvider.from_steps("scripted", "scripted", [plan_command])

    def runtime_factory(store, agent, config, task, sid):
        runtime = driver.runtime(agent, config, task, session_id=sid, store=store)

        def lose_manager(point, plan):
            if point == "after_external_call" and plan is not None and plan.payload["op_kind"] == "tool":
                deadline = monotonic() + 5
                while not launched.exists() or launched.read_text(encoding="utf-8") != "started\n":
                    assert monotonic() < deadline, "LocalEnvironment did not start the command"
                    sleep(0.01)
                os.kill(os.getpid(), signal.SIGKILL)

        runtime.hook = lose_manager
        return runtime

    with (
        signed_w3_store(database, signed=True) as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys,
        closing(SessionDriver(store=store, content_key_provider=keys, runtime_factory=runtime_factory)) as driver,
    ):
        driver.create(SESSION_ID, str(workspace))
        config = _local_command_config(workspace, provider)
        result = driver.start(SESSION_ID, _local_command_agent(), config, "run", input_id="initial").result(timeout=30)
        tool_errors = [tool.error_code for cycle in result.raw_result.cycles for tool in cycle.tool_results]
    raise AssertionError(f"worker returned before the local command cut: status={result.status}, tool_errors={tool_errors}")


@pytest.mark.sqlite_file
@pytest.mark.skipif(sys.platform != "linux", reason="Linux process manager evidence")
def test_signed_worker_recovers_lost_local_manager_without_guessing_or_relaunch(
    database: Path, tmp_path: Path, monkeypatch
) -> None:
    install_w3_store(database, signed=True)
    key_state = tmp_path / "keys.sqlite"
    context = multiprocessing.get_context("spawn")
    worker = context.Process(target=_local_worker_loses_manager, args=(database, tmp_path, key_state))
    worker.start()
    try:
        worker.join(45)
        assert worker.exitcode == -signal.SIGKILL, "worker did not die after the command started and before committing a receipt"
    finally:
        (tmp_path / "finish").touch()
        if worker.is_alive():
            worker.kill()
            worker.join(5)
        worker.close()

    with open_w3_reader(database, key_state, signed=True) as observer:
        observer.verify_ledger(SESSION_ID)
        original_prefix = observer.read(SESSION_ID).records
        records = logical_records(observer)
        (plan,) = [record for record in records if record.kind == "op_planned" and record.payload["op_kind"] == "tool"]
        (started,) = [record for record in records if record.operation_id == plan.operation_id and record.kind == "op_started"]
        assert started.attempt == 1
        assert not any(record.operation_id == plan.operation_id and record.kind == "op_completed" for record in records)
        _, original_epoch, _ = observer.lease_status(SESSION_ID)

    with signed_w3_store(database, signed=True) as store, store.atomic():
        store._rows("UPDATE sk_session SET lease_until_ms=0 WHERE tenant_id=%s AND session_id=%s", (TENANT_ID, SESSION_ID))

    def finish(request: LlmRequest) -> LLMResponse:
        (tool_message,) = [message for message in request.messages if message.tool_call_id == "local-bash"]
        assert tool_message.content == TOOL_OUTCOME_UNKNOWN_CONTENT
        return LLMResponse("done")

    def unexpected_signal(*_args):
        pytest.fail("the replacement worker signalled a process it does not own")

    provider = ScriptedModelProvider.from_callback("scripted", "scripted", finish)
    config = _local_command_config(tmp_path, provider)
    with (
        monkeypatch.context() as recovery,
        signed_w3_store(database, signed=True) as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys,
        closing(SessionDriver(store=store, content_key_provider=keys, worker_level=3)) as replacement,
    ):
        recovery.setattr(os, "kill", unexpected_signal)
        recovery.setattr(os, "killpg", unexpected_signal)
        assert replacement.start(SESSION_ID, _local_command_agent(), config, None).result(timeout=30).final_output == "done"

    assert (tmp_path / "launched").read_text(encoding="utf-8") == "started\n"
    with open_w3_reader(database, key_state, signed=True) as observer:
        observer.verify_ledger(SESSION_ID)
        snapshot = observer.read_state(SESSION_ID)
        assert snapshot[1][: len(original_prefix)] == original_prefix
        records = logical_records(observer)
        original = [record for record in records if record.operation_id == plan.operation_id]
        assert [record.kind for record in original if record.kind != "op_prepared"] == ["op_planned", "op_started", "op_unknown"]
        unknown = original[-1]
        assert unknown.payload["reason"] == "worker lost before durable result"
        assert unknown.payload["retry"] == "stop" and unknown.attempt == 1
        assert next(row.writer_epoch for row in snapshot[1] if row.record.record_id == unknown.record_id) > original_epoch
        assert thread_status(None, SESSION_ID, store=observer, snapshot=snapshot, pending=False)["unconfirmedCount"] == 1


@pytest.mark.persistent_store
@pytest.mark.parametrize("cancel_reply", ["accepted", "unknown"])
def test_w3_unconfirmed_cancel_keeps_late_exit_audit_only(database: Database, tmp_path: Path, cancel_reply: str) -> None:
    install_w3_store(database, signed=True)
    key_state = tmp_path / "keys.sqlite"
    registry = tmp_path / "execution-registry"
    provider = _UnconfirmedCancelProvider(registry, cancel_reply)
    with open_w3_driver(database, key_state, provider, signed=True) as (driver, agent, config):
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
        assert all(result["operation_id"] != binding.operation_id for result in terminal.payload["adopted_results"])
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
    with open_w3_reader(database, key_state, signed=True) as observer:
        observer.verify_ledger(SESSION_ID)
        source = observer.read(SESSION_ID).records
        after = logical_records(observer)
        receipts = {record.payload["input"]["input_id"]: record.payload for record in after if record.kind == "input_applied"}
        assert receipts[missing_acceptance.input_id]["disposition"] == "rejected"
        assert receipts[missing_acceptance.input_id]["reason"] == "provider_result_invalid"
        assert receipts[wrong_environment_generation.input_id]["disposition"] == "rejected"
        assert receipts[wrong_environment_generation.input_id]["reason"] == "provider_result_invalid"
        assert receipts[late.input_id]["disposition"] == "applied"
        for item in (missing_acceptance, wrong_environment_generation, late):
            (retained,) = [
                row.record.payload
                for row in source
                if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == item.input_id
            ]
            assert retained["input_proof"]["signature"] and retained["input"]["admission_proof"] is not None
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
        assert observer.read_state(SESSION_ID)[0].active_turn_id is None

    assert len(provider.submissions) == 1 and provider.cancellations == [original_handle]
    assert not provider.lookups and _read_registry(registry) == [entry]
