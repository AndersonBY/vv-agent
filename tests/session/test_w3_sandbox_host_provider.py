"""Exercise the Sandbox Host adapter through public level-3 managed workers."""

from __future__ import annotations

import json
import multiprocessing
import signal
from collections.abc import Callable
from dataclasses import replace
from multiprocessing.connection import Connection
from pathlib import Path
from threading import Event
from time import monotonic
from typing import Any, cast

import pytest

from tests.sim.world import Choices
from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256
from vv_agent.kernel._content import ContentRef, Principal
from vv_agent.kernel._context import TOOL_OUTCOME_UNKNOWN_CONTENT
from vv_agent.kernel._hydration import reference_digest
from vv_agent.run_handle import RunHandle
from vv_agent.runtime.cancellation import CancellationToken
from vv_agent.runtime.hooks import BaseRuntimeHook, BeforeToolCallEvent
from vv_agent.runtime.remote_environment import SandboxHostCommandProvider, W3HostTransport
from vv_agent.session.app_server import thread_status
from vv_agent.session.environments import EnvironmentCapabilities, LookupBinding, LookupStatus, ProviderLookupResult
from vv_agent.session.providers import Accepted, Definitive, Outcome, Provider, Unknown
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.runtime import Runtime, RuntimeNotReady, TrustedEnvironmentBinding
from vv_agent.session.store import Lease, SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.timing import Clock, ThreadInvoker
from vv_agent.types import ToolCall, ToolResultStatus
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    SESSION_ID,
    TENANT_ID,
    _binding,
    _CommandEnvironment,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
)

_COMMAND = {"command": "printf 'host-probe'", "timeout_seconds": 7}
_NO_START = ["host_attempt_1_prohibited", "host_w3_no_start_sha256:" + "1" * 64]
_ADMISSION_PENDING = ["host_original_admission_pending"]
_LOOKUP_CONTROL_CUTS = [
    ("suspend", "running", None),
    ("suspend", "exited", None),
    ("cancel", "running", "exited"),
    ("cancel", "running", "unknown"),
    ("cancel", "exited", None),
    ("cancel", "unknown", None),
    ("lease_lost", "exited", None),
]


class _Host:
    def __init__(self, receipt: Path, *, timeout_seconds: int = 7) -> None:
        self.receipt = receipt
        self.timeout_seconds = timeout_seconds
        self.actions: list[str] = []
        self.status = "running"
        self.finish_after_queries = False
        self.queried = Event()
        self.alter: Callable[[dict[str, Any]], None] | None = None

    def __call__(self, *, execution_id, action, binding, command_spec, yield_time_ms=None):
        self.actions.append(action)
        assert execution_id == binding["execution_id"]
        if action == "start":
            assert binding["operational_policy"] == _binding().operational_policy
            assert command_spec == {
                "command_text": _COMMAND["command"],
                "argv": [],
                "cwd": "/workspace",
                "stdin_base64": None,
                "stdin_mode": "none",
                "secret_ref_names": [],
                "limits": {"wall_time_ms": self.timeout_seconds * 1000, "output_bytes": 65536},
            }
            destination = self.receipt
            if binding["attempt"] == 2:
                assert self.status == "not_started"
                assert json.loads(self.receipt.read_text()) | {"attempt": 2} == binding
                destination = self.receipt.with_suffix(".retry")
            with destination.open("x") as result:
                json.dump(binding, result)
            destination.with_suffix(destination.suffix + ".window").write_text(str(yield_time_ms))
        else:
            assert command_spec is None and yield_time_ms is None
            expected = self.receipt if binding["attempt"] == 1 else self.receipt.with_suffix(".retry")
            assert json.loads(expected.read_text()) == binding
        status = "exited" if self.finish_after_queries and len(self.actions) >= 2 else self.status
        if action == "start":
            status = "accepted"
        if action == "initial" and binding["attempt"] == 2:
            status = "exited"
        reply: dict[str, Any] = {
            "contract_version": 1,
            "binding": binding,
            "status": status,
            "evidence": ["host_original_admitted" if status == "accepted" else f"test-host:{status}"],
        }
        if status == "not_started":
            reply["evidence"] = list(_NO_START)
        if action == "initial" and status in {"running", "exited"}:
            result = {
                "yield_time_ms": int(expected.with_suffix(expected.suffix + ".window").read_text()),
                "output": "host-probe",
                "truncated": False,
            }
            if status == "exited":
                result["exit_code"] = 0
            reply.update(initial=result, evidence=["host_original_initial_observation"])
            self.queried.set()
        elif status == "exited":
            reply["result"] = {"exit_code": 0, "output": "host-probe", "truncated": False}
        if self.alter is not None:
            self.alter(reply)
        return reply


def _provider(
    database: Database, key_state: Path, host: W3HostTransport, store: SessionStore, *, signed: bool = False
) -> SandboxHostCommandProvider:
    created = store.read(SESSION_ID, limit=1).records[0].record
    capabilities = _binding().capabilities
    return SandboxHostCommandProvider(
        principal=Principal.from_dict(created.payload["principal"]),
        session_id=SESSION_ID,
        runtime_id=capabilities.environment_id,
        generation=capabilities.generation,
        open_store=lambda: open_w3_reader(database, key_state, signed=signed),
        execute=host,
    )


def _factory(database: Database, key_state: Path, host: W3HostTransport) -> Callable[[SessionStore], Provider]:
    return lambda store: _provider(database, key_state, host, store)


def _await_terminal(driver: SessionDriver, handle: RunHandle, host: _Host) -> None:
    assert host.queried.wait(20), "managed worker did not perform the due Host query"
    deadline = monotonic() + 20
    pause = Event()
    while monotonic() < deadline:
        if any(
            item.record.kind == "turn_ended" and item.record.turn_id == handle.run_id
            for item in driver.store.read(SESSION_ID).records
        ):
            return
        pause.wait(0.02)
    raise AssertionError("managed worker did not commit the queried turn result")


def _lose_worker(database: Database, key_state: Path, receipt: Path, pipe: Connection, *, signed: bool = False) -> None:
    def cut(_runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "after_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            pipe.send(("accepted", receipt.exists()))
            Event().wait(90)
            raise AssertionError("worker did not exit before committing")

    with (
        pipe,
        open_w3_driver(
            database,
            key_state,
            None,
            signed=signed,
            provider_factory=lambda store: _provider(database, key_state, _Host(receipt), store, signed=signed),
            command=_COMMAND,
            on_hook=cut,
        ) as (driver, agent, config),
    ):
        driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=90)


def _kill_after_host_acceptance(database: Database, key_state: Path, receipt: Path, *, signed: bool = False) -> None:
    context = multiprocessing.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=_lose_worker, args=(database, key_state, receipt, write), kwargs={"signed": signed})
    with read, write:
        process.start()
        write.close()
        try:
            assert read.poll(45), "first worker did not reach the Host acceptance cut"
            assert read.recv() == ("accepted", True)
        finally:
            if process.is_alive():
                process.kill()
            process.join(10)
    assert process.exitcode == -signal.SIGKILL
    process.close()


@pytest.mark.persistent_store
@pytest.mark.parametrize("lookup_status", ["running", "unknown", "not_started"])
def test_sandbox_host_worker_recovers_accepted_execution(database: Database, tmp_path: Path, lookup_status: str) -> None:
    install_w3_store(database)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    _kill_after_host_acceptance(database, key_state, receipt)
    with open_store(database) as store, store.atomic():
        store._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")

    host = _Host(receipt)
    host.status = lookup_status
    host.finish_after_queries = lookup_status == "running"
    live = _binding()
    if lookup_status == "running":
        live.operational_policy["network_policy_digest"] = "a" * 64
    environment = _CommandEnvironment(live, LocalWorkspaceBackend(tmp_path / "replacement"))

    def measure_unavailable() -> TrustedEnvironmentBinding:
        raise RuntimeNotReady(100)

    def bind_recovery_only(_store: SessionStore, runtime: Runtime, _lease: Lease) -> None:
        runtime.trusted_environment_binding = None
        runtime.measure_turn_environment = measure_unavailable

    with open_w3_driver(
        database, key_state, None, resume=True, provider_factory=_factory(database, key_state, host), environment=environment
    ) as (
        driver,
        agent,
        config,
    ):
        if lookup_status != "not_started":
            driver.bind_runtime_claim = bind_recovery_only
        handle = driver.start(SESSION_ID, agent, config, None)
        if lookup_status != "unknown":
            _await_terminal(driver, handle, host)
        result = handle.result(timeout=30)
        records = logical_records(driver.store)

    if lookup_status == "unknown":
        assert host.actions == ["lookup"]
        assert not environment.scopes
        (unknown,) = [record for record in records if record.kind == "op_unknown"]
        assert unknown.payload["retry"] == "stop"
        assert unknown.payload["observation"]["lookup_status"] == "unknown"
        assert unknown.payload["observation"]["active_interval_missing"] is True
        assert not receipt.with_suffix(".retry").exists()
        return

    assert result.final_output == "done"
    assert result.raw_result.cycles[0].tool_results[0].content == "host-probe"
    if lookup_status == "not_started":
        assert host.actions == ["lookup", "start", "initial"]
        original = json.loads(receipt.read_text())
        assert json.loads(receipt.with_suffix(".retry").read_text()) == original | {"attempt": 2}
        operation = [record for record in records if record.operation_id == original["operation_id"]]
        assert [record.attempt for record in operation if record.kind == "op_started"] == [1, 2]
        (unknown,) = [record for record in operation if record.kind == "op_unknown"]
        assert unknown.payload["retry"] == "retry"
        assert unknown.payload["observation"]["lookup_evidence"] == _NO_START
        (terminal,) = [record for record in operation if record.kind == "op_completed"]
        assert terminal.attempt == 2
        with open_w3_reader(database, key_state) as store:
            provider = _provider(database, key_state, host, store)
        original.pop("operational_policy")
        retry_binding = LookupBinding.from_dict(original | {"attempt": 2})
        assert provider.lookup(retry_binding.execution_id, retry_binding).status is LookupStatus.UNKNOWN
        return

    assert host.actions == ["lookup", "initial"]
    assert not environment.scopes
    execution_id = json.loads(receipt.read_text())["execution_id"]
    (parked,) = [record for record in records if record.kind == "op_parked"]
    (terminal,) = [record for record in records if record.kind == "op_completed" and record.operation_id == parked.operation_id]
    acceptance = f"sandbox-host:accepted:{execution_id}"
    assert parked.payload["handle"]["evidence"] == [acceptance]
    assert "execution_id" not in parked.payload["handle"]
    assert acceptance in terminal.payload["evidence"]


@pytest.mark.persistent_store
@pytest.mark.parametrize("lookup_status", ["running", "exited", "unknown", "not_started"])
def test_sandbox_host_recovers_lost_start_reply_in_the_live_worker(
    database: Database, tmp_path: Path, lookup_status: str
) -> None:
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    host = _Host(receipt)
    host.status = lookup_status

    def execute(**request):
        response = host(**request)
        if request["action"] == "start" and request["binding"]["attempt"] == 1:
            assert response["status"] == "accepted"
            raise RuntimeError("Host START reply was lost after admission")
        return response

    with open_w3_driver(
        database,
        key_state,
        None,
        signed=True,
        provider_factory=lambda store: _provider(database, key_state, execute, store, signed=True),
        command=_COMMAND,
    ) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        if lookup_status in {"running", "not_started"}:
            _await_terminal(driver, handle, host)
        result = handle.result(timeout=30)
        records = logical_records(driver.store)
        source = driver.store.read(SESSION_ID).records
        driver.store.verify_ledger(SESSION_ID)

    original = json.loads(receipt.read_text())
    command = [record for record in records if record.operation_id == original["operation_id"]]
    starts = [record.attempt for record in command if record.kind == "op_started"]
    observations = [
        record for record in records if record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence"
    ]
    if lookup_status == "unknown":
        assert not observations
    else:
        (observation,) = observations
        assert observation.payload["disposition"] == "applied"
        lookup = observation.payload["input"]["payload"]["provider_lookup"]
        assert lookup["status"] == lookup_status
        assert lookup["binding"] == {key: value for key, value in original.items() if key != "operational_policy"}
        epochs = {row.record.record_id: row.writer_epoch for row in source}
        first_start = next(record for record in command if record.kind == "op_started")
        assert epochs[observation.record_id] == epochs[first_start.record_id]
    if lookup_status == "not_started":
        assert host.actions == ["start", "lookup", "start", "initial"]
        assert starts == [1, 2]
        assert json.loads(receipt.with_suffix(".retry").read_text()) == original | {"attempt": 2}
        (unknown,) = [record for record in command if record.kind == "op_unknown"]
        assert unknown.payload["retry"] == "retry"
        assert unknown.payload["observation"]["lookup_evidence"] == _NO_START
        assert result.raw_result.cycles[0].tool_results[0].content == "host-probe"
        return

    assert starts == [1]
    assert not receipt.with_suffix(".retry").exists()
    if lookup_status == "unknown":
        assert host.actions == ["start", "lookup"]
        assert command[-1].kind == "op_unknown"
        assert command[-1].payload["retry"] == "stop"
        assert command[-1].payload["observation"]["lookup_status"] == "unknown"
        assert command[-1].payload["observation"]["active_interval_missing"] is False
        (terminal,) = [record for record in records if record.kind == "turn_ended"]
        assert terminal.payload["unconfirmed_operations"] == [original["operation_id"]]
        return

    assert command[-1].kind == "op_completed", (host.actions, command[-1].payload)
    (tool_result,) = result.raw_result.cycles[0].tool_results
    acceptance = f"sandbox-host:accepted:{original['execution_id']}"
    assert acceptance in command[-1].payload["evidence"]
    if lookup_status == "running":
        assert host.actions == ["start", "lookup", "initial"]
        (parked,) = [record for record in command if record.kind == "op_parked"]
        assert parked.payload["handle"]["evidence"] == [acceptance]
        assert tool_result.metadata["session_id"] == original["execution_id"]
    else:
        assert host.actions == ["start", "lookup"]
        assert tool_result.content == "host-probe"
        assert tool_result.metadata["exit_code"] == 0


@pytest.mark.persistent_store
@pytest.mark.parametrize("case", ["delayed_exit", "unconfirmed", "wrong_binding", "other_provider", "cancelled"])
def test_sandbox_host_only_rechecks_authenticated_pending_admission(database: Database, tmp_path: Path, case: str) -> None:
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    timeout_seconds = 30 if case == "delayed_exit" else 7
    host = _Host(receipt, timeout_seconds=timeout_seconds)
    token = CancellationToken()
    admitted_at: float | None = None
    lookups = 0
    lookup_epochs: list[int] = []

    def execute(**request):
        nonlocal admitted_at, lookups
        action = request["action"]
        if action == "start":
            assert host(**request)["status"] == "accepted"
            admitted_at = monotonic()
            raise RuntimeError("Host START reply lost after admission")

        assert action == "lookup"
        assert admitted_at is not None
        lookups += 1
        if case == "delayed_exit":
            with open_w3_reader(database, key_state, signed=True) as reader:
                _, epoch, _ = reader.lease_status(SESSION_ID)
            lookup_epochs.append(epoch)
        confirmed = case == "delayed_exit" and monotonic() - admitted_at >= 11
        host.status = "exited" if confirmed else "unknown"
        reply = host(**request)
        if confirmed or (case == "unconfirmed" and lookups == 2):
            return reply
        if case == "cancelled" and lookups == 2:
            token.cancel("cancel")
            return reply | {"status": "not_started", "evidence": _NO_START}
        reply["evidence"] = _ADMISSION_PENDING
        if case == "wrong_binding":
            reply["binding"] = dict(reply["binding"], generation=reply["binding"]["generation"] + 1)
        return reply

    class OtherProvider:
        def __init__(self, provider: SandboxHostCommandProvider) -> None:
            self._provider = provider

        def __getattr__(self, name: str) -> Any:
            return getattr(self._provider, name)

        def __deepcopy__(self, _memo: dict[int, Any]) -> OtherProvider:
            return self

    def provider_factory(store: SessionStore) -> Provider:
        provider = _provider(database, key_state, execute, store, signed=True)
        return cast(Provider, OtherProvider(provider)) if case == "other_provider" else provider

    with open_w3_driver(
        database,
        key_state,
        None,
        signed=True,
        provider_factory=provider_factory,
        command=_COMMAND | {"timeout_seconds": timeout_seconds},
    ) as (
        driver,
        agent,
        config,
    ):
        config.cancellation_token = token
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)
        driver.store.verify_ledger(SESSION_ID)

    operation = json.loads(receipt.read_text())["operation_id"]
    command = [record for record in records if record.operation_id == operation]
    assert [record.attempt for record in command if record.kind == "op_started"] == [1]
    assert host.actions == ["start", *["lookup"] * lookups]
    if case == "delayed_exit":
        assert lookups >= 2
        assert lookup_epochs == sorted(set(lookup_epochs)) and len(lookup_epochs) == lookups
        assert command[-1].kind == "op_completed"
        assert result.raw_result.cycles[0].tool_results[0].content == "host-probe"
        (observation,) = [
            record
            for record in records
            if record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence"
        ]
        assert observation.payload["input"]["payload"]["provider_lookup"]["status"] == "exited"
        return
    assert lookups == (2 if case in {"unconfirmed", "cancelled"} else 1)
    assert command[-1].kind == "op_unknown"
    assert command[-1].payload["retry"] == "stop"
    assert not any(record.kind == "op_parked" for record in command)


@pytest.mark.persistent_store
@pytest.mark.parametrize("seed", [14, 1, 7, 9, 5, 19, 0])
def test_sandbox_host_retains_verified_lookup_during_turn_control(
    database: Database, tmp_path: Path, seed: int, record_property: Callable[[str, object], None]
) -> None:
    choices = Choices(seed)
    control, status, stop_status = choices.choose("w3/lookup-control-cut", _LOOKUP_CONTROL_CUTS)
    record_property("w3_lookup_control_schedule", json.dumps({"seed": seed, "decisions": choices.trace}, sort_keys=True))
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    host = _Host(receipt)
    lookup_entered, control_seen = Event(), Event()
    observed_controls: list[str | None] = []

    class ControlCutInvoker(ThreadInvoker):
        def invoke(
            self,
            callback: Callable[[], Outcome],
            *,
            timeout: float,
            token: CancellationToken,
            cancellation_grace: float,
            clock: Clock,
        ) -> Outcome:
            if host.actions == ["start"]:

                def signal_control() -> None:
                    observed_controls.append(token.reason)
                    control_seen.set()

                token.on_cancel(signal_control)
            return super().invoke(callback, timeout=timeout, token=token, cancellation_grace=cancellation_grace, clock=clock)

    def execute(**request):
        action = request["action"]
        if action == "start":
            assert host(**request)["status"] == "accepted"
            raise RuntimeError("Host START reply lost after admission")
        if action == "lookup" and not lookup_entered.is_set():
            host.status = status
            reply = host(**request)
            lookup_entered.set()
            assert control_seen.wait(10), "the original lookup never observed its control or lease loss"
            return reply
        if action == "lookup":
            assert control == "lease_lost"
            host.status = "unknown"
            return host(**request)
        assert action == "stop" and stop_status is not None
        host.status = stop_status
        return host(**request)

    with open_w3_driver(
        database,
        key_state,
        None,
        signed=True,
        provider_factory=lambda store: _provider(database, key_state, execute, store, signed=True),
        command=_COMMAND,
    ) as (driver, agent, config):
        original_factory = driver.runtime_factory
        assert original_factory is not None

        def runtime_factory(*args):
            runtime = original_factory(*args)
            runtime.invoker = ControlCutInvoker()
            runtime.cancellation_grace = 2
            return runtime

        driver.runtime_factory = runtime_factory
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        assert lookup_entered.wait(20), "the worker did not query the original admission"
        if control == "lease_lost":
            with open_store(database) as store, store.atomic():
                store._rows(
                    "UPDATE sk_session SET lease_until_ms=0 WHERE tenant_id=%s AND session_id=%s", (TENANT_ID, SESSION_ID)
                )
        else:
            driver.push(
                SESSION_ID,
                InboxItem(f"cut-{control}", "control", {"action": control}, handle.run_id),
                actor_subject_id="run-handle",
            )
        assert control_seen.wait(15) and observed_controls == [control]
        if control == "suspend":
            deadline = monotonic() + 20
            while True:
                records = logical_records(driver.store)
                kinds = {record.kind for record in records if "/tool/" in (record.operation_id or "")}
                if kinds & {"op_parked", "op_completed", "op_unknown"}:
                    break
                assert monotonic() < deadline, "the suspended turn did not settle its incoming observation"
                Event().wait(0.02)
        else:
            handle.result(timeout=30)
            records = logical_records(driver.store)
        source = driver.store.read(SESSION_ID).records
        driver.store.verify_ledger(SESSION_ID)

    original = json.loads(receipt.read_text())
    operation_id = original["operation_id"]
    command = [record for record in records if record.operation_id == operation_id]
    (started,) = [record for record in command if record.kind == "op_started"]
    assert started.attempt == 1
    assert host.actions == ["start", "lookup"] + (["lookup"] if control == "lease_lost" else ["stop"] if stop_status else [])
    observations = [
        record for record in records if record.kind == "input_applied" and record.payload["input"]["kind"] == "provider_evidence"
    ]
    if status == "unknown" or control == "lease_lost":
        assert not observations
    else:
        (applied,) = observations
        assert applied.payload["disposition"] == "applied"
        lookup = applied.payload["input"]["payload"]["provider_lookup"]
        assert lookup["status"] == status
        assert lookup["binding"] == {key: value for key, value in original.items() if key != "operational_policy"}
        assert next(row.record for row in source if row.record.record_id == applied.record_id).payload["input_proof"]["signature"]
        control_record = next(
            record
            for record in records
            if record.kind == "input_applied" and record.payload["input"]["input_id"] == f"cut-{control}"
        )
        assert records.index(control_record) < records.index(applied)
    if control == "suspend":
        assert not any(record.kind == "turn_ended" for record in records)
        assert command[-1].kind == ("op_parked" if status == "running" else "op_completed")
        if status == "running":
            assert command[-1].payload["handle"]["job_id"] == original["execution_id"]
        else:
            assert command[-1].payload["context"] == "normal" and command[-1].payload["result"]["content"] == "host-probe"
        return
    (terminal,) = [record for record in records if record.kind == "turn_ended"]
    if control == "cancel":
        assert terminal.payload["status"] == "cancelled"
        assert not any(record.kind == "op_parked" for record in command)
        assert all(item["operation_id"] != operation_id for item in terminal.payload["adopted_results"])
    if control == "lease_lost":
        epochs = {row.record.record_id: row.writer_epoch for row in source}
        assert epochs[command[-1].record_id] > epochs[started.record_id]
    if control == "lease_lost" or status == "unknown" or stop_status == "unknown":
        assert command[-1].kind == "op_unknown" and command[-1].payload["retry"] == "stop"
        assert terminal.payload["unconfirmed_operations"] == [operation_id]
    else:
        assert command[-1].kind == "op_completed" and command[-1].payload["context"] == "audit"
        assert command[-1].payload["result"]["metadata"]["exit_code"] == 0
        assert terminal.payload["unconfirmed_operations"] == []


@pytest.mark.persistent_store
def test_sandbox_host_pending_lookup_keeps_original_deadline_after_takeover(database: Database, tmp_path: Path) -> None:
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    _kill_after_host_acceptance(database, key_state, receipt, signed=True)
    with open_store(database) as store, store.atomic():
        store._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")
    # The original seven-second command and ten-second Host allowance both elapse.
    Event().wait(17.05)
    host = _Host(receipt)
    host.status = "unknown"
    host.alter = lambda reply: reply.update(evidence=_ADMISSION_PENDING)

    with open_w3_driver(
        database,
        key_state,
        None,
        signed=True,
        resume=True,
        provider_factory=lambda store: _provider(database, key_state, host, store, signed=True),
    ) as (driver, agent, config):
        driver.start(SESSION_ID, agent, config, None).result(timeout=30)
        records = logical_records(driver.store)
        source = driver.store.read(SESSION_ID).records
        driver.store.verify_ledger(SESSION_ID)

    assert host.actions == ["lookup"]
    operation = json.loads(receipt.read_text())["operation_id"]
    command = [record for record in records if record.operation_id == operation]
    assert [record.kind for record in command] == ["op_planned", "op_prepared", "op_started", "op_unknown"]
    started, unknown = command[-2:]
    epochs = {row.record.record_id: row.writer_epoch for row in source}
    assert epochs[started.record_id] < epochs[unknown.record_id]
    assert unknown.payload["retry"] == "stop"
    assert unknown.payload["observation"]["lookup_evidence"] == _ADMISSION_PENDING


@pytest.mark.persistent_store
def test_sandbox_host_recovery_preserves_old_binding_after_generation_cutover(
    database: Database, tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "old-host-acceptance"
    _kill_after_host_acceptance(database, key_state, receipt, signed=True)

    accepted = json.loads(receipt.read_text())
    frozen_policy = accepted["operational_policy"]
    original = LookupBinding.from_dict({key: value for key, value in accepted.items() if key != "operational_policy"})
    old = _binding()
    with open_w3_reader(database, key_state, signed=True) as before:
        before.verify_ledger(SESSION_ID)
        state, source, _ = before.read_state(SESSION_ID)
        turn_id = state.active_turn_id
        assert turn_id is not None and not state.turns[turn_id].ended
        command = [row for row in source if row.record.operation_id == original.operation_id]
        assert [row.record.kind for row in command] == ["op_planned", "op_prepared", "op_started"]
        first_epoch = command[-1].writer_epoch
        old_turn = state.turns[turn_id].start
        retained_turn = next(record for record in logical_records(before) if record.record_id == old_turn.record_id)
        assert frozen_policy == old.operational_policy
        assert (original.environment_id, original.generation) == (old.capabilities.environment_id, old.capabilities.generation)
        assert retained_turn.payload["environment"] == old.capabilities.to_dict() | {
            "descriptor": old.descriptor,
            "operational_policy": old.operational_policy,
        }

    capabilities = old.capabilities.to_dict()
    capabilities.pop("capabilities_digest")
    capabilities["environment_id"] = "env-command-2"
    capabilities["generation"] = original.generation + 1
    isolation_digest = canonical_json_sha256({"profile": "replacement"})
    live = replace(
        old,
        capabilities=EnvironmentCapabilities.create(**capabilities),
        operational_policy=old.operational_policy | {"isolation_policy_digest": isolation_digest},
    )
    environment = _CommandEnvironment(live, LocalWorkspaceBackend(tmp_path / "replacement"))
    host = _Host(tmp_path / "new-host-acceptance")
    lookups: list[tuple[str, LookupBinding, LookupStatus]] = []
    recovery_epochs: list[int] = []

    class RecordingProvider(SandboxHostCommandProvider):
        def lookup(self, execution_id: str, binding: LookupBinding) -> ProviderLookupResult:
            result = super().lookup(execution_id, binding)
            lookups.append((execution_id, binding, result.status))
            return result

    def bind_replacement(store: SessionStore, runtime: Runtime, lease: Lease) -> None:
        assert lease.session_id == SESSION_ID and lease.epoch > first_epoch
        recovery_epochs.append(lease.epoch)
        created = store.read(SESSION_ID, limit=1).records[0].record
        runtime.trusted_environment_binding = live
        runtime.providers["bash"] = RecordingProvider(
            principal=Principal.from_dict(created.payload["principal"]),
            session_id=SESSION_ID,
            runtime_id=live.capabilities.environment_id,
            generation=live.capabilities.generation,
            open_store=lambda: open_w3_reader(database, key_state, signed=True),
            execute=host,
        )

    with open_w3_driver(database, key_state, None, signed=True, resume=True, environment=environment) as (
        driver,
        agent,
        config,
    ):
        driver.bind_runtime_claim = bind_replacement
        handle = driver.start(SESSION_ID, agent, config, None)
        assert handle.run_id == turn_id
        # Let the killed worker's real database lease expire without changing its row.
        result = handle.result(timeout=90)

    assert lookups == [(original.execution_id, original, LookupStatus.UNKNOWN)]
    assert environment.scopes == [] and host.actions == [] and not host.receipt.exists()
    assert json.loads(receipt.read_text()) == accepted and not receipt.with_suffix(".retry").exists()
    with open_w3_reader(database, key_state, signed=True) as observer:
        observer.verify_ledger(SESSION_ID)
        snapshot = observer.read_state(SESSION_ID)
        visible = thread_status(None, SESSION_ID, store=observer, snapshot=snapshot, pending=False)
        records = logical_records(observer)

    operation = [record for record in records if record.operation_id == original.operation_id]
    assert [record.kind for record in operation] == ["op_planned", "op_prepared", "op_started", "op_unknown"]
    unknown = operation[-1]
    assert unknown.attempt == 1 and unknown.payload["retry"] == "stop"
    assert unknown.payload["observation"]["lookup_status"] == "unknown"
    assert unknown.payload["observation"]["lookup_evidence"] == ["sandbox-host:lookup-unconfirmed"]
    (terminal,) = [record for record in records if record.kind == "turn_ended"]
    assert terminal.turn_id == turn_id and terminal.payload["unconfirmed_operations"] == [original.operation_id]
    assert visible["unconfirmedCount"] == 1
    assert result.final_output == "done"
    latest_model = next(
        record for record in reversed(records) if record.kind == "op_planned" and record.payload["op_kind"] == "model"
    )
    (tool_message,) = [
        message for message in latest_model.payload["request"]["messages"] if message.get("tool_call_id") == "bash-1"
    ]
    assert tool_message["content"] == TOOL_OUTCOME_UNKNOWN_CONTENT
    record_property(
        "w3_generation_recovery",
        json.dumps(
            {
                "old_binding": accepted,
                "new_environment_id": live.capabilities.environment_id,
                "new_generation": live.capabilities.generation,
                "new_operational_policy": live.operational_policy,
                "old_lease_epoch": first_epoch,
                "recovery_epochs": recovery_epochs,
                "attachment_count": len(environment.scopes),
                "provider_lookup_status": lookups[0][2].value,
                "host_lookup_count": host.actions.count("lookup"),
                "old_start_count": 1,
                "new_start_count": host.actions.count("start"),
                "terminal_status": terminal.payload["status"],
                "unconfirmed_count": visible["unconfirmedCount"],
                "tool_result": json.loads(tool_message["content"]),
            },
            sort_keys=True,
        ),
    )


@pytest.mark.persistent_store
@pytest.mark.parametrize("supported", [True, False], ids=["ready", "unsupported"])
def test_sandbox_host_waits_for_a_fresh_measurement_before_starting_a_turn(
    database: Database, tmp_path: Path, supported: bool
) -> None:
    install_w3_store(database)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    host = _Host(receipt)
    attempted, ready = Event(), Event()
    refusal = RuntimeError("The Host does not support the requested W3 attachment profile")

    def measure() -> TrustedEnvironmentBinding:
        if not ready.is_set():
            attempted.set()
            raise RuntimeNotReady(100)
        if not supported:
            raise refusal
        return _binding()

    def bind_claim(_store: SessionStore, runtime: Runtime, _lease: Lease) -> None:
        runtime.trusted_environment_binding = None
        runtime.measure_turn_environment = measure

    with open_w3_driver(database, key_state, None, provider_factory=_factory(database, key_state, host), command=_COMMAND) as (
        driver,
        agent,
        config,
    ):
        driver.bind_runtime_claim = bind_claim
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        assert attempted.wait(20)
        assert not host.actions
        assert all(row.record.kind != "turn_started" for row in driver.store.read(SESSION_ID).records)
        ready.set()
        if supported:
            _await_terminal(driver, handle, host)
            assert handle.result(timeout=30).final_output == "done"
            assert host.actions == ["start", "initial"]
        else:
            with pytest.raises(RuntimeError) as error:
                handle.result(timeout=30)
            assert error.value is refusal
            assert all(row.record.kind not in {"turn_started", "op_started"} for row in driver.store.read(SESSION_ID).records)
            assert not host.actions


@pytest.mark.persistent_store
@pytest.mark.parametrize("lookup_status", ["not_started", "unknown"])
def test_sandbox_host_defers_command_attachment_until_original_lookup(
    database: Database, tmp_path: Path, lookup_status: str
) -> None:
    install_w3_store(database, signed=True)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-lookup"

    class DeferredEnvironment(_CommandEnvironment):
        def _attach_w3_command(self, descriptor, *, principal, session_id):
            if not receipt.exists():
                raise RuntimeNotReady(100)
            return self.attach(descriptor, principal=principal, session_id=session_id)

    class UnstartedHost(_Host):
        def __call__(self, *, execution_id, action, binding, command_spec, yield_time_ms=None):
            if action == "lookup" and not receipt.exists():
                assert not self.actions
                assert binding["attempt"] == 1
                with open_w3_reader(database, key_state, signed=True) as reader:
                    reader.verify_ledger(SESSION_ID)
                    command = [
                        row for row in reader.read(SESSION_ID).records if row.record.operation_id == binding["operation_id"]
                    ]
                    assert [row.record.kind for row in command] == ["op_planned", "op_prepared", "op_started"]
                    _, epoch, remaining_ms = reader.lease_status(SESSION_ID)
                    assert epoch > command[-1].writer_epoch and remaining_ms > 0
                # Retain the lookup binding for the test Host's no-start proof, before any start.
                receipt.write_text(json.dumps(binding))
            return super().__call__(
                execution_id=execution_id, action=action, binding=binding, command_spec=command_spec, yield_time_ms=yield_time_ms
            )

    host = UnstartedHost(receipt)
    host.status = lookup_status
    environment = DeferredEnvironment(_binding(), LocalWorkspaceBackend(tmp_path / "attached"))
    with open_w3_driver(
        database,
        key_state,
        None,
        signed=True,
        provider_factory=lambda store: _provider(database, key_state, host, store, signed=True),
        command=_COMMAND,
        environment=environment,
    ) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        if lookup_status == "not_started":
            _await_terminal(driver, handle, host)
        assert handle.result(timeout=30).final_output == "done"
        records = logical_records(driver.store)

    original = json.loads(receipt.read_text())
    command = [record for record in records if record.operation_id == original["operation_id"]]
    (unknown,) = [record for record in command if record.kind == "op_unknown"]
    assert unknown.payload["observation"]["lookup_status"] == lookup_status
    if lookup_status == "not_started":
        assert host.actions == ["lookup", "start", "initial"]
        assert json.loads(receipt.with_suffix(".retry").read_text()) == original | {"attempt": 2}
        assert unknown.payload["retry"] == "retry"
        assert [record.attempt for record in command if record.kind == "op_started"] == [1, 2]
        (completed,) = [record for record in command if record.kind == "op_completed"]
        assert completed.attempt == 2
    else:
        assert host.actions == ["lookup"]
        assert unknown.payload["retry"] == "stop"
        assert [record.kind for record in command] == ["op_planned", "op_prepared", "op_started", "op_unknown"]
    (terminal,) = [record for record in records if record.kind == "turn_ended"]
    assert terminal.turn_id == handle.run_id


@pytest.mark.persistent_store
def test_sandbox_host_binds_receipts_and_requires_terminal_stop(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    host = _Host(receipt)
    host.finish_after_queries = True
    with open_w3_driver(database, key_state, None, provider_factory=_factory(database, key_state, host), command=_COMMAND) as (
        driver,
        agent,
        config,
    ):
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        _await_terminal(driver, handle, host)
        result = handle.result(timeout=30)
        records = logical_records(driver.store)
    assert result.raw_result.cycles[0].tool_results[0].content == "host-probe"
    assert host.actions == ["start", "initial"]
    assert any(record.kind == "op_parked" for record in records)

    with open_w3_reader(database, key_state) as store:
        provider = _provider(database, key_state, host, store)
        retained = [row.record for row in store.read(SESSION_ID).records]
    (turn,) = [record for record in retained if record.kind == "turn_started"]
    policy_ref = ContentRef.from_dict(turn.payload["environment"]["operational_policy"])
    ref_digest = reference_digest(policy_ref)
    wire_binding = json.loads(receipt.read_text())
    wire_policy = wire_binding.pop("operational_policy")
    assert wire_policy == {
        "network_policy_digest": canonical_json_sha256({"network": "none"}),
        "isolation_policy_digest": canonical_json_sha256({"cpu_millis": 1000}),
    }
    clear_records = canonical_json_bytes([record.to_dict() for record in retained])
    for digest in wire_policy.values():
        assert digest != ref_digest and digest.encode() not in clear_records
    binding = LookupBinding.from_dict(wire_binding)
    host.finish_after_queries = False
    observation = provider.lookup(binding.execution_id, binding)
    assert observation.status is LookupStatus.RUNNING
    assert isinstance(observation.outcome, Accepted)
    handle = observation.outcome.handle
    initial = provider.query(handle)
    assert isinstance(initial, Definitive)
    assert initial.result["metadata"]["status"] == "running"
    assert initial.result["metadata"]["session_id"] == binding.execution_id
    assert set(handle["evidence"]).issubset(initial.evidence)
    host.alter = lambda reply: reply["initial"].update(output="start β", truncated=True)
    partial = provider.query(handle)
    assert isinstance(partial, Definitive)
    preview = json.loads(partial.result["content"])
    assert preview["status"] == "running" and preview["session_id"] == binding.execution_id
    assert "start β" in preview["output"] and "do not rerun" in preview["output"]
    assert partial.result["metadata"]["retention"]["status"] == "unavailable"
    assert partial.result.get("artifact") is None
    host.status = "exited"
    host.alter = lambda reply: reply["initial"].update(exit_code=7, output="head" + "x" * 13000 + "tail", truncated=True)
    partial_exit = provider.query(handle)
    assert isinstance(partial_exit, Definitive)
    assert partial_exit.result["metadata"]["exit_code"] == 7 and partial_exit.result["status_code"] == "ERROR"
    assert partial_exit.result["content"].startswith("head") and partial_exit.result["content"].endswith("tail")
    assert len(partial_exit.result["content"]) <= 12_000 and partial_exit.result.get("artifact") is None
    host.status = "running"
    host.alter = lambda reply: reply["initial"].update(yield_time_ms=0)
    assert isinstance(provider.query(handle), Unknown)
    host.alter = None
    assert isinstance(provider.cancel(handle), Unknown)
    assert host.actions[-1] == "stop"

    host.status = "exited"
    terminal = provider.cancel(handle)
    assert isinstance(terminal, Definitive)
    assert terminal.result["tool_call_id"] == "bash-1"
    assert set(handle["evidence"]).issubset(terminal.evidence)

    host.status = "not_started"
    for alter in (
        lambda reply: reply.update(contract_version=True),
        lambda reply: reply.update(native_command_id="untrusted"),
        lambda reply: reply.update(evidence=[""]),
        lambda reply: reply.update(evidence=["test-host:no-start"]),
        lambda reply: reply.update(evidence=[*_NO_START, "host_w3_no_start_sha256:" + "2" * 64]),
        lambda reply: reply.update(evidence=[_NO_START[0], "host_w3_no_start_sha256:" + "F" * 64]),
        lambda reply: reply.update(status="accepted", evidence=["host_original_admitted"]),
        lambda reply: reply["binding"].update(generation=float(binding.generation)),
        lambda reply: reply["binding"]["operational_policy"].update(network_policy_digest=ref_digest),
        lambda reply: reply["binding"]["operational_policy"].update(isolation_policy_digest=ref_digest),
    ):
        host.alter = alter
        assert provider.lookup(binding.execution_id, binding).status is LookupStatus.UNKNOWN

    host.alter = None
    assert provider.lookup(binding.execution_id, binding).status is LookupStatus.NOT_STARTED
    previous = list(host.actions)
    binding = replace(binding, request_digest="b" * 64)
    assert provider.lookup(binding.execution_id, binding).status is LookupStatus.UNKNOWN
    assert isinstance(provider.cancel(dict(handle, cancel_ref="untrusted")), Unknown)
    assert host.actions == previous


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    "case",
    ["valid", "wrong_binding", "wrong_action", "bad_proof", "bad_body_digest", "extra_field", "lost"],
)
def test_sandbox_host_routes_only_proven_start_rejection(database: Database, tmp_path: Path, case: str) -> None:
    install_w3_store(database)
    key_state = tmp_path / "keys.sqlite"
    evidence = ["host_start_prohibited", "host_w3_rejection_sha256:" + "a" * 64]
    body_digest = "b" * 64
    actions: list[str] = []
    bindings: list[LookupBinding] = []

    def execute(*, execution_id, action, binding, command_spec, yield_time_ms=None):
        # The transport double starts after authentication and exact signed-byte verification.
        actions.append(action)
        bindings.append(LookupBinding.from_dict({key: value for key, value in binding.items() if key != "operational_policy"}))
        assert execution_id == bindings[-1].execution_id
        if case == "lost":
            raise OSError("lost response")
        reply: dict[str, Any] = {
            "contract_version": 1,
            "binding": binding,
            "status": "rejected",
            "evidence": evidence,
            "rejection": {"action": "start", "code": "binding_mismatch", "body_sha256": body_digest},
        }
        if case == "wrong_binding":
            reply["binding"] = binding | {"generation": binding["generation"] + 1}
        elif case == "wrong_action":
            reply["rejection"]["action"] = "lookup"
        elif case == "bad_proof":
            reply["evidence"] = [evidence[0], evidence[1].upper()]
        elif case == "bad_body_digest":
            reply["rejection"]["body_sha256"] = body_digest.upper()
        elif case == "extra_field":
            reply["retryable"] = False
        return reply

    with open_w3_driver(database, key_state, None, provider_factory=_factory(database, key_state, execute), command=_COMMAND) as (
        driver,
        agent,
        config,
    ):
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)
        stored = [row.record for row in driver.store.read(SESSION_ID).records]

    assert actions == (["start"] if case == "valid" else ["start", "lookup"])
    binding = bindings[0]
    assert all(observed == binding for observed in bindings)
    operation = [record for record in records if record.operation_id == binding.operation_id]
    terminal_kind = "op_completed" if case == "valid" else "op_unknown"
    assert [record.kind for record in operation] == ["op_planned", "op_prepared", "op_started", terminal_kind]
    assert all(record.attempt == 1 for record in operation)
    terminal = operation[-1]
    if case != "valid":
        assert terminal.payload["retry"] == "stop"
        return

    (tool_result,) = result.raw_result.cycles[0].tool_results
    assert tool_result.tool_call_id == "bash-1"
    assert tool_result.status_code is ToolResultStatus.ERROR
    assert tool_result.error_code == "binding_mismatch"
    assert json.loads(tool_result.content)["retryable"] is False
    public_result = json.dumps(tool_result.to_dict())
    assert body_digest not in public_result and evidence[1] not in public_result
    assert terminal.payload["evidence"] == evidence
    (stored_terminal,) = [
        record for record in stored if record.operation_id == binding.operation_id and record.kind == "op_completed"
    ]
    assert type(stored_terminal.payload["evidence"]) is dict
    assert evidence[1] not in json.dumps(stored_terminal.payload)

    with open_w3_reader(database, key_state) as store:
        provider = _provider(database, key_state, execute, store)
        assert provider.lookup(binding.execution_id, binding).status is LookupStatus.UNKNOWN
    assert actions == ["start", "lookup"]


@pytest.mark.persistent_store
def test_sandbox_host_publishes_prepared_window_handle_after_park(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    host = _Host(receipt)

    class ImmediateObservation(BaseRuntimeHook):
        def before_tool_call(self, event: BeforeToolCallEvent) -> ToolCall:
            call = event.call
            return ToolCall(call.id, call.name, call.arguments | {"yield_time_ms": 0})

    with open_w3_driver(
        database, key_state, None, provider_factory=_factory(database, key_state, host), command=_COMMAND | {"yield_time_ms": 250}
    ) as (driver, agent, config):
        agent.hooks.append(ImmediateObservation())
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        _await_terminal(driver, handle, host)
        result = handle.result(timeout=30)
        records = logical_records(driver.store)
        stored = driver.store.read(SESSION_ID).records

    assert result.final_output == "done"
    assert host.actions == ["start", "initial"]
    assert receipt.with_suffix(".window").read_text() == "0"
    wire_binding = json.loads(receipt.read_text())
    wire_binding.pop("operational_policy")
    binding = LookupBinding.from_dict(wire_binding)
    operation = [record for record in records if record.operation_id == binding.operation_id]
    assert [record.kind for record in operation] == ["op_planned", "op_prepared", "op_started", "op_parked", "op_completed"]
    assert operation[0].payload["request"]["arguments"]["yield_time_ms"] == 250
    assert operation[1].payload["request"]["arguments"]["yield_time_ms"] == 0
    parked = next(record for record in stored if record.record.kind == "op_parked")
    assert parked.record.payload["poll_at_ms"] <= parked.created_ms
    result = operation[-1].payload["result"]
    body = json.loads(result["content"])
    assert (body["status"], body["session_id"], body["output"]) == ("running", binding.execution_id, "host-probe")
    assert result["directive"] == "continue"
    assert result["status_code"] == "SUCCESS"

    host.status = "exited"
    with open_w3_reader(database, key_state) as store:
        provider = _provider(database, key_state, host, store)
        assert provider.lookup(binding.execution_id, binding).status is LookupStatus.EXITED
        assert logical_records(store) == records
