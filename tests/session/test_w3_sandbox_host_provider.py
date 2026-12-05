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
from typing import Any

import pytest

from vv_agent.kernel._content import Principal
from vv_agent.run_handle import RunHandle
from vv_agent.runtime.remote_environment import SandboxHostCommandProvider, W3HostTransport
from vv_agent.session.environments import LookupBinding, LookupStatus
from vv_agent.session.providers import Accepted, Definitive, Provider, Unknown
from vv_agent.session.records import Record
from vv_agent.session.runtime import Runtime
from vv_agent.session.store import SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    SESSION_ID,
    _binding,
    _CommandEnvironment,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
)

_COMMAND = {"command": "printf 'host-probe'", "timeout_seconds": 7}
_NO_START = ["host_attempt_1_prohibited", "host_w3_no_start_sha256:" + "1" * 64]


class _Host:
    def __init__(self, receipt: Path) -> None:
        self.receipt = receipt
        self.actions: list[str] = []
        self.status = "running"
        self.finish_after_queries = False
        self.queried = Event()
        self.alter: Callable[[dict[str, Any]], None] | None = None

    def __call__(self, *, execution_id, action, binding, command_spec):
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
                "limits": {"wall_time_ms": 7000, "output_bytes": 65536},
            }
            destination = self.receipt
            if binding["attempt"] == 2:
                assert self.status == "not_started"
                assert json.loads(self.receipt.read_text()) | {"attempt": 2} == binding
                destination = self.receipt.with_suffix(".retry")
            with destination.open("x") as result:
                json.dump(binding, result)
        else:
            assert command_spec is None
            expected = self.receipt if binding["attempt"] == 1 else self.receipt.with_suffix(".retry")
            assert json.loads(expected.read_text()) == binding
        status = "exited" if self.finish_after_queries and len(self.actions) >= 2 else self.status
        if action == "start" and status == "running":
            status = "accepted"
        if action == "start" and binding["attempt"] == 2:
            status = "exited"
        reply: dict[str, Any] = {
            "contract_version": 1,
            "binding": binding,
            "status": status,
            "evidence": ["host_original_admitted" if status == "accepted" else f"test-host:{status}"],
        }
        if status == "not_started":
            reply["evidence"] = list(_NO_START)
        if status == "exited":
            reply["result"] = {"exit_code": 0, "output": "host-probe", "truncated": False}
            if action == "lookup":
                self.queried.set()
        if self.alter is not None:
            self.alter(reply)
        return reply


def _provider(database: Database, key_state: Path, host: W3HostTransport, store: SessionStore) -> SandboxHostCommandProvider:
    created = store.read(SESSION_ID, limit=1).records[0].record
    capabilities = _binding().capabilities
    return SandboxHostCommandProvider(
        principal=Principal.from_dict(created.payload["principal"]),
        session_id=SESSION_ID,
        runtime_id=capabilities.environment_id,
        generation=capabilities.generation,
        open_store=lambda: open_w3_reader(database, key_state),
        execute=host,
    )


def _factory(database: Database, key_state: Path, host: W3HostTransport) -> Callable[[SessionStore], Provider]:
    return lambda store: _provider(database, key_state, host, store)


def _await_terminal(driver: SessionDriver, handle: RunHandle, host: _Host, *, query_expected: bool = True) -> None:
    if query_expected:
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


def _lose_worker(database: Database, key_state: Path, receipt: Path, pipe: Connection) -> None:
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
            provider_factory=_factory(database, key_state, _Host(receipt)),
            command=_COMMAND,
            on_hook=cut,
        ) as (driver, agent, config),
    ):
        driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=90)


@pytest.mark.persistent_store
@pytest.mark.parametrize("lookup_status", ["running", "not_started"])
def test_sandbox_host_worker_recovers_accepted_execution(database: Database, tmp_path: Path, lookup_status: str) -> None:
    install_w3_store(database)
    key_state, receipt = tmp_path / "keys.sqlite", tmp_path / "host-acceptance"
    context = multiprocessing.get_context("spawn")
    read, write = context.Pipe(duplex=False)
    process = context.Process(target=_lose_worker, args=(database, key_state, receipt, write))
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
    with open_store(database) as store, store.atomic():
        store._rows("UPDATE sk_session SET lease_until_ms=0 WHERE lease_owner IS NOT NULL")

    host = _Host(receipt)
    host.status = lookup_status
    host.finish_after_queries = lookup_status == "running"
    live = _binding()
    if lookup_status == "running":
        live.operational_policy["network_policy_digest"] = "a" * 64
    environment = _CommandEnvironment(live, LocalWorkspaceBackend(tmp_path / "replacement"))
    with open_w3_driver(
        database, key_state, None, resume=True, provider_factory=_factory(database, key_state, host), environment=environment
    ) as (
        driver,
        agent,
        config,
    ):
        handle = driver.start(SESSION_ID, agent, config, None)
        _await_terminal(driver, handle, host, query_expected=lookup_status == "running")
        result = handle.result(timeout=30)
        records = logical_records(driver.store)

    assert result.final_output == "done"
    assert result.raw_result.cycles[0].tool_results[0].content == "host-probe"
    if lookup_status == "not_started":
        assert host.actions == ["lookup", "start"]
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

    assert host.actions == ["lookup", "lookup"]
    assert not environment.scopes
    execution_id = json.loads(receipt.read_text())["execution_id"]
    (parked,) = [record for record in records if record.kind == "op_parked"]
    (terminal,) = [record for record in records if record.kind == "op_completed" and record.operation_id == parked.operation_id]
    acceptance = f"sandbox-host:accepted:{execution_id}"
    assert parked.payload["handle"]["evidence"] == [acceptance]
    assert "execution_id" not in parked.payload["handle"]
    assert acceptance in terminal.payload["evidence"]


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
    assert host.actions == ["start", "lookup"]
    assert any(record.kind == "op_parked" for record in records)

    with open_w3_reader(database, key_state) as store:
        provider = _provider(database, key_state, host, store)
    wire_binding = json.loads(receipt.read_text())
    wire_binding.pop("operational_policy")
    binding = LookupBinding.from_dict(wire_binding)
    host.finish_after_queries = False
    observation = provider.lookup(binding.execution_id, binding)
    assert observation.status is LookupStatus.RUNNING
    assert isinstance(observation.outcome, Accepted)
    handle = observation.outcome.handle
    assert provider.query(handle) == observation.outcome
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
        lambda reply: reply["binding"]["operational_policy"].update(network_policy_digest="a" * 64),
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
