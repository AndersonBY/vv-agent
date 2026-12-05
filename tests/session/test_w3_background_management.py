"""Public W3 management reauthorizes the execution exposed by the original command."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._content import Principal
from vv_agent.llm.base import LlmRequest
from vv_agent.runtime.remote_environment import SandboxHostCommandProvider
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.environments import LookupBinding, LookupStatus, ProviderLookupResult
from vv_agent.session.providers import Accepted, Definitive
from vv_agent.session.records import Record, SessionSpec
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry, build_default_registry
from vv_agent.tools.handlers.background import background_command_result, background_session_manager
from vv_agent.types import LLMResponse, ToolCall, ToolExecutionResult, ToolResultStatus
from vv_agent.workspace import MemoryWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    HOST_CAPABILITIES,
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    CommandProvider,
    _binding,
    install_w3_store,
    open_w3_reader,
)


def _provider_handle(binding: LookupBinding) -> dict:
    return {
        "kind": "provider",
        "provider": binding.provider_id,
        "job_id": "original-job",
        "operation_id": binding.operation_id,
        "attempt": binding.attempt,
        "request_digest": binding.request_digest,
        "execution_id": binding.execution_id,
        "command_digest": binding.command_digest,
        "environment_id": binding.environment_id,
        "generation": binding.generation,
        "evidence": ["registry:original"],
        "query_ref": None,
        "cancel_ref": None,
    }


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    "mode",
    [
        "confirmed",
        "ack",
        "missing",
        "wrong-binding",
        "unsupported",
        "other-principal",
        "other-generation",
        "output",
        "output-unknown",
        "host-stop-running",
        "host-stop-exited",
        "host-stop-wrong-handle",
    ],
)
def test_w3_background_tools_reauthorize_the_original_execution(
    database: Database, tmp_path: Path, mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    local_check = Mock(side_effect=AssertionError("W3 reached the local background manager"))
    local_stop = Mock(side_effect=AssertionError("W3 reached the local background manager"))
    monkeypatch.setattr(background_session_manager, "check_for_tool", local_check)
    monkeypatch.setattr(background_session_manager, "stop_for_tool", local_stop)
    start_ids: list[str] = []
    lookups: list[LookupBinding] = []
    stops: list[LookupBinding] = []
    attaches: list[int] = []
    output_reads = []
    host_actions = []
    concrete_host = mode.startswith("host-stop")
    key_state = tmp_path / "keys.sqlite"
    workspace = MemoryWorkspaceBackend()
    started_followup = False

    def source_result(plan: Record) -> Definitive:
        execution_id = plan.payload["execution_identity"]["execution_id"]
        start_ids.append(execution_id)
        result = background_command_result({"status": "running", "session_id": execution_id, "output": "alive"})
        result.tool_call_id = "start"
        return Definitive(result.to_dict(), ("registry:original",))

    provider = CommandProvider(source_result)
    named_unauthorized_provider = CommandProvider(Mock(side_effect=AssertionError("tool name is not an environment grant")))

    def observe(execution_id: str, binding: LookupBinding) -> ProviderLookupResult:
        assert execution_id == binding.execution_id == start_ids[0]
        lookups.append(binding)
        if mode == "missing":
            return ProviderLookupResult(binding, LookupStatus.NOT_STARTED, None, ("registry:missing",), feature_level=3)
        if mode == "wrong-binding":
            binding = replace(binding, generation=binding.generation + 1)
        return ProviderLookupResult(
            binding, LookupStatus.RUNNING, Accepted(_provider_handle(binding)), ("registry:original",), feature_level=3
        )

    def stop(original_handle: dict, binding: LookupBinding) -> ProviderLookupResult:
        assert binding == lookups[-1] and original_handle == _provider_handle(binding)
        stops.append(binding)
        if mode == "ack":
            return ProviderLookupResult(
                binding, LookupStatus.RUNNING, Accepted(original_handle), ("registry:original", "stop:ack"), feature_level=3
            )
        terminal = ToolExecutionResult("start", "process reaped", metadata={"status": "stopped", "exit_code": 0})
        evidence = ("registry:original", "stop:confirmed-exit")
        return ProviderLookupResult(
            binding, LookupStatus.EXITED, Definitive(terminal.to_dict(), evidence), evidence, feature_level=3
        )

    def read_output(**request):
        output_reads.append(request)
        output = "current β".encode() + bytes([0xC3])
        return {
            "state": "UNKNOWN" if mode == "output-unknown" else "RUNNING",
            "output": output,
            "next_offset": len(output),
            "exit_code": None,
            "truncated": True,
        }

    def transport(*, execution_id, action, binding, command_spec, yield_time_ms=None):
        assert concrete_host and execution_id == start_ids[0] == binding["execution_id"]
        assert action in {"lookup", "stop"} and command_spec is None and yield_time_ms is None
        host_actions.append((action, binding))
        reply = {"contract_version": 1, "binding": binding, "status": "running", "evidence": ["host_original_running"]}
        if action == "stop" and mode == "host-stop-exited":
            return reply | {
                "status": "exited",
                "evidence": ["host_original_exit"],
                "result": {"exit_code": 143, "output": "original stopped", "truncated": False},
            }
        return reply

    class Environment:
        def __init__(self, output_provider: SandboxHostCommandProvider) -> None:
            self.output_provider = output_provider

        def attach(self, descriptor, *, principal, session_id):
            frozen = _binding(generation=8 if started_followup and mode == "other-generation" else 7)
            assert descriptor == frozen.descriptor
            assert (principal.tenant_id, principal.subject_id, session_id) == (TENANT_ID, "test-host", SESSION_ID)
            attaches.append(frozen.capabilities.generation)

            def stop_from_attachment(handle, binding):
                if not concrete_host:
                    return stop(handle, binding)
                if mode == "host-stop-wrong-handle":
                    handle = handle | {"job_id": "foreign"}
                return self.output_provider.stop(handle, binding)

            return SimpleNamespace(
                capabilities=frozen.capabilities,
                descriptor=descriptor,
                operational_policy=frozen.operational_policy,
                principal=principal,
                files=workspace,
                lookup=self.output_provider.lookup if concrete_host else observe,
                stop=None if mode == "unsupported" else stop_from_attachment,
                observe_output=self.output_provider.observe_output if concrete_host or mode.startswith("output") else None,
            )

    model_steps = iter(("launch", "finish", "manage", "finish"))

    def reply(_request: LlmRequest) -> LLMResponse:
        step = next(model_steps)
        if step == "launch":
            return LLMResponse("", [ToolCall("start", "bash", {"command": "echo live", "yield_time_ms": 0})])
        if step == "manage":
            return LLMResponse(
                "",
                [
                    ToolCall("check", "check_background_command", {"session_id": start_ids[0]}),
                    ToolCall("stop", "stop_background_command", {"session_id": start_ids[0]}),
                    ToolCall("legacy", "stop_background_command", {"session_id": "bg_0123456789ab"}),
                    ToolCall("guessed", "stop_background_command", {"session_id": "a" * 64}),
                ],
            )
        return LLMResponse("done")

    registry = build_default_registry()
    names = ("bash", "check_background_command", "stop_background_command")
    agent = Agent(
        "w3-background", "Observe an existing command.", model="scripted", tools=[registry.get_executor(n) for n in names]
    )
    config = RunConfig(
        model_provider=ScriptedModelProvider.from_callback("scripted", "scripted", reply),
        workspace="/workspace",
        session_memory_enabled=False,
        tool_registry_factory=ToolRegistry,
        tool_providers={"bash": provider, **dict.fromkeys(names[1:], named_unauthorized_provider)},
    )

    def runtime_factory(store, run_agent, run_config, task, sid):
        runtime = driver.runtime(run_agent, run_config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = _binding(generation=8 if started_followup and mode == "other-generation" else 7)
        created = store.read(sid, limit=1).records[0].record
        capabilities = _binding().capabilities
        output_provider = SandboxHostCommandProvider(
            principal=Principal.from_dict(created.payload["principal"]),
            session_id=sid,
            runtime_id=capabilities.environment_id,
            generation=capabilities.generation,
            open_store=lambda: open_w3_reader(database, key_state),
            execute=transport if concrete_host else Mock(side_effect=AssertionError("unexpected W3 mutation or lookup")),
            read_output=read_output,
        )
        runtime.environment_provider = Environment(output_provider)
        return runtime

    install_w3_store(database)
    with open_store(database) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        driver = SessionDriver(
            store=store,
            content_key_provider=keys,
            worker_level=3,
            capabilities=HOST_CAPABILITIES,
            runtime_factory=runtime_factory,
        )
        with closing(driver):
            requirements = static_session_requirements(
                agent, config, level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES
            )
            with driver.store.atomic() as tx:
                writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)
                writer.create_session(
                    lambda content: SessionSpec(
                        SESSION_ID,
                        content.service_principal("test-host")[0],
                        content.put_json("/workspace").to_dict(),
                        attributes=content.put_json({}).to_dict(),
                        feature_level=2,
                        bootstrap=requirements,
                    ),
                    consumers=("events",),
                )
            original = driver.start(SESSION_ID, agent, config, "launch", input_id="launch").result(timeout=30)
            assert original.final_output == "done"
            started_followup = True
            actor = (
                {"tenant_id": TENANT_ID, "subject_id": "other-user", "subject_kind": "user", "attributes": {}}
                if mode == "other-principal"
                else None
            )
            observation = driver.start(SESSION_ID, agent, config, "manage", input_id="manage", actor=actor).result(timeout=30)

    results = {item.tool_call_id: item for cycle in observation.raw_result.cycles for item in cycle.tool_results}
    assert len(provider.submissions) == len(start_ids) == 1
    assert named_unauthorized_provider.submissions == []
    local_check.assert_not_called()
    local_stop.assert_not_called()
    assert results["legacy"].error_code == results["guessed"].error_code == "background_execution_denied"
    check, stopped = results["check"], results["stop"]
    if concrete_host:
        assert not lookups and not stops and len(output_reads) == 1
        original_binding = output_reads[0]["binding"]
        assert original_binding["execution_id"] == start_ids[0]
        assert check.metadata["status"] == "running"
        if mode == "host-stop-wrong-handle":
            assert host_actions == [("lookup", original_binding)]
            assert stopped.metadata["status"] == "unknown" and stopped.metadata.get("exit_code") is None
        else:
            assert host_actions == [("lookup", original_binding), ("stop", original_binding)]
            if mode == "host-stop-running":
                assert stopped.metadata["status"] == "stopping" and stopped.metadata.get("exit_code") is None
            else:
                assert stopped.metadata["status"] == "failed" and stopped.metadata["exit_code"] == 143
                assert stopped.content == "original stopped"
    elif mode.startswith("output"):
        assert len(output_reads) == len(lookups) == 1 and stops == [lookups[0]]
        assert output_reads[0] == {
            "execution_id": start_ids[0],
            "binding": lookups[0].to_dict() | {"operational_policy": _binding().operational_policy},
            "offset": 0,
            "limit": 65536,
            "max_output_bytes": 65536,
        }
        body = json.loads(check.content)
        if mode == "output":
            assert "current β�" in body["output"] and "do not rerun" in body["output"]
            assert check.metadata["output_truncated"] is True and check.metadata["retention"]["status"] == "unavailable"
            assert check.artifact is None
            assert body["status"] == "running"
        else:
            assert body["status"] == "unknown" and "output" not in body and "exit_code" not in body
    elif mode in {"other-principal", "other-generation"}:
        assert check.error_code == stopped.error_code == "background_execution_denied"
        assert attaches == [7] and not lookups and not stops
    elif mode == "wrong-binding":
        assert check.error_code == stopped.error_code == "background_execution_denied"
        assert len(lookups) == 2 and not stops
    elif mode == "unsupported":
        assert check.metadata["status"] == "running"
        assert stopped.error_code == "background_execution_unsupported"
        assert len(lookups) == 1 and not stops
    elif mode == "missing":
        assert check.metadata["status"] == stopped.metadata["status"] == "unknown"
        assert len(lookups) == 2 and not stops
    else:
        assert check.metadata["status"] == "running"
        assert stopped.metadata["status"] == ("stopping" if mode == "ack" else "stopped")
        assert stopped.metadata.get("exit_code") == (None if mode == "ack" else 0)
        assert check.status_code is stopped.status_code is ToolResultStatus.SUCCESS
        assert len(lookups) == 2 and stops == [lookups[0]]
