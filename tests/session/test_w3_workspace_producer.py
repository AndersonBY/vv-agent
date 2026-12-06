"""Drive actual file tools through a worker's authorized W3 attachment."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.runtime import local_environment
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.records import SessionSpec
from vv_agent.session.runtime import RuntimeNotReady, static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry, build_default_registry
from vv_agent.types import LLMResponse, ToolCall, ToolResultStatus
from vv_agent.workspace import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    HOST_CAPABILITIES,
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    _binding,
    install_w3_store,
    logical_records,
    open_w3_reader,
)


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    "scenario", ["attached", "missing", "denied", "generation", "descriptor", "policy", "principal", "not-ready"]
)
def test_public_workspace_tools_use_only_the_frozen_attachment(
    database: Database, tmp_path: Path, scenario: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_native_search():
        raise AssertionError("the bound workspace must not launch the worker's ripgrep")

    monkeypatch.setattr(local_environment, "_resolve_rg_executable", unexpected_native_search)
    fallback = LocalWorkspaceBackend(tmp_path / "worker")
    fallback.write_text("worker-only.txt", "needle")
    fallback.write_text("worker-only.png", "private worker bytes")
    authorized = LocalWorkspaceBackend(tmp_path / "authorized")
    authorized.write_text("authorized.txt", "needle")
    other_task_artifact = f".vv-agent/artifacts/other-task/capture-{'1' * 32}.txt"
    authorized.write_text_exclusive(other_task_artifact, "private artifact")
    frozen = _binding()
    observed: list[str] = []
    key_state = tmp_path / "keys.sqlite"

    class Provider:
        def attach(self, descriptor, *, principal, session_id):
            assert descriptor == frozen.descriptor
            assert (principal.tenant_id, principal.subject_id, session_id) == (TENANT_ID, "test-host", SESSION_ID)
            observed.append(session_id)
            if scenario == "denied":
                raise PermissionError("resource ACL rejected")
            if scenario == "not-ready" and len(observed) <= 2:
                with open_w3_reader(database, key_state) as store:
                    records = logical_records(store)
                plan = next(record for record in records if record.kind == "op_planned" and record.payload["op_kind"] == "tool")
                assert not any(row.kind == "op_started" and row.operation_id == plan.operation_id for row in records)
                assert not (authorized.root / "retry-write.txt").exists()
                if len(observed) == 1:
                    raise RuntimeNotReady(50)
            return SimpleNamespace(
                capabilities=_binding(generation=8).capabilities if scenario == "generation" else frozen.capabilities,
                descriptor={"provider": "foreign"} if scenario == "descriptor" else descriptor,
                operational_policy=dict(frozen.operational_policy, network_policy_digest="3" * 64)
                if scenario == "policy"
                else frozen.operational_policy,
                principal=replace(principal, subject_id="unauthorized") if scenario == "principal" else principal,
                files=authorized,
            )

    calls = [
        ToolCall("find", "find_files", {"path": "."}),
        ToolCall("search", "search_files", {"pattern": "needle"}),
        ToolCall("image", "read_image", {"path": "worker-only.png"}),
        ToolCall("foreign", "read_file", {"path": other_task_artifact}),
    ]
    if scenario == "not-ready":
        calls = [ToolCall("write", "write_file", {"path": "retry-write.txt", "content": "written once"})]
    registry = build_default_registry()
    agent = Agent(
        "w3-files", "Use the authorized workspace.", model="scripted", tools=[registry.get_executor(c.name) for c in calls]
    )
    config = RunConfig(
        model_provider=ScriptedModelProvider.new("scripted", "scripted", [LLMResponse("", calls), LLMResponse("done")]),
        workspace=str(fallback.root),
        workspace_backend=fallback,
        session_memory_enabled=False,
        tool_registry_factory=ToolRegistry,
    )

    def runtime_factory(store, run_agent, run_config, task, sid):
        runtime = driver.runtime(run_agent, run_config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = frozen
        if scenario != "missing":
            runtime.environment_provider = Provider()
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
                        content.put_json(str(fallback.root)).to_dict(),
                        attributes=content.put_json({}).to_dict(),
                        feature_level=2,
                        bootstrap=requirements,
                    ),
                    consumers=("events",),
                )
            result = driver.start(SESSION_ID, agent, config, "look up needle", input_id="initial").result(timeout=30)
            records = logical_records(driver.store) if scenario == "not-ready" else []

    tool_results = {item.tool_call_id: item for item in result.raw_result.cycles[0].tool_results}
    expected_attachments = 0 if scenario == "missing" else len(calls) + (scenario == "not-ready")
    assert observed == [SESSION_ID] * expected_attachments
    if scenario == "not-ready":
        assert tool_results["write"].status_code == ToolResultStatus.SUCCESS
        assert (authorized.root / "retry-write.txt").read_text() == "written once"
        assert not (fallback.root / "retry-write.txt").exists()
        (plan,) = [record for record in records if record.kind == "op_planned" and record.payload["op_kind"] == "tool"]
        assert [record.kind for record in records if record.operation_id == plan.operation_id] == [
            "op_planned",
            "op_started",
            "op_completed",
        ]
        return
    if scenario == "attached":
        assert json.loads(tool_results["find"].content)["files"] == ["authorized.txt"]
        assert tool_results["search"].metadata["files"] == ["authorized.txt"]
        assert tool_results["image"].error_code == "image_not_found"
        assert tool_results["image"].image_url is None
        assert tool_results["foreign"].error_code == "artifact_read_denied"
    else:
        assert {item.status_code for item in tool_results.values()} == {ToolResultStatus.ERROR}
        assert {item.error_code for item in tool_results.values()} == {"invalid_trusted_environment_binding"}
        assert all("worker-only" not in item.content and "authorized.txt" not in item.content for item in tool_results.values())
