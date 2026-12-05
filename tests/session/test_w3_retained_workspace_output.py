"""Retained W3 output stays readable when execution and result storage are separate."""

from __future__ import annotations

import base64
import json
import re
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.llm.base import LlmRequest
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.projection import hydrate_records, hydration_for_session_store
from vv_agent.session.records import SessionSpec
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.tool_result_read import ToolResultReadError, read_tool_result
from vv_agent.session.tool_results import project_tool_result
from vv_agent.tools import ToolRegistry, build_default_registry
from vv_agent.types import LLMResponse, ToolCall, ToolResultStatus
from vv_agent.workspace import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import HOST_CAPABILITIES, MASTER_KEY, SESSION_ID, TENANT_ID, _binding, install_w3_store


@pytest.mark.persistent_store
@pytest.mark.parametrize("archive", ["intact", "missing", "wrong-digest", "not-retained", "unavailable"])
def test_w3_tool_rereads_only_the_committed_archive(database: Database, tmp_path: Path, archive: str) -> None:
    class ResultWorkspace(LocalWorkspaceBackend):
        task_id = "host-result-task"

        def retain_output(self, path, *, expected):
            if archive == "unavailable":
                raise PermissionError("host could not establish immutable retention")
            if archive == "not-retained":
                return None
            return super().retain_output(path, expected=expected)

    retained = ResultWorkspace(tmp_path / "retained")
    attached = LocalWorkspaceBackend(tmp_path / "attached")
    attached.write_text("input.txt", "\n".join(f"needle row {i:02} " + "x" * 590 for i in range(28)))
    hidden = f".vv-agent/artifacts/{retained.task_id}/unlisted-{'a' * 32}.txt"
    retained.write_text_exclusive(hidden, "unreceipted host-only artifact")
    frozen = _binding()
    attach_calls: list[str] = []
    found: dict[str, str | bytes] = {}

    def reply(request: LlmRequest) -> LLMResponse:
        results = [message.content for message in request.messages if message.role == "tool"]
        if not results:
            return LLMResponse("", [ToolCall("produce", "search_files", {"pattern": "needle", "output_mode": "content"})])
        if "path" in found:
            return LLMResponse("done")
        match = re.search(r"full text in (\.vv-agent/artifacts/[^;]+);", str(results[-1]))
        assert match is not None
        path = match[1]
        original = retained.read_bytes(path)
        assert len(original) > 12_000 and b"needle row 12" in original
        found.update(path=path, original=original)
        attached.write_text_exclusive(path, "shadow in execution workspace")
        target = retained._artifact_root / path
        if archive == "missing":
            target.unlink()
        elif archive == "wrong-digest":
            target.write_bytes(b"z" * len(original))
        return LLMResponse(
            "",
            [
                ToolCall("read", "read_file", {"path": path}),
                ToolCall("search-artifact", "search_files", {"path": path, "pattern": "needle row 12", "output_mode": "count"}),
                ToolCall("info", "file_info", {"path": path}),
                ToolCall("unlisted", "read_file", {"path": hidden}),
            ],
        )

    registry = build_default_registry()
    tools = [registry.get_executor(name) for name in ("search_files", "read_file", "file_info")]
    agent = Agent("w3-retention", "Read the search results.", model="scripted", tools=tools)
    config = RunConfig(
        model_provider=ScriptedModelProvider.from_callback("scripted", "scripted", reply),
        workspace=str(retained.root),
        workspace_backend=retained,
        session_memory_enabled=False,
        tool_registry_factory=ToolRegistry,
    )

    class Provider:
        def attach(self, descriptor, *, principal, session_id):
            assert descriptor == frozen.descriptor
            attach_calls.append(session_id)
            return SimpleNamespace(
                capabilities=frozen.capabilities,
                descriptor=descriptor,
                operational_policy=frozen.operational_policy,
                principal=principal,
                files=attached,
            )

    def runtime_factory(store, run_agent, run_config, task, sid):
        runtime = driver.runtime(run_agent, run_config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = frozen
        runtime.environment_provider = Provider()
        return runtime

    install_w3_store(database)
    with open_store(database) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "keys.sqlite")) as keys:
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
                        content.put_json(str(retained.root)).to_dict(),
                        attributes=content.put_json({"app_server": True}).to_dict(),
                        feature_level=2,
                        bootstrap=requirements,
                    ),
                    consumers=("events",),
                )
            result = driver.start(SESSION_ID, agent, config, "look up needle", input_id="initial").result(timeout=30)

            records = driver.store.read(SESSION_ID).records
            hydration = hydration_for_session_store(driver.store, SESSION_ID)
            completions = [row for row in records if row.record.kind == "op_completed"]
            (receipt,) = [
                row
                for row in hydrate_records(completions, hydration)
                if row.record.payload["result"].get("tool_call_id") == "produce"
            ]
            summary = project_tool_result(receipt)
            params = {"threadId": SESSION_ID, "ref": summary["ref"], "part": "resource:0", "offset": 0, "limit": 4096}
            host = SimpleNamespace(authorize_tool_result_resource=lambda request: request.workspace_backend is retained)
            adapter = SimpleNamespace(kernel=driver, _resource_binding=lambda *_args: (agent, config))
            if archive == "intact":
                page = read_tool_result(adapter, host, "connection", params)
                assert base64.b64decode(page["data"]) == found["original"][:4096]
            else:
                reason = {
                    "missing": "resource_missing",
                    "wrong-digest": "stale_reference",
                    "not-retained": "resource_not_retained",
                    "unavailable": "resource_not_retained",
                }
                with pytest.raises(ToolResultReadError, match=reason[archive]):
                    read_tool_result(adapter, host, "connection", params)
            assert attach_calls == [SESSION_ID] * 5

            if archive not in ("not-retained", "unavailable"):
                wrong = replace(config, workspace_backend=attached)
                adapter._resource_binding = lambda *_args: (agent, wrong)
                host.authorize_tool_result_resource = lambda _request: True
                with pytest.raises(ToolResultReadError, match="permission_denied"):
                    read_tool_result(adapter, host, "connection", params)

    tool_results = {tool.tool_call_id: tool for cycle in result.raw_result.cycles for tool in cycle.tool_results}
    original = found["original"]
    assert isinstance(original, bytes)
    assert tool_results["produce"].status_code is ToolResultStatus.SUCCESS
    assert tool_results["unlisted"].status_code is ToolResultStatus.ERROR
    assert all("shadow in execution workspace" not in item.content for item in tool_results.values())
    if archive == "intact":
        assert tool_results["read"].truncated is True
        assert tool_results["read"].content.startswith(original.decode()[:12_000] + "\nNext page:")
        assert tool_results["search-artifact"].metadata["artifact_search"]["matched_lines"] == 1
        assert json.loads(tool_results["info"].content)["size"] == len(original)
    else:
        assert all(tool_results[name].status_code is ToolResultStatus.ERROR for name in ("read", "search-artifact", "info"))
