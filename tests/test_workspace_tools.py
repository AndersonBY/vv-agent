from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

from vv_agent.runtime import local_environment
from vv_agent.runtime.context import ExecutionContext
from vv_agent.session.environments import EnvironmentCapabilities, IsolationMode, NetworkMode
from vv_agent.tools import ToolContext, build_default_registry, dispatch_tool_call
from vv_agent.tools.handlers import bash as bash_handler
from vv_agent.tools.handlers.bash import run_bash_command
from vv_agent.tools.handlers.search import search_files
from vv_agent.tools.handlers.workspace_io import find_files
from vv_agent.types import ToolCall, ToolExecutionResult, ToolResultStatus
from vv_agent.workspace import LocalWorkspaceBackend, MemoryWorkspaceBackend
from vv_agent.workspace.matching import RegexBudget


def _context(workspace: Path) -> ToolContext:
    return ToolContext(
        workspace=workspace,
        shared_state={},
        cycle_index=1,
        workspace_backend=LocalWorkspaceBackend(workspace),
        ctx=ExecutionContext(),
    )


def test_default_tools_use_the_host_workspace(tmp_path: Path) -> None:
    (tmp_path / "hit.txt").write_text("needle\n", encoding="utf-8")
    context = _context(tmp_path)

    assert run_bash_command(context, {"command": "echo hello"}).content == "hello\n"
    assert json.loads(find_files(context, {"path": "."}).content)["files"] == ["hit.txt"]
    assert search_files(context, {"pattern": "needle"}).metadata["files"] == ["hit.txt"]


@pytest.mark.parametrize("key", ["local_environment", "local_environment_capabilities"])
@pytest.mark.parametrize("source", ["metadata", "task_metadata", "execution_context"])
def test_explicit_environment_rejects_before_host_fallback(tmp_path: Path, key: str, source: str) -> None:
    context = _context(tmp_path)
    assert context.ctx is not None
    metadata = context.ctx.metadata if source == "execution_context" else getattr(context, source)
    metadata[key] = object()

    assert run_bash_command(context, {"command": "echo hello > ran.txt"}).error_code == "local_environment_rejected"
    assert not (tmp_path / "ran.txt").exists()
    assert find_files(context, {"path": "."}).error_code == "local_environment_rejected"
    assert search_files(context, {"pattern": "needle"}).error_code == "local_environment_rejected"


@pytest.mark.parametrize(
    ("network", "isolation", "resource_limits"),
    [
        pytest.param(NetworkMode.NONE, IsolationMode.NONE, False, id="network-none"),
        pytest.param(NetworkMode.ALLOWLIST, IsolationMode.NONE, False, id="network-allowlist"),
        pytest.param(NetworkMode.OPEN, IsolationMode.CONTAINER, False, id="isolation"),
        pytest.param(NetworkMode.OPEN, IsolationMode.NONE, True, id="resource-limits"),
    ],
)
def test_host_tools_reject_unenforceable_environment_before_start(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    network: NetworkMode,
    isolation: IsolationMode,
    resource_limits: bool,
) -> None:
    context = _context(tmp_path)
    context.task_metadata["local_environment_capabilities"] = EnvironmentCapabilities.create(
        environment_id="required-environment",
        generation=1,
        isolation=isolation,
        network=network,
        enforces_network_policy=network is not NetworkMode.OPEN,
        enforces_resource_limits=resource_limits,
        persistent=False,
        environment_capabilities=(),
        network_policy_ref_digest=None,
        isolation_policy_ref_digest=None,
    ).to_dict()

    def reject_local_start(*_args, **_kwargs):
        pytest.fail("explicit environment requirements reached the host process path")

    monkeypatch.setattr(bash_handler, "start_captured_process", reject_local_start)
    monkeypatch.setattr(local_environment, "_resolve_rg_executable", reject_local_start)
    registry = build_default_registry()
    for call in (
        ToolCall("shell", "bash", {"command": "echo blocked"}),
        ToolCall("find", "find_files", {"path": "."}),
        ToolCall("search", "search_files", {"pattern": "needle"}),
    ):
        result = dispatch_tool_call(registry=registry, context=context, call=call)
        assert isinstance(result, ToolExecutionResult)
        assert result.status_code is ToolResultStatus.ERROR
        assert result.error_code == "local_environment_rejected"


def test_remote_backend_root_cannot_select_native_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class VirtualWorkspace(MemoryWorkspaceBackend):
        root = tmp_path

    def unreachable():
        raise AssertionError("virtual workspaces cannot start a host search")

    monkeypatch.setattr(local_environment, "_resolve_rg_executable", unreachable)
    context = _context(tmp_path)
    (tmp_path / "worker-only.txt").write_text("needle", encoding="utf-8")
    context.workspace_backend = VirtualWorkspace()
    context.workspace_backend.write_text("authorized.txt", "needle")

    assert json.loads(find_files(context, {"path": "."}).content)["files"] == ["authorized.txt"]
    assert search_files(context, {"pattern": "needle"}).metadata["files"] == ["authorized.txt"]


def test_local_discovery_uses_the_backend_root(tmp_path: Path) -> None:
    worker = tmp_path / "worker"
    worker.mkdir()
    (worker / "worker-only.txt").write_text("needle", encoding="utf-8")
    authorized = tmp_path / "authorized"
    authorized.mkdir()
    context = _context(worker)
    context.workspace_backend = LocalWorkspaceBackend(authorized)
    context.workspace_backend.write_text("allowed.txt", "needle")

    assert json.loads(find_files(context, {"path": "."}).content)["files"] == ["allowed.txt"]
    assert search_files(context, {"pattern": "needle"}).metadata["files"] == ["allowed.txt"]


def test_native_discovery_kills_and_reaps_on_matching_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []

    class SearchProcess:
        stdout = BytesIO(b"candidate.txt\x00")

        def kill(self) -> None:
            events.append("kill")

        def wait(self, timeout: float) -> int:
            assert timeout == 1
            events.append("wait")
            return -9

    def timeout(*_args):
        raise TimeoutError("matcher deadline exceeded")

    process = SearchProcess()
    monkeypatch.setattr(local_environment, "_resolve_rg_executable", lambda: "rg")
    monkeypatch.setattr(local_environment.subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(RegexBudget, "match", timeout)

    assert find_files(_context(tmp_path), {"path": "."}).error_code == "regex_timeout"
    assert events == ["kill", "wait"]
    assert process.stdout.closed
