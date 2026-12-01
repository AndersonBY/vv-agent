from __future__ import annotations

import json
from pathlib import Path

import pytest

from vv_agent.runtime.context import ExecutionContext
from vv_agent.tools import ToolContext
from vv_agent.tools.handlers.bash import run_bash_command
from vv_agent.tools.handlers.search import search_files
from vv_agent.tools.handlers.workspace_io import find_files
from vv_agent.workspace import LocalWorkspaceBackend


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
