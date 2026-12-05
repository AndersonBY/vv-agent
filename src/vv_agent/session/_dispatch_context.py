"""SDK context construction on either side of the core compiled call facts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Never, cast

from vv_agent.constants import (
    EDIT_FILE_TOOL_NAME,
    FILE_INFO_TOOL_NAME,
    FIND_FILES_TOOL_NAME,
    READ_FILE_TOOL_NAME,
    READ_IMAGE_TOOL_NAME,
    SEARCH_FILES_TOOL_NAME,
    WRITE_FILE_TOOL_NAME,
)
from vv_agent.kernel import _driver_planning as planning
from vv_agent.kernel._call_context import CompiledCallFacts, approved_tool_call
from vv_agent.kernel._content import Principal
from vv_agent.kernel._tool_policy import apply_tool_context_policy
from vv_agent.runtime.cancellation import CancellationToken
from vv_agent.runtime.context import ExecutionContext
from vv_agent.tools.base import ToolContext
from vv_agent.types import AgentTask
from vv_agent.workspace.base import WorkspaceBackend

from .environments import EnvironmentCapabilities
from .records import Record
from .store import SessionStore

if TYPE_CHECKING:
    from .runtime import Runtime, TrustedEnvironmentBinding


_WORKSPACE_TOOLS = frozenset(
    {
        EDIT_FILE_TOOL_NAME,
        FILE_INFO_TOOL_NAME,
        FIND_FILES_TOOL_NAME,
        READ_FILE_TOOL_NAME,
        READ_IMAGE_TOOL_NAME,
        SEARCH_FILES_TOOL_NAME,
        WRITE_FILE_TOOL_NAME,
        *planning.W3_BACKGROUND_TOOLS,
    }
)


class _UnattachedWorkspace:
    def __getattr__(self, _name: str) -> Never:
        from .runtime import InvalidTrustedEnvironmentBinding

        raise InvalidTrustedEnvironmentBinding("The turn has no authorized environment attachment.")


_UNATTACHED_WORKSPACE = cast(WorkspaceBackend, _UnattachedWorkspace())


@dataclass
class _PreparedContext:
    metadata: dict[str, Any]
    ctx: ExecutionContext
    workspace: Path


def begin_context(
    runtime: Runtime,
    task: AgentTask,
    plan: Record,
    token: CancellationToken,
    *,
    approved: bool,
    shared_state: dict[str, Any] | None,
) -> _PreparedContext:
    metadata = dict(task.metadata)
    if plan._payload["op_kind"] != "model":
        apply_tool_context_policy(
            metadata, agent_policy=runtime.agent.tool_policy, run_policy=runtime.config.tool_policy, shared_state=shared_state
        )
    ctx = ExecutionContext(cancellation_token=token, metadata=metadata)
    if approved:
        ctx._approved_tool_approval = SimpleNamespace(call=approved_tool_call(plan))
    workspace = Path(runtime.config.workspace or ".")
    return _PreparedContext(metadata, ctx, workspace)


def _session_principal(store: SessionStore | None, session_id: str | None) -> Principal | None:
    if store is None or session_id is None:
        return None
    read = getattr(store, "read", None)
    if not callable(read):
        return None
    try:
        page = read(session_id, limit=1)
    except KeyError:
        return None
    if not page.records:
        return None
    created = page.records[0].record
    if created.kind != "session_created" or "principal" not in created.payload:
        return None
    principal = Principal.from_dict(created.payload["principal"])
    tenant_id = getattr(store, "tenant_id", None)
    if isinstance(tenant_id, str) and principal.tenant_id != tenant_id:
        raise ValueError("session principal belongs to another tenant")
    return principal


def finish_context(
    runtime: Runtime,
    prepared: _PreparedContext,
    task: AgentTask,
    plan: Record,
    facts: CompiledCallFacts,
    *,
    shared_state: dict[str, Any] | None,
    store: SessionStore | None,
    session_id: str | None,
    workspace_attachment_required: bool = False,
) -> ToolContext:
    return ToolContext(
        workspace=prepared.workspace,
        shared_state=shared_state if shared_state is not None else dict(task.initial_shared_state),
        run_context=runtime.run_context(task.task_id),
        cycle_index=facts.cycle_index,
        workspace_backend=_UNATTACHED_WORKSPACE if workspace_attachment_required else runtime.workspace_backend,
        task_id=facts.task_id,
        ctx=prepared.ctx,
        task_metadata=prepared.metadata,
        sub_task_manager=runtime.child_tasks(store, session_id)
        if store and session_id and plan._payload["request"].get("name") == "sub_task_status"
        else None,
        idempotency_key=facts.idempotency_key,
        metadata=facts.metadata(session_id),
        principal=_session_principal(store, session_id),
        _allow_native_workspace_search=not workspace_attachment_required,
    )


def requires_workspace_attachment(view: planning.PlanningView, plan: Record) -> bool:
    if plan._payload["op_kind"] != "tool" or plan._payload["request"].get("name") not in _WORKSPACE_TOOLS:
        return False
    return view.state.turns[plan.turn_id or ""].start.feature_level == 3


def frozen_workspace_environment(view: planning.PlanningView, plan: Record) -> TrustedEnvironmentBinding | None:
    if not requires_workspace_attachment(view, plan):
        return None

    from .runtime import TrustedEnvironmentBinding

    descriptor, capabilities, policy = planning._frozen_environment(view, plan.turn_id)
    return TrustedEnvironmentBinding(EnvironmentCapabilities.from_dict(capabilities), descriptor, policy)


def context(
    runtime: Runtime,
    task: AgentTask,
    plan: Record,
    token: CancellationToken,
    *,
    approved: bool,
    shared_state: dict[str, Any] | None,
    store: SessionStore | None,
    session_id: str | None,
) -> ToolContext:
    prepared = begin_context(runtime, task, plan, token, approved=approved, shared_state=shared_state)
    facts = CompiledCallFacts(task, plan)
    return finish_context(runtime, prepared, task, plan, facts, shared_state=shared_state, store=store, session_id=session_id)
