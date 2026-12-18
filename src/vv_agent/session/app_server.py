"""App Server adapter and disposable snapshots from kernel records; no thread ledger."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, cast

from vv_agent.app_server.host import AgentResolutionRequest, RunConfigResolutionRequest
from vv_agent.app_server.item_mapper import _reasoning_lifecycle_item, map_run_event
from vv_agent.app_server.protocol import ApprovalRequestParams, RequestId
from vv_agent.app_server.run_adapter import TurnResumeError
from vv_agent.app_server.run_adapter import _RunAdapterFormatting as RunAdapter
from vv_agent.app_server.thread_store import ThreadRecord, ThreadSnapshot, TurnRecord
from vv_agent.app_server.usage_projection import task_token_usage_to_wire
from vv_agent.events import ApprovalRequestedEvent, ReasoningDeltaEvent
from vv_agent.interaction import derive_controller_command_id
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import INPUT_ACTOR_ATTRIBUTES, SESSION_PRINCIPAL_ATTRIBUTES
from vv_agent.kernel._postgres import _ObjectPublicationBusy
from vv_agent.kernel._provider_outcomes import ProviderResultInvalid
from vv_agent.kernel._requirements import SessionRequirements, normalize_requirements
from vv_agent.kernel._sql import MAX_WORKER_FEATURE_LEVEL, UnsupportedFeatureLevel
from vv_agent.kernel._state import child_handles, queued_input_starts_turn, queued_turn_inputs
from vv_agent.model import ModelError
from vv_agent.types import AgentStatus, Message

from .bindings import MissingHostBinding
from .context_view import context_view
from .projection import (
    SessionHydration,
    hydrate_input,
    hydrate_record_payload,
    hydration_for_store,
    project_records,
)
from .records import InboxItem, digest
from .reducer import ExecutionState
from .result import project_result
from .runtime import (
    Runtime,
    _ChildWaitTarget,
    static_model_selection_requirements,
    static_session_requirements,
    static_worker_supports,
)
from .store import Conflict, Lease, SessionStore, StoredRecord
from .surfaces import (
    PrincipalInput,
    SessionDriver,
    _LocalTurnBinding,
    _persisted_principal,
    _principal_payload,
    _read_input_snapshot,
    _read_snapshot,
)
from .timing import Clock, SystemClock


class ThreadStatus(StrEnum):
    IDLE = "idle"
    RUNNING = "running"
    PROVIDER_RUNNING = "provider_running"
    CHILD_RUNNING = "child_running"
    USER_WAIT = "user_wait"
    APPROVAL_WAIT = "approval_wait"
    RETRY_BACKOFF = "retry_backoff"
    SUSPENDED = "suspended"
    TERMINAL = "terminal"
    ARCHIVED = "archived"
    CLOSED = "closed"


def project_thread_status(state: ExecutionState, *, pending: bool = False, now_ms: int | None = None) -> ThreadStatus:
    if now_ms is None:
        now_ms = SystemClock().now_ms()
    if state.closed:
        return ThreadStatus.CLOSED
    if state.archived:
        return ThreadStatus.ARCHIVED
    tid = state.active_turn_id
    if not tid:
        return ThreadStatus.RUNNING if pending else ThreadStatus.TERMINAL if state.turns else ThreadStatus.IDLE
    if state.turns[tid].suspended:
        return ThreadStatus.SUSPENDED
    kinds = {wait["handle"]["kind"] for _, wait in state._pending_turn_waits(tid)}
    for kind, status in (
        ("approval", ThreadStatus.APPROVAL_WAIT),
        ("user", ThreadStatus.USER_WAIT),
        ("child", ThreadStatus.CHILD_RUNNING),
        ("provider", ThreadStatus.PROVIDER_RUNNING),
    ):
        if kind in kinds or (kind == "user" and state.turns[tid].wait):
            return status
    for op in state.operations.values():
        if op.turn_id != tid or op.state == "completed":
            continue
        attempt = op.attempts[max(op.attempts)]
        retry_at = attempt.unknown._payload["retry_at_ms"] if attempt.unknown else attempt.plan._payload["not_before_ms"]
        if retry_at is not None and retry_at > now_ms:
            return ThreadStatus.RETRY_BACKOFF
        if op.kind == "model" and attempt.state == "started":
            return ThreadStatus.PROVIDER_RUNNING
    return ThreadStatus.RUNNING


def _content(
    adapter: RunAdapter, input: list[dict[str, Any]], metadata: dict[str, Any], kind: str, expected_turn_id: str | None
) -> dict[str, Any]:
    input = cast(list[dict[str, Any]], json.loads(canonical_json_bytes(input)))
    metadata = cast(dict[str, Any], json.loads(canonical_json_bytes(metadata)))
    text = adapter._prompt_from_input(input)
    messages = [Message("user", text)]
    messages.extend(
        Message("user", "", image_url=item["url"])
        for item in input
        if item.get("type") == "image" and isinstance(item.get("url"), str)
    )
    return {
        "text": text,
        "messages": [m.to_dict() for m in messages],
        "app_server": {"input": input, "metadata": metadata, "kind": kind, "expected_turn_id": expected_turn_id},
    }


def _pending_thread_inputs(store, thread_id, state, records) -> Iterator[tuple[InboxItem, int]]:
    for entry in store.peek_inbox(thread_id):
        if entry.item.kind in {"user", "follow_up"} and entry.item.target_turn_id is None:
            yield entry.item, entry.received_ms
    for key, record in state.applied_inputs.items():
        if key not in state.admitted_inputs and queued_input_starts_turn(record):
            yield InboxItem(**record._payload["input"]), records[-1].created_ms


@dataclass(frozen=True, slots=True)
class _ThreadStatusProjection:
    status: dict[str, Any]
    interactions: tuple[tuple[tuple[str, ...], dict[str, Any]], ...]

    def render(self, can_read_child: Callable[[str], bool] | None = None) -> dict[str, Any]:
        access: dict[str, bool] = {}

        def readable(child_id: str) -> bool:
            if child_id not in access:
                access[child_id] = can_read_child is None or can_read_child(child_id)
            return access[child_id]

        interaction = next((form for path, form in self.interactions if all(readable(child_id) for child_id in path)), None)
        return self.status | {"pendingInteraction": interaction}


def _capture_thread_status(
    kernel,
    thread_id,
    *,
    snapshot=None,
    clock: Clock | None = None,
    store=None,
    pending: bool | None = None,
    can_read_child: Callable[[str], bool] | None = None,
) -> _ThreadStatusProjection:
    selected_store = store or kernel.store
    state, records, _ = snapshot or selected_store.read_state(thread_id)
    if pending is None:
        pending = next(_pending_thread_inputs(selected_store, thread_id, state, records), None) is not None
    status = project_thread_status(state, pending=pending, now_ms=(clock if clock is not None else SystemClock()).now_ms())
    wait_kind = {
        "provider_running": "provider",
        "child_running": "child",
        "user_wait": "user",
        "approval_wait": "approval",
        "retry_backoff": "retry",
    }.get(status.value)
    interactions = []
    if state.active_turn_id:
        child_paths: dict[str, tuple[str, ...]] = {}
        waits = [
            {**wait, "session_id": sid}
            for sid, _, wait in kernel._waits(
                thread_id,
                snapshot=(state, records, 0),
                store=selected_store,
                can_read_child=can_read_child,
                child_paths=child_paths,
            )
        ]
        waits.sort(key=lambda w: ("request_id" not in w, w["session_id"], w.get("operation_id", "")))
        for wait in waits:
            sid = wait["session_id"]
            interaction = (
                wait["interaction"]
                if "interaction" in wait
                else {
                    "kind": "approval",
                    "sessionId": sid,
                    "turnId": wait["turn_id"],
                    "requestId": wait["request_id"],
                }
            )
            interactions.append((() if sid == thread_id else child_paths[sid], interaction))
    turn_id = state.active_turn_id or next(reversed(state.turns), None)
    turn = state.turns.get(turn_id) if turn_id is not None else None
    if turn is not None and turn.ended and turn.start.feature_level == 3:
        # A terminal projection preserves the signed report of its own turn.
        unconfirmed_count = len(set(records[state.terminal_seq - 1].record._payload["unconfirmed_operations"]))
    else:
        unconfirmed_count = sum(op.unconfirmed for op in state.operations.values() if op.turn_id == turn_id)
    payload = {
        "threadId": thread_id,
        "status": status.value,
        "phase": state.phase,
        "waitKind": wait_kind,
        "nextDriveAt": state.next_drive_ms,
        "pendingInteraction": None,
        "unconfirmedCount": unconfirmed_count,
        "projectionWatermark": records[-1].seq,
    }
    return _ThreadStatusProjection(payload, tuple(interactions))


def thread_status(kernel, thread_id, *, snapshot=None, clock: Clock | None = None, store=None, pending: bool | None = None):
    return _capture_thread_status(kernel, thread_id, snapshot=snapshot, clock=clock, store=store, pending=pending).render()


class SubmissionConflict(ValueError):
    pass


class ContextVersionMismatch(ValueError):
    pass


class TurnMismatch(ValueError):
    pass


class _ApprovalDelivery(StrEnum):
    BLOCKED = "blocked"
    SENT = "sent"
    UNROUTED = "unrouted"


def _database_now_ms(store) -> int | None:
    current = getattr(store, "_now", None)
    if not callable(current):
        return None
    now_ms = current()
    if isinstance(now_ms, bool) or not isinstance(now_ms, int):
        raise TypeError("store _now() must return integer milliseconds")
    return now_ms


@dataclass
class _NotificationPosition:
    seq: int
    implicit_child: bool = False
    due: float = 0.0
    delay: float = 0.05
    warning_at: float = 0.0
    replay_approvals: bool = False
    unrouted_approval: tuple[int, dict[str, object]] | None = None
    child_wait_pending: bool = False
    approval_owner_generation: int = 0


class _KernelThreadStore:
    def __init__(self, kernel: SessionDriver, *, clock: Clock | None = None) -> None:
        self.clock = clock if clock is not None else SystemClock()
        self.kernel = kernel

    def prepare_static_session(self, requirements: SessionRequirements, *, strict_policy: bool = False) -> bool:
        """Prepare the App Server store for one level-2 creation bootstrap."""

        return self.kernel._prepare_client_static_session(requirements, strict_policy=strict_policy)

    def _hydration(self, thread_id: str, store=None) -> SessionHydration:
        return hydration_for_store(
            store or self.kernel.store,
            tenant_id=self.kernel.tenant_id,
            session_id=thread_id,
        )

    def _runtime_view(self, thread_id: str, *, store=None):
        try:
            return self.kernel._projection_runtime_view(thread_id, store=store)
        except MissingHostBinding:
            return None

    def _thread_creation(self, thread_id: str) -> dict[str, Any]:
        try:
            page = self.kernel.store.read(thread_id, limit=1)
        except Conflict as exc:
            raise KeyError(thread_id) from exc
        if not page.records or page.records[0].record.kind != "session_created":
            raise SubmissionConflict("submission_conflict")
        creation = hydrate_record_payload(page.records[0], self._hydration(thread_id))
        if not isinstance(creation.get("attributes"), dict):
            raise SubmissionConflict("submission_conflict")
        return creation

    def _encoded_thread_principal(self, thread_id: str) -> dict[str, Any]:
        page = self.kernel.store.read(thread_id, limit=1)
        principal = page.records[0].record.payload.get("principal")
        if not isinstance(principal, dict):
            raise SubmissionConflict("submission_conflict")
        return principal

    def _thread_creation_matches(
        self,
        creation: dict[str, Any],
        *,
        thread_id: str,
        agent_key: str,
        cwd: str | None,
        metadata: dict[str, Any] | None,
        principal: PrincipalInput | None,
    ) -> bool:
        expected_principal = (
            {
                "tenant_id": self.kernel.tenant_id,
                "subject_id": "app-server",
                "subject_kind": "service",
                "attributes": {"role": "app-server"},
            }
            if principal is None
            else _principal_payload(principal)
        )
        app_server = creation["attributes"].get("app_server")
        principal_matches = (
            creation.get("principal") == expected_principal or self._encoded_thread_principal(thread_id) == expected_principal
        )
        return principal_matches and app_server == {
            "agent_key": agent_key,
            "cwd": cwd,
            "metadata": metadata or {},
        }

    def _thread_receipt(self, thread_id: str, *, agent_key: str, cwd: str | None, replayed: bool):
        state, _, _ = self.kernel.store.read_state(thread_id)
        return {
            "threadId": thread_id,
            "agentKey": agent_key,
            "cwd": cwd,
            "status": project_thread_status(state, now_ms=self.clock.now_ms()).value,
            "accepted": True,
            "replayed": replayed,
        }

    def create_thread_receipt(
        self,
        *,
        input_id,
        agent_key,
        cwd=None,
        metadata=None,
        context=None,
        principal: PrincipalInput | None = None,
        bootstrap: SessionRequirements | None = None,
        strict_policy: bool = False,
    ):
        attributes = {"app_server": {"agent_key": agent_key, "cwd": cwd, "metadata": metadata or {}}}
        values = attributes | ({"app_server_context": context} if context is not None else {})
        try:
            existing = self._thread_creation(input_id)
        except KeyError:
            existing = None
        if existing is not None:
            if not self._thread_creation_matches(
                existing,
                thread_id=input_id,
                agent_key=agent_key,
                cwd=cwd,
                metadata=metadata,
                principal=principal,
            ):
                raise SubmissionConflict("submission_conflict")
            return self._thread_receipt(input_id, agent_key=agent_key, cwd=cwd, replayed=True)
        if strict_policy:
            if bootstrap is None:
                raise ValueError("strict session requires a trusted creation bootstrap")
            self.kernel._prepare_strict_session(bootstrap)
        else:
            bootstrap = self.kernel._prepare_client_thread(bootstrap)
        try:
            receipt = self.kernel._create_session_receipt(
                input_id,
                cwd or ".",
                values,
                principal=principal,
                subject_id="app-server",
                bootstrap=bootstrap,
                strict_policy=strict_policy,
            )
            replayed = receipt.replayed
        except Conflict as create_error:
            try:
                existing = self._thread_creation(input_id)
            except KeyError:
                raise create_error from None
            if not self._thread_creation_matches(
                existing,
                thread_id=input_id,
                agent_key=agent_key,
                cwd=cwd,
                metadata=metadata,
                principal=principal,
            ):
                raise SubmissionConflict("submission_conflict") from create_error
            replayed = True
        return self._thread_receipt(input_id, agent_key=agent_key, cwd=cwd, replayed=replayed)

    @staticmethod
    def _thread_binding_fields(thread_id, creation):
        attributes = creation["attributes"].get("app_server")
        if attributes is None:
            raise KeyError(thread_id)
        metadata = attributes["metadata"] | (
            {"lineage": attributes["app_server_fork"]["lineage"]} if "app_server_fork" in attributes else {}
        )
        return attributes["agent_key"], attributes["cwd"], metadata

    def _thread_metadata(self, thread_id, state, records, *, pending=None, store=None):
        active = self.kernel.store if store is None else store
        creation = hydrate_record_payload(records[0], self._hydration(thread_id, active))
        agent_key, cwd, metadata = self._thread_binding_fields(thread_id, creation)
        if pending is None:
            pending = tuple(_pending_thread_inputs(active, thread_id, state, records))
        archived = next(
            (
                r.created_ms / 1000
                for r in records
                if r.record.kind == "input_applied"
                and r.record._payload["disposition"] == "applied"
                and r.record._payload["input"]["kind"] == "control"
                and r.record._payload["input"]["payload"]["action"] == "archive"
            ),
            None,
        )
        return ThreadRecord(
            thread_id,
            agent_key,
            cwd,
            records[0].created_ms / 1000,
            records[-1].created_ms / 1000,
            archived,
            project_thread_status(state, pending=bool(pending), now_ms=self.clock.now_ms()).value,
            state.active_turn_id or (f"{thread_id}/turn/{pending[-1][0].input_id}" if pending else None),
            metadata,
        )

    def _input_content(self, thread_id: str, item: InboxItem) -> Any:
        return hydrate_input(item, self._hydration(thread_id)).payload.get("content")

    def read_resume_snapshot(self, thread_id: str, *, can_read_child: Callable[[str], bool] | None = None) -> ThreadSnapshot:
        return self._read_thread_projection(thread_id, read_only=True, can_read_child=can_read_child)[0]

    def read_thread(self, thread_id, *, can_read_child: Callable[[str], bool] | None = None):
        return self._read_thread_projection(thread_id, can_read_child=can_read_child)[0]

    def _controller_turn_flags(self, thread_id: str, turn_id: str) -> tuple[bool, bool]:
        (state, records, _), pending = self._read_thread_sources(thread_id)
        # Check the root binding without projecting turns or opening their retained content.
        creation = hydrate_record_payload(records[0], self._hydration(thread_id), hydrate_nested=False)
        self._thread_binding_fields(thread_id, creation)
        known_turn = turn_id in state.turns or any(turn_id == f"{thread_id}/turn/{item.input_id}" for item, _ in pending)
        return state.archived, known_turn

    def _read_thread_projection(
        self, thread_id: str, *, read_only: bool = False, can_read_child: Callable[[str], bool] | None = None
    ) -> tuple[ThreadSnapshot, _ThreadStatusProjection]:
        if read_only:
            with _read_snapshot(self.kernel.store):
                sources = self._read_thread_sources(thread_id)
        else:
            sources = self._read_thread_sources(thread_id)
        # Retained object reads open their own authorization snapshots around external I/O.
        return self._project_thread(thread_id, *sources, can_read_child=can_read_child)

    def _read_thread_sources(self, thread_id):
        try:
            snapshot = self.kernel.store.read_state(thread_id)
        except KeyError:
            raise KeyError(thread_id) from None
        state, records, _ = snapshot
        return snapshot, tuple(_pending_thread_inputs(self.kernel.store, thread_id, state, records))

    def _project_thread(self, thread_id, snapshot, pending, *, can_read_child=None):
        state, records, _ = snapshot
        thread = self._thread_metadata(thread_id, state, records, pending=pending)
        hydration = self._hydration(thread_id)
        turns = []
        runtime = self._runtime_view(thread_id)
        for tid, turn in state.turns.items():
            start = next(r for r in records if r.record == turn.start)
            initial = InboxItem(**state.applied_inputs[turn.start._payload["input_ids"][0]]._payload["input"])
            content = self._input_content(thread_id, initial)
            wire_input = content.get("app_server", {}).get("input", []) if isinstance(content, dict) else []
            terminal = next((r for r in records if r.record.kind == "turn_ended" and r.record.turn_id == tid), None)
            status = (
                "completed"
                if terminal and terminal.record._payload["status"] == "completed"
                else "failed"
                if terminal
                else ("interrupted" if state.turns[tid].wait or state.turns[tid].suspended or state.waits else "running")
            )
            projected = project_result(self.kernel.store, thread_id, tid, runtime=runtime, snapshot=snapshot)
            result = _result_fields(projected)
            turns.append(
                TurnRecord(
                    tid,
                    thread_id,
                    tid,
                    status,
                    start.created_ms / 1000,
                    terminal.created_ms / 1000 if terminal else None,
                    wire_input,
                    result,
                )
            )
        for item, received in pending:
            tid = f"{thread_id}/turn/{item.input_id}"
            content = self._input_content(thread_id, item)
            turns.append(
                TurnRecord(
                    tid,
                    thread_id,
                    tid,
                    input=content.get("app_server", {}).get("input", []) if isinstance(content, dict) else [],
                    started_at=received / 1000,
                )
            )
        items = []
        approval_arguments: dict[str, dict[str, Any]] = {}
        for event in project_records(records, hydration=hydration, approval_arguments=approval_arguments):
            projection = map_run_event(
                event, thread_id=thread_id, turn_id=event.run_id, approval_arguments=approval_arguments.get(event.event_id)
            )
            if projection.item:
                items.append(projection.item)
        status = _capture_thread_status(
            self.kernel, thread_id, snapshot=snapshot, clock=self.clock, pending=bool(pending), can_read_child=can_read_child
        )
        return ThreadSnapshot(thread, turns, items, status.render()), status

    def list_threads(self, *, include_archived=False, authorize=None, archived=None, offset=0, limit=None):
        candidates = []
        after = None
        while ids := self.kernel.store.list_sessions(after=after):
            for sid in ids:
                if authorize is not None and not authorize(sid):
                    continue
                page = self.kernel.store.read(sid, limit=1)
                attributes = hydrate_record_payload(page.records[0], self._hydration(sid))["attributes"]
                if not attributes.get("app_server"):
                    continue
                is_archived = any(
                    r.record._payload["disposition"] == "applied" and r.record._payload["input"]["payload"]["action"] == "archive"
                    for r in self.kernel.store.control_records(sid, through_seq=page.head_seq)
                )
                if (include_archived or not is_archived) and (archived is None or archived is is_archived):
                    candidates.append((page.records[0].created_ms, sid))
            after = ids[-1]
        candidates.sort()
        end = None if limit is None else offset + limit
        threads = []
        for _, sid in candidates[offset:end]:
            state, records, _ = self.kernel.store.read_state(sid)
            threads.append(self._thread_metadata(sid, state, records))
        return threads

    def archive_thread(self, thread_id, *, actor: PrincipalInput | None = None, keep_waiting: Callable[[], bool] | None = None):
        # Archiving is a durable control. Reading the full projection first can
        # surface an unfinished provider failure and prevent that control from
        # ever reaching the session driver.
        if not self._thread_creation(thread_id)["attributes"].get("app_server"):
            raise KeyError(thread_id)
        input_id = "app_server/archive"
        if keep_waiting is None:
            self.kernel.control(thread_id, "archive", input_id, actor=actor)
            return
        self.kernel.push(
            thread_id,
            InboxItem(input_id, "control", {"action": "archive"}),
            actor=actor,
            actor_subject_id="local-control",
            _notify_local=False,
        )
        self.kernel._wait_for_control_applied(thread_id, input_id, keep_waiting=keep_waiting)

    def append_item(self, item, *, run_event_id=None):
        del run_event_id
        if item not in self.read_thread(item.thread_id).items:
            raise ValueError("App Server items must project kernel records")
        return True

    def update_turn(self, turn_id, *, status, run_id=None, completed_at=None, result=None):
        del status, run_id, completed_at, result
        return next(
            t
            for thread in self.list_threads(include_archived=True)
            for t in self.read_thread(thread.thread_id).turns
            if t.turn_id == turn_id
        )

    def set_active_turn(self, thread_id, active_turn_id, status):
        del thread_id, active_turn_id, status


def _result_fields(result):
    fields: dict[str, Any] = {"tokenUsage": task_token_usage_to_wire(result.token_usage)}
    for name, value in (
        ("finalOutput", result.final_output),
        ("waitReason", "suspended" if result.status is AgentStatus.SUSPENDED else result.wait_reason),
        (
            "completionReason",
            result.completion_reason.value if result.completion_reason and result.status is not AgentStatus.SUSPENDED else None,
        ),
        ("completionToolName", result.completion_tool_name),
        ("partialOutput", result.partial_output),
    ):
        if value is not None:
            fields[name] = value
    if result.raw_result.error:
        fields["error"] = RunAdapter._result_error_text(result.raw_result.error)
    if result.budget_usage:
        fields["budgetUsage"] = result.budget_usage.to_dict()
    if result.budget_exhaustion:
        fields["budgetExhaustion"] = result.budget_exhaustion.to_dict()
    return fields


class _KernelRunAdapter(RunAdapter):
    _store: _KernelThreadStore

    def __init__(self, *, kernel, recover_gateway_work: bool = False, **kwargs):
        super().__init__(**kwargs)
        self.kernel = kernel
        self.clock = self._store.clock
        self.kernel.model_resolver = self._host.resolve_model
        self.kernel._app_server_claim_binding = self._resolve_claim_binding
        self._notification_positions: dict[str, _NotificationPosition] = {}
        self._scheduled_host_wakes: set[str] = set()
        self._gateway_approval_eligible: Callable[[str, dict[str, Any]], bool] | None = None
        self._turn_connections: dict[tuple[str, str], str | None] = {}
        self._reasoning_capabilities: dict[str, bool] = {}
        self._reasoning_active: dict[tuple[str, str, int], Any] = {}
        self._reasoning_sequences: dict[str, int] = {}
        self._observe_with_driver, self._detach_observer = self.kernel._install_client_observer(
            self._observe_client,
            on_local_turn_bound=self._prepare_local_turn_connection,
            recover_due_session=self._bind_gateway_recovery if recover_gateway_work else None,
        )
        self.kernel._on_close(self.close)

    def set_reasoning_capability(self, connection_id: str, enabled: bool) -> None:
        """Record the negotiated opt-in for private reasoning notifications."""

        capabilities = getattr(self, "_reasoning_capabilities", None)
        if capabilities is None:
            capabilities = self._reasoning_capabilities = {}
        capabilities[connection_id] = enabled

    def _reasoning_allowed(self, connection_id: str, thread_id: str, turn_id: str | None = None) -> bool:
        if not getattr(self, "_reasoning_capabilities", {}).get(connection_id, False):
            return False
        params: dict[str, Any] = {"threadId": thread_id}
        if turn_id is not None:
            params["turnId"] = turn_id
        try:
            return bool(self._host.authorize(connection_id, "item/reasoning", params))
        except Exception:
            return False

    def can_read_reasoning(self, connection_id: str, thread_id: str, turn_id: str | None = None) -> bool:
        return self._reasoning_allowed(connection_id, thread_id, turn_id)

    def _next_reasoning_sequence(self, thread_id: str, *, floor: int | None = None) -> int:
        sequences = getattr(self, "_reasoning_sequences", None)
        if sequences is None:
            sequences = self._reasoning_sequences = {}
        current = sequences.get(thread_id, 0)
        if floor is not None:
            current = max(current, floor)
        current += 1
        sequences[thread_id] = current
        return current

    @staticmethod
    def _with_notification_sequence(params: dict[str, Any], sequence: int) -> dict[str, Any]:
        return {**params, "sequence": sequence}

    def _close_reasoning_items(
        self,
        thread_id: str,
        turn_id: str,
        *,
        created_at: float | None = None,
        notifications: list[tuple[int, str, dict[str, Any] | _ThreadStatusProjection]] | None = None,
        notification_seq: int | None = None,
    ) -> None:
        active_items = getattr(self, "_reasoning_active", None)
        if active_items is None:
            active_items = self._reasoning_active = {}
        active = [key for key in active_items if key[:2] == (thread_id, turn_id)]
        for key in active:
            item = active_items.pop(key)
            sequence = self._next_reasoning_sequence(thread_id, floor=notification_seq)
            completed = _reasoning_lifecycle_item(
                item,
                status="completed",
                sequence=sequence,
            )
            if created_at is not None:
                completed["createdAt"] = created_at
                completed["updatedAt"] = created_at
            if notifications is None:
                self._notify_subscribers(thread_id, "item/completed", completed)
            else:
                notifications.append((notification_seq or sequence, "item/completed", completed))

    def _publish_stream_projection(self, thread_id: str, event, *, turn_id: str) -> None:
        active_items = getattr(self, "_reasoning_active", None)
        if active_items is None:
            active_items = self._reasoning_active = {}
        if isinstance(event, ReasoningDeltaEvent):
            cycle_index = event.cycle_index if event.cycle_index is not None else 1
            key = (thread_id, turn_id, cycle_index)
            sequence_floor = event.metadata.get("session_seq") if isinstance(event.metadata, dict) else None
            floor = sequence_floor if type(sequence_floor) is int and sequence_floor > 0 else None
            if key not in active_items:
                # A new model cycle closes the previous reasoning item before
                # its first delta. Tool and terminal events also close items
                # through the non-reasoning path below.
                self._close_reasoning_items(thread_id, turn_id, created_at=event.created_at)
                projection = map_run_event(
                    event,
                    thread_id=thread_id,
                    turn_id=turn_id,
                )
                if projection.item is not None:
                    active_items[key] = projection.item
                    for method, params in projection.leading_notifications:
                        self._notify_subscribers(
                            thread_id,
                            method,
                            self._with_notification_sequence(params, self._next_reasoning_sequence(thread_id, floor=floor)),
                        )
            sequence = self._next_reasoning_sequence(thread_id, floor=floor)
            projection = map_run_event(event, thread_id=thread_id, turn_id=turn_id, sequence=sequence)
            if projection.item is not None:
                active_items[key] = projection.item
            if projection.notification_method:
                self._notify_subscribers(thread_id, projection.notification_method, projection.notification_params)
            return

        self._close_reasoning_items(thread_id, turn_id, created_at=getattr(event, "created_at", None))
        projection = map_run_event(event, thread_id=thread_id, turn_id=turn_id)
        if projection.notification_method and (projection.item is None or projection.notification_method.endswith("/delta")):
            self._notify_subscribers(thread_id, projection.notification_method, projection.notification_params)
        for method, params in projection.additional_notifications:
            if method.endswith("/delta"):
                self._notify_subscribers(thread_id, method, params)

    def _hydration(self, thread_id: str, store=None) -> SessionHydration:
        return hydration_for_store(
            store or self.kernel.store,
            tenant_id=self.kernel.tenant_id,
            session_id=thread_id,
        )

    def _routing_requirements(
        self,
        thread_id: str,
        state: ExecutionState,
        records,
        *,
        stored_inputs=None,
    ) -> SessionRequirements:
        """Derive worker support from public durable reads; claiming verifies the SQL cache."""

        if not records or records[0].record.kind != "session_created":
            raise Conflict("session has no durable session_created record")
        if stored_inputs is None:
            stored_inputs = self.kernel.store.peek_inbox(thread_id, ready_only=False)
        bootstrap = (
            SessionRequirements(1, None, ())
            if records[0].record.feature_level == 1
            else normalize_requirements(records[0].record._payload["bootstrap"])
        )

        if state.active_turn_id is not None:
            turn = state.turns.get(state.active_turn_id)
            if turn is None:
                raise Conflict("active turn has no durable turn_started record")
            route = normalize_requirements(turn.start._payload["requirements"])
        else:
            candidates = []
            for key, record in state.applied_inputs.items():
                if key not in state.admitted_inputs and queued_input_starts_turn(record):
                    candidates.append(InboxItem(**record._payload["input"]))
            candidates.extend(
                stored.item
                for stored in stored_inputs
                if stored.item.kind in {"user", "follow_up"} and stored.item.target_turn_id is None
            )
            selected = next((item for item in candidates if item.kind == "user"), candidates[0] if candidates else None)
            route = normalize_requirements(selected.requirements) if selected and selected.requirements is not None else bootstrap

        capabilities = set(route.capabilities)
        level = route.level
        applied_selection = InboxItem(**state.model_selection._payload["input"]) if state.model_selection is not None else None
        selections = [applied_selection] if applied_selection is not None else []
        selections.extend(stored.item for stored in stored_inputs if stored.item.kind == "model_selection")
        effective_selection = None
        for selection in selections:
            requirements = normalize_requirements(selection.requirements) if selection.requirements is not None else None
            if (
                requirements is not None
                and requirements.handler_version not in {None, route.handler_version}
                and (state.active_turn_id is None or selection is not applied_selection)
            ):
                continue
            effective_selection = None if selection.payload.get("selection") is None else requirements
            if state.active_turn_id is not None and effective_selection is not None:
                # A parked operation can still need the applied model while a new selection waits.
                level = max(level, effective_selection.level)
                capabilities.update(effective_selection.capabilities)
        if state.active_turn_id is None and effective_selection is not None:
            level = max(level, effective_selection.level)
            capabilities.update(effective_selection.capabilities)

        return SessionRequirements.normalized(
            level=level,
            handler_version=route.handler_version,
            capabilities=capabilities,
        )

    def _restore_worker_support(self, thread_id: str, *, state=None, records=None, store=None, runtime=None) -> None:
        active = self.kernel.store if store is None else store
        if state is None or records is None:
            state, records, _ = active.read_state(thread_id)
        # A recovery binding comes from the work ready to run on this worker.
        if state.active_turn_id is not None:
            stored_inputs = self.kernel._inbox_entries(active, thread_id)
        else:
            stored_inputs = active.peek_inbox(thread_id, ready_only=runtime is not None)
        required = self._routing_requirements(thread_id, state, records, stored_inputs=stored_inputs)
        if required.level < 2 and not state.strict_policy:
            return
        handler_version = self.kernel._handler_version(required.handler_version or self.kernel.default_handler_version)
        if runtime is None:
            _thread, agent, config = self._binding(thread_id)
            runtime = self.kernel.runtime(agent, config, session_id=thread_id)
        else:
            agent, config = runtime.agent, runtime.config
        base = static_session_requirements(
            agent,
            config,
            runtime.resolved,
            level=required.level,
            handler_version=handler_version,
            extra_capabilities=self.kernel.capabilities,
        )
        # Registration widens support monotonically. Preserve capabilities that
        # this worker has already declared when restoring a later turn.
        _, worker_capabilities = self.kernel._client_worker_declaration()
        capabilities = set(worker_capabilities)
        capabilities.update(
            static_worker_supports(
                agent,
                config,
                runtime.resolved,
                extra_capabilities=self.kernel.capabilities,
            )
        )
        capabilities.update(base.capabilities)

        selections: dict[str, InboxItem] = {}
        if state.model_selection is not None:
            applied = InboxItem(**state.model_selection._payload["input"])
            selections[applied.input_id] = applied
        for stored in stored_inputs:
            if stored.item.kind == "model_selection":
                selections.setdefault(stored.item.input_id, stored.item)
        hydration = self._hydration(thread_id, active)
        required_capabilities = set(required.capabilities)
        for item in selections.values():
            selection = hydrate_input(item, hydration).payload.get("selection")
            if not isinstance(selection, dict):
                continue
            try:
                declared = static_model_selection_requirements(
                    selection,
                    resolve_model=runtime.resolve_model,
                    handler_version=handler_version,
                )
            except (ModelError, ValueError):
                continue
            if set(declared.capabilities) <= required_capabilities:
                capabilities.update(declared.capabilities)

        # A previous registration cannot prove the tokenizer for this binding.
        capabilities = {capability for capability in capabilities if not capability.startswith("tokenizer:")}
        counting_capability = self.kernel._counting_capability(agent, config, runtime.resolved)
        if counting_capability is not None:
            capabilities.add(counting_capability)

        worker_level, _ = self.kernel._client_worker_declaration()
        level = 5 if state.strict_policy else max(worker_level, min(base.level, MAX_WORKER_FEATURE_LEVEL))
        supported = tuple(sorted(capabilities))
        self.kernel._require_session_support(
            required,
            level=level,
            handler_version=handler_version,
            capabilities=supported,
        )
        self.kernel._ensure_static_worker_support(
            level=level,
            capabilities=supported,
            store=store,
        )

    def _warn_worker_support_restore(self, thread_id: str, error: Exception, reason: str) -> None:
        self._notify_subscribers(
            thread_id,
            "error/warning",
            {"message": str(error), "code": "worker_support_restore", "reason": reason},
        )

    def _warn_turn_start_support_error(self, thread_id: str, error: Exception) -> bool:
        if isinstance(error, UnsupportedFeatureLevel):
            reason = "unsupported_feature_level"
        elif isinstance(error, ModelError):
            reason = "model_resolution_failed"
        elif isinstance(error, Conflict):
            if type(error) is not Conflict:
                return False
            reason = "worker_support_conflict"
        elif isinstance(error, ValueError):
            reason = "invalid_worker_support"
        else:
            return False
        self._warn_worker_support_restore(thread_id, error, reason)
        return True

    def _with_app_server_controls(self, run_config, *, thread_id: str, turn_id: str):
        return replace(
            run_config,
            metadata={
                **run_config.metadata,
                "thread_id": thread_id,
                "turn_id": turn_id,
                "session_id": thread_id,
            },
            approval_provider=run_config.approval_provider,
        )

    def _turn_runtime_config(self, run_config, *, thread_id: str, turn_id: str):
        host_stream = run_config.stream

        def stream(event):
            if host_stream:
                host_stream(event)
            self._publish_stream_projection(thread_id, event, turn_id=event.run_id)
            self.kernel._signal_client_input(thread_id)

        return replace(run_config, stream=stream)

    def _prepare_turn_runtime(self, *, thread_id: str, input_id: str, content):
        turn_id = f"{thread_id}/turn/{input_id}"
        _thread, agent, config = self._binding(thread_id, content)
        config = self._with_app_server_controls(config, thread_id=thread_id, turn_id=turn_id)
        runtime_config = self._turn_runtime_config(config, thread_id=thread_id, turn_id=turn_id)
        return self.kernel.runtime(agent, runtime_config, session_id=thread_id)

    def _submission_matches(
        self,
        thread_id: str,
        retained: InboxItem,
        *,
        kind: str,
        expected_turn_id: str | None,
        content: Any,
        actor_payload: dict[str, Any],
    ) -> bool:
        retained_content = hydrate_input(retained, self._hydration(thread_id)).payload.get("content")
        return (
            retained.kind == ("user" if kind == "start" else kind)
            and retained.target_turn_id == (expected_turn_id if kind == "steer" else None)
            and self._controller_actor_matches(thread_id, retained, actor_payload)
            and canonical_json_bytes(retained_content) == canonical_json_bytes(content)
        )

    def _replay_submission(
        self,
        *,
        thread_id: str,
        input_id: str,
        expected_turn_id: str | None,
        kind: str,
        content: Any,
        actor: PrincipalInput | None,
    ) -> dict[str, Any] | None:
        stored = self.kernel.store.read_input(thread_id, input_id)
        if stored is None:
            return None
        actor_payload = self._controller_actor_payload(thread_id, actor)
        if not self._submission_matches(
            thread_id,
            stored.item,
            kind=kind,
            expected_turn_id=expected_turn_id,
            content=content,
            actor_payload=actor_payload,
        ):
            raise SubmissionConflict("submission_conflict")
        return {
            "threadId": thread_id,
            "turnId": expected_turn_id if kind == "steer" else f"{thread_id}/turn/{input_id}",
            "inputId": input_id,
            "inputSeq": stored.input_seq,
            "accepted": True,
            "replayed": True,
        }

    def subscribe(
        self,
        thread_id,
        connection_id,
        *,
        restore_errors_as_warning: bool = False,
        resume_position: tuple[int, int] | None = None,
        gateway_subscription: bool = False,
    ) -> bool:
        if self._gateway_approval_eligible is not None and not gateway_subscription:
            return True
        state, records, _ = self.kernel.store.read_state(thread_id)
        start = state.turns[state.active_turn_id].start if state.active_turn_id else None
        position = next(r.seq for r in records if r.record == start) - 1 if start else records[-1].seq
        if not self._router.is_registered(connection_id):
            return True
        if resume_position is None:
            self._notification_positions.setdefault(thread_id, _NotificationPosition(position, due=0.0))
            self._claim_disconnected_turn_owner(connection_id, thread_id, state, allow_missing=True)
            self._state_manager.subscribe(thread_id, connection_id)
            if gateway_subscription:
                self._request_approval_replay(thread_id)
        if self.kernel._can_drive_client_sessions:
            try:
                self._restore_worker_support(thread_id, state=state, records=records)
            except ModelError as exc:
                if not restore_errors_as_warning:
                    raise ValueError(str(exc)) from None
                if not self._warn_turn_start_support_error(thread_id, exc):
                    raise
            except (UnsupportedFeatureLevel, Conflict, ValueError) as error:
                if not restore_errors_as_warning or not self._warn_turn_start_support_error(thread_id, error):
                    raise
        registration = self.kernel._registration_for_cursor(thread_id)
        pending_start = self._has_pending_start_input(thread_id, self.kernel.store, state)
        if resume_position is not None:
            if not self._router.is_registered(connection_id):
                return True
            snapshot_head, generation = resume_position

            def cursor_covers_snapshot() -> bool:
                cursor = self._notification_positions.get(thread_id)
                if cursor is not None and cursor.seq > snapshot_head:
                    return False
                self._notification_positions.setdefault(thread_id, _NotificationPosition(min(position, snapshot_head), due=0.0))
                return True

            if not self._state_manager.subscribe_at_snapshot(thread_id, connection_id, generation, cursor_covers_snapshot):
                return False
            if self._claim_disconnected_turn_owner(connection_id, thread_id, state, allow_missing=True):
                for child_id, _, wait in self.kernel._waits(
                    thread_id,
                    snapshot=(state, records, 0),
                    can_read_child=lambda child_id: self._can_read_child(connection_id, child_id),
                ):
                    if child_id != thread_id and wait.get("kind") == "approval":
                        self._ensure_child_observation(
                            child_id, self.kernel.store, parent_id=thread_id, owner=connection_id, expected_turn=wait["turn_id"]
                        )
        # Observe durable state without a local runtime, but leave worker scans
        # to the admission/recovery path when there is runnable turn work.
        if self.kernel._can_drive_client_sessions and (
            (pending_start and self._state_manager.active_turn(thread_id) is None)
            or (state.active_turn_id is not None and registration is None)
        ):
            return True
        self.kernel._schedule_client_observation(self._observe_with_driver)
        return True

    def _discard_unsubscribed_cursor(self, thread_id: str) -> bool:
        def discard() -> None:
            self._notification_positions.pop(thread_id, None)

        return self._state_manager.discard_unsubscribed_cursor(thread_id, discard)

    def unsubscribe(self, thread_id, connection_id):
        released = []

        def release_routes(unsubscribed: set[str]) -> None:
            affected = unsubscribed | {thread_id}
            for key, owner in tuple(self._turn_connections.items()):
                if key[0] in affected and owner == connection_id:
                    self._release_turn_connection(key)
                    released.append(key)
            for child_id in unsubscribed - {thread_id}:
                if self._discard_unsubscribed_cursor(child_id):
                    self._clear_turn_connections(child_id)

        self._state_manager.unsubscribe(thread_id, connection_id, on_unsubscribe=release_routes)
        for owned_thread, turn_id in released:
            self._router._cancel_matching_server_requests(connection_id, thread_id=owned_thread, turn_id=turn_id)
        if self._gateway_approval_eligible is not None:
            if self._discard_unsubscribed_cursor(thread_id):
                self._clear_turn_connections(thread_id)
            elif released:
                self._request_approval_replay(thread_id)
            return
        if self._discard_unsubscribed_cursor(thread_id):
            state, _, _ = self.kernel.store.read_state(thread_id)
            self._settle_turn_connections(thread_id, state, self.kernel.store)

    def unsubscribe_connection(self, connection_id):
        discarded = []

        def release_routes() -> None:
            for key, owner in tuple(self._turn_connections.items()):
                if owner == connection_id:
                    self._release_turn_connection(key)
            for sid, position in tuple(self._notification_positions.items()):
                if self._discard_unsubscribed_cursor(sid):
                    if position.implicit_child:
                        self._clear_turn_connections(sid)
                    else:
                        discarded.append(sid)

        # The router has already resolved the disconnected connection's pending requests.
        self._state_manager._unsubscribe_connection(connection_id, release_routes)
        for sid in discarded:
            state, _, _ = self.kernel.store.read_state(sid)
            unended = {turn_id for turn_id, turn in state.turns.items() if not turn.ended}

            def prune_released(sid=sid, unended=unended) -> None:
                for key, owner in tuple(self._turn_connections.items()):
                    if key[0] == sid and owner is None and key[1] not in unended:
                        self._turn_connections.pop(key, None)

            self._state_manager.discard_unsubscribed_cursor(sid, prune_released)

    def _release_turn_connection(self, key: tuple[str, str]) -> None:
        position = self._notification_positions.get(key[0])
        if position is not None:
            position.approval_owner_generation += 1
        self._turn_connections[key] = None

    def _clear_turn_connections(self, thread_id: str) -> None:
        for key in tuple(self._turn_connections):
            if key[0] == thread_id:
                self._turn_connections.pop(key, None)

    def wake(self, thread_id, *, recover_unbound: bool = False):
        if self.kernel._can_drive_client_sessions and not self.kernel._is_closed:
            if recover_unbound:
                self.recover(None, thread_id, watch_scheduled=True)
            elif self.kernel._has_armed_client_runtime(thread_id):
                self.kernel._signal_client_input(thread_id)
        position = self._notification_positions.get(thread_id)
        if position is not None:
            position.due = 0.0
            position.delay = 0.05
        self.kernel._schedule_client_observation(self._observe_with_driver, ignore_stopped=True)

    def _observe_client(self, store) -> None:
        for sid in self._scheduled_host_wakes.copy():
            self._recover_scheduled_host_wake(store, sid)
        for parent_id in tuple(self._notification_positions):
            for child_id in self.kernel._discover_child_runtimes(store, parent_id, allow_unbound=True):
                self._ensure_child_observation(child_id, store, parent_id=parent_id)
        self._observe(store)
        active_threads = {
            active.thread_id
            for handle in self.kernel.handles
            if handle.consumer == "app_server"
            for active in (self._state_manager.active_turn(handle.session_id),)
            if active is not None
        }
        for sid in active_threads:
            self._reconcile_local_turn(sid, store)

    def _bind_gateway_recovery(self, store: SessionStore, session_id: str) -> None:
        self._recover_scheduled_host_wake(store, session_id, gateway_scan=True)

    def _recover_scheduled_host_wake(
        self, store: SessionStore, sid: str, *, gateway_scan: bool = False, owning_turn: str | None = None
    ) -> None:
        if not self.kernel._can_drive_client_sessions:
            self._scheduled_host_wakes.discard(sid)
            return
        try:
            snapshot = store.read_state(sid)
            state, records, _ = snapshot
            if state.closed or state.archived:
                self._scheduled_host_wakes.discard(sid)
                return
            if owning_turn is not None and state.active_turn_id != owning_turn:
                return
            if gateway_scan and records and records[0].record._payload["parent_session_id"] is not None:
                recovery = self._child_turn_recovery_root(sid, store=store)
                if recovery is None:
                    return
                root, turn, chain = recovery
                if chain is None:
                    self._recover_scheduled_host_wake(store, root, owning_turn=turn)
                else:
                    parent_state, parent_records, _ = store.read_state(root)
                    self._bind_background_recovery(
                        root, turn, chain, parent_state, parent_records, child_snapshot=snapshot, store=store
                    )
                return
            kinds = {"user", "follow_up"}
            if gateway_scan:
                kinds.add("model_selection")
            if not self._has_recovery_work(state, store, sid, kinds):
                if not self._has_recovery_input(store, sid, kinds, ready_only=False):
                    self._scheduled_host_wakes.discard(sid)
                return
            tid = self._next_turn_id(sid, store, state)
            if self.kernel._has_armed_client_runtime(sid, turn_id=tid):
                self._scheduled_host_wakes.discard(sid)
                return
            _, agent, config = self._binding(sid, store=store, snapshot=(state, records))
            config = self._with_app_server_controls(config, thread_id=sid, turn_id=tid)
            config = self._turn_runtime_config(config, thread_id=sid, turn_id=tid)
            runtime = self.kernel.runtime(agent, config, session_id=sid, store=store)
            self._restore_worker_support(sid, state=state, records=records, store=store, runtime=runtime)
            if self.kernel._bind_scheduled_client_runtime(sid, runtime, store, head=records[-1].seq):
                self._scheduled_host_wakes.discard(sid)
        except (Conflict, KeyError, ModelError, ValueError) as exc:
            self._scheduled_host_wakes.discard(sid)
            self._notify_subscribers(sid, "error/warning", {"message": str(exc), "code": "drive_start"})

    def _observe(self, store) -> None:
        """Tail committed records and durable waits on the coordinator thread."""

        now = self.clock.monotonic()
        for sid in tuple(self._notification_positions):
            position = self._notification_positions.get(sid)
            if position is None:
                continue
            if self._discard_unsubscribed_cursor(sid):
                state, _, _ = store.read_state(sid)
                self._settle_turn_connections(sid, state, store)
                continue
            try:
                operational = self._publish_operational_error(sid, store)
                previous_seq = position.seq
                rows = store.read(sid, after_seq=previous_seq, limit=256).records
                if now < position.due:
                    if not rows:
                        continue
                    # A committed record is progress even when its producer did
                    # not call wake(). Reset only this session's throttling.
                    position.due = 0.0
                    position.delay = 0.05
                progressed = operational
                if position.replay_approvals:
                    delivery = self._send_pending_approvals(
                        sid,
                        store,
                        after_seq=previous_seq,
                        through_seq=previous_seq,
                        replay_approvals=True,
                    )
                    if delivery is _ApprovalDelivery.BLOCKED:
                        self._reconcile_local_turn(sid, store)
                        continue
                    position.replay_approvals = False

                # Discover approvals before advancing through this same committed page.
                approval_indices = (
                    index
                    for index, row in enumerate(rows)
                    if row.record.kind == "op_parked" and row.record._payload["handle"]["kind"] == "approval"
                )
                approval_index = next(approval_indices, None)
                announced_seq = None
                unrouted_seq = None
                if approval_index is not None:
                    approval_seq = rows[approval_index].seq
                    progressed = (
                        self._publish_turns(sid, store=store, rows=rows[:approval_index], publish_child_wait=False) or progressed
                    )
                    delivery = self._send_pending_approvals(
                        sid,
                        store,
                        after_seq=previous_seq,
                        through_seq=approval_seq,
                    )
                    if delivery is _ApprovalDelivery.BLOCKED:
                        self._reconcile_local_turn(sid, store)
                        continue
                    if delivery is _ApprovalDelivery.SENT:
                        announced_seq = approval_seq
                    elif delivery is _ApprovalDelivery.UNROUTED:
                        unrouted_seq = approval_seq
                    rows = rows[approval_index : next(approval_indices, None)]
                progressed = (
                    self._publish_turns(
                        sid, store=store, rows=rows, skip_approval_requested_seq=announced_seq, unrouted_approval_seq=unrouted_seq
                    )
                    or progressed
                )
                self._reconcile_local_turn(sid, store)
            except Exception as exc:
                position.delay = min(1.0, max(0.05, position.delay * 2))
                position.due = now + position.delay
                if now >= position.warning_at:
                    position.warning_at = now + 1.0
                    self._notify_subscribers(
                        sid,
                        "error/warning",
                        {"message": str(exc), "code": "notification_stream"},
                    )
            else:
                position.delay = 0.05 if progressed else min(1.0, max(0.05, position.delay * 2))
                position.due = now + position.delay

    def _publish_operational_error(self, sid: str, store) -> bool:
        failure = self.kernel._observed_client_failure(store, sid)
        if failure is None or not isinstance(failure.error, (ProviderResultInvalid, MissingHostBinding)) or failure.warning_sent:
            return False
        if not self._state_manager.subscribers(sid):
            return False
        active = self._state_manager.active_turn(sid)
        code = failure.error.code
        self._notify_subscribers(
            sid,
            "error/warning",
            {"message": code, "code": code},
        )
        failure.warning_sent = True
        if (
            active is not None
            and (failure.turn_id is None or failure.turn_id == active.turn_id)
            and self._state_manager.clear_active_turn(sid, active.turn_id, handle=active.handle)
        ):
            self.kernel._abandon_handle(active.handle)
        return True

    def _interrupted_turn_notifications(
        self, sid, turn_id, *, store, runtime, snapshot, approval_route: tuple[str, str] | None = None
    ):
        status = _capture_thread_status(self.kernel, sid, snapshot=snapshot, clock=self.clock, store=store)
        if approval_route is not None:
            connection_id, request_id = approval_route
            form = self._visible_thread_status(connection_id, status)["pendingInteraction"]
            if status.status["waitKind"] != "approval" or form is None or form.get("requestId") != request_id:
                return ()
        result = project_result(store, sid, turn_id, runtime=runtime, snapshot=snapshot)
        return (
            ("thread/status/changed", status),
            ("turn/completed", {"threadId": sid, "turnId": turn_id, "status": "interrupted", **_result_fields(result)}),
        )

    def _publish_turns(
        self,
        sid,
        *,
        store,
        rows: tuple[StoredRecord, ...],
        skip_approval_requested_seq: int | None = None,
        unrouted_approval_seq: int | None = None,
        publish_child_wait: bool = True,
    ):
        """Publish one committed record page exactly once for this node position."""

        position = self._notification_positions.get(sid)
        if position is None:
            return False
        if not rows:
            return publish_child_wait and self._publish_child_wait(sid, store, position)
        notifications: list[tuple[int, str, dict[str, Any] | _ThreadStatusProjection]] = []
        approval_owners: dict[int, str] = {}
        child_approvals: set[int] = set()
        user_wait = False
        state, all_records, _ = store.read_state(sid)
        is_child = bool(all_records[0].record._payload.get("parent_session_id"))
        snapshot = (state, all_records, 0)
        runtime = self._store._runtime_view(sid, store=store)
        for stored in rows:
            record = stored.record
            handle = record._payload["handle"] if record.kind == "op_parked" else {}
            kind = handle.get("kind")
            if kind == "child" and not handle["background"]:
                position.child_wait_pending = True
            if kind == "approval" and is_child:
                child_approvals.add(stored.seq)
            parked_for_user = record.kind == "turn_parked" or kind == "user"
            user_wait |= parked_for_user
            if position.implicit_child or record.turn_id is None:
                continue
            if record.kind == "turn_started":
                self._ensure_turn_connection(sid, record.turn_id, store=store)
                notifications.append((stored.seq, "turn/started", {"threadId": sid, "turnId": record.turn_id}))
            elif parked_for_user or kind == "approval":
                pending = None
                if kind == "approval":
                    request_id = handle["request_id"]
                    pending = self._router.get_pending_server_request(RequestId(request_id))
                    if (
                        pending is None
                        or pending.method != "approval/request"
                        or (pending.params or {}).get("threadId") != sid
                        or (pending.params or {}).get("turnId") != record.turn_id
                    ):
                        continue
                if pending is not None:
                    approval_owners[stored.seq] = pending.connection_id
                notifications.extend(
                    (stored.seq, method, params)
                    for method, params in self._interrupted_turn_notifications(
                        sid,
                        record.turn_id,
                        store=store,
                        runtime=runtime,
                        snapshot=snapshot,
                        approval_route=(pending.connection_id, handle["request_id"]) if pending is not None else None,
                    )
                )
            elif record.kind == "turn_ended":
                result = project_result(store, sid, record.turn_id, runtime=runtime, snapshot=(state, all_records, 0))
                notifications.append(
                    (
                        stored.seq,
                        "thread/status/changed",
                        _capture_thread_status(
                            self.kernel,
                            sid,
                            snapshot=(state, all_records, 0),
                            clock=self.clock,
                            store=store,
                        ),
                    )
                )
                notifications.append(
                    (
                        stored.seq,
                        "turn/completed",
                        {
                            "threadId": sid,
                            "turnId": record.turn_id,
                            "status": "completed" if record._payload["status"] == "completed" else "failed",
                            **_result_fields(result),
                        },
                    )
                )
        sequences = {row.seq for row in rows}
        approval_arguments: dict[str, dict[str, Any]] = {}
        active_items = getattr(self, "_reasoning_active", None)
        if active_items is None:
            active_items = self._reasoning_active = {}
        for event in project_records(
            store.projection_context(sid, rows), hydration=self._hydration(sid, store), approval_arguments=approval_arguments
        ):
            if event.metadata["session_seq"] not in sequences:
                continue
            if not isinstance(event, ReasoningDeltaEvent):
                self._close_reasoning_items(
                    sid,
                    event.run_id,
                    created_at=event.created_at,
                    notifications=notifications,
                    notification_seq=event.metadata["session_seq"],
                )
            projection = map_run_event(
                event, thread_id=sid, turn_id=event.run_id, approval_arguments=approval_arguments.get(event.event_id)
            )
            if isinstance(event, ReasoningDeltaEvent):
                cycle_index = event.cycle_index if event.cycle_index is not None else 1
                key = (sid, event.run_id, cycle_index)
                event_seq = event.metadata["session_seq"]
                if key not in active_items and projection.item is not None:
                    self._close_reasoning_items(
                        sid,
                        event.run_id,
                        created_at=event.created_at,
                        notifications=notifications,
                        notification_seq=event_seq,
                    )
                    active_items[key] = projection.item
                    for method, params in projection.leading_notifications:
                        notifications.append(
                            (
                                event_seq,
                                method,
                                self._with_notification_sequence(
                                    params,
                                    self._next_reasoning_sequence(sid, floor=event_seq),
                                ),
                            )
                        )
                projection = map_run_event(
                    event,
                    thread_id=sid,
                    turn_id=event.run_id,
                    approval_arguments=approval_arguments.get(event.event_id),
                    sequence=self._next_reasoning_sequence(sid, floor=event_seq),
                )
                if projection.item is not None:
                    active_items[key] = projection.item
            if projection.notification_method == "error/warning" or (
                not position.implicit_child and projection.item is not None and projection.notification_method is not None
            ):
                notifications.append(
                    (event.metadata["session_seq"], projection.notification_method, projection.notification_params)
                )
            notifications.extend(
                (event.metadata["session_seq"], method, params)
                for method, params in projection.additional_notifications
                if method.startswith(("approval/", "contextCompaction/"))
                and not (method == "approval/requested" and event.metadata["session_seq"] == skip_approval_requested_seq)
            )

        def advance_cursor() -> bool:
            if self._notification_positions.get(sid) is not position:
                return False
            position.seq = max(position.seq, rows[-1].seq)
            return True

        # Joining a subscription cannot change the recipients of an in-flight page.
        subscribers = self._state_manager.reserve_notification_batch(sid, advance_cursor)
        if subscribers is None:
            return False
        if unrouted_approval_seq is not None and not position.implicit_child:
            # Late delivery follows the original page's subscription identities.
            position.unrouted_approval = (unrouted_approval_seq, subscribers)
        rank = {"turn/started": 0, "turn/completed": 2}
        for seq, method, params in sorted(notifications, key=lambda entry: (entry[0], rank.get(entry[1], 1))):
            owner = approval_owners.get(seq)
            recipients = (owner,) if owner is not None and method in {"thread/status/changed", "turn/completed"} else subscribers
            for connection_id in recipients:
                subscription = subscribers.get(connection_id)
                if (
                    is_child
                    and (seq in child_approvals or method == "approval/resolved")
                    and not self._can_read_child(connection_id, sid)
                ):
                    continue
                if subscription is not None and self._state_manager.is_subscribed(sid, connection_id, subscription=subscription):
                    self._send_thread_notification(connection_id, method, params, subscription=subscription)
        if user_wait:
            self._notify_ancestor_wait_status(sid, all_records[0].record._payload.get("parent_session_id"), store)
        for turn_id in {row.record.turn_id for row in rows if row.record.kind == "turn_ended"}:
            self._router.cancel_matching_server_requests(thread_id=sid, turn_id=turn_id)
        self._settle_turn_connections(sid, state, store)
        if state.active_turn_id is not None or self._has_pending_start_input(sid, store, state):
            self.kernel._signal_client_input(sid)
        if publish_child_wait:
            self._publish_child_wait(sid, store, position)
        return True

    def _publish_child_wait(self, sid: str, store, position: _NotificationPosition) -> bool:
        if position.implicit_child or not position.child_wait_pending:
            return False
        with _read_input_snapshot(store, sid) as held_children:
            snapshot = store.read_state(sid)
            state, records, _ = snapshot
            turn_id = state.active_turn_id
            if turn_id is None or not any(
                state.operations[operation_id].turn_id == turn_id
                and (handle := wait["handle"])["kind"] == "child"
                and not handle["background"]
                for (operation_id, _), wait in state.waits.items()
            ):
                position.child_wait_pending = False
                return False
            if position.seq < records[-1].seq or state.phase != "parked":
                return False
            # A descendant can open a user wait without advancing this cursor.
            _, quiescent, error = self.kernel._snapshot_status(
                store, sid, state, turn_id, captured_head=position.seq, held_children=held_children
            )
            if error is not None or not quiescent:
                return False
        # Retained form and result reads perform external I/O outside the ledger snapshot.
        status = _capture_thread_status(self.kernel, sid, snapshot=snapshot, clock=self.clock, store=store, pending=False)
        if status.status["waitKind"] != "child" or not status.interactions:
            return False
        runtime = self._store._runtime_view(sid, store=store)
        result = project_result(store, sid, turn_id, runtime=runtime, snapshot=snapshot)

        def clear_pending() -> bool:
            if self._notification_positions.get(sid) is not position or not position.child_wait_pending:
                return False
            position.child_wait_pending = False
            return True

        subscribers = self._state_manager.reserve_notification_batch(sid, clear_pending)
        if subscribers is None:
            return False
        completed = {"threadId": sid, "turnId": turn_id, "status": "interrupted", **_result_fields(result)}
        for method, params in (("thread/status/changed", status), ("turn/completed", completed)):
            for connection_id, subscription in subscribers.items():
                if self._state_manager.is_subscribed(sid, connection_id, subscription=subscription):
                    self._send_thread_notification(connection_id, method, params, subscription=subscription)
        return True

    def _notify_ancestor_wait_status(self, sid: str, parent_id: str | None, store) -> None:
        seen = {sid}
        while parent_id and parent_id not in seen:
            seen.add(parent_id)
            snapshot = store.read_state(parent_id)
            position = self._notification_positions.get(parent_id)
            if position is not None and not position.implicit_child and self._state_manager.subscribers(parent_id):
                status = _capture_thread_status(self.kernel, parent_id, snapshot=snapshot, clock=self.clock, store=store)
                if status.status["waitKind"] == "child":
                    self._publish_child_wait(parent_id, store, position)
                else:
                    self._notify_subscribers(parent_id, "thread/status/changed", status)
            parent_id = snapshot[1][0].record._payload.get("parent_session_id")

    def _has_pending_start_input(self, thread_id: str, store, state) -> bool:
        if any(
            key not in state.admitted_inputs and queued_input_starts_turn(record) for key, record in state.applied_inputs.items()
        ):
            return True
        return any(
            entry.item.kind in {"user", "follow_up"} and entry.item.target_turn_id is None
            for entry in store.peek_inbox(thread_id)
        )

    def _next_turn_id(self, thread_id: str, store, state, *, input_id: str | None = None) -> str:
        if input_id is not None:
            return f"{thread_id}/turn/{input_id}"
        if state.active_turn_id is not None:
            return state.active_turn_id
        queued = next(
            (
                record._payload["input"]["input_id"]
                for key, record in state.applied_inputs.items()
                if key not in state.admitted_inputs and queued_input_starts_turn(record)
            ),
            None,
        )
        pending = next(
            (
                entry.item.input_id
                for entry in store.peek_inbox(thread_id)
                if entry.item.kind in {"user", "follow_up"} and entry.item.target_turn_id is None
            ),
            None,
        )
        identity = queued or pending
        return f"{thread_id}/turn/{identity}" if identity else next(reversed(state.turns), "")

    def _latest_turn_owner(self, thread_id: str, *, exclude: str | None = None) -> str | None:
        owner = None
        for (candidate_thread, turn_id), candidate in tuple(self._turn_connections.items()):
            if candidate_thread != thread_id or turn_id == exclude or candidate is None:
                continue
            if self._router.is_registered(candidate):
                owner = candidate
        return owner

    def _prepare_local_turn_connection(
        self, lease: Lease, turn_id: str, admitted: bool, child: _ChildWaitTarget | None
    ) -> _LocalTurnBinding | None:
        sid = lease.session_id
        key = (sid, turn_id)
        position = self._notification_positions.get(sid)
        # A drive claim can recover a turn whose approval still belongs to a peer.
        if position is None or lease.tenant_id != self.kernel.tenant_id or (not admitted and key not in self._turn_connections):
            return None
        generation = position.approval_owner_generation
        child_wait, route_key = child if child is not None else (None, key)

        def same_subscription() -> bool:
            return self._notification_positions.get(sid) is position and position.approval_owner_generation == generation

        def route(store: SessionStore, select: bool, observer_active: Callable[[], bool]) -> bool:
            def publish_owner(connection_id: str) -> bool:
                if not observer_active() or not same_subscription():
                    return False
                current = self._turn_connections.get(route_key)
                if current is None or not self._router.is_registered(current):
                    if child_wait is not None and route_key in self._turn_connections:
                        return False
                    if not admitted and (current is not None or route_key not in self._turn_connections):
                        return False
                    if child_wait is not None:
                        return self._open_implicit_child(*route_key, connection_id, 0, parent_id=sid)
                    self._turn_connections[route_key] = connection_id
                return True

            existing = self._turn_connections.get(route_key)
            if existing is not None and self._router.is_registered(existing):
                return True
            # Observation may run after this local epoch has already released.
            if not select or not same_subscription():
                return False
            if child_wait is not None:
                handle_target = child_wait._payload["handle"]["delivery_target"]
                state, _, _ = store.read_state(sid)
                if (
                    state.active_turn_id != turn_id
                    or state.waits.get((handle_target["operation_id"], handle_target["attempt"])) != child_wait._payload
                ):
                    return False
                child_id, child_turn_id = route_key
                child_state, _, _ = store.read_state(child_id)
                child_turn = child_state.turns.get(child_turn_id)
                if child_state.active_turn_id not in {None, child_turn_id} or (child_turn is not None and child_turn.ended):
                    return False
            if store.lease_status(sid)[1] != lease.epoch:
                return False
            preferred = (
                self._turn_connections.get(key) if child_wait is not None else self._latest_turn_owner(sid, exclude=turn_id)
            )
            for owner in sorted(self._state_manager.subscribers(sid), key=lambda cid: (cid != preferred, cid)):
                if child_wait is not None and not self._can_read_child(owner, route_key[0]):
                    continue
                if self._router.is_registered(owner) and self._state_manager._bind_subscriber(
                    sid, owner, lambda owner=owner: publish_owner(owner)
                ):
                    self._request_approval_replay(route_key[0])
                    return True
            return False

        return route

    def _claim_disconnected_turn_owner(
        self,
        connection_id,
        thread_id: str,
        state,
        *,
        allow_missing: bool = False,
    ) -> bool:
        if (
            self._gateway_approval_eligible is not None
            or state.active_turn_id is None
            or connection_id is None
            or not self._router.is_registered(connection_id)
        ):
            return False
        owner_key = (thread_id, state.active_turn_id)
        if owner_key not in self._turn_connections and not allow_missing:
            return False
        owner = self._turn_connections.get(owner_key)
        if owner is not None and self._router.is_registered(owner):
            return False
        _, lease_epoch, lease_remaining = self.kernel.store.lease_status(thread_id)
        # A local cursor can observe another worker's drive without owning its lease.
        if lease_remaining > 0 and not self.kernel._owns_client_lease(thread_id, lease_epoch):
            return False

        def publish_owner() -> bool:
            if not self._router.is_registered(connection_id) or (owner_key not in self._turn_connections and not allow_missing):
                return False
            owner = self._turn_connections.get(owner_key)
            if owner is not None and self._router.is_registered(owner):
                return False
            self._turn_connections[owner_key] = connection_id
            self._request_approval_replay(thread_id)
            return True

        return self._state_manager._bind_subscriber(thread_id, connection_id, publish_owner, require_subscription=False)

    def _request_approval_replay(self, thread_id: str) -> None:
        """Trigger a durable-record scan after an owner connection transition."""

        position = self._notification_positions.get(thread_id)
        if position is None:
            return
        position.due = 0.0
        position.delay = 0.05
        position.replay_approvals = True

    def _ensure_turn_connection(self, thread_id: str, turn_id: str, *, store=None) -> None:
        key = (thread_id, turn_id)
        if key not in self._turn_connections:
            owner = self._inherited_turn_owner(thread_id, turn_id, store or self.kernel.store)
            if owner is not None:
                self._turn_connections[key] = owner

    def _inherited_turn_owner(self, thread_id: str, turn_id: str, store) -> str | None:
        owner = None
        current = thread_id
        seen: set[str] = set()
        while owner is None and current not in seen:
            seen.add(current)
            owner = self._latest_turn_owner(current, exclude=turn_id if current == thread_id else None)
            if owner is not None:
                break
            try:
                page = store.read(current, limit=1)
            except (Conflict, KeyError):
                break
            if not page.records:
                break
            creation = page.records[0].record._payload
            parent = creation.get("parent_session_id")
            operation = creation.get("parent_operation_id")
            if (
                isinstance(parent, str)
                and parent
                and isinstance(operation, str)
                and not self._can_inherit_child_route(store, parent, operation, current)
            ):
                return None
            position = self._notification_positions.get(thread_id) if current == thread_id else None
            if parent and position is not None and not position.implicit_child:
                return None
            current = parent if isinstance(parent, str) and parent else ""
        if owner is not None and (current == thread_id or self._can_read_child(owner, thread_id)):
            return owner
        return None

    def _can_inherit_child_route(self, store, parent_id: str, operation: str, child_id: str) -> bool:
        state, records, _ = store.read_state(parent_id)
        for row in reversed(records):
            park = row.record
            if park.kind != "op_parked" or park.operation_id != operation or park.turn_id is None:
                continue
            handle = park._payload["handle"]
            if handle["kind"] != "child" or not any(child["session_id"] == child_id for child in child_handles(handle)):
                continue
            start_id = state.turns[park.turn_id].start.record_id
            # A foreground child admitted on takeover must use the admitting node's local route.
            return handle["background"] or any(
                start.record.record_id == start_id and start.writer_epoch == row.writer_epoch for start in reversed(records)
            )
        return False

    def _can_read_child(self, owner: str, child_id: str) -> bool:
        try:
            return self._host.authorize(owner, "thread/read", {"threadId": child_id})
        except Exception:
            return False

    def _visible_thread_status(self, connection_id: str, status: _ThreadStatusProjection) -> dict[str, Any]:
        return status.render(lambda child_id: self._can_read_child(connection_id, child_id))

    def _send_thread_notification(
        self,
        connection_id: str,
        method: str,
        params: dict[str, Any] | _ThreadStatusProjection,
        *,
        subscription: object | None = None,
    ) -> None:
        if method.startswith("item/reasoning") or (
            method in {"item/started", "item/completed"} and isinstance(params, dict) and params.get("type") == "reasoning"
        ):
            thread_id = params.get("threadId") if isinstance(params, dict) else None
            turn_id = params.get("turnId") if isinstance(params, dict) else None
            if not isinstance(thread_id, str) or not self._reasoning_allowed(connection_id, thread_id, turn_id):
                return
        if isinstance(params, _ThreadStatusProjection):
            params = self._visible_thread_status(connection_id, params)
            if subscription is not None and not self._state_manager.is_subscribed(
                params["threadId"], connection_id, subscription=subscription
            ):
                return
        self._router.send_notification(connection_id, method, params)

    def _notify_subscribers(
        self, thread_id: str, method: str, params: dict[str, Any] | _ThreadStatusProjection, *, exclude: set[str] | None = None
    ) -> None:
        if not isinstance(params, _ThreadStatusProjection):
            excluded = exclude or set()
            for subscriber in self._state_manager.subscribers(thread_id, publishing=not method.endswith("/delta")):
                if subscriber not in excluded:
                    self._send_thread_notification(subscriber, method, params)
            return
        subscribers = self._state_manager.reserve_notification_batch(thread_id, lambda: True) or {}
        for subscriber, subscription in subscribers.items():
            if exclude is None or subscriber not in exclude:
                self._send_thread_notification(subscriber, method, params, subscription=subscription)

    def _open_implicit_child(
        self, child_id: str, turn_id: str, owner: str, seq: int, *, parent_id: str, reopening: bool = False
    ) -> bool:
        generation = self._state_manager.notification_generation(child_id)
        if generation and not reopening:
            return False

        def attach() -> bool:
            if child_id in self._notification_positions:
                return False
            self._turn_connections[(child_id, turn_id)] = owner
            self._notification_positions[child_id] = _NotificationPosition(seq, implicit_child=True)
            return True

        return self._state_manager.subscribe_at_snapshot(child_id, owner, generation, attach, implicit_parent=parent_id)

    def _ensure_child_observation(
        self, child_id: str, store, *, parent_id: str, owner: str | None = None, expected_turn: str | None = None
    ) -> None:
        if self._gateway_approval_eligible is not None or child_id in self._notification_positions:
            return
        if expected_turn is None and self._state_manager.notification_generation(child_id):
            return
        if owner is not None and not self._can_read_child(owner, child_id):
            return
        state, records, _ = store.read_state(child_id)
        start = state.turns[state.active_turn_id].start if state.active_turn_id else None
        position = next((row.seq for row in records if row.record == start), records[-1].seq) - 1 if start else records[-1].seq
        turn_id = state.active_turn_id or (next(reversed(state.turns), None) if state.turns else None)
        if turn_id is None or (expected_turn is not None and state.active_turn_id != expected_turn):
            return
        if owner is None:
            route_key = (child_id, turn_id)
            owner = (
                self._turn_connections[route_key]
                if route_key in self._turn_connections
                else self._inherited_turn_owner(child_id, turn_id, store)
            )
        if owner is None or not self._router.is_registered(owner) or not self._can_read_child(owner, child_id):
            return
        self._open_implicit_child(child_id, turn_id, owner, position, parent_id=parent_id, reopening=expected_turn is not None)

    def _settle_turn_connections(self, thread_id: str, state, store) -> None:
        active = state.active_turn_id
        pending = self._has_pending_start_input(thread_id, store, state)
        owner_turn = active or next(
            (turn_id for turn_id, turn in reversed(state.turns.items()) if not turn.ended),
            None,
        )
        if owner_turn is not None:
            self._ensure_turn_connection(thread_id, owner_turn, store=store)
            for key in tuple(self._turn_connections):
                if key[0] == thread_id and key[1] != owner_turn:
                    self._turn_connections.pop(key, None)
        elif pending:
            owners = [
                (key, owner)
                for key, owner in self._turn_connections.items()
                if key[0] == thread_id and owner is not None and self._router.is_registered(owner)
            ]
            self._clear_turn_connections(thread_id)
            if owners:
                self._turn_connections[owners[-1][0]] = owners[-1][1]
        else:
            self._clear_turn_connections(thread_id)

    def _reconcile_local_turn(self, sid: str, store) -> None:
        active = self._state_manager.active_turn(sid)
        if active is None:
            return
        state, _records, _ = store.read_state(sid)
        if store.lease_status(sid)[2] > 0:
            return
        turn = state.turns.get(active.turn_id)
        ended = turn is not None and turn.ended
        has_foreground_child_wait = any(
            wait.get("handle", {}).get("kind") == "child" and wait.get("handle", {}).get("background") is False
            for wait in state.waits.values()
        )
        durable_wait = (turn is not None and (turn.wait is not None or turn.suspended)) or bool(state.waits)
        parked = state.phase == "parked" and bool(state.waits)
        if not ended and not durable_wait and not parked:
            return
        if not ended and has_foreground_child_wait and self.kernel._pending_child_work(store, state):
            return
        if not self._state_manager.clear_active_turn(sid, active.turn_id, handle=active.handle):
            return
        self.kernel._abandon_handle(active.handle)
        self._settle_turn_connections(sid, state, store)
        if ended:
            self._router.cancel_matching_server_requests(thread_id=sid, turn_id=active.turn_id)

    def _approval_answered(self, store, thread_id: str, request_id: str) -> bool:
        state, _records, _ = store.read_state(thread_id)
        items = [
            InboxItem(**record._payload["input"])
            for record in state.applied_inputs.values()
            if record._payload.get("disposition") == "applied"
            if record._payload["input"].get("kind") in {"approval_answer", "approval_vote"}
            and record._payload["input"].get("payload", {}).get("request_id") == request_id
        ]
        items.extend(
            entry.item
            for entry in store.peek_inbox(thread_id)
            if entry.item.kind in {"approval_answer", "approval_vote"} and entry.item.payload.get("request_id") == request_id
        )
        if any(item.kind == "approval_answer" or item.payload.get("decision") != "allow_session" for item in items):
            return bool(items)
        votes = [item for item in items if item.kind == "approval_vote"]
        if not votes:
            return False
        quorum = next(
            (
                candidate
                for candidate in (item.payload.get("quorum") for item in votes)
                if type(candidate) is int and candidate >= 1
            ),
            1,
        )
        for operation in state.operations.values():
            for attempt in operation.attempts.values():
                wait = attempt.wait
                if wait is not None and wait.get("handle", {}).get("request_id") == request_id:
                    candidate = wait["handle"].get("quorum", 1)
                    if type(candidate) is int and candidate >= 1:
                        quorum = candidate
                    break
        subjects = {item.actor.get("subject_id") for item in votes if isinstance(item.actor, dict)}
        return len(subjects) >= quorum

    def _approval_arguments(self, sid: str, store, state, records, event, wait) -> dict[str, Any]:
        operation = state.operations.get(wait.get("operation_id")) if wait is not None else None
        attempt = operation.attempts.get(wait.get("attempt")) if operation is not None and wait is not None else None
        if attempt is None:
            raise ValueError("trusted approval execution plan is unavailable")

        source = attempt.prepared or attempt.plan
        stored = next((row for row in records if row.record.record_id == source.record_id), None)
        if stored is None:
            raise ValueError("trusted approval execution plan record is unavailable")
        request = hydrate_record_payload(stored, self._hydration(sid, store)).get("request")
        if type(request) is not dict:
            raise ValueError("trusted approval request must be an object")
        if request.get("id") != event.tool_call_id or request.get("name") != event.tool_name:
            raise ValueError("approval request identity does not match the execution plan")
        arguments = request.get("arguments")
        if type(arguments) is not dict:
            raise ValueError("trusted approval arguments must be an object")
        return dict(arguments)

    def _send_pending_approvals(
        self,
        sid: str,
        store,
        *,
        after_seq: int,
        through_seq: int,
        replay_approvals: bool = False,
    ) -> _ApprovalDelivery | None:
        if self.kernel._uses_host_approval_provider(sid):
            return None
        state, records, inbox_seq = store.read_state(sid)
        is_child = bool(records and records[0].record._payload.get("parent_session_id"))
        position = self._notification_positions.get(sid) if replay_approvals else None
        snapshot = (state, records, inbox_seq)
        events = {
            event.request_id: event
            for event in project_records(records, hydration=self._hydration(sid, store))
            if isinstance(event, ApprovalRequestedEvent)
        }
        waits = {
            (wait.get("turn_id"), wait.get("request_id")): wait
            for wait_sid, _, wait in self.kernel.waits(
                sid,
                snapshot=snapshot,
                store=store,
            )
            if wait_sid == sid and wait.get("kind") == "approval"
        }
        now_ms = _database_now_ms(store)
        delivery = None
        gateway_eligible = self._gateway_approval_eligible
        for request_id, event in events.items():
            event_seq = event.metadata["session_seq"]
            if event_seq > through_seq or (event_seq <= after_seq and not replay_approvals):
                continue
            turn_id = event.run_id
            wait = waits.get((turn_id, request_id))
            if wait is None:
                continue
            deadline_ms = wait.get("deadline_ms")
            if deadline_ms is None:
                durable_wait = state.waits.get((wait.get("operation_id"), wait.get("attempt")))
                deadline_ms = durable_wait.get("deadline_ms") if durable_wait is not None else None
            if deadline_ms is not None and now_ms is not None and now_ms >= deadline_ms:
                continue
            if self._approval_answered(store, sid, request_id):
                continue
            owner = self._turn_connections.get((sid, turn_id))
            if gateway_eligible is None:
                if owner is None:
                    self._ensure_turn_connection(sid, turn_id, store=store)
                    owner = self._turn_connections.get((sid, turn_id))
                if owner is None or not self._router.is_registered(owner):
                    if delivery is None:
                        delivery = _ApprovalDelivery.UNROUTED
                    continue
            if self._router.get_pending_server_request(RequestId(request_id)) is not None:
                continue
            if gateway_eligible is None and is_child and (owner is None or not self._can_read_child(owner, sid)):
                continue
            if store.lease_status(sid)[2] > 0:
                return _ApprovalDelivery.BLOCKED
            arguments = self._approval_arguments(sid, store, state, records, event, wait)
            request_params = ApprovalRequestParams(
                request_id=request_id,
                thread_id=sid,
                turn_id=turn_id,
                tool_call_id=event.tool_call_id,
                tool_name=event.tool_name,
                preview=event.message or f"Approval required for tool {event.tool_name}.",
                arguments=arguments,
            ).to_dict()
            if gateway_eligible is not None:
                owner = next(
                    (
                        candidate
                        for candidate in sorted(self._state_manager.subscribers(sid))
                        if self._router.is_registered(candidate) and gateway_eligible(candidate, request_params)
                    ),
                    None,
                )
                if owner is None:
                    if delivery is None:
                        delivery = _ApprovalDelivery.UNROUTED
                    continue
                self._turn_connections[(sid, turn_id)] = owner
            assert owner is not None
            if not replay_approvals and getattr(self, "_state_manager", None) is not None:
                if is_child:
                    for connection in self._state_manager.subscribers(sid, publishing=True):
                        if self._can_read_child(connection, sid) and self._state_manager.is_subscribed(sid, connection):
                            self._router.send_notification(connection, "approval/requested", request_params)
                else:
                    self._notify_subscribers(sid, "approval/requested", request_params)
            unrouted = position.unrouted_approval if position is not None else None
            if unrouted is not None and unrouted[0] != event_seq:
                unrouted = None
            subscription = unrouted[1].get(owner) if unrouted is not None else None
            late_notifications = ()
            if subscription is not None and self._state_manager.is_subscribed(sid, owner, subscription=subscription):
                late_notifications = self._interrupted_turn_notifications(
                    sid,
                    turn_id,
                    store=store,
                    runtime=self._store._runtime_view(sid, store=store),
                    snapshot=snapshot,
                    approval_route=(owner, request_id),
                )
            if is_child and (
                not self._can_read_child(owner, sid)
                or not self._state_manager.is_subscribed(sid, owner)
                or self._turn_connections.get((sid, turn_id)) != owner
            ):
                continue
            try:
                self._router.send_server_request(
                    owner,
                    "approval/request",
                    request_params,
                    request_id=RequestId(request_id),
                )
            except ValueError as exc:
                if not str(exc).startswith("Duplicate server request id:"):
                    raise
            else:
                if gateway_eligible is not None and self._router.get_pending_server_request(RequestId(request_id)) is None:
                    if delivery is None:
                        delivery = _ApprovalDelivery.UNROUTED
                    continue
                # A failed transport write unregisters the owner in the router.
                if position is not None and unrouted is not None and self._router.is_registered(owner):
                    position.unrouted_approval = None
                for method, params in late_notifications:
                    if subscription is not None and self._state_manager.is_subscribed(sid, owner, subscription=subscription):
                        self._send_thread_notification(owner, method, params, subscription=subscription)
            delivery = _ApprovalDelivery.SENT
            self.kernel._signal_client_input(sid)
        return delivery

    def close(self):
        self._detach_observer()
        thread_ids = {key[0] for key in self._turn_connections} | set(self._notification_positions)
        subscribed = {connection_id for thread_id in thread_ids for connection_id in self._state_manager.subscribers(thread_id)}
        for thread_id, turn_id in tuple(self._turn_connections):
            self._router.cancel_matching_server_requests(thread_id=thread_id, turn_id=turn_id)
        for connection_id in subscribed:
            self._state_manager.unsubscribe_connection(connection_id)
        for handle in tuple(self.kernel.handles):
            if handle.consumer == "app_server":
                self.kernel._abandon_handle(handle)
        self._notification_positions.clear()
        self._scheduled_host_wakes.clear()
        self._turn_connections.clear()

    def _resolve_claim_binding(
        self, store: SessionStore, sid: str, registered_turn: str, selected_turn: str | None, child_sid: str | None
    ) -> Runtime | None:
        owning_turn = None
        if child_sid is not None:
            from .tool_result_read import ToolResultReadError, validate_child_graph

            try:
                _, owning_turn = validate_child_graph(store, sid, child_sid)
            except ToolResultReadError as exc:
                raise Conflict("child claim requires a verified App Server admission") from exc
            if owning_turn is None:
                raise Conflict("child claim has no owning App Server turn")
        state, records, _ = store.read_state(sid)
        admitted_turn = owning_turn or state.active_turn_id
        turn_id = admitted_turn or selected_turn
        if turn_id is None or turn_id == registered_turn:
            return None
        content = None
        if admitted_turn is None:
            queued = next(iter(queued_turn_inputs(state)), None)
            if queued is None:
                raise Conflict("selected App Server turn has no applied input")
            input_id, row = queued
            item = InboxItem(**row._payload["input"])
            if (item.target_turn_id or f"{sid}/turn/{input_id}") != turn_id:
                raise Conflict("selected App Server turn no longer owns admission")
            content = hydrate_input(item, self._hydration(sid, store)).payload["content"]
        _, agent, config = self._binding(sid, content, turn_id=admitted_turn, store=store, snapshot=(state, records))
        config = self._with_app_server_controls(config, thread_id=sid, turn_id=turn_id)
        config = self._turn_runtime_config(config, thread_id=sid, turn_id=turn_id)
        return self.kernel.runtime(agent, config, session_id=sid, store=store)

    def _binding(self, thread_id, content=None, *, turn_id=None, store=None, snapshot=None):
        active = self.kernel.store if store is None else store
        if snapshot is None:
            state, records, _ = active.read_state(thread_id)
        else:
            state, records = snapshot
        thread = self._store._thread_metadata(thread_id, state, records, store=active)
        if content is None:
            selected_turn = turn_id or state.active_turn_id
            initial_id = state.turns[selected_turn].start._payload["input_ids"][0] if selected_turn else None
            queued = next(
                (
                    r._payload["input"]
                    for key, r in state.applied_inputs.items()
                    if key not in state.admitted_inputs and queued_input_starts_turn(r)
                ),
                None,
            )
            pending = next(
                (
                    x.item
                    for x in active.peek_inbox(thread_id)
                    if x.item.kind in {"user", "follow_up"} and x.item.target_turn_id is None
                ),
                None,
            )
            item = active.read_input(thread_id, initial_id).item if initial_id else (InboxItem(**queued) if queued else pending)
            if item is not None:
                content = hydrate_input(item, self._hydration(thread_id, active)).payload.get("content")
        agent, config = self._resolve_host_binding(thread_id, thread.agent_key, thread.cwd, thread.metadata, content)
        if config.strict_policy != state.strict_policy:
            raise Conflict("runtime strict_policy does not match retained session activation")
        if state.turns:
            # The current runtime may carry a later turn's output schema.
            prior = project_result(active, thread_id, turn_id or next(reversed(state.turns)))
            config = replace(config, shared_state=prior.raw_result.shared_state)
        return thread, agent, config

    def _resolve_host_binding(self, thread_id, agent_key, cwd, metadata, content):
        metadata = metadata | (content.get("app_server", {}).get("metadata", {}) if isinstance(content, dict) else {})
        agent = self._host.resolve_agent(AgentResolutionRequest(thread_id, agent_key, cwd, metadata))
        config = self._host.build_run_config(RunConfigResolutionRequest(thread_id, agent_key, cwd, metadata))
        return agent, replace(config, initial_messages=None, metadata=config.metadata | metadata)

    def _resource_binding(self, thread_id, state, creation, turn_id):
        # A resource page needs the admitted turn's workspace metadata. The transcript and
        # final shared state are unrelated to workspace binding and must not be rebuilt here.
        agent_key, cwd, metadata = self._store._thread_binding_fields(thread_id, creation)
        initial_id = state.turns[turn_id].start._payload["input_ids"][0]
        item = self.kernel.store.read_input(thread_id, initial_id).item
        content = hydrate_input(item, self._hydration(thread_id)).payload.get("content")
        return self._resolve_host_binding(thread_id, agent_key, cwd, metadata, content)

    def submit_input(
        self,
        *,
        connection_id,
        thread_id,
        input_id,
        expected_turn_id,
        kind,
        input,
        metadata=None,
        actor: PrincipalInput | None = None,
        _prepared_content=None,
        _start_runtime=None,
    ):
        content = (
            _prepared_content if _prepared_content is not None else _content(self, input, metadata or {}, kind, expected_turn_id)
        )

        def check_retained(item: InboxItem) -> None:
            if not self._submission_matches(
                thread_id,
                item,
                kind=kind,
                expected_turn_id=expected_turn_id,
                content=content,
                actor_payload=self._controller_actor_payload(thread_id, actor),
            ):
                raise SubmissionConflict("submission_conflict")

        def prepare_new(state: ExecutionState) -> InboxItem:
            if state.closed or state.archived:
                raise TurnMismatch("Thread is closed or archived")
            latest = next(reversed(state.turns), None)
            if expected_turn_id != (state.active_turn_id if kind == "steer" else latest):
                raise TurnMismatch("turn_mismatch")
            if kind == "start" and (
                state.active_turn_id
                or any(
                    key not in state.admitted_inputs and queued_input_starts_turn(record)
                    for key, record in state.applied_inputs.items()
                )
                or any(
                    entry.item.kind in {"user", "follow_up"} and entry.item.target_turn_id is None
                    for entry in self.kernel.store.peek_inbox(thread_id)
                )
            ):
                raise TurnMismatch("Thread already has an active turn")
            if kind != "start" and expected_turn_id is None:
                raise TurnMismatch("turn_mismatch")
            return InboxItem(
                input_id,
                "user" if kind == "start" else kind,
                {"content": content},
                expected_turn_id if kind == "steer" else None,
                state.turns[expected_turn_id].start._payload["generation"] if kind == "steer" else None,
            )

        self.kernel._prepare_client_turn(start=kind == "start", runtime=_start_runtime)
        try:
            receipt = self.kernel._submit_client_turn(
                thread_id,
                input_id,
                start=kind == "start",
                runtime=_start_runtime,
                actor=actor,
                check_retained=check_retained,
                prepare_new=prepare_new,
            )
        except _ObjectPublicationBusy:
            raise
        except Conflict as exc:
            raise SubmissionConflict("submission_conflict") from exc
        tid = expected_turn_id if kind == "steer" else f"{thread_id}/turn/{input_id}"
        payload = {
            "threadId": thread_id,
            "turnId": tid,
            "inputId": input_id,
            "inputSeq": receipt.input_seq,
            "accepted": True,
            "replayed": receipt.replayed,
        }
        if (
            self._gateway_approval_eligible is None
            and kind in {"start", "follow_up"}
            and self._router.is_registered(connection_id)
        ):
            key = (thread_id, tid)
            owner = self._turn_connections.get(key)
            if kind == "start" or owner is None:
                inherited = None if kind == "start" else self._latest_turn_owner(thread_id, exclude=tid)
                self._turn_connections[key] = inherited or connection_id
        return payload, content

    def start_turn(
        self,
        *,
        connection_id,
        thread_id,
        input,
        input_id,
        expected_turn_id,
        metadata=None,
        request_id=None,
        actor: PrincipalInput | None = None,
    ):
        content = _content(self, input, metadata or {}, "start", expected_turn_id)
        replayed = self._replay_submission(
            thread_id=thread_id,
            input_id=input_id,
            expected_turn_id=expected_turn_id,
            kind="start",
            content=content,
            actor=actor,
        )
        if replayed is not None:
            turn_id = f"{thread_id}/turn/{input_id}"
            if self._gateway_approval_eligible is None and self._router.is_registered(connection_id):
                key = (thread_id, turn_id)
                owner = self._turn_connections.get(key)
                if owner is None or not self._router.is_registered(owner):
                    self._turn_connections[key] = connection_id
            try:
                self.subscribe(thread_id, connection_id, restore_errors_as_warning=True)
            except (UnsupportedFeatureLevel, ModelError, Conflict, ValueError) as error:
                if not self._warn_turn_start_support_error(thread_id, error):
                    raise
            if request_id is not None:
                self._router.send_response(connection_id, request_id, replayed)
            self._notify_subscribers(
                thread_id,
                "thread/status/changed",
                self._thread_status_projection(thread_id),
            )
            try:
                self.wake(thread_id)
                self.recover(connection_id, thread_id)
            except (UnsupportedFeatureLevel, ModelError, Conflict, ValueError) as error:
                if not self._warn_turn_start_support_error(thread_id, error):
                    raise
            return replayed
        start_runtime = None
        if self.kernel._can_drive_client_sessions:
            try:
                start_runtime = self._prepare_turn_runtime(
                    thread_id=thread_id,
                    input_id=input_id,
                    content=content,
                )
            except (ModelError, UnsupportedFeatureLevel) as exc:
                raise ValueError(str(exc)) from None
            except Conflict as exc:
                if type(exc) is not Conflict:
                    raise
                raise SubmissionConflict("submission_conflict") from exc
        payload, _submitted_content = self.submit_input(
            connection_id=connection_id,
            thread_id=thread_id,
            input_id=input_id,
            expected_turn_id=expected_turn_id,
            kind="start",
            input=input,
            metadata=metadata,
            actor=actor,
            _prepared_content=content,
            _start_runtime=start_runtime,
        )
        try:
            self.subscribe(thread_id, connection_id, restore_errors_as_warning=True)
        except (UnsupportedFeatureLevel, ModelError, Conflict, ValueError) as error:
            if not self._warn_turn_start_support_error(thread_id, error):
                raise
        if request_id is not None:
            self._router.send_response(connection_id, request_id, payload)
        self._notify_subscribers(
            thread_id,
            "thread/status/changed",
            self._thread_status_projection(thread_id),
        )
        try:
            self.recover(connection_id, thread_id)
        except (UnsupportedFeatureLevel, ModelError, Conflict, ValueError) as error:
            if not self._warn_turn_start_support_error(thread_id, error):
                raise
        return payload

    def _start(
        self,
        connection_id,
        thread_id,
        content,
        *,
        input_id=None,
        request_id=None,
        lease_retry=True,
        actor: PrincipalInput | None = None,
    ):
        with self._state_manager.turn_lock(thread_id):
            active = self._state_manager.active_turn(thread_id)
            if active is None:
                return self._start_locked(
                    connection_id,
                    thread_id,
                    content,
                    input_id=input_id,
                    request_id=request_id,
                    lease_retry=lease_retry,
                    actor=actor,
                )
            if request_id is not None:
                self._router.send_response(
                    connection_id,
                    request_id,
                    {"threadId": thread_id, "turnId": active.turn_id, "runId": active.turn_id, "status": "running"},
                )
            return None

    def _start_locked(
        self,
        connection_id,
        thread_id,
        content,
        *,
        input_id=None,
        request_id=None,
        lease_retry=True,
        actor: PrincipalInput | None = None,
    ):
        subscribe = connection_id is not None and self._router.is_registered(connection_id)
        if subscribe:
            self.subscribe(thread_id, connection_id)
        state, _records, _ = self.kernel.store.read_state(thread_id)
        tid = self._next_turn_id(
            thread_id,
            self.kernel.store,
            state,
            input_id=input_id if content is not None else None,
        )
        owner_key = (thread_id, tid)
        if (
            self._turn_connections.get(owner_key) is None
            and connection_id is not None
            and self._router.is_registered(connection_id)
        ):
            inherited_owner = self._latest_turn_owner(thread_id, exclude=tid)
            if inherited_owner is not None:
                self._turn_connections[owner_key] = inherited_owner
            elif self.kernel.store.lease_status(thread_id)[2] == 0:
                self._turn_connections[owner_key] = connection_id
        binding = self.kernel._registered_client_turn(thread_id, tid)
        if binding is not None:
            agent, runtime_config = binding
        else:
            _thread, agent, config = self._binding(thread_id, content)
            config = self._with_app_server_controls(
                config,
                thread_id=thread_id,
                turn_id=tid,
            )
            runtime_config = self._turn_runtime_config(config, thread_id=thread_id, turn_id=tid)
            runtime = self.kernel.runtime(agent, runtime_config, session_id=thread_id)
            if content is None and not subscribe:
                self._restore_worker_support(thread_id, state=state, records=_records, runtime=runtime)
            registered = self.kernel._bind_client_turn_runtime(thread_id, runtime)
            agent, runtime_config = registered.agent, registered.config
        handle = self.kernel.start(
            thread_id,
            agent,
            runtime_config,
            content,
            input_id=input_id,
            consumer="app_server",
            autostart=False,
            actor=actor,
            actor_subject_id="app-server",
        )
        self._state_manager.set_active_turn(thread_id=thread_id, turn_id=handle.run_id, handle=handle)
        if request_id is not None:
            self._router.send_response(
                connection_id,
                request_id,
                {
                    "threadId": thread_id,
                    "turnId": handle.run_id,
                    "status": "running",
                    **({"runId": handle.run_id} if content is None else {}),
                },
            )
        self.kernel._schedule_client_observation(self._observe_with_driver)
        try:
            handle.start()
        except Exception as exc:
            self._state_manager.clear_active_turn(thread_id, handle.run_id, handle=handle)
            self.kernel._abandon_handle(handle)
            self._notify_subscribers(thread_id, "error/warning", {"message": str(exc), "code": "drive_start"})
        if content is None and handle.done():
            state, _, _ = self.kernel.store.read_state(thread_id)
            if state.phase == "parked":
                self._state_manager.clear_active_turn(thread_id, handle.run_id, handle=handle)
                self.kernel._abandon_handle(handle)
        return handle

    @staticmethod
    def _has_recovery_input(store, thread_id, kinds, *, ready_only=True):
        return any(
            (entry.item.kind in kinds and entry.item.target_turn_id is None)
            or entry.item.kind in {"control", "provider_result", "provider_evidence", "child_result"}
            for entry in store.peek_inbox(thread_id, ready_only=ready_only)
        )

    def _has_recovery_work(self, state, store, thread_id, kinds):
        return (
            state.active_turn_id is not None
            or any(
                key not in state.admitted_inputs
                and queued_input_starts_turn(record)
                and record._payload["input"]["kind"] in kinds
                for key, record in state.applied_inputs.items()
            )
            or self._has_recovery_input(store, thread_id, kinds)
        )

    @staticmethod
    def _child_admissions(state: ExecutionState):
        for operation in state.operations.values():
            for attempt in operation.attempts.values():
                if attempt.child_handle is not None:
                    for handle in child_handles(attempt.child_handle):
                        yield operation.turn_id, handle

    def _background_recovery_targets(self, thread_id: str, state: ExecutionState) -> Iterator[tuple[str, list[str]]]:
        from .tool_result_read import ToolResultReadError, validate_child_graph

        store = self.kernel.store
        pending = [
            (turn_id, handle)
            for turn_id, handle in self._child_admissions(state)
            if handle["background"] and state.turns[turn_id].ended
        ]
        if not pending:
            return
        if self.kernel._has_armed_client_runtime(thread_id):
            missing = self.kernel._due_children_missing_support(thread_id)
            if missing is not None:
                admissions = {(turn_id, handle["session_id"]) for turn_id, handle in pending}
                for child_id in missing:
                    try:
                        chain, owning_turn = validate_child_graph(store, thread_id, child_id)
                    except ToolResultReadError:
                        continue
                    if owning_turn is not None and (owning_turn, chain[0]) in admissions:
                        yield owning_turn, chain
                return
        seen = {thread_id}
        while pending:
            owning_turn, handle = pending.pop()
            child_id = handle["session_id"]
            if child_id in seen:
                continue
            seen.add(child_id)
            try:
                child, _, _ = store.read_state(child_id)
            except Conflict as exc:
                if not self.kernel._is_deleted_session_conflict(exc):
                    raise
                continue
            if child.closed or child.archived:
                continue
            if (handle["turn_id"] not in child.turns or child.active_turn_id == handle["turn_id"]) and (
                child.next_drive_ms is not None or store.peek_inbox(child_id, ready_only=False)
            ):
                try:
                    chain, verified_turn = validate_child_graph(store, thread_id, child_id)
                except ToolResultReadError:
                    continue
                if verified_turn == owning_turn:
                    yield owning_turn, chain
            pending.extend((owning_turn, child_handle) for _, child_handle in self._child_admissions(child))

    def _bind_background_recovery(
        self,
        thread_id: str,
        turn_id: str,
        child_chain: list[str],
        state,
        records,
        *,
        child_snapshot=None,
        store: SessionStore | None = None,
    ) -> bool:
        if self.kernel._is_closed or not self.kernel._can_drive_client_sessions:
            return False
        store = self.kernel.store if store is None else store
        child_id = child_chain[-1]
        child, child_records, _ = child_snapshot if child_snapshot is not None else store.read_state(child_id)
        if child.closed or child.archived:
            return False
        required = self._routing_requirements(
            child_id, child, child_records, stored_inputs=self.kernel._inbox_entries(store, child_id)
        )
        worker_supports = self.kernel._client_worker_supports()
        required_creation_level = child_records[0].record.feature_level if child.strict_policy else 0
        supported = (not child.strict_policy or worker_supports.max_level >= required_creation_level) and worker_supports.accepts(
            level=required.level, handler_version=required.handler_version, capabilities=required.capabilities
        )
        armed = self.kernel._has_armed_client_runtime(thread_id)
        if supported and armed:
            return True
        _, agent, config = self._binding(thread_id, turn_id=turn_id, snapshot=(state, records), store=store)
        config = self._with_app_server_controls(config, thread_id=thread_id, turn_id=turn_id)
        config = self._turn_runtime_config(config, thread_id=thread_id, turn_id=turn_id)
        runtime = self.kernel.runtime(agent, config, session_id=thread_id, store=store)
        if not supported:
            with self.kernel._open_drive_store() as drive_store:
                children = [(sid, self.kernel._created_payload(drive_store, sid)) for sid in child_chain]
                root = self.kernel._runtime_for_session(
                    drive_store, agent, runtime.config, None, thread_id, runtime.handler_version
                )
                child_runtime = self.kernel._derive_child_runtime(drive_store, root, children)
                self._restore_worker_support(child_id, store=drive_store, runtime=child_runtime)
        if armed:
            return True
        # A background child needs its historical binding, with no recovered root handle.
        return self.kernel._bind_scheduled_client_runtime(
            thread_id, runtime, store, head=records[-1].seq, background_recovery=True
        )

    def recover(self, connection_id, thread_id, *, follow_up_only=False, lease_retry=True, watch_scheduled=False):
        if not self.kernel._can_drive_client_sessions:
            if self._gateway_approval_eligible is None or self._state_manager.is_subscribed(thread_id, connection_id):
                self.kernel._schedule_client_observation(self._observe_with_driver)
            return
        try:
            with self._state_manager.turn_lock(thread_id):
                if self._state_manager.active_turn(thread_id) is not None:
                    self.kernel._signal_client_input(thread_id)
                else:
                    state, records, _ = self.kernel.store.read_state(thread_id)
                    if watch_scheduled and (state.closed or state.archived):
                        return
                    kinds = {"follow_up"} if follow_up_only else {"user", "follow_up"}
                    root_work = self._has_recovery_work(state, self.kernel.store, thread_id, kinds)
                    if root_work and not (
                        watch_scheduled
                        and self.kernel._has_armed_client_runtime(
                            thread_id, turn_id=self._next_turn_id(thread_id, self.kernel.store, state)
                        )
                    ):
                        self._start(
                            connection_id,
                            thread_id,
                            None,
                            lease_retry=lease_retry,
                        )
                    if watch_scheduled:
                        if not root_work and self._has_recovery_input(self.kernel.store, thread_id, kinds, ready_only=False):
                            self._scheduled_host_wakes.add(thread_id)
                        for owning_turn, chain in self._background_recovery_targets(thread_id, state):
                            with suppress(UnsupportedFeatureLevel, ModelError, MissingHostBinding):
                                self._bind_background_recovery(thread_id, owning_turn, chain, state, records)
                        if self.kernel._has_armed_client_runtime(thread_id):
                            self.kernel._signal_client_input(thread_id)
        except Exception as exc:
            self._notify_subscribers(thread_id, "error/warning", {"message": str(exc), "code": "drive_start"})

    def resume_turn(self, *, connection_id, thread_id, turn_id, request_id=None):
        snapshot = self._store.read_thread(thread_id)
        if snapshot.thread.status == ThreadStatus.CLOSED:
            raise TurnResumeError("Thread is closed")
        turn = next((t for t in snapshot.turns if t.turn_id == turn_id), None)
        if turn is None:
            raise TurnResumeError("Turn does not belong to the requested thread")
        state, _, _ = self.kernel.store.read_state(thread_id)
        durable_turn = state.turns.get(turn_id)
        if durable_turn is None:
            if state.active_turn_id is not None and state.active_turn_id != turn_id:
                raise TurnResumeError("Thread has a different active turn")
            self.recover(connection_id, thread_id)
            if request_id is not None:
                self._router.send_response(
                    connection_id,
                    request_id,
                    {"threadId": thread_id, "turnId": turn_id, "runId": turn_id, "status": turn.status},
                )
            return
        if durable_turn.ended:
            # The initial thread snapshot and the reducer state are read from
            # separate database snapshots. If the terminal record commits
            # between those reads, refresh the turn projection before serving
            # the durable result so the response carries the terminal output.
            latest_turn = next(
                (candidate for candidate in self._store.read_thread(thread_id).turns if candidate.turn_id == turn_id),
                turn,
            )
            if request_id is not None:
                self._router.send_response(
                    connection_id,
                    request_id,
                    {
                        "threadId": thread_id,
                        "turnId": turn_id,
                        "runId": turn_id,
                        "status": latest_turn.status,
                        **latest_turn.result,
                    },
                )
            return
        if state.active_turn_id != turn_id:
            raise TurnResumeError("Thread has a different active turn")
        if not self.kernel._can_drive_client_sessions:
            self._claim_disconnected_turn_owner(connection_id, thread_id, state)
            self.recover(connection_id, thread_id)
            if request_id is not None:
                self._router.send_response(
                    connection_id,
                    request_id,
                    {"threadId": thread_id, "turnId": turn_id, "runId": turn_id, "status": turn.status},
                )
            return
        self.subscribe(thread_id, connection_id)
        self.kernel._clear_provider_error_for_retry(thread_id)
        if self._state_manager.active_turn(thread_id) is not None:
            if request_id is not None:
                self._router.send_response(
                    connection_id, request_id, {"threadId": thread_id, "turnId": turn_id, "runId": turn_id, "status": "running"}
                )
            return
        self._start(connection_id, thread_id, None, request_id=request_id)

    def public_thread_status(self, thread_id, *, connection_id: str | None = None):
        status = self._thread_status_projection(thread_id, connection_id=connection_id)
        return status.render() if connection_id is None else self._visible_thread_status(connection_id, status)

    def _thread_status_projection(self, thread_id, *, connection_id: str | None = None) -> _ThreadStatusProjection:
        return _capture_thread_status(
            self.kernel,
            thread_id,
            clock=self.clock,
            can_read_child=(lambda child_id: self._can_read_child(connection_id, child_id))
            if connection_id is not None
            else None,
        )

    def _fork_principal_matches(self, thread_id: str, principal: PrincipalInput | None) -> bool:
        creation = self._store._thread_creation(thread_id)
        persisted = _persisted_principal(principal) if principal is not None else None
        if persisted is not None:
            fork = creation["attributes"].get("app_server_fork", {})
            if fork.get("persisted_principal_digest") == digest(persisted.to_dict()):
                return True
        expected = (
            {
                "tenant_id": self.kernel.tenant_id,
                "subject_id": "app-server",
                "subject_kind": "service",
                "attributes": {"role": "app-server"},
            }
            if principal is None
            else _principal_payload(principal)
        )
        return creation.get("principal") == expected or self._store._encoded_thread_principal(thread_id) == expected

    def fork_thread(self, params, *, principal: PrincipalInput | None = None):
        from .fork import fork_thread

        destination_id = "fork/" + digest([params["threadId"], params["forkId"]])
        try:
            self._store._thread_creation(destination_id)
        except KeyError:
            pass
        else:
            if not self._fork_principal_matches(destination_id, principal):
                raise SubmissionConflict("submission_conflict")

        result = fork_thread(self.kernel, self._host, params, principal=principal)
        if result.get("replayed") and not self._fork_principal_matches(destination_id, principal):
            raise SubmissionConflict("submission_conflict")
        return result

    def read_context(self, thread_id):
        return context_view(self.kernel.store, thread_id)

    def compact_thread(
        self,
        *,
        thread_id,
        action_id,
        expected_context_version=None,
        connection_id=None,
        actor: PrincipalInput | None = None,
    ):
        params = {"threadId": thread_id, "actionId": action_id}
        if expected_context_version is not None:
            params["expectedContextVersion"] = expected_context_version
        request_id = "compaction/" + digest([thread_id, action_id])
        content = {
            "text": "",
            "messages": [],
            "metadata": {"request_compaction": True},
            "app_server_compaction": params,
        }

        def check_compaction(state: ExecutionState, context_version: str | None) -> None:
            if state.closed or state.archived:
                raise TurnResumeError("Thread is closed or archived")
            if expected_context_version is not None and context_version != expected_context_version:
                raise ContextVersionMismatch("context_version_mismatch")

        try:
            receipt = self.kernel._submit_client_compaction(
                thread_id,
                InboxItem(request_id, "user", {"content": content}),
                actor=actor,
                read_context_version=lambda: (
                    self.read_context(thread_id)["contextVersion"] if expected_context_version is not None else None
                ),
                check_current=check_compaction,
            )
        except Conflict as exc:
            if str(exc) == "session or cursor not found":
                raise KeyError(thread_id) from exc
            raise SubmissionConflict("submission_conflict") from exc
        result = {
            "threadId": thread_id,
            "actionId": action_id,
            "requestId": request_id,
            "inputSeq": receipt.input_seq,
            "accepted": True,
            "replayed": receipt.replayed,
        }
        if not receipt.replayed:
            self.recover(connection_id, thread_id)
        return result

    def select_model(self, *, thread_id, input_id, selection, actor: PrincipalInput | None = None):
        snapshot = self._store.read_thread(thread_id)
        if snapshot.thread.status in {ThreadStatus.CLOSED, ThreadStatus.ARCHIVED}:
            raise SubmissionConflict("submission_conflict")
        requirements = None
        if selection is not None and self.kernel._can_drive_client_sessions:
            try:
                requirements = static_model_selection_requirements(
                    selection,
                    resolve_model=self._host.resolve_model,
                    handler_version=self.kernel.default_handler_version,
                )
            except ModelError:
                pass
            except Conflict:
                raise
            except ValueError:
                pass
        try:
            self.kernel.push(
                thread_id,
                InboxItem(
                    input_id,
                    "model_selection",
                    {"selection": selection},
                ),
                actor=actor,
                actor_subject_id="app-server",
            )
            if requirements is not None:
                self.kernel._ensure_static_worker_support(
                    level=requirements.level,
                    capabilities=requirements.capabilities,
                )
                if self.kernel._has_armed_client_runtime(thread_id):
                    self.kernel._signal_client_input(thread_id)
        except UnsupportedFeatureLevel:
            raise
        except Conflict as exc:
            raise SubmissionConflict("submission_conflict") from exc
        return {"threadId": thread_id, "inputId": input_id, "accepted": True}

    def _controller_actor_payload(self, thread_id: str, actor: PrincipalInput | None) -> dict[str, Any]:
        if actor is None:
            principal = self.kernel._session_principal(thread_id)
            payload = principal.to_dict()
            payload["attributes"] = self.kernel.read_record_content(
                thread_id,
                1,
                principal.attributes,
                slot=SESSION_PRINCIPAL_ATTRIBUTES,
            )
        else:
            payload = _principal_payload(actor)
        if payload["tenant_id"] != self.kernel.tenant_id:
            raise ValueError("input actor must use the session tenant")
        return payload

    def _controller_actor_matches(
        self,
        thread_id: str,
        item: InboxItem,
        actor_payload: dict[str, Any],
    ) -> bool:
        retained = item.actor
        if retained is None:
            return False
        retained_payload = {key: retained[key] for key in ("tenant_id", "subject_id", "subject_kind")}
        retained_attributes = self.kernel.read_input_content(
            thread_id,
            item.input_id,
            retained["attributes"],
            slot=INPUT_ACTOR_ATTRIBUTES,
        )
        retained_payload["attributes"] = retained_attributes
        return canonical_json_bytes(retained_payload) == canonical_json_bytes(actor_payload)

    def controller_action(
        self,
        *,
        thread_id,
        turn_id,
        action_id,
        action,
        connection_id,
        actor: PrincipalInput | None = None,
    ):
        from vv_agent.app_server.protocol.identity import client_id

        for identity, name in ((thread_id, "threadId"), (turn_id, "turnId"), (action_id, "actionId")):
            self._validate_public_controller_action_identity(identity, name)
        try:
            client_id(action_id, "actionId")
        except ValueError as exc:
            raise TurnResumeError(str(exc)) from exc
        self._validate_public_controller_action(action)
        input_id = "controller/" + derive_controller_command_id(thread_id, turn_id, action_id)
        response = {"threadId": thread_id, "turnId": turn_id, "actionId": action_id, "accepted": True, "status": "running"}

        def authorize_child(target_id: str, target_turn_id: str) -> bool:
            return self._host.authorize(
                connection_id,
                "turn/action",
                {"threadId": target_id, "turnId": target_turn_id, "actionId": action_id, "action": action},
            )

        def wake_pending(target_id: str) -> None:
            try:
                stored = self.kernel.store.read_input(target_id, input_id)
                if stored is None or stored.consumed_seq is not None:
                    return
                self._recover_written_target(thread_id, turn_id, target_id, input_id=input_id)
            except Exception:
                # A local wake failure leaves the accepted controller input replayable.
                pass

        previous = self.kernel._retained_reply(thread_id, input_id)
        if previous:
            target_id, retained = previous
            if retained.kind == "user" and target_id != thread_id:
                target_turn_id = retained.target_turn_id
                if target_turn_id is None or not authorize_child(target_id, target_turn_id):
                    raise PermissionError("permission_denied")
            actor_payload = self._controller_actor_payload(thread_id, actor)
            if not self._controller_actor_matches(target_id, retained, actor_payload):
                raise SubmissionConflict("submission_conflict")
            if retained.kind == "user":
                retained_content = hydrate_input(retained, self._hydration(target_id)).payload.get("content")
                if not isinstance(retained_content, dict):
                    raise SubmissionConflict("submission_conflict")
                original = {"kind": "respond", **retained_content["metadata"]["interaction_response"]}
            elif retained.kind == "control":
                original = {"kind": retained.payload["action"]}
            else:
                original = None
            if canonical_json_bytes(original) != canonical_json_bytes(action):
                raise SubmissionConflict("submission_conflict")
            wake_pending(target_id)
            return response
        from vv_agent.interaction import InteractionAnswer, InteractionReplyTarget

        from .interactions import InteractionError
        from .tool_result_read import ToolResultReadError, validate_child_graph

        target_id = thread_id
        if action["kind"] == "respond":
            target = InteractionReplyTarget.from_dict(action["target"])
            target_id = target.session_id
            if target.session_id != thread_id:
                if not authorize_child(target.session_id, target.turn_id):
                    raise PermissionError("permission_denied")
                try:
                    _, root_turn = validate_child_graph(self.kernel.store, thread_id, target.session_id)
                except ToolResultReadError:
                    raise InteractionError("stale_interaction") from None
                if root_turn != turn_id:
                    raise TurnMismatch("Turn does not own the child interaction")
            target_state, _, _ = self.kernel.store.read_state(target.session_id)
            if target.turn_id not in target_state.turns:
                raise TurnMismatch("Turn does not belong to the target session")
        state, _, _ = self.kernel.store.read_state(thread_id)
        if turn_id not in state.turns:
            raise TurnMismatch("Turn does not belong to the requested thread")
        if state.active_turn_id is not None and state.active_turn_id != turn_id:
            raise TurnMismatch("Thread has a different active turn")
        actor_payload = self._controller_actor_payload(thread_id, actor)
        runtime = self._store._runtime_view(thread_id)
        try:
            if action["kind"] == "respond":
                self.kernel.answer(
                    thread_id,
                    runtime,
                    target,
                    InteractionAnswer.from_dict(action["answer"]),
                    input_id,
                    actor=actor_payload,
                )
            else:
                self.kernel.push(
                    thread_id,
                    InboxItem(
                        input_id,
                        "control",
                        {"action": action["kind"]},
                        turn_id,
                        state.turns[turn_id].start._payload["generation"],
                    ),
                    actor=actor_payload,
                    actor_subject_id="app-server",
                )
        except Conflict as exc:
            raise SubmissionConflict("submission_conflict") from exc
        except InteractionError:
            raise
        except ValueError as exc:
            raise TurnResumeError(str(exc)) from exc
        wake_pending(target_id)
        return response

    def _child_turn_recovery_root(
        self, child_id: str, *, store: SessionStore | None = None
    ) -> tuple[str, str, list[str] | None] | None:
        from .tool_result_read import validate_child_graph

        store = self.kernel.store if store is None else store
        seen: set[str] = set()
        root_id = child_id
        while root_id not in seen:
            seen.add(root_id)
            page = store.read(root_id, limit=1)
            if not page.records or page.records[0].record.kind != "session_created":
                return None
            row = page.records[0]
            ancestor_id = row.record._payload["parent_session_id"]
            if ancestor_id is not None:
                root_id = ancestor_id
                continue
            chain, root_turn_id = validate_child_graph(store, root_id, child_id)
            state, _, _ = store.read_state(root_id)
            if root_turn_id is None or state.closed or state.archived:
                return None
            background = state.turns[root_turn_id].ended and any(
                handle["background"] and handle["session_id"] == chain[0]
                for turn_id, handle in self._child_admissions(state)
                if turn_id == root_turn_id
            )
            if state.active_turn_id != root_turn_id and not background:
                return None
            creation = hydrate_record_payload(row, self._hydration(root_id, store))
            return (root_id, root_turn_id, chain if background else None) if "app_server" in creation["attributes"] else None
        return None

    def _recover_written_target(self, thread_id: str, turn_id: str, target_id: str, *, input_id: str) -> None:
        store = self.kernel.store
        creation = store.read(thread_id, limit=1).records[0].record
        is_child = creation._payload["parent_session_id"] is not None
        if is_child or target_id != thread_id:
            recovery = self._child_turn_recovery_root(target_id)
            if recovery is None or (not is_child and recovery[:2] != (thread_id, turn_id)):
                return
            thread_id, turn_id, child_chain = recovery
            if child_chain is not None:
                with self._state_manager.turn_lock(thread_id):
                    state, records, _ = store.read_state(thread_id)
                    child_snapshot = store.read_state(target_id)
                    child = child_snapshot[0]
                    stored = store.read_input(target_id, input_id)
                    if (
                        state.closed
                        or state.archived
                        or child.closed
                        or child.archived
                        or stored is None
                        or stored.consumed_seq is not None
                        or child.active_turn_id is None
                        or child.active_turn_id != stored.item.target_turn_id
                    ):
                        return
                    if self._bind_background_recovery(
                        thread_id, turn_id, child_chain, state, records, child_snapshot=child_snapshot
                    ):
                        self.wake(thread_id)
                return
        self._recover_written_turn(thread_id, turn_id)

    def _recover_written_turn(self, thread_id: str, turn_id: str) -> None:
        if self.kernel._is_closed:
            return
        with self._state_manager.turn_lock(thread_id):
            state, records, _ = self.kernel.store.read_state(thread_id)
            if state.active_turn_id != turn_id or state.closed or state.archived:
                return
            active = self._state_manager.active_turn(thread_id)
            if (
                active is not None
                or self.kernel._has_armed_client_runtime(thread_id, turn_id=turn_id)
                or not self.kernel._can_drive_client_sessions
            ):
                self.wake(thread_id)
                return
            _, agent, config = self._binding(thread_id, turn_id=turn_id, snapshot=(state, records))
            config = self._with_app_server_controls(config, thread_id=thread_id, turn_id=turn_id)
            runtime_config = self._turn_runtime_config(config, thread_id=thread_id, turn_id=turn_id)
            runtime = self.kernel.runtime(agent, runtime_config, session_id=thread_id)
            self._restore_worker_support(thread_id, state=state, records=records, runtime=runtime)
            with self.kernel._attach_recovered_client_turn(thread_id, turn_id, runtime) as attached:
                if attached is None:
                    return
                _, _, handle = attached
            self._state_manager.set_active_turn(thread_id=thread_id, turn_id=turn_id, handle=handle)
            try:
                handle.start()
            except Exception:
                self._state_manager.clear_active_turn(thread_id, turn_id, handle=handle)
                self.kernel._abandon_handle(handle)
                raise
        self.kernel._schedule_client_observation(self._observe_with_driver, ignore_stopped=True)

    def resolve_approval(
        self,
        *,
        connection_id,
        thread_id,
        turn_id,
        request_id,
        decision,
        actor: PrincipalInput | None = None,
        authorization_params: dict[str, Any] | None = None,
    ):
        from vv_agent.approval import ApprovalDecision

        state, _, _ = self.kernel.store.read_state(thread_id)
        input_id = f"approval/{request_id}/answer"
        if getattr(state, "policy_feature_level", 0) == 6:
            actor_subject_id = (
                cast(Mapping[str, Any], actor).get("subject_id")
                if isinstance(actor, Mapping)
                else getattr(actor, "subject_id", None)
            )
            subject_id = actor_subject_id or "anonymous"
            input_id = f"approval/{request_id}/vote/{subject_id}"
        previous = self.kernel._retained_reply(thread_id, input_id)
        if state.active_turn_id != turn_id and not previous:
            raise TurnResumeError("Turn does not belong to the active thread")
        runtime = self._store._runtime_view(thread_id)
        target_thread_id = thread_id
        recovery_turn_id = turn_id

        def authorize_target(target: str, target_turn: str | None) -> None:
            nonlocal recovery_turn_id, target_thread_id
            if target == thread_id:
                if target_turn is not None:
                    recovery_turn_id = target_turn
                return
            params = (
                authorization_params
                if authorization_params is not None
                else {
                    "requestId": request_id,
                    "decision": decision["action"],
                    "reason": decision["reason"],
                    "metadata": decision["metadata"],
                }
            )
            if target_turn is None or not self._host.authorize(
                connection_id, "approval/resolve", {**params, "threadId": target, "turnId": target_turn}
            ):
                raise PermissionError("permission_denied")
            target_thread_id = target

        try:
            self.kernel._approve(
                thread_id,
                runtime,
                request_id,
                ApprovalDecision(**decision),
                input_id,
                actor=actor,
                authorize_target=authorize_target,
            )
        except Conflict as exc:
            raise SubmissionConflict("submission_conflict") from exc
        if getattr(state, "policy_feature_level", 0) == 6:
            updated, _, _ = self.kernel.store.read_state(target_thread_id)
            pending = any(
                attempt.approval is None and attempt.wait is not None and attempt.wait.get("handle", {}).get("kind") == "approval"
                for operation in updated.operations.values()
                for attempt in operation.attempts.values()
            )
            if pending:
                return
        # The durable answer is authoritative. Release any legacy provider
        # waiter, then attempt execution without changing the replayable receipt.
        self._router.cancel_server_request(RequestId(request_id))
        with suppress(Exception):
            self._recover_written_target(thread_id, recovery_turn_id, target_thread_id, input_id=input_id)

    def join(self):
        self.kernel._join_client(
            consumer="app_server",
            observed_sessions=self._notification_positions.__iter__,
            observe=self._observe_with_driver,
            clock=self.clock,
        )
