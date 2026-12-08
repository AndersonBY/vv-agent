"""Synchronous, lease-fenced driver. Durable facts live only in the session log."""

from __future__ import annotations

import logging
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from copy import copy, deepcopy
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, cast

from vv_agent.budget import BudgetEvaluator, BudgetExhaustion
from vv_agent.constants import SUB_TASK_STATUS_TOOL_NAME
from vv_agent.kernel import _driver_outcomes
from vv_agent.kernel._boundary_hydration import (
    _MISSING,
    HydratedFoldResult,
    SessionHydration,
    _lookup_input_owner,
    _payload_slots,
    _session_content_frame,
    declared_content_ref,
    hydrate_and_fold_records,
    hydrate_session_record_payload,
    logical_owner_links,
    validate_logical_content_frame,
)
from vv_agent.kernel._budget import BudgetObservation, HostCostObservation, _BudgetStopIteration
from vv_agent.kernel._budget_values import BudgetUnavailableReason
from vv_agent.kernel._cancellation import Cancellation
from vv_agent.kernel._content import SESSION_ATTRIBUTES, ContentRef, KeyUnavailable, SessionHead
from vv_agent.kernel._content_publication import _REFERENCE_DIGESTS, COUNTING_EVIDENCE
from vv_agent.kernel._content_runtime import _uses_postgres_objects, _uses_sqlite_objects
from vv_agent.kernel._driver import CoreDriver
from vv_agent.kernel._driver_planning import ProviderAvailable, _PlanningStopIteration
from vv_agent.kernel._event_validation import validate_retained_event
from vv_agent.kernel._execution_values import SubTaskOutcome
from vv_agent.kernel._hydration import DefinitionContent, HydrationError, reference_digest
from vv_agent.kernel._record_codec import RecordError
from vv_agent.kernel._reducer import Fold as CoreFold
from vv_agent.kernel._reducer import logical_operation_payloads
from vv_agent.kernel._requirements import normalize_requirements
from vv_agent.kernel._sql import MAX_WORKER_FEATURE_LEVEL, UnsupportedFeatureLevel, _supports_required_level
from vv_agent.kernel._state import child_handles
from vv_agent.kernel._summary_requests import compaction_request
from vv_agent.kernel._tool_values import ToolExecutionResult
from vv_agent.tools.base import ToolContext
from vv_agent.tools.handlers.sub_agents import create_sub_task
from vv_agent.types import AgentTask, Message

from . import _drive_phase, _driver_dispatch, _driver_inputs, _driver_planning, _driver_recovery
from ._driver_scope import HeartbeatStopped as HeartbeatStopped
from ._driver_scope import _lease_backend, _Scope
from ._driver_scope import _LeaseHeartbeat as _LeaseHeartbeat
from .bindings import MissingHostBinding
from .context import project_context
from .projection import (
    fold_hydrated_records,
    hydrate_input,
    hydrate_records,
    hydrate_stored_record,
    hydration_for_session_store,
)
from .providers import (
    Accepted,
    Definitive,
)
from .records import InboxItem, Record, copy_json
from .reducer import Attempt, ExecutionState, Operation, _fold_factory_for
from .runtime import Runtime, _LocalTurnObserver
from .runtime import RuntimeNotReady as RuntimeNotReady
from .store import Conflict, Lease, SessionStore, StoredRecord
from .timing import Clock, LeaseKeeper


def read_state(store: SessionStore, sid: str) -> tuple[ExecutionState, tuple[StoredRecord, ...], int]:
    return store.read_state(sid)


logger = logging.getLogger(__name__)
_NOT_VERIFIED = object()
_REUSED_LOGICAL_CONTENT_SLOTS = frozenset(
    {
        "budget_admission",
        COUNTING_EVIDENCE,
        "evidence",
        "request",
        "result",
        "tool",
        "usage",
    }
)


def _record_has_retained_content(record: Record) -> bool:
    return any(
        value is not _MISSING and value is not None and declared_content_ref(value) is not None
        for _path, _slot, value in _payload_slots(record.kind, record._payload)
    )


def _record_needs_logical_hydration(record: Record) -> bool:
    return record.kind != "turn_ended" and _record_has_retained_content(record)


@dataclass(frozen=True, slots=True)
class _LogicalPrefix(HydratedFoldResult):
    retry_record_ids: frozenset[str]
    retry_source_record_ids: frozenset[str]
    deep_record_ids: frozenset[str]
    raw_records: tuple[StoredRecord, ...]
    owner_links: tuple[tuple[str, str, ContentRef], ...]


def _is_content_ref(value: Any) -> bool:
    if isinstance(value, ContentRef):
        return True
    if type(value) is not dict:
        return False
    try:
        ContentRef.from_dict(value)
    except (TypeError, ValueError):
        return False
    return True


def _single_primary_receipt(operation: Operation) -> Attempt | None:
    if operation.kind != "model" or operation.selected_attempt != 1 or len(operation.attempts) != 1:
        return None
    attempt = operation.attempts[1]
    if (
        attempt.state != "completed"
        or attempt.result is None
        or attempt.context != "normal"
        or attempt.plan._payload["purpose"] != "primary"
    ):
        return None
    return attempt


def _project_configured_child_results(
    plan: Record,
    outcomes: Sequence[SubTaskOutcome],
    delegation: Mapping[str, Any],
) -> ToolExecutionResult:
    del delegation
    values = iter(outcomes)
    context = SimpleNamespace(
        sub_task_runner=lambda _request: next(values),
        sub_task_manager=None,
        run_context=None,
        ctx=None,
        tool_call_id="",
        workspace_backend=None,
    )
    result = create_sub_task(
        cast(ToolContext, context),
        copy_json(plan._payload["request"]["arguments"]) | {"wait_for_completion": True},
    )
    result.tool_call_id = plan._payload["request"]["id"]
    return result


class _Driver(CoreDriver):
    scope: _Scope

    def __init__(
        self,
        store: SessionStore,
        sid: str,
        runtime: Runtime,
        scope: _Scope,
        *,
        one_turn: bool = False,
        expected_head: SessionHead | tuple[int, str] | None = None,
    ):
        self.runtime, self.one_turn = runtime, one_turn
        self._load_state_version = 0
        self._logical_dirty = False
        self._logical_scope_depth = 0
        self._active_logical_fold: CoreFold | None = None
        self._logical_hydrated_records: tuple[StoredRecord, ...] = ()
        self._logical_history_deferred = False
        self._logical_projected_state: ExecutionState | None = None
        self._logical_retry_record_ids: set[str] = set()
        self._logical_retry_source_record_ids: set[str] = set()
        self._logical_deep_record_ids: set[str] = set()
        self._logical_prefix: _LogicalPrefix | None = None
        self._logical_frame_verified_record_ids: set[str] = set()
        self._logical_frame_fingerprints: dict[tuple[str, str, str, str, ContentRef], str] = {}
        self._logical_prefix_fingerprints: dict[tuple[str, str, str, str, ContentRef], str] = {}

        def observe_cost() -> dict[str, Any] | None:
            cost = None
            if runtime.config.host_cost_meter is not None:
                with suppress(Exception):
                    observed = runtime.config.host_cost_meter.read()
                    cost = observed.to_dict() if observed else None
            return cost

        def emit_phase(duration: float, fields: dict[str, Any]) -> None:
            logger.log(
                logging.WARNING if duration >= runtime.ttl_ms / 2 else logging.DEBUG,
                "session transaction phase",
                extra=fields,
            )

        super().__init__(
            store,
            sid,
            scope,
            fold_factory=lambda: _fold_factory_for(store)(),
            clock=runtime.clock,
            observe_cost=observe_cost,
            hook=lambda point, record: runtime.hook(point, record),
            emit_phase=emit_phase,
            content_reader=runtime.content_reader,
            expected_head=expected_head,
            project_configured_child_results=_project_configured_child_results,
        )

    def load_state(self) -> None:
        super().load_state()
        if self.runtime.config.strict_policy != self.state.strict_policy:
            raise Conflict("runtime strict_policy does not match retained session activation")
        self._counting_bootstrap_handoff = None
        if self.records and self.records[0].record.feature_level in {2, 5, 6}:
            created = self.records[0].record
            bootstrap_level = normalize_requirements(created._payload["bootstrap"]).level
            # The locked SQL route may select a typed lower-level input in place of the counting bootstrap.
            if bootstrap_level == 4 and getattr(self.store, "worker_level", None) == 2:
                self._counting_bootstrap_handoff = getattr(self.store, "_draft_bootstrap_handoff", None)
            if not callable(self._counting_bootstrap_handoff) and not self._supports_execution_level(bootstrap_level):
                raise UnsupportedFeatureLevel(f"session feature level {bootstrap_level} exceeds supported execution level")
        self._require_executable_records(self.records)
        self._load_state_version += 1
        self._invalidate_logical_view()
        self._raw_prefix_changed()

    def _draft_handoff_after_turn(self) -> bool:
        handoff = self._counting_bootstrap_handoff
        return callable(handoff) and handoff(self.sid)

    def _supports_execution_level(self, level: int) -> bool:
        return level <= MAX_WORKER_FEATURE_LEVEL or _supports_required_level(getattr(self.store, "worker_level", 1), level)

    def _require_executable_records(self, records: tuple[StoredRecord, ...]) -> None:
        for stored in records:
            record = stored.record
            if not self._supports_execution_level(record.feature_level):
                raise UnsupportedFeatureLevel(f"record feature level {record.feature_level} exceeds supported execution level")

    def extend(self, records: tuple[StoredRecord, ...]) -> None:
        self._require_executable_records(records)
        super().extend(records)
        if records:
            if self._logical_history_deferred:
                self._discard_active_logical_view()
            elif self._active_logical_fold is not None:
                try:
                    self._active_logical_fold = self._extend_logical_fold(records)
                except (HydrationError, KeyUnavailable):
                    self._invalidate_logical_view()
                    self._raw_prefix_changed()
                    return
            self._raw_prefix_changed()

    def _raw_prefix_changed(self) -> None:
        if self._logical_scope_depth:
            self._logical_dirty = True

    def bind_turn(self) -> None:
        state = self.fold.state if self._logical_dirty else self.state
        tid = state.active_turn_id
        changed = tid != self.active_tid
        if changed:
            self.active_since = self.clock.monotonic_ns()
            self.active_tid = tid
        generation = state.turns[tid].start._payload["generation"] if tid else None
        self.scope.bind_turn(tid, generation, state.applied_inputs)
        observer = self.runtime._on_local_turn_bound
        if changed and tid is not None and observer is not None and not self.scope.lost:
            # A UI routing failure cannot invalidate a committed turn transition.
            with suppress(Exception):
                lease = self.scope.lease
                started = self._stored_by_id[state.turns[tid].start.record_id]
                observer(lease, tid, started.writer_epoch == lease.epoch, None)

    def commit(
        self,
        records: list[Record],
        consumed: tuple[str, ...] = (),
        *,
        guarded: bool = False,
        prepare: Callable[[Any], list[Record]] | None = None,
        child_admission: bool = False,
        _logical_base: CoreFold | None = None,
    ) -> None:
        if self._logical_history_deferred and (prepare is not None or any(r.kind != "turn_ended" for r in records)):
            self._materialize_logical_history()
        # A surrounding execution scope may hold logical state. Commits always advance the raw fold.
        logical_state = self.state if self.content_reader is not None and self.state is not self.fold.state else None
        load_state_version = self._load_state_version
        record_count = len(self.records)
        if logical_state is not None:
            self.state = self.fold.state
        logical_base = _logical_base
        if logical_base is None and logical_state is not None and self._active_logical_fold is not None:
            logical_base = self._active_logical_fold.fork()
        counter = nullcontext()
        if any(record.kind == "context_compacted" for record in records):
            from vv_agent.kernel._compaction_counting import _draft_counting_counter

            from . import _compaction_counting

            counter = _draft_counting_counter(_compaction_counting._bound_message_counter)
        try:
            with counter:
                super().commit(
                    records,
                    consumed,
                    guarded=guarded,
                    prepare=prepare,
                    child_admission=child_admission,
                    _logical_base=logical_base,
                )
        finally:
            if logical_state is not None and self._load_state_version == load_state_version:
                advanced = len(self.records) != record_count
                if advanced and self._active_logical_fold is not None:
                    assert self._logical_projected_state is not None
                    self._state = self._logical_projected_state
                    self._logical_dirty = False
                else:
                    self._state = logical_state
                    self._logical_dirty = advanced

        observer = self.runtime._on_local_turn_bound
        if (
            observer is not None
            and not self.scope.lost
            and (
                child_admission
                or any(record.kind == "op_parked" and record._payload["handle"]["kind"] == "approval" for record in records)
            )
        ):
            with suppress(Exception):
                self._bind_committed_wait(observer, self.records[record_count:], child_admission)

    def _bind_committed_wait(self, observer: _LocalTurnObserver, rows: tuple[StoredRecord, ...], child_admission: bool) -> None:
        state = self.fold.state
        tid = state.active_turn_id
        if not rows or tid is None:
            return
        lease = self.scope.lease
        if self._stored_by_id[state.turns[tid].start.record_id].writer_epoch == lease.epoch:
            return
        parks = tuple(
            row.record
            for row in rows
            if row.writer_epoch == lease.epoch and row.record.turn_id == tid and row.record.kind == "op_parked"
        )
        if child_admission:
            # A takeover can open a new child wait without owning the parent turn's callback route.
            for record in parks:
                handle = record._payload["handle"]
                if handle["kind"] == "child" and not handle["background"]:
                    for child in child_handles(handle):
                        observer(lease, tid, True, (record, (child["session_id"], child["turn_id"])))
            return
        parked = {(record.operation_id, record.attempt) for record in parks if record._payload["handle"]["kind"] == "approval"}
        if parked:
            pending = {key for key, wait in state._pending_turn_waits(tid) if wait["handle"]["kind"] == "approval"}
            # The route covers the turn and cannot adopt an earlier pending request.
            if pending and pending <= parked:
                observer(lease, tid, True, None)

    @property
    def state(self) -> ExecutionState:
        """Restore a committed logical view lazily when its execution scope still needs it."""

        if self._logical_dirty:
            result = self._logical_view()
            self._state = result.state
            self._logical_dirty = False
        return self._state

    @state.setter
    def state(self, value: ExecutionState) -> None:
        self._state = value
        self._logical_dirty = False

    def _logical_state(self) -> ExecutionState:
        if self.content_reader is None:
            return self._state
        if self._logical_scope_depth == 0:
            self._invalidate_logical_view()
            return self._logical_view().state
        if self._state is not self.fold.state and not self._logical_dirty:
            return self._state
        return self._logical_view().state

    def _invalidate_logical_view(self) -> None:
        self._discard_active_logical_view()
        self._logical_prefix = None
        self._logical_prefix_fingerprints.clear()

    def _discard_active_logical_view(self) -> None:
        self._active_logical_fold = None
        self._logical_hydrated_records = ()
        self._logical_history_deferred = False
        self._logical_projected_state = None
        self._logical_retry_record_ids.clear()
        self._logical_retry_source_record_ids.clear()
        self._logical_deep_record_ids.clear()
        self._logical_frame_verified_record_ids.clear()
        self._logical_frame_fingerprints.clear()

    def _materialize_logical_history(self) -> None:
        self._discard_active_logical_view()
        self.state = self._logical_view().state

    def _park_logical_view(self) -> None:
        if self._logical_history_deferred:
            self._invalidate_logical_view()
            return
        reader = self.content_reader
        fingerprints = getattr(reader, "fingerprints", None)
        if not isinstance(fingerprints, dict):
            # A reader without a verification frame must rehydrate on the next step.
            self._invalidate_logical_view()
            return
        self._logical_frame_fingerprints.update(fingerprints)
        if (
            self._active_logical_fold is not None
            and self._logical_projected_state is not None
            and len(self._active_logical_fold.history) == len(self.records)
        ):
            prefix = self._logical_prefix
            if prefix is not None and self._matches_raw_prefix(prefix.raw_records):
                owner_links = prefix.owner_links + tuple(logical_owner_links(self.records[len(prefix.raw_records) :], reader))
            else:
                owner_links = tuple(logical_owner_links(self.records, reader))
            self._logical_prefix = _LogicalPrefix(
                self._active_logical_fold,
                self._logical_projected_state,
                self._logical_hydrated_records,
                frozenset(self._logical_retry_record_ids),
                frozenset(self._logical_retry_source_record_ids),
                frozenset(self._logical_deep_record_ids),
                self.records,
                owner_links,
            )
            self._logical_prefix_fingerprints = dict(self._logical_frame_fingerprints)
        self._discard_active_logical_view()

    def _archived_receipt_prefix(self, hydration: SessionHydration) -> tuple[StoredRecord, ...]:
        """Identify independent closed model turns that cannot affect a retained receipt."""

        ledger_mode = getattr(self.store, "_ledger_integrity_mode", None)
        if not callable(ledger_mode) or ledger_mode() != "signed":
            return ()
        # SQL owner links cannot establish that an external object is still readable.
        if _uses_sqlite_objects(self.store) or _uses_postgres_objects(self.store):
            return ()
        state = self.fold.state
        active = state.active_turn_id
        if active is None or len(state.turns) < 2:
            return ()
        turn = state.turns[active]
        if turn.cancelled or turn.suspended or turn.wait is not None:
            return ()
        operation_turns = set()
        attempt = None
        for operation in state.operations.values():
            selected = _single_primary_receipt(operation)
            if selected is None or operation.turn_id in operation_turns:
                return ()
            operation_turns.add(operation.turn_id)
            if operation.turn_id == active:
                attempt = selected
        if attempt is None or attempt.result is None or self.records[-1].record.record_id != attempt.result.record_id:
            return ()
        assert_link = getattr(hydration.reader, "assert_link", None)
        if not callable(assert_link) or self.runtime.hooks.has_hooks() or self.runtime.config.after_cycle_hooks:
            return ()
        agent = self.runtime.agent
        if agent.output_guardrails or agent.output_type is not None or agent.output_validation_enabled:
            return ()
        deferred_kinds = {"turn_started", "turn_ended", "op_planned", "op_started", "op_completed", "usage_observed"}
        archived = []
        memory = []
        for row in self.records:
            record = row.record
            if record.turn_id == active:
                # An active input or boundary can resume work against the cross-turn transcript.
                if record.kind in {"input_applied", "context_compacted"}:
                    return ()
                if record.kind == "boundary_recorded":
                    p = record._payload
                    if (
                        record.feature_level != 1
                        or p["stage"] not in {"memory_started", "memory_completed"}
                        or p["source_operation_id"] is not None
                        or p["source_digest"] is not None
                    ):
                        return ()
                    memory.append(row)
                continue
            if record.turn_id not in state.turns:
                continue
            if record.feature_level != 1:
                return ()
            if record.kind == "input_applied":
                if record._payload["input"]["kind"] != "user" or record._payload["target_wait_id"] is not None:
                    return ()
                continue
            if record.kind not in deferred_kinds:
                return ()
            if record.kind == "turn_ended" and record._payload["status"] != "completed":
                return ()
            archived.append(row)

        created = self.records[0]
        attributes = created.record._payload["attributes"]
        if _is_content_ref(attributes):
            attributes = hydration.read(f"record:{created.seq}", SESSION_ATTRIBUTES, ContentRef.from_dict(attributes))
        seed = attributes.get("seed") if type(attributes) is dict else None
        if type(seed) is not dict or seed.get("unseen_input_protection", False):
            return ()
        receipt = self.hydrate_record_field(attempt.result, "result", attempt.result._payload["result"])
        if type(receipt) is not dict or receipt.get("tool_calls") or receipt.get("error_code"):
            return ()
        if self.hydrated_definition(turn.start).task.no_tool_policy != "finish":
            return ()
        if memory and not self._independent_memory_observation(hydration, turn.start, attempt.plan, memory):
            return ()
        # The signed skeleton still binds the archived owners. A transcript or
        # historical projection materializes their contents through its own frame.
        for row in archived:
            for owner, slot, ref in logical_owner_links((row,)):
                digest_field = _REFERENCE_DIGESTS.get((row.record.kind, slot))
                if digest_field is not None and reference_digest(ref) != row.record._payload[digest_field]:
                    return ()
                assert_link(hydration.tenant_id, hydration.session_id, owner, slot, ref)
        return tuple(archived)

    def _independent_memory_observation(
        self, hydration: SessionHydration, start: Record, plan: Record, records: list[StoredRecord]
    ) -> bool:
        """Recognize a completed automatic observation that did not rewrite context."""
        if len(records) != 2:
            return False
        started, completed = records
        begin, end = started.record._payload, completed.record._payload
        if (
            begin["stage"] != "memory_started"
            or end["stage"] != "memory_completed"
            or begin["boundary_id"] != end["boundary_id"]
            or not self.stored_record(start).seq < started.seq < completed.seq < self.stored_record(plan).seq
        ):
            return False

        input_ids = start._payload["input_ids"]
        if len(input_ids) != 1:
            return False
        applied = self.fold.state.applied_inputs.get(input_ids[0])
        if applied is None or applied.turn_id is not None:
            return False
        source = applied._payload
        if source["disposition"] != "queued" or source["target_wait_id"] is not None or source["input"]["kind"] != "user":
            return False
        item = InboxItem(**hydrate_session_record_payload(self.stored_record(applied), hydration)["input"])
        if compaction_request(item) is not None:
            return False

        opened = hydrate_session_record_payload(started, hydration)["data"]["event"]
        closed = hydrate_session_record_payload(completed, hydration)["data"]["event"]
        validate_retained_event(opened)
        validate_retained_event(closed)
        boundary_id = begin["boundary_id"]
        return (
            opened["type"] == "memory_compact_started"
            and closed["type"] == "memory_compact_completed"
            and opened["event_id"] == f"sk/memory/{boundary_id}/started"
            and closed["event_id"] == f"sk/memory/{boundary_id}/completed"
            and opened["run_id"] == closed["run_id"] == start.turn_id
            and opened["session_id"] == closed["session_id"] == self.sid
            and opened.get("cycle_index") is not None
            and opened["cycle_index"] == closed.get("cycle_index")
            and opened["trigger"] == "full_threshold"
            and closed["mode"] == "none"
            and not closed["changed"]
            and opened["message_count"] == closed["before_count"] == closed["after_count"]
            and closed["archived_count"] == closed["reclaimed_tokens"] == closed["artifact_failure_count"] == 0
            and opened.get("metadata") == closed.get("metadata") == {}
        )

    def _logical_view(self, *, recovering_receipt: bool = False) -> HydratedFoldResult:
        if self._active_logical_fold is not None and len(self._active_logical_fold.history) == len(self.records):
            assert self._logical_projected_state is not None
            result = HydratedFoldResult(self._active_logical_fold, self._logical_projected_state, ())
        else:
            input_ids = (input_id for stored in self.records if (input_id := _lookup_input_owner(stored.record)) is not None)
            with _session_content_frame(
                self,
                record_seqs=(stored.seq for stored in self.records),
                input_ids=input_ids,
            ) as hydration:
                archived = self._archived_receipt_prefix(hydration) if recovering_receipt else ()
                deep_record_ids, retry_source_ids = self._logical_plan_hydration_ids(
                    self.records,
                    hydration,
                    base_fold=None,
                )
                retry_payloads = self._logical_retry_plan_payloads(hydration)
                self._logical_retry_record_ids = set(retry_payloads)
                self._logical_retry_source_record_ids = set(retry_source_ids)
                with logical_operation_payloads(retry_payloads):
                    result = hydrate_and_fold_records(
                        self.records,
                        _fold_factory_for(self.store),
                        hydration,
                        hydrated_records=archived or None,
                        deep_record_ids=deep_record_ids,
                    )
            hydrated_records = result.hydrated_records
            if archived:
                archived_ids = {row.record.record_id for row in archived}
                hydrated_records = tuple(row for row in hydrated_records if row.record.record_id not in archived_ids)
                deep_record_ids.difference_update(archived_ids)
            self._logical_history_deferred = bool(archived)
            self._active_logical_fold = result.fold
            self._logical_hydrated_records = hydrated_records
            self._logical_deep_record_ids = deep_record_ids
            self._logical_projected_state = self._logical_state_from_fold(result.fold)
            self._logical_frame_verified_record_ids = {row.record.record_id for row in hydrated_records}
            result = HydratedFoldResult(result.fold, self._logical_projected_state, hydrated_records)
        return result

    def _extend_logical_fold(self, records: tuple[StoredRecord, ...]) -> CoreFold:
        """Advance the retained logical prefix by only the newly committed records."""

        assert self._active_logical_fold is not None
        retry_sources = self._logical_retry_source_records(records, self._active_logical_fold)
        frame_sources = tuple({stored.record.record_id: stored for stored in (*records, *retry_sources)}.values())
        input_ids = (input_id for stored in frame_sources if (input_id := _lookup_input_owner(stored.record)) is not None)
        with _session_content_frame(
            self,
            record_seqs=(stored.seq for stored in frame_sources),
            input_ids=input_ids,
        ) as hydration:
            deep_record_ids, retry_source_ids = self._logical_plan_hydration_ids(
                records,
                hydration,
                base_fold=self._active_logical_fold,
            )
            external_retry_source_ids = {stored.record.record_id for stored in retry_sources}
            deep_record_ids.update(external_retry_source_ids)
            retry_source_ids.update(external_retry_source_ids)
            retry_payloads = self._logical_retry_plan_payloads_for(
                hydration,
                records,
                base_fold=self._active_logical_fold,
            )
            previous_state = self._active_logical_fold.state
            with logical_operation_payloads(retry_payloads):
                result = hydrate_and_fold_records(
                    records,
                    _fold_factory_for(self.store),
                    hydration,
                    hydrated_records=tuple(stored for stored in records if not _record_needs_logical_hydration(stored.record)),
                    deep_record_ids=deep_record_ids,
                    base_fold=self._active_logical_fold,
                    record_bodies=tuple(stored.record.encode() for stored in records),
                )
        self._logical_retry_record_ids.update(retry_payloads)
        self._logical_retry_source_record_ids.update(retry_source_ids)
        self._logical_deep_record_ids.update(deep_record_ids)
        self._logical_hydrated_records += result.hydrated_records
        self._logical_frame_verified_record_ids.update(row.record.record_id for row in result.hydrated_records)
        if self._logical_projected_state is not None:
            self._logical_projected_state = self._advance_logical_state(previous_state, result.fold.state)
        return result.fold

    def _active_logical_record_ids(self, state: ExecutionState) -> set[str]:
        record_ids = set(self._logical_retry_record_ids) | set(self._logical_retry_source_record_ids)
        active_turn_id = state.active_turn_id
        if active_turn_id is None:
            return record_ids
        turn = state.turns[active_turn_id]
        record_ids.add(turn.start.record_id)
        if turn.wait is not None:
            record_ids.add(turn.wait.record_id)
        record_ids.update(record.record_id for record in state.applied_inputs.values() if record.turn_id == active_turn_id)
        if state.model_selection is not None and state.model_selection.turn_id == active_turn_id:
            record_ids.add(state.model_selection.record_id)

        active_attempts: set[tuple[str, int]] = set()
        for operation_id, operation in state.operations.items():
            if not operation.attempts:
                continue
            number = max(operation.attempts)
            attempt = operation.attempts[number]
            if attempt.state not in {"completed", "failed", "superseded"}:
                active_attempts.add((operation_id, number))
        if active_attempts:
            record_ids.update(
                stored.record.record_id
                for stored in self.records
                if stored.record.operation_id is not None
                and stored.record.attempt is not None
                and (stored.record.operation_id, stored.record.attempt) in active_attempts
            )

        for stored in reversed(self.records):
            record = stored.record
            if record.turn_id == active_turn_id and record.kind in {"boundary_recorded", "context_compacted"}:
                record_ids.add(record.record_id)
                break
        return record_ids

    def _logical_retry_source_records(
        self,
        records: Sequence[StoredRecord],
        base_fold: CoreFold,
    ) -> tuple[StoredRecord, ...]:
        """Return prior attempt owners that a retry in this batch compares against."""

        plans = {
            (stored.record.operation_id, stored.record.attempt): stored
            for stored in records
            if stored.record.kind == "op_planned" and stored.record.operation_id is not None and stored.record.attempt is not None
        }
        sources: dict[str, StoredRecord] = {}
        for stored in plans.values():
            record = stored.record
            if record.operation_id is None or record.attempt is None or record.attempt <= 1:
                continue
            previous = plans.get((record.operation_id, record.attempt - 1))
            if previous is None:
                operation = base_fold.state.operations.get(record.operation_id or "")
                previous_attempt = operation.attempts.get(record.attempt - 1) if operation is not None else None
                if previous_attempt is not None:
                    previous = self._stored_by_id.get(previous_attempt.plan.record_id)
            if previous is not None:
                sources[previous.record.record_id] = previous
        return tuple(sources.values())

    def _logical_plan_hydration_ids(
        self,
        records: Sequence[StoredRecord],
        hydration: SessionHydration,
        *,
        base_fold: CoreFold | None,
    ) -> tuple[set[str], set[str]]:
        """Select completed plans whose nested message objects the fold never reads."""

        plans = tuple(stored for stored in records if stored.record.kind == "op_planned")
        if not plans:
            return set(), set()

        by_operation: dict[str, list[StoredRecord]] = {}
        completed: set[tuple[str, int]] = set()
        provider_plans: set[tuple[str, int]] = set()
        for stored in records:
            record = stored.record
            if record.kind == "op_completed" and record.operation_id is not None and record.attempt is not None:
                completed.add((record.operation_id, record.attempt))
            elif record.kind == "input_applied":
                item = record._payload["input"]
                if item.get("kind") not in {"provider_evidence", "provider_result"}:
                    continue
                payload = item.get("payload")
                if type(payload) is dict and isinstance(payload.get("operation_id"), str):
                    attempt = payload.get("attempt")
                    if type(attempt) is int:
                        provider_plans.add((payload["operation_id"], attempt))

        for stored in plans:
            record = stored.record
            if record.operation_id is not None:
                by_operation.setdefault(record.operation_id, []).append(stored)

        retry_sources: set[str] = set()
        for operation_plans in by_operation.values():
            highest_attempt = max(stored.record.attempt or 0 for stored in operation_plans)
            for stored in operation_plans:
                if (stored.record.attempt or 0) < highest_attempt:
                    retry_sources.add(stored.record.record_id)

        protection_enabled = base_fold.state._protection is not None if base_fold is not None else False
        if base_fold is None:
            created = next((stored for stored in records if stored.record.kind == "session_created"), None)
            if created is not None:
                attributes = created.record._payload["attributes"]
                if _is_content_ref(attributes):
                    attributes = hydration.read(f"record:{created.seq}", SESSION_ATTRIBUTES, ContentRef.from_dict(attributes))
                if type(attributes) is dict:
                    seed = attributes.get("seed")
                    protection_enabled = type(seed) is dict and seed.get("unseen_input_protection") is True

        deep: set[str] = set()
        for stored in plans:
            record = stored.record
            key = (record.operation_id, record.attempt)
            requires_deep = (
                record.operation_id is None
                or record.attempt is None
                or record._payload["op_kind"] == "interaction"
                or record.attempt > 1
                or key not in completed
                or key in provider_plans
                or stored.record.record_id in retry_sources
                or record._payload["purpose"] in {"compaction", "session_memory", "output_repair"}
                or (protection_enabled and record._payload["op_kind"] == "model" and record._payload["purpose"] == "primary")
            )
            if requires_deep:
                deep.add(record.record_id)

        return deep, retry_sources

    def _matches_raw_prefix(self, records: tuple[StoredRecord, ...]) -> bool:
        # Exact bytes and owner sequence, never record ID alone, authorize retained expectations.
        return len(records) <= len(self.records) and all(
            previous is current or (previous.seq == current.seq and previous.record.encode() == current.record.encode())
            for previous, current in zip(records, self.records, strict=False)
        )

    def _resume_logical_prefix(self, hydration: SessionHydration) -> HydratedFoldResult | None:
        prefix = self._logical_prefix
        if prefix is None:
            return None
        if not self._matches_raw_prefix(prefix.raw_records):
            self._invalidate_logical_view()
            return None
        if len(prefix.raw_records) != len(self.records):
            return None

        reused_fingerprints = {
            key: fingerprint
            for key, fingerprint in self._logical_prefix_fingerprints.items()
            if key[3] in _REUSED_LOGICAL_CONTENT_SLOTS or (prefix.state.strict_policy and key[3] == "definition")
        }
        if any(
            slot == COUNTING_EVIDENCE and (hydration.tenant_id, hydration.session_id, owner, slot, ref) not in reused_fingerprints
            for owner, slot, ref in prefix.owner_links
        ):
            return None
        active_record_ids = self._active_logical_record_ids(prefix.fold.state)
        active_record_ids.update(prefix.retry_record_ids)
        active_record_ids.update(prefix.retry_source_record_ids)
        verified_ids = validate_logical_content_frame(
            self.records,
            hydration,
            owner_links=prefix.owner_links,
            deep_record_ids=active_record_ids,
            expected_fingerprints=reused_fingerprints,
        )
        self._logical_retry_record_ids = set(prefix.retry_record_ids)
        self._logical_retry_source_record_ids = set(prefix.retry_source_record_ids)
        self._logical_deep_record_ids = set(prefix.deep_record_ids)
        self._active_logical_fold = prefix.fold
        self._logical_hydrated_records = prefix.hydrated_records
        self._logical_projected_state = prefix.state
        self._logical_frame_verified_record_ids = set(verified_ids)
        self._logical_frame_fingerprints = reused_fingerprints
        return prefix

    def _logical_state_from_fold(self, fold: CoreFold) -> ExecutionState:
        """Project the SDK-facing operation view from one captured logical fold."""

        state = fold.state
        previous_state, previous_dirty = self._state, self._logical_dirty
        self._state, self._logical_dirty = self.fold.state, False
        try:
            operations = {
                operation_id: self._logical_operation(operation) for operation_id, operation in state.operations.items()
            }
        finally:
            self._state, self._logical_dirty = previous_state, previous_dirty
        logical_state = copy(state)
        logical_state.operations = operations
        return logical_state

    def _advance_logical_state(self, previous: ExecutionState, current: ExecutionState) -> ExecutionState:
        """Replace only operations whose copy-on-write state changed in one appended batch."""

        assert self._logical_projected_state is not None
        operations = self._logical_projected_state.operations.copy()
        for operation_id, operation in current.operations.items():
            if previous.operations.get(operation_id) is not operation:
                operations[operation_id] = self._logical_operation(operation)
        for operation_id in previous.operations.keys() - current.operations.keys():
            operations.pop(operation_id, None)
        projected = copy(current)
        projected.operations = operations
        return projected

    def _logical_operation(self, operation) -> Any:
        # Interaction and retry plans remain logical for reply and retry identity;
        # other plans reopen through their raw owner records.
        return replace(
            operation,
            attempts={
                number: replace(
                    attempt,
                    plan=(
                        (
                            attempt.plan
                            if not _is_content_ref(attempt.plan._payload["request"])
                            else self.hydrate_plan(attempt.plan)
                        )
                        if operation.kind == "interaction" or attempt.plan.record_id in self._logical_retry_record_ids
                        else self.stored_record(attempt.plan).record
                    ),
                    prepared=(self.stored_record(attempt.prepared).record if attempt.prepared is not None else None),
                )
                for number, attempt in operation.attempts.items()
            },
        )

    def _logical_retry_plan_payloads_for(
        self,
        hydration: SessionHydration,
        records: tuple[StoredRecord, ...],
        *,
        hydrated_records: tuple[StoredRecord, ...] | None = None,
        base_fold: CoreFold | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Resolve retry plans from either the retained prefix or the current batch."""

        seen_operations: set[str] = set()
        has_retry = False
        for stored in records:
            record = stored.record
            if record.kind != "op_planned" or record.operation_id is None:
                continue
            if (record.attempt or 0) > 1 and (base_fold is not None or record.operation_id in seen_operations):
                has_retry = True
                break
            seen_operations.add(record.operation_id)
        if not has_retry:
            return {}
        if hydrated_records is None:
            hydrated_records = hydrate_records(
                (stored for stored in records if stored.record.kind == "op_planned"),
                hydration,
            )
        hydrated_by_identity = {(stored.record.record_id, stored.seq): stored for stored in hydrated_records}

        def hydrated(stored: StoredRecord) -> Record:
            found = hydrated_by_identity.get((stored.record.record_id, stored.seq))
            if found is not None:
                return found.record
            return hydrate_stored_record(stored, hydration, include_input=False).record

        def logical_previous(
            previous_stored: StoredRecord | None,
            previous_record: Record | None,
        ) -> Record | None:
            if previous_stored is None and previous_record is not None:
                previous_stored = self._stored_by_id.get(previous_record.record_id)
            return hydrated(previous_stored) if previous_stored is not None else previous_record

        # Whole-history folds must apply preparation before hydrating a retained retry.
        prepared_by_attempt = {
            (stored.record.operation_id, stored.record.attempt): hydrated(stored)
            for stored in records
            if stored.record.kind == "op_prepared"
            and stored.record.operation_id is not None
            and stored.record.attempt is not None
        }
        payloads: dict[str, dict[str, Any]] = {}
        previous_by_operation: dict[str, tuple[StoredRecord | None, Record | None]] = {}
        for stored in records:
            record = stored.record
            if record.kind != "op_planned" or record.operation_id is None:
                continue
            operation_id = record.operation_id
            attempt = record.attempt or 0
            previous = previous_by_operation.get(operation_id)
            previous_is_effective = False
            if previous is None and attempt > 1 and base_fold is not None:
                operation = base_fold.state.operations.get(operation_id)
                previous_attempt = operation.attempts.get(attempt - 1) if operation is not None else None
                if previous_attempt is not None:
                    previous = (None, previous_attempt.execution_plan)
                    # The execution plan shares the raw plan id; rehydrating that id would discard preparation.
                    previous_is_effective = previous_attempt.prepared is not None
            if previous is None:
                if attempt == 1:
                    previous_by_operation[operation_id] = (stored, None)
                continue

            current = hydrated(stored)
            if not _is_content_ref(record._payload["request"]):
                previous_by_operation[operation_id] = (stored, current)
                continue
            previous_stored, previous_record = previous
            if not previous_is_effective:
                previous_record = logical_previous(previous_stored, previous_record)
            if previous_record is None:
                previous_by_operation[operation_id] = (stored, current)
                continue
            prepared = prepared_by_attempt.get((operation_id, attempt - 1))
            if prepared is not None:
                previous_record = Attempt(plan=previous_record, prepared=prepared).execution_plan
            payload = copy_json(current._payload)
            for slot in ("request", "tool", "budget_admission"):
                payload[slot] = copy_json(previous_record._payload[slot])
            payloads[record.record_id] = payload
            previous_by_operation[operation_id] = (stored, replace(current, payload=payload))
        return payloads

    def _logical_retry_plan_payloads(
        self,
        hydration: SessionHydration,
        *,
        hydrated_records: tuple[StoredRecord, ...] | None = None,
    ) -> dict[str, dict[str, Any]]:
        return self._logical_retry_plan_payloads_for(
            hydration,
            self.records,
            hydrated_records=hydrated_records,
        )

    @contextmanager
    def _logical_state_scope(self, *, recovering_receipt: bool = False) -> Iterator[ExecutionState]:
        """Expose a call-local logical view while the raw fold remains authoritative."""

        outer = self._logical_scope_depth == 0
        if self.content_reader is None:
            yield self.state
            return
        if outer:
            with _session_content_frame(
                self,
                record_seqs=(stored.seq for stored in self.records),
                input_ids=(
                    stored.record._payload["input"]["input_id"]
                    for stored in self.records
                    if stored.record.kind == "input_applied"
                ),
            ) as hydration:
                result = self._resume_logical_prefix(hydration)
                if result is None:
                    result = self._logical_view(recovering_receipt=recovering_receipt)
                self.state = result.state
                self._logical_scope_depth += 1
                try:
                    yield self.state
                finally:
                    self._logical_scope_depth -= 1
                    self._park_logical_view()
                    self.state = self.fold.state
            return
        self._logical_scope_depth += 1
        try:
            yield self.state
        finally:
            self._logical_scope_depth -= 1

    def _logical_input(self, item: InboxItem) -> InboxItem:
        if self.content_reader is None:
            return item
        return hydrate_input(item, hydration_for_session_store(self.store, self.sid))

    def live_budget(self) -> BudgetEvaluator | None:
        inputs = self._run_outcome_steps(_driver_outcomes.live_budget_inputs_steps(self))
        if inputs is None:
            return None
        limits, initial = inputs
        return BudgetEvaluator(
            limits,
            initial_usage=initial,
            host_cost_meter=self.runtime.config.host_cost_meter,
            clock_ns=self.clock.monotonic_ns,
        )

    def budget_record(
        self,
        identity: str,
        evaluator: BudgetEvaluator,
        exhaustion: BudgetExhaustion | None,
        names: list[str] | None = None,
        source: str | None = None,
    ) -> Record:
        return _driver_outcomes.budget_record(self, identity, evaluator, exhaustion, names, source)

    def task(self) -> AgentTask:
        assert self.state.active_turn_id is not None
        start = self.state.turns[self.state.active_turn_id].start
        if self.content_reader is None:
            return start.task()
        return deepcopy(self._hydrated_definition().task)

    def _task(self) -> AgentTask:
        assert self.state.active_turn_id is not None
        start = self.state.turns[self.state.active_turn_id].start
        if self.content_reader is None:
            return start._task()
        return self._hydrated_definition().task

    def _hydrated_definition(self) -> DefinitionContent:
        assert self.state.active_turn_id is not None
        start = self.state.turns[self.state.active_turn_id].start
        return self.hydrated_definition(start)

    def hydrated_definition(self, record: Record) -> DefinitionContent:
        return super().hydrated_definition(self.stored_record(record).record)

    def context_history_task(self, record: Record) -> AgentTask:
        # Publication briefly uses the raw state. Reuse the same authenticated task as planning.
        if self._logical_scope_depth and not self._logical_dirty and self._active_logical_fold is not None:
            turn = self._active_logical_fold.state.turns.get(record.turn_id or "")
            if turn is not None and turn.start._task_value is not None:
                stored = self.stored_record(record)
                if turn.start.encode() == stored.record.encode() and self._logical_record_is_frame_verified(
                    stored, ("definition",)
                ):
                    return turn.start._task_value
        return super().context_history_task(record)

    def record_content_ref(self, record: Record, slot: str) -> ContentRef | None:
        stored = self._optional_stored_record(record)
        return super().record_content_ref(stored.record if stored is not None else record, slot)

    def _optional_stored_record(self, record: Record) -> StoredRecord | None:
        if not isinstance(record, Record):
            raise TypeError("record must be a Record")
        if record.session_id != self.sid:
            raise RecordError("record belongs to another session")
        return self._stored_by_id.get(record.record_id)

    def _verified_completed_field(self, record: Record, slot: str) -> Any:
        if (
            slot not in {"result", "evidence", "usage"}
            or record.kind != "op_completed"
            or self._logical_scope_depth == 0
            or self._logical_dirty
            or self._active_logical_fold is None
            or record.operation_id is None
            or record.attempt is None
        ):
            return _NOT_VERIFIED
        operation = self._active_logical_fold.state.operations.get(record.operation_id)
        attempt = operation.attempts.get(record.attempt) if operation is not None else None
        if attempt is None or attempt.result is not record:
            return _NOT_VERIFIED
        stored = self._stored_by_id.get(record.record_id)
        if stored is None or stored.record.kind != "op_completed" or record.encode() != stored.record.encode():
            return _NOT_VERIFIED
        if not self._logical_record_is_frame_verified(stored, (slot,)):
            return _NOT_VERIFIED
        return copy_json(record._payload[slot])

    def hydrate_record_field(self, record: Record, slot: str, ref: Any) -> Any:
        # A prepared overlay keeps the plan envelope, so resolve refs against the record that declared them.
        operation = self.state.operations.get(record.operation_id or "")
        attempt = operation.attempts.get(record.attempt) if operation is not None and record.attempt is not None else None
        if attempt is not None and attempt.prepared is not None:
            prepared = self.stored_record(attempt.prepared).record
            try:
                prepared_ref = self._content_field(prepared, slot)
            except RecordError:
                pass
            else:
                supplied_ref = ref.to_dict() if isinstance(ref, ContentRef) else ref
                if prepared_ref == supplied_ref:
                    return super().hydrate_record_field(prepared, slot, prepared_ref)
        verified = self._verified_completed_field(record, slot)
        if verified is not _NOT_VERIFIED:
            return verified
        stored = self._optional_stored_record(record)
        if stored is None:
            return super().hydrate_record_field(record, slot, ref)
        raw = stored.record
        return super().hydrate_record_field(raw, slot, self._content_field(raw, slot))

    def hydrate_plan(self, record: Record) -> Record:
        cached = self._cached_logical_plan(record)
        if cached is not None:
            return cached
        hydrated = super().hydrate_plan(self.stored_record(record).record)
        if not _is_content_ref(hydrated._payload["request"]):
            return hydrated
        previous = next(
            (
                stored.record
                for stored in reversed(self.records)
                if stored.record.kind == "op_planned"
                and stored.record.operation_id == hydrated.operation_id
                and (stored.record.attempt or 0) < (hydrated.attempt or 0)
            ),
            None,
        )
        if previous is None:
            return hydrated
        previous_plan = super().hydrate_plan(previous)
        if not _is_content_ref(previous_plan._payload["request"]):
            payload = copy_json(hydrated._payload)
            for slot in ("request", "tool", "budget_admission"):
                payload[slot] = copy_json(previous_plan._payload[slot])
            return replace(hydrated, payload=payload)
        return hydrated

    def _cached_logical_plan(self, record: Record) -> Record | None:
        if (
            self._logical_scope_depth == 0
            or self._logical_dirty
            or self._active_logical_fold is None
            or record.operation_id is None
            or record.attempt is None
        ):
            return None
        operation = self._active_logical_fold.state.operations.get(record.operation_id)
        attempt = operation.attempts.get(record.attempt) if operation is not None else None
        if attempt is None:
            return None
        plan = attempt.execution_plan
        if plan.record_id != record.record_id or _is_content_ref(plan._payload["request"]):
            return None
        if plan.record_id not in self._logical_deep_record_ids:
            return None
        stored = self._stored_by_id.get(record.record_id)
        if stored is None or not self._logical_record_is_frame_verified(
            stored,
            ("request", "tool", "budget_admission"),
        ):
            return None
        return plan

    def _logical_record_is_frame_verified(self, stored: StoredRecord, slots: Sequence[str]) -> bool:
        if stored.record.record_id in self._logical_frame_verified_record_ids:
            return True
        _reader, tenant_id = self._content_reader_binding()
        owner = f"record:{stored.seq}"
        for slot in slots:
            try:
                ref = self.record_content_ref(stored.record, slot)
            except RecordError:
                return False
            if ref is None:
                continue
            if (tenant_id, self.sid, owner, slot, ref) not in self._logical_frame_fingerprints:
                return False
        return True

    def hydrate_parked_wait(self, operation_id: str, attempt: int, wait: dict[str, Any]) -> dict[str, Any]:
        if self.state is self.fold.state:
            return super().hydrate_parked_wait(operation_id, attempt, wait)
        stored = next(
            (
                row.record
                for row in reversed(self.records)
                if row.record.kind == "op_parked" and row.record.operation_id == operation_id and row.record.attempt == attempt
            ),
            None,
        )
        return super().hydrate_parked_wait(operation_id, attempt, stored._payload if stored is not None else wait)

    @property
    def policy_enabled(self) -> bool:
        return self.runtime.config.policy_document is not None

    def runtime_policy_digest(self) -> str | None:
        document = self.runtime.config.policy_document
        return document.digest if document is not None else None

    def effective_model(self) -> dict[str, Any]:
        return _driver_planning.effective_model(self)

    def plan(
        self,
        oid: str,
        request: dict[str, Any],
        kind: str,
        *,
        number: int = 1,
        dependencies: list[str] | None = None,
        capability: dict[str, Any] | None = None,
        purpose: str = "primary",
    ) -> Record:
        return _driver_planning.plan(
            self, oid, request, kind, number=number, dependencies=dependencies, capability=capability, purpose=purpose
        )

    def _run_outcome_steps[T](
        self,
        steps: Generator[_driver_outcomes.OutcomeRequest, Any, T],
        *,
        prepare_resources: Callable[[Record, dict[str, Any], Any], dict[str, Any]] | None = None,
    ) -> T:
        response = None
        budget_meter = None
        try:
            while True:
                try:
                    request = steps.send(response)
                except StopIteration as done:
                    return done.value
                except _BudgetStopIteration as transport:
                    raise transport.original from transport.original.__cause__
                except (_driver_outcomes._OutcomeStopIteration, _PlanningStopIteration) as transport:
                    error = transport.original
                    original_context = error.__context__
                    try:
                        raise error
                    finally:
                        error.__context__ = original_context
                response = None
                if request in (
                    _driver_outcomes.OutcomeRead.CANCELLATION_REASON,
                    _driver_outcomes.OutcomeRead.SCOPE_CANCELLED,
                ):
                    token = self.scope.token
                    assert isinstance(token, Cancellation)
                    response = token.reason if request is _driver_outcomes.OutcomeRead.CANCELLATION_REASON else token.cancelled
                elif request is _driver_outcomes.OutcomeRead.HOST_CANCELLED:
                    response = (
                        self.runtime.config.cancellation_token is not None and self.runtime.config.cancellation_token.cancelled
                    )
                elif request is _driver_outcomes.OutcomeRead.APPROVAL_TIMEOUT:
                    response = self.runtime.config.approval_timeout_seconds
                elif request is _driver_outcomes.OutcomeRead.APPROVAL_DB_NOW:
                    response = _lease_backend(self.store)._now()
                elif request is _driver_outcomes.OutcomeRead.POLL_LEASE:
                    response = self.scope.confirmed_poll()
                elif request is _driver_outcomes.OutcomeRead.POLL_INTERVAL:
                    response = self.runtime.poll_ms
                elif request is _driver_outcomes.OutcomeRead.ACTIVE_INTERVAL_NS:
                    response = self.clock.monotonic_ns()
                elif request is _driver_outcomes.OutcomeRead.BIND_BUDGET_METER:
                    budget_meter = self.runtime.config.host_cost_meter
                elif request is BudgetObservation.CLOCK_NS:
                    response = self.clock.monotonic_ns()
                elif request is BudgetObservation.HOST_COST:
                    if budget_meter is None:
                        response = HostCostObservation(unavailable_reason=BudgetUnavailableReason.METER_MISSING)
                    else:
                        try:
                            reading = budget_meter.read()
                        except Exception:
                            response = HostCostObservation(unavailable_reason=BudgetUnavailableReason.METER_ERROR)
                        else:
                            response = HostCostObservation(reading=reading)
                elif isinstance(request, _driver_outcomes.PrepareToolResources):
                    assert prepare_resources is not None
                    response = prepare_resources(request.plan, request.result, self.runtime.workspace_backend)
                elif isinstance(request, _driver_outcomes.LookupYieldCallback):
                    binding = (
                        self.runtime.children.get(request.plan._payload["request"]["name"])
                        if request.child
                        else self.provider(request.plan)
                    )
                    response = getattr(binding, "on_yield", None)
                elif isinstance(request, _driver_outcomes.InvokeYieldCallback):
                    try:
                        response = request.callback(request.plan, request.handles, "steer")
                    except Exception as error:
                        response = _driver_outcomes.YieldCallbackError(error)
                elif isinstance(request, ProviderAvailable):
                    response = request.name in self.runtime.providers
                else:
                    raise AssertionError(f"Unknown receipt observation: {request!r}")
        finally:
            steps.close()

    def compaction_intent(self, plan: Record, result: dict[str, Any]) -> dict[str, Any]:
        return _driver_outcomes.compaction_intent(self, plan, result)

    def completed(self, plan: Record, outcome: Definitive) -> list[Record]:
        from .tool_results import prepare_tool_resources

        return self._run_outcome_steps(
            _driver_outcomes.completed_steps(self, plan, outcome), prepare_resources=prepare_tool_resources
        )

    def completion_effects(self, plan: Record, outcome: Definitive, context: str) -> list[Record]:
        return self._run_outcome_steps(_driver_outcomes.completion_effects_steps(self, plan, outcome, context))

    def unknown(self, plan: Record, reason: str) -> Record:
        return _driver_recovery.unknown(self, plan, reason)

    def provider(self, plan: Record):
        binding = plan._payload["provider_binding"]
        if binding == "function":
            return self.runtime.functions
        if binding not in self.runtime.providers:
            raise MissingHostBinding(f"Missing provider host binding: {binding}")
        provider = self.runtime.providers[binding]
        if binding == SUB_TASK_STATUS_TOOL_NAME:
            from .delegation import SubTaskStatusProvider

            if isinstance(provider, SubTaskStatusProvider):
                return provider.bind_confirmed_poll(lambda: self.scope.confirmed_poll().db_now_ms)
        return provider

    def check_provider_result(self, plan: Record, outcome: Definitive) -> None:
        return _driver_outcomes.check_provider_result(self, plan, outcome)

    def parked(self, plan: Record, handle: dict[str, Any], *, after: bool) -> Record:
        return self._run_outcome_steps(_driver_outcomes.parked_steps(self, plan, handle, after=after))

    def accepted(self, plan: Record, outcome: Accepted) -> Record:
        return self._run_outcome_steps(_driver_outcomes.accepted_steps(self, plan, outcome))

    def yield_results(self, attempts: list[Attempt], item: InboxItem) -> list[Record]:
        def prepare_resources(plan: Record, result: dict[str, Any], backend: Any) -> dict[str, Any]:
            from .tool_results import prepare_tool_resources

            return prepare_tool_resources(plan, result, backend)

        return self._run_outcome_steps(
            _driver_outcomes.yield_results_steps(self, attempts, item), prepare_resources=prepare_resources
        )

    def apply_input(self) -> bool:
        return _driver_inputs.apply_input(self)

    def apply_child(self, item: InboxItem) -> tuple[str, list[Record], str, str | None]:
        return _driver_inputs.apply_child(self, item)

    def start_turn(self) -> bool:
        return _driver_inputs.start_turn(self)

    def transcript(self) -> list[Message]:
        if self.content_reader is None:
            return project_context(self.records, self.state, _fold_factory=_fold_factory_for(self.store))
        if self._logical_history_deferred:
            self._materialize_logical_history()
        if self._active_logical_fold is not None and len(self._active_logical_fold.history) == len(self.records):
            return project_context(
                self._logical_hydrated_records,
                self._active_logical_fold.state,
                _fold_factory=_fold_factory_for(self.store),
            )
        hydration = hydration_for_session_store(self.store, self.sid)
        records = hydrate_records(self.records, hydration)
        state = fold_hydrated_records(records, self.records, _fold_factory_for(self.store), hydration)
        return project_context(records, state, _fold_factory=_fold_factory_for(self.store))

    def shared_state(self) -> dict[str, Any]:
        assert self.state.active_turn_id is not None
        return self.runtime.bind_state(self.durable_shared_state(), self._task())

    def model_plan(self) -> Record | None:
        return _driver_planning.model_plan(self)

    def close(self, status: str, reason: str | None, result: Any = None, *, transferred: bool = False) -> None:
        with self._logical_state_scope():
            return _driver_recovery.close(self, status, reason, result, transferred=transferred)

    def dispatch(self, attempt: Attempt) -> None:
        return _driver_dispatch.dispatch(self, attempt)

    def finalize_tool(self, plan: Record, context, outcome: Definitive) -> Definitive:
        return _driver_dispatch.finalize_tool(self, plan, context, outcome)

    def step(self) -> bool:
        active = self.fold.state.active_turn_id
        if active is None:
            return _driver_recovery.step(self)
        with self._logical_state_scope(recovering_receipt=True):
            start = self.state.turns[active].start._payload
            if start["requirements"]["level"] == 4:
                from vv_agent._token_counting import _bound_message_counter

                _bound_message_counter(start["tokenizer_binding"], start["definition"]["model_binding"])
            return _driver_recovery.step(self)


def drive(
    store: SessionStore,
    session_id: str,
    *,
    runtime: Runtime | Callable[[str], Runtime],
    failure_backoff_ms: int = 1000,
    expected_head: SessionHead | tuple[int, str] | None = None,
    _one_turn: bool = False,
    _wait_for_lease: bool = False,
    _lease: Lease | None = None,
    _initial_polled: set[tuple[str, int]] | None = None,
) -> bool:
    """Run the session through the shared lease-fenced driver."""
    return _drive(
        store,
        session_id,
        runtime=runtime,
        failure_backoff_ms=failure_backoff_ms,
        expected_head=expected_head,
        _one_turn=_one_turn,
        _wait_for_lease=_wait_for_lease,
        _lease=_lease,
        _initial_polled=_initial_polled,
    )


def _drive(
    store: SessionStore,
    session_id: str,
    *,
    runtime: Runtime | Callable[[str], Runtime],
    failure_backoff_ms: int = 1000,
    expected_head: SessionHead | tuple[int, str] | None = None,
    _one_turn: bool = False,
    _wait_for_lease: bool = False,
    _lease: Lease | None = None,
    _initial_polled: set[tuple[str, int]] | None = None,
    clock: Clock | None = None,
    lease_keeper: LeaseKeeper | None = None,
) -> bool:
    """Drive with runtime bindings and optional factory-admission seams."""
    return _drive_phase.drive_with_runtime(
        store,
        session_id,
        runtime=runtime,
        failure_backoff_ms=failure_backoff_ms,
        expected_head=expected_head,
        one_turn=_one_turn,
        wait_for_lease=_wait_for_lease,
        lease=_lease,
        initial_polled=_initial_polled,
        clock=clock,
        lease_keeper=lease_keeper,
    )
