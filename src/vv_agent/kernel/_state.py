"""Pure execution state values shared by the reducer, projection and stores."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from vv_agent.kernel._records import Record

if TYPE_CHECKING:
    from vv_agent.kernel._context import InputProtection


@dataclass
class Attempt:
    plan: Record
    state: str = "planned"
    dispatch: Record | None = None
    wait: dict[str, Any] | None = None
    child_handle: dict[str, Any] | None = None
    unknown: Record | None = None
    result: Record | None = None
    context: str | None = None
    unknown_consumed: bool = False
    approval: str | None = None
    superseded: bool = False
    prepared: Record | None = None
    approval_answer: Record | None = None
    approval_votes: dict[str, Record] = field(default_factory=dict)
    approval_grant: Record | None = None
    proved_not_started: bool = False

    @property
    def unconfirmed(self) -> bool:
        return self.state != "completed" and not self.proved_not_started

    @property
    def yielded(self) -> bool:
        return self.result is not None and "yielded_by" in self.result._payload

    @property
    def execution_plan(self) -> Record:
        if self.prepared is None:
            return self.plan
        p = self.prepared._payload
        payload = self.plan._payload | {
            **{key: p[key] for key in ("request", "request_digest", "tool", "op_kind", "provider_binding", "idempotency_key")},
            "budget_admission": {"hook_result": p["hook_result"], "shared_state": p["shared_state"]},
        }
        if p.get("policy_decision") is not None:
            payload["policy_decision"] = p["policy_decision"]
        if "command_digest" in p:
            payload["command_digest"] = p["command_digest"]
        return replace(
            self.plan,
            payload=payload,
        )

    @property
    def started(self) -> bool:
        return self.dispatch is not None


@dataclass
class Operation:
    turn_id: str
    kind: str
    attempts: dict[int, Attempt] = field(default_factory=dict)
    selected_attempt: int | None = None

    @property
    def state(self) -> str:
        return self.attempts[max(self.attempts)].state

    @property
    def unconfirmed(self) -> bool:
        return any(attempt.unconfirmed for attempt in self.attempts.values())


@dataclass
class Turn:
    start: Record
    ended: bool = False
    cancelled: bool = False
    suspended: bool = False
    wait: Record | None = None


@dataclass
class ExecutionState:
    _protection: InputProtection | None = field(default=None, init=False, repr=False, compare=False)

    session_id: str | None = None
    strict_policy: bool = False
    policy_feature_level: int = 0
    principal_tenant_id: str | None = None
    principal_subject_id: str | None = None
    operations: dict[str, Operation] = field(default_factory=dict)
    turns: dict[str, Turn] = field(default_factory=dict)
    active_turn_id: str | None = None
    closed: bool = False
    archived: bool = False
    cancel_requested: bool = False
    suspend_requested: bool = False
    phase: str = "idle"
    due_ms: tuple[int, ...] = ()
    next_drive_ms: int | None = None
    terminal_seq: int = 0
    applied_inputs: dict[str, Record] = field(default_factory=dict)
    admitted_inputs: set[str] = field(default_factory=set)
    child_completions: dict[tuple[str, int, str], Record] | None = None
    usage_observations: dict[str, int] = field(default_factory=dict)
    usage_values: dict[str, Record] = field(default_factory=dict)
    compactions: list[Record] = field(default_factory=list)
    boundaries: dict[tuple[str, str, str], Record] = field(default_factory=dict)
    preferred_endpoint_id: str | None = None
    model_selection: Record | None = None
    _draft_counting_possible: bool = field(default=False, repr=False, compare=False)

    @property
    def waits(self) -> dict[tuple[str, int], dict[str, Any]]:
        return {
            (oid, number): attempt.wait
            for oid, op in self.operations.items()
            for number, attempt in op.attempts.items()
            if attempt.state == "parked" and attempt.wait is not None
        }

    def _pending_turn_waits(self, turn_id: str) -> Iterator[tuple[tuple[str, int], dict[str, Any]]]:
        for key, wait in self.waits.items():
            operation = self.operations[key[0]]
            if operation.turn_id != turn_id:
                continue
            # A tool awaiting its child summary can stay parked after its approval was answered.
            if wait["handle"]["kind"] == "approval" and operation.attempts[key[1]].approval is not None:
                continue
            yield key, wait


def child_handles(handle: dict[str, Any]) -> list[dict[str, Any]]:
    base = {key: value for key, value in handle.items() if key != "siblings"}
    return [base, *(base | sibling for sibling in handle.get("siblings", []))]


def _child_admission_plan_id(state: ExecutionState, child_sid: str, parent_operation_id: str) -> str | None:
    """Find a child's unique original plan in an already verified parent state."""
    operation = state.operations.get(parent_operation_id)
    if operation is None:
        return None
    matches = [
        attempt.plan.record_id
        for attempt in operation.attempts.values()
        if attempt.child_handle is not None
        and any(member["session_id"] == child_sid for member in child_handles(attempt.child_handle))
    ]
    return matches[0] if len(matches) == 1 else None


def queued_input_starts_turn(applied: Record) -> bool:
    """Return whether a retained input-applied record can open a later turn."""
    payload = applied._payload
    kind = payload["input"]["kind"]
    # Only compaction queues a user input against an already active turn.
    return payload["disposition"] == "queued" and (kind == "follow_up" or (kind == "user" and applied.turn_id is None))


def queued_turn_inputs(state: ExecutionState) -> list[tuple[str, Record]]:
    return sorted(
        (
            (input_id, applied)
            for input_id, applied in state.applied_inputs.items()
            if input_id not in state.admitted_inputs and queued_input_starts_turn(applied)
        ),
        key=lambda pair: pair[1]._payload["input"]["kind"] == "follow_up",
    )
