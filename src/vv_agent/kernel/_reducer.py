"""One deterministic fold; this module neither reads clocks nor performs effects."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import replace
from hashlib import sha256
from typing import Any, Protocol

from vv_agent.kernel import _summary_compaction
from vv_agent.kernel._baseline_policy import (
    BASELINE_DIGEST,
    decision,
    requires_approval,
    valid_approval_binding,
    valid_session_approval_binding,
    valid_tool_decision,
)
from vv_agent.kernel._compaction_text import build_compacted_tool_content
from vv_agent.kernel._content_publication import declared_content_ref
from vv_agent.kernel._context import InputProtection, label_context_replacement, message_ids, project_context, protected_start
from vv_agent.kernel._context_messages import filter_empty_assistant_messages, retained_start
from vv_agent.kernel._message_values import Message
from vv_agent.kernel._microcompaction import (
    EXCERPT_METADATA_KEY,
    estimate_tool_artifact_path,
    plan_memory_microcompact,
    replace_with_compacted_marker,
)
from vv_agent.kernel._records import InboxItem, Record, _MessageCache, copy_json, digest
from vv_agent.kernel._state import Attempt, ExecutionState, Operation, Turn, child_handles, queued_input_starts_turn
from vv_agent.kernel._store import StoredRecord
from vv_agent.kernel._token_count import TokenCount, _StopIterationTransport

NormalizeMemorySettings = Callable[[dict[str, Any], int | None], dict[str, Any]]
_LOGICAL_WAIT_RESULTS: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar("logical_turn_wait_results", default=None)
_LOGICAL_INPUTS: ContextVar[dict[str, InboxItem] | None] = ContextVar("logical_inputs", default=None)
_LOGICAL_OPERATION_PAYLOADS: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar("logical_operation_payloads", default=None)
_LOGICAL_OPERATION_REQUESTS: ContextVar[dict[tuple[str, int], str] | None] = ContextVar(
    "logical_operation_requests", default=None
)
_LOGICAL_BOUNDARY_SOURCES: ContextVar[dict[str, list[Message]] | None] = ContextVar("logical_boundary_sources", default=None)
_LOGICAL_BOUNDARY_PAYLOADS: ContextVar[dict[str, dict[str, Any]] | None] = ContextVar("logical_boundary_payloads", default=None)
_APPROVAL_DECISION_ALIASES = {"approve_once": "approve", "approve_for_session": "allow_session"}
_APPROVAL_DECISIONS = frozenset({"approve", "allow_session", "deny", "timeout"}) | frozenset(_APPROVAL_DECISION_ALIASES)


def _valid_w6b_decision(value: Any, policy_digest: str | None) -> bool:
    return (
        isinstance(value, dict)
        and set(value) == {"policy_digest", "rule_id", "effect"}
        and isinstance(policy_digest, str)
        and value.get("policy_digest") == policy_digest
        and isinstance(value.get("rule_id"), str)
        and bool(value["rule_id"])
        and value.get("effect") in {"allow", "deny", "require_approval"}
    )


@contextmanager
def logical_turn_wait_results(results: dict[str, dict[str, Any]]):
    token = _LOGICAL_WAIT_RESULTS.set(results)
    try:
        yield
    finally:
        _LOGICAL_WAIT_RESULTS.reset(token)


@contextmanager
def logical_inputs(items: dict[str, InboxItem]):
    token = _LOGICAL_INPUTS.set(items)
    try:
        yield
    finally:
        _LOGICAL_INPUTS.reset(token)


@contextmanager
def logical_operation_payloads(payloads: dict[str, dict[str, Any]]):
    token = _LOGICAL_OPERATION_PAYLOADS.set(payloads)
    try:
        yield
    finally:
        _LOGICAL_OPERATION_PAYLOADS.reset(token)


@contextmanager
def logical_operation_requests(requests: dict[tuple[str, int], str]):
    token = _LOGICAL_OPERATION_REQUESTS.set(requests)
    try:
        yield
    finally:
        _LOGICAL_OPERATION_REQUESTS.reset(token)


@contextmanager
def logical_boundary_sources(sources: dict[str, list[Message]]):
    token = _LOGICAL_BOUNDARY_SOURCES.set(sources)
    try:
        yield
    finally:
        _LOGICAL_BOUNDARY_SOURCES.reset(token)


@contextmanager
def logical_boundary_payloads(payloads: dict[str, dict[str, Any]]):
    token = _LOGICAL_BOUNDARY_PAYLOADS.set(payloads)
    try:
        yield
    finally:
        _LOGICAL_BOUNDARY_PAYLOADS.reset(token)


class CountMessages(Protocol):
    def __call__(self, messages: list[dict[str, Any]], *, model: str) -> int: ...


class TransitionError(ValueError):
    pass


def normalize_approval_decision(decision: str) -> str:
    """Map S1 decision names onto the established driver authorization values."""

    if decision not in _APPROVAL_DECISIONS:
        raise ValueError(f"Unknown approval decision: {decision}")
    return _APPROVAL_DECISION_ALIASES.get(decision, decision)


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise TransitionError(reason)


def _is_retained(value: Any, reason: str) -> bool:
    """Identify an S1 value while leaving its plaintext semantics to logical hydration."""

    try:
        return declared_content_ref(value) is not None
    except ValueError as exc:
        raise TransitionError(reason) from exc


def _approval_vote_scope_matches(
    scope: Any,
    *,
    session_id: str | None,
    turn_id: str,
    operation_id: str,
    attempt_number: int,
    attempt: Attempt,
    policy: dict[str, Any],
    deadline_ms: int | None,
) -> bool:
    if not isinstance(scope, dict):
        return False
    required = {
        "session_id",
        "turn_id",
        "operation_id",
        "attempt",
        "request_digest",
        "tool",
        "arguments_digest",
        "policy_digest",
        "rule_id",
        "expires_ms",
    }
    if set(scope) != required:
        return False
    request = attempt.execution_plan._payload.get("request")
    if (
        isinstance(request, dict)
        and {"name", "arguments"}.issubset(request)
        and (
            scope["tool"] != request.get("name")
            or not isinstance(request.get("arguments"), dict)
            or scope["arguments_digest"] != digest(request["arguments"])
        )
    ):
        return False
    return (
        isinstance(scope["session_id"], str)
        and scope["session_id"] == session_id
        and isinstance(scope["turn_id"], str)
        and scope["turn_id"] == turn_id
        and isinstance(scope["operation_id"], str)
        and scope["operation_id"] == operation_id
        and scope["attempt"] == attempt_number
        and scope["request_digest"] == attempt.execution_plan._payload.get("request_digest")
        and isinstance(scope["tool"], str)
        and bool(scope["tool"])
        and isinstance(scope["arguments_digest"], str)
        and len(scope["arguments_digest"]) == 64
        and all(character in "0123456789abcdef" for character in scope["arguments_digest"])
        and scope["policy_digest"] == policy.get("policy_digest")
        and scope["rule_id"] == policy.get("rule_id")
        and isinstance(scope["expires_ms"], int)
        and scope["expires_ms"] == deadline_ms
    )


def retry_request_identity(request: dict[str, Any]) -> str:
    value = copy_json(request)
    metadata = value.get("metadata")
    if type(metadata) is dict:
        session = metadata.get("vv_session")
        if type(session) is dict:
            session.pop("cycle_index", None)
            session.pop("shared_state", None)
    return digest(value)


def _require_level_3_plan_binding(
    turn: Turn,
    payload: dict[str, Any],
    tenant_id: str,
) -> None:
    require(turn.start.feature_level == 3, "level-3 plan requires a level-3 turn")
    environment = turn.start._payload["environment"]
    require(type(environment) is dict, "level-3 plan requires a trusted turn environment")
    identity = payload["execution_identity"]
    require(
        identity["environment_id"] == environment["environment_id"],
        "execution identity changed turn environment",
    )
    require(identity["tenant_id"] == tenant_id, "execution identity changed session tenant")
    require(
        isinstance(payload["provider_binding"], str) and bool(payload["provider_binding"]),
        "level-3 plan requires a provider",
    )


def _input(state: ExecutionState, record: Record, consumed: dict[str, InboxItem]) -> None:
    p = record._payload
    item = InboxItem(**p["input"])
    require(
        item.input_id in consumed and consumed[item.input_id].encode() == item.encode(), "input not consumed with identical bytes"
    )
    item = (_LOGICAL_INPUTS.get() or {}).get(record.record_id, item)
    require(item.input_id not in state.applied_inputs, "input applied twice")
    state.applied_inputs[item.input_id] = record
    if p["disposition"] != "applied":
        return
    tid = item.target_turn_id if item.target_turn_id is not None else record.turn_id
    if tid is not None:
        require(tid == record.turn_id, "input targets another turn")
    session_control = item.kind == "control" and item.payload["action"] in {"close", "archive"}
    evidence_input = item.kind in {"provider_result", "provider_evidence", "child_result"}
    if evidence_input:
        require(tid in state.turns, "evidence targets an unknown turn")
        op = state.operations.get(item.payload["operation_id"])
        require(op is not None and op.turn_id == tid, "evidence operation mismatch")
        assert op is not None
        if item.kind == "child_result":
            attempt = op.attempts.get(item.payload["attempt"])
            handle = attempt.child_handle if attempt else None
            require(handle is not None, "child result has no child handle")
            assert handle is not None
            target = handle["delivery_target"]
            require(
                any(
                    h["session_id"] == item.payload["session_id"] and h["turn_id"] == item.payload["turn_id"]
                    for h in child_handles(handle)
                )
                and target["session_id"] == state.session_id
                and target["turn_id"] == tid
                and target["generation"] == item.generation
                and target["operation_id"] == item.payload["operation_id"]
                and target["attempt"] == item.payload["attempt"],
                "child result target mismatch",
            )
        else:
            number = item.payload["attempt"]
            require(number in op.attempts, "evidence attempt mismatch")
            plan = op.attempts[number].execution_plan._payload
            require(item.payload["request_digest"] == plan["request_digest"], "evidence request mismatch")
            if item.kind == "provider_result":
                require(item.payload["provider_binding"] == plan["provider_binding"], "evidence provider mismatch")
    if item.kind == "child_result":
        key = (item.payload["operation_id"], item.payload["attempt"], item.payload["session_id"])
        if state.child_completions is None:
            state.child_completions = {}
        require(key not in state.child_completions, "child completion applied twice")
        state.child_completions[key] = record
    if session_control and tid is not None:
        require(tid == state.active_turn_id, "session control targets an inactive turn")
    if item.kind == "model_selection":
        require(item.target_turn_id is None and item.generation is None, "selection needs session scope")
        require(not state.closed, "selection after session close")
        selection = p["input"]["payload"]["selection"]
        if selection is None:
            state.model_selection = None
            return
        require("model_binding" in p, "selection needs resolved binding")
        retained_selection = _is_retained(selection, "selection contains a malformed ContentRef")
        retained_binding = _is_retained(p["model_binding"], "selection binding contains a malformed ContentRef")
        require(retained_selection, "selection input must retain a ContentRef")
        require(type(p["model_binding"]) is dict, "selection binding must be an object")
        if not retained_binding:
            logical_selection = item.payload["selection"]
            require(type(logical_selection) is dict, "logical selection must be an object")
            require(p["model_binding"].get("model") == logical_selection.get("model"), "selection binding model mismatch")
        logical_record = record
        if not retained_binding:
            logical_record = replace(record, payload=p | {"input": item.to_dict()})
        state.model_selection = logical_record
        return
    if item.kind not in {"user", "follow_up"} and not session_control and not evidence_input:
        require(tid == state.active_turn_id and tid in state.turns, "applied input needs active target turn")
    if tid in state.turns and item.generation is not None:
        require(item.generation == state.turns[tid].start._payload["generation"], "input generation mismatch")
    if item.kind == "control":
        action = item.payload["action"]
        control_tid = tid if tid is not None else state.active_turn_id
        turn = state.turns.get(control_tid) if control_tid is not None else None
        if action == "archive":
            state.archived = True
        elif action == "close":
            state.closed = True
            if turn is not None:
                turn.cancelled = True
        else:
            require(turn is not None, "turn control needs a turn")
            assert turn is not None
            if action in {"cancel", "abort"}:
                turn.cancelled = True
            else:
                require(not turn.cancelled, "cannot resume or suspend a cancelled turn")
                turn.suspended = action == "suspend"
    if (
        item.kind == "user"
        and p["reason"] != "host compaction request"
        and tid in state.turns
        and state.turns[tid].wait is not None
    ):
        waiting = state.turns[tid].wait
        assert waiting is not None
        content = item.payload["content"]
        require(
            p["target_wait_id"] == waiting._payload["interaction_id"]
            and p["target_operation_id"] is None
            and (
                (isinstance(content, dict) and content.get("interaction_id") == waiting._payload["interaction_id"])
                or declared_content_ref(content) is not None
            ),
            "no-tool reply identity mismatch",
        )
        state.turns[tid].wait = None
    if item.kind == "approval_answer":
        answer = item.payload
        op = state.operations.get(answer["operation_id"])
        require(op is not None and op.turn_id == tid and answer["attempt"] in op.attempts, "approval operation mismatch")
        assert op is not None
        attempt = op.attempts[answer["attempt"]]
        require(attempt.state == "parked" and attempt.wait is not None, "approval has no wait")
        assert attempt.wait is not None
        handle = attempt.wait["handle"]
        retained_answer_scope = _is_retained(answer["scope"], "approval answer scope contains a malformed ContentRef")
        retained_wait_scope = _is_retained(handle["scope"], "approval wait scope contains a malformed ContentRef")
        require(retained_answer_scope == retained_wait_scope, "approval scope mixes retained and hydrated content")
        require(
            handle["kind"] == "approval"
            and handle["request_id"] == answer["request_id"]
            and handle["request_digest"] == answer["request_digest"]
            and (retained_answer_scope or handle["scope"] == answer["scope"]),
            "approval identity or scope mismatch",
        )
        require(
            p["target_operation_id"] == answer["operation_id"] and p["target_wait_id"] == answer["request_id"],
            "approval application target mismatch",
        )
        require(attempt.approval is None, "approval already answered")
        decision = normalize_approval_decision(answer["decision"])
        policy = attempt.execution_plan._payload.get("policy_decision")
        if policy is not None and requires_approval(policy):
            expiry = attempt.wait["deadline_ms"]
            require(
                valid_approval_binding(policy, expiry, answer, decision=decision),
                "strict tool approval does not match its retained policy and expiry",
            )
            if state.policy_feature_level == 6:
                raise TransitionError("level-6 approval requires durable approval votes")
            require(
                decision != "approve" or (item.actor or {}).get("subject_kind") == "user",
                "strict tool approval lacks an authenticated user",
            )
        attempt.approval = decision
        attempt.approval_answer = record
    elif item.kind == "approval_vote":
        vote = item.payload
        op = state.operations.get(vote["operation_id"])
        require(op is not None and op.turn_id == tid and vote["attempt"] in op.attempts, "approval vote operation mismatch")
        assert op is not None
        attempt = op.attempts[vote["attempt"]]
        require(attempt.state == "parked" and attempt.wait is not None, "approval vote has no wait")
        require(attempt.approval is None, "approval already resolved")
        wait = attempt.wait
        assert wait is not None
        handle = wait["handle"]
        policy = attempt.execution_plan._payload.get("policy_decision")
        if not isinstance(tid, str) or not isinstance(policy, dict):
            raise TransitionError("approval vote has no active turn or policy")
        require(
            handle["kind"] == "approval"
            and handle["request_id"] == vote["request_id"]
            and handle["request_digest"] == vote["request_digest"]
            and (
                handle["scope"] == vote["scope"]
                or (
                    _is_retained(handle["scope"], "approval vote wait scope contains malformed ContentRef")
                    and _approval_vote_scope_matches(
                        vote["scope"],
                        session_id=state.session_id,
                        turn_id=tid,
                        operation_id=vote["operation_id"],
                        attempt_number=vote["attempt"],
                        attempt=attempt,
                        policy=policy,
                        deadline_ms=wait["deadline_ms"],
                    )
                )
            ),
            "approval vote identity or scope mismatch",
        )
        require(
            p["target_operation_id"] == vote["operation_id"] and p["target_wait_id"] == vote["request_id"],
            "approval vote application target mismatch",
        )
        actor = item.actor or {}
        require(actor.get("tenant_id") == state.principal_tenant_id, "approval vote tenant mismatch")
        if vote["decision"] == "timeout":
            require(
                actor.get("subject_kind") == "user"
                or (actor.get("subject_kind") == "service" and actor.get("subject_id") == "approval-provider"),
                "approval timeout vote requires an authenticated user or approval provider",
            )
        else:
            require(actor.get("subject_kind") == "user", "approval vote requires an authenticated user")
        require(actor.get("subject_id") != state.principal_subject_id, "approval vote cannot self-approve")
        require(actor.get("subject_id") not in attempt.approval_votes, "duplicate approval vote")
        require(policy is not None and requires_approval(policy), "approval vote requires a governed operation")
        require(
            valid_session_approval_binding(policy, wait["deadline_ms"], vote),
            "approval vote policy or expiry mismatch",
        )
        quorum = handle.get("quorum", 1)
        require(type(quorum) is int and quorum >= 1 and vote["quorum"] == quorum, "approval vote quorum mismatch")
        attempt.approval_votes[actor["subject_id"]] = record
        if vote["decision"] != "allow_session":
            attempt.approval = "deny" if vote["decision"] == "deny" else "timeout"
            attempt.approval_answer = record
        elif len(attempt.approval_votes) >= quorum:
            attempt.approval = "allow_session"
            attempt.approval_answer = record
            attempt.approval_grant = record


def _proved_w3_no_start(turn: Turn, previous: Attempt, retry: Record, history: Sequence[StoredRecord]) -> bool:
    unknown = previous.unknown
    if (
        retry.feature_level != 3
        or retry.attempt != 2
        or previous.plan.feature_level != 3
        or previous.prepared is None
        or unknown is None
        or previous.state != "unknown"
        or len(history) < 2
        or history[-1].record.record_id != unknown.record_id
    ):
        return False
    receipt = history[-2].record
    if receipt.kind != "input_applied" or receipt.turn_id != retry.turn_id:
        return False
    p = receipt._payload
    proof = p["input_proof"]
    if p["disposition"] != "applied" or proof is None or p["target_operation_id"] != retry.operation_id:
        return False
    retained_item = InboxItem(**p["input"])
    item = (_LOGICAL_INPUTS.get() or {}).get(receipt.record_id, retained_item)
    actor = item.actor or {}
    binding = previous.execution_plan
    if (
        item.feature_level != 3
        or item.kind != "provider_evidence"
        or retained_item.admission_proof
        != {
            "admission_key_id": proof["key_id"],
            "admission_signature": proof["signature"],
            "admission_signed_ms": proof["signed_ms"],
        }
        or retained_item.digest != p["input_digest"]
        or item.target_turn_id != retry.turn_id
        or item.generation != turn.start._payload["generation"]
        or actor.get("subject_kind") != "service"
        or actor.get("subject_id") != "provider-recovery"
        or actor.get("tenant_id") != binding._payload["execution_identity"]["tenant_id"]
        or item.payload["operation_id"] != retry.operation_id
        or item.payload["attempt"] != 1
        or item.payload["request_digest"] != binding._payload["request_digest"]
        or unknown._payload["retry"] != "retry"
        or unknown._payload["retry_at_ms"] != 0
        or unknown._payload["duplicate_cost_risk"]
        or any(
            retry._payload[key] != binding._payload[key]
            for key in ("execution_identity", "idempotency_key", "command_digest", "request_digest")
        )
    ):
        return False

    from ._driver_inputs import _PROVIDER_RECOVERY_LOOKUP_PREFIX, _decoded_provider_lookup
    from ._provider_outcomes import ProviderResultInvalid

    if not item.input_id.startswith(_PROVIDER_RECOVERY_LOOKUP_PREFIX):
        return False
    unknown_payload = (_LOGICAL_OPERATION_PAYLOADS.get() or {}).get(unknown.record_id, unknown._payload)
    observation = unknown_payload["observation"]
    if not isinstance(observation, dict) or (
        declared_content_ref(observation) is None
        and (
            observation.get("code") != "lookup_not_started"
            or observation.get("lookup_status") != "not_started"
            or observation.get("evidence_input_id") != item.input_id
            or observation.get("evidence_owner") != f"input:{item.input_id}"
            or observation.get("evidence_slot") != "provider_lookup"
        )
    ):
        return False
    # The raw fold sees the signed application and retry authorization. The logical
    # fold additionally checks the encrypted outcome against the original binding.
    if declared_content_ref(item.payload["provider_lookup"]) is None:
        try:
            lookup = _decoded_provider_lookup(item, binding, turn)
        except ProviderResultInvalid:
            return False
        if lookup.status.value != "not_started" or observation.get("lookup_evidence") != list(lookup.evidence):
            return False
    return True


def _plan(state: ExecutionState, record: Record, *, tenant_id: str, history: Sequence[StoredRecord]) -> None:
    logical_payloads = _LOGICAL_OPERATION_PAYLOADS.get() or {}
    p, oid, tid, number = (
        logical_payloads.get(record.record_id, record._payload),
        record.operation_id,
        record.turn_id,
        record.attempt,
    )
    assert oid is not None and tid is not None and number is not None
    require(tid == state.active_turn_id, "plan outside active turn")
    turn = state.turns[tid]
    require(
        not turn.cancelled and not turn.suspended and not state.closed and turn.wait is None,
        "plan after cancel/suspend/close/wait",
    )
    op = state.operations.get(oid)
    if record.feature_level == 3:
        _require_level_3_plan_binding(turn, p, tenant_id)
    if op is None:
        require(number == 1, "first attempt must be 1")
        op = Operation(tid, p["op_kind"])
        state.operations[oid] = op
    else:
        require(op.turn_id == tid and op.kind == p["op_kind"], "operation identity changed")
        previous = op.attempts[max(op.attempts)]
        retained_result = previous.result is not None and _is_retained(
            previous.result._payload["result"], "model result contains a malformed ContentRef"
        )
        if retained_result:
            # The reference form proves only that the prior model attempt completed.
            # Hydrated fold validates rejection code and retryability below.
            rejection_retry = op.kind == "model" and p["purpose"] != "output_repair" and previous.state == "completed"
        else:
            rejection_retry = (
                op.kind == "model"
                and p["purpose"] != "output_repair"
                and previous.state == "completed"
                and previous.result is not None
                and previous.result._payload["result"].get("error_code") == "model_request_rejected"
                and previous.result._payload["result"].get("rejection", {}).get("retryable") is True
            )
        require(number == max(op.attempts) + 1, "retry attempt is not sequential")
        require(
            rejection_retry
            or (previous.state == "unknown" and previous.unknown is not None and previous.unknown._payload["retry"] == "retry"),
            "retry not authorized",
        )
        require(rejection_retry or op.selected_attempt is None, "retry after adopted result")
        prepared_retry = record.feature_level == 3 and previous.prepared is not None
        retry_source = previous.execution_plan if prepared_retry else previous.plan
        previous_payload = (
            retry_source._payload if prepared_retry else logical_payloads.get(retry_source.record_id, retry_source._payload)
        )
        require(record.feature_level == previous.plan.feature_level, "retry changed level-3 plan format")
        current_retained = _is_retained(p["request"], "retry request contains a malformed ContentRef")
        previous_retained = _is_retained(previous_payload["request"], "previous retry request contains a malformed ContentRef")
        require(current_retained == previous_retained, "retry mixes retained and hydrated request")
        previous_operation_id, previous_attempt = retry_source.operation_id, retry_source.attempt
        assert previous_operation_id is not None and previous_attempt is not None
        previous_identity = None
        if not prepared_retry:
            previous_identity = (_LOGICAL_OPERATION_REQUESTS.get() or {}).get((previous_operation_id, previous_attempt))
        if current_retained:
            # Raw folds compare immutable structural identities. The provisional
            # semantic fold below compares the hydrated request after publication.
            require(p["request_digest"] == previous_payload["request_digest"], "retry changed request")
        else:
            if previous_identity is None:
                previous_identity = retry_request_identity(previous_payload["request"])
            require(
                retry_request_identity(p["request"]) == previous_identity,
                "retry changed request",
            )
        require(p["provider_binding"] == previous_payload["provider_binding"], "retry changed provider")
        require(p["context_version"] == previous_payload["context_version"], "retry changed context")
        require(p["purpose"] == previous_payload["purpose"], "retry changed purpose")
        if op.kind == "model" and not _is_retained(p["request"], "model request contains a malformed ContentRef"):
            # A retained request hides endpoint_order and retryability inside C; logical fold validates both.
            order = p["request"].get("metadata", {}).get("vv_session", {}).get("endpoint_order", [])
            require(number <= max(2, len(order)), "model retry limit exceeded")
        due = previous.unknown._payload["retry_at_ms"] if previous.unknown else None
        require(due is None or (p["not_before_ms"] or 0) >= due, "retry before not-before")
        if rejection_retry:
            op.selected_attempt = None
        if _proved_w3_no_start(turn, previous, record, history):
            previous.proved_not_started = True
    for dependency in p["dependencies"]:
        require(dependency in state.operations and state.operations[dependency].turn_id == tid, "unknown dependency")
        require(dependency != oid, "operation depends on itself")
    for ref in p["consumed_unknowns"]:
        source = state.operations.get(ref["operation_id"])
        require(op.kind == "model" and source is not None and ref["attempt"] in source.attempts, "unknown consumption reference")
        assert source is not None
        source_attempt = source.attempts[ref["attempt"]]
        require(source.turn_id == tid and source_attempt.state == "unknown", "request did not consume an unknown")
        if not source_attempt.proved_not_started:
            source_attempt.unknown_consumed = True
    retained_request = _is_retained(p["request"], "operation request contains a malformed ContentRef")
    session = {} if retained_request else p["request"].get("metadata", {}).get("vv_session", {})
    order = session.get("endpoint_order")
    governed_model = state.strict_policy and op.kind == "model"
    if order is not None or (governed_model and not retained_request):
        if not isinstance(order, list):
            raise TransitionError("invalid frozen endpoint order")
        require(
            op.kind == "model" and all(isinstance(e, str) and bool(e) for e in order) and len(set(order)) == len(order),
            "invalid frozen endpoint order",
        )
        if governed_model and state.policy_feature_level == 5:
            authority = session.get("endpoint_authority")
            expected = decision("W6A-07", "allow") if order else decision("W6A-06", "deny")
            require(
                isinstance(authority, dict) and set(authority) == set(order) and p.get("policy_decision") == expected,
                "strict model plan disagrees with its frozen endpoint authorization",
            )
        elif governed_model and state.policy_feature_level == 6:
            policy_digest = state.turns[state.active_turn_id or ""].start._payload.get("policy_digest")
            authority = session.get("endpoint_authority")
            expected = {
                "policy_digest": policy_digest,
                "rule_id": "model",
                "effect": "allow" if order else "deny",
            }
            require(
                isinstance(authority, dict)
                and set(authority) == set(order)
                and p.get("policy_decision") == expected
                and _valid_w6b_decision(p.get("policy_decision"), policy_digest),
                "level-6 model plan lacks its retained policy decision",
            )
        else:
            require(bool(order), "invalid frozen endpoint order")
    op.attempts[number] = Attempt(record, prepared=previous.prepared if number > 1 else None)


def _operation(state: ExecutionState, record: Record) -> None:
    logical_payloads = _LOGICAL_OPERATION_PAYLOADS.get() or {}
    p = logical_payloads.get(record.record_id, record._payload)
    oid, number = record.operation_id, record.attempt
    assert oid is not None and number is not None
    op = state.operations.get(oid)
    require(op is not None and op.turn_id == record.turn_id and number in op.attempts, "operation/attempt/turn mismatch")
    assert op is not None
    attempt, turn = op.attempts[number], state.turns[op.turn_id]
    execution_plan_payload = logical_payloads.get(attempt.execution_plan.record_id, attempt.execution_plan._payload)
    if state.strict_policy:
        if state.policy_feature_level == 6:
            turn_digest = turn.start._payload.get("policy_digest")
            require(
                _valid_w6b_decision({"policy_digest": turn_digest, "rule_id": "turn", "effect": "allow"}, turn_digest),
                "level-6 turn has no retained policy digest",
            )
        else:
            require(turn.start._payload.get("policy_digest") == BASELINE_DIGEST, "strict turn has no current baseline policy")
    strict_tool = state.strict_policy and op.kind != "model"
    strict_model = state.strict_policy and op.kind == "model"
    if record.kind == "op_prepared":
        require(op.kind != "model" and attempt.state == "planned" and attempt.prepared is None, "invalid hook preparation")
        plan_payload = logical_payloads.get(attempt.plan.record_id, attempt.plan._payload)
        if attempt.plan.feature_level == 3 or record.feature_level == 3:
            require(
                attempt.plan.feature_level == record.feature_level == 3,
                "level-3 preparation does not match its plan",
            )
            require(
                p["provider_binding"] == plan_payload["provider_binding"],
                "preparation changed provider",
            )
        require(
            op.turn_id == state.active_turn_id and not turn.cancelled and not turn.suspended, "prepare outside executable turn"
        )
        retained_request = _is_retained(p["request"], "prepared request contains a malformed ContentRef")
        retained_definition = _is_retained(turn.start._payload["definition"], "turn definition contains a malformed ContentRef")
        if p["tool"] is not None:
            retained_tool = _is_retained(p["tool"], "prepared tool contains a malformed ContentRef")
            require(
                retained_request == retained_tool == retained_definition,
                "hook preparation mixes retained and hydrated content",
            )
        else:
            require(retained_request == retained_definition, "hook preparation mixes retained and hydrated content")
        if not retained_request:
            # Call identity, frozen capabilities and hook kind require the hydrated request/definition.
            require(p["request"]["id"] == attempt.plan._payload["request"]["id"], "hook changed tool call identity")
            require(
                p["tool"] == turn.start._payload["definition"]["capabilities"].get(p["request"]["name"], {}),
                "hook changed frozen capability",
            )
            require(p["op_kind"] == ("interaction" if p["request"]["name"] == "ask_user" else "tool"), "hook kind mismatch")
        if strict_tool:
            if state.policy_feature_level == 6:
                require(
                    _valid_w6b_decision(p.get("policy_decision"), turn.start._payload.get("policy_digest")),
                    "level-6 tool preparation lacks a retained decision",
                )
            else:
                require(valid_tool_decision(p.get("policy_decision")), "strict tool preparation lacks a baseline decision")
        attempt.prepared = record
    elif record.kind == "op_started":
        require(
            op.turn_id == state.active_turn_id
            and not turn.cancelled
            and not turn.suspended
            and not state.closed
            and turn.wait is None,
            "dispatch outside executable turn",
        )
        require(number == max(op.attempts) and op.selected_attempt is None, "superseded dispatch")
        ready = attempt.state == "planned" or (attempt.state == "parked" and attempt.approval in {"approve", "allow_session"})
        require(ready, "start requires plan or approved before-dispatch wait")
        if strict_tool:
            policy = attempt.execution_plan._payload.get("policy_decision")
            valid = (
                _valid_w6b_decision(policy, turn.start._payload.get("policy_digest"))
                if state.policy_feature_level == 6
                else valid_tool_decision(policy)
            )
            require(
                attempt.prepared is not None and policy is not None and valid and policy["effect"] != "deny",
                "strict tool start lacks an allowing policy decision",
            )
            if requires_approval(policy):
                require(
                    attempt.approval in ({"approve", "allow_session"} if state.policy_feature_level == 6 else {"approve"})
                    and attempt.approval_answer is not None,
                    "strict tool start lacks its operation-specific approval",
                )
        if strict_model:
            model_policy = attempt.plan._payload.get("policy_decision")
            if state.policy_feature_level == 6:
                require(
                    model_policy is not None
                    and _valid_w6b_decision(model_policy, turn.start._payload.get("policy_digest"))
                    and model_policy["effect"] == "allow",
                    "level-6 model start lacks an allowing policy decision",
                )
            else:
                require(
                    model_policy == decision("W6A-07", "allow"),
                    "strict model start lacks an allowing baseline decision",
                )
        if attempt.plan.feature_level == 3:
            require(attempt.prepared is not None, "level-3 dispatch requires preparation")
        require(
            all(state.operations[dep].state == "completed" for dep in attempt.plan._payload["dependencies"]),
            "unfinished dependency",
        )
        endpoint = p.get("endpoint_id")
        request = attempt.plan._payload["request"]
        if _is_retained(request, "dispatch request contains a malformed ContentRef"):
            # Endpoint order lives inside the request C object; logical fold verifies the selected endpoint.
            require(op.kind == "model" or endpoint is None, "non-model dispatch has an endpoint")
        else:
            order = request.get("metadata", {}).get("vv_session", {}).get("endpoint_order", [])
            require(
                (op.kind == "model" and bool(order) and endpoint == order[(number - 1) % len(order)])
                or (not order and endpoint is None),
                "dispatch endpoint differs from frozen routing",
            )
        attempt.state, attempt.dispatch, attempt.wait = "started", record, None
    elif record.kind == "op_parked":
        require(op.turn_id == state.active_turn_id and not turn.cancelled, "park outside active turn")
        before = p["phase"] == "before_dispatch"
        require(attempt.state == ("planned" if before else "started"), "invalid park transition")
        handle = p["handle"]
        if "yield_on_steer" in p:
            require(
                not before and op.kind == "tool" and handle["kind"] in {"child", "provider"},
                "only dispatched observations may yield",
            )
            if handle["kind"] == "child":
                require(
                    not handle["background"]
                    and "yieldable_children" in p
                    and bool(p["yieldable_children"])
                    and len(set(p["yieldable_children"])) == len(p["yieldable_children"])
                    and set(p["yieldable_children"]) <= {h["session_id"] for h in child_handles(handle)},
                    "invalid yieldable child membership",
                )
            else:
                require("yieldable_children" not in p, "provider cannot declare child membership")
        else:
            require("yieldable_children" not in p, "yieldable children require declaration")
        require(not before or handle["kind"] in {"approval", "user", "child"}, "provider park needs dispatch")
        if handle["kind"] == "user":
            require(
                execution_plan_payload["op_kind"] == "interaction" and before,
                "user wait requires undispatched interaction",
            )
        if "interaction_result" in p:
            from vv_agent.kernel._tool_values import ToolDirective, ToolExecutionResult, ToolResultStatus

            retained_result = _is_retained(p["interaction_result"], "interaction result contains a malformed ContentRef")
            result = None if retained_result else ToolExecutionResult.from_dict(p["interaction_result"])
            require(
                handle["kind"] == "user"
                and (
                    retained_result
                    or (
                        result is not None
                        and result.tool_call_id == execution_plan_payload["request"]["id"]
                        and result.directive == ToolDirective.WAIT_USER
                        and result.status_code == ToolResultStatus.WAIT_RESPONSE
                    )
                ),
                "invalid interaction result",
            )
        if handle["kind"] == "approval":
            require(
                before and handle["request_digest"] == execution_plan_payload["request_digest"],
                "approval request mismatch",
            )
            if strict_tool and requires_approval(attempt.execution_plan._payload.get("policy_decision")):
                require(p["deadline_ms"] is not None, "strict tool approval lacks a finite deadline")
        if handle["kind"] == "provider":
            require(
                handle["operation_id"] == oid
                and handle["attempt"] == number
                and handle["request_digest"] == execution_plan_payload["request_digest"]
                and handle["provider"] == execution_plan_payload["provider_binding"],
                "provider handle mismatch",
            )
        if handle["kind"] == "child":
            target = handle["delivery_target"]
            require(
                not before
                and target
                == {
                    "session_id": state.session_id,
                    "turn_id": op.turn_id,
                    "generation": turn.start._payload["generation"],
                    "operation_id": oid,
                    "attempt": number,
                },
                "child delivery target mismatch",
            )
            members = child_handles(handle)
            require(len({h["session_id"] for h in members}) == len(members), "duplicate child membership")
            attempt.child_handle = copy_json(handle)
        attempt.state, attempt.wait = "parked", copy_json(p)
    elif record.kind == "op_unknown":
        require(
            attempt.state == "started" or (attempt.state == "parked" and attempt.started and turn.cancelled),
            "only dispatched work or cancelled provider waits can become unknown",
        )
        require(bool(p["dispatch_evidence"]), "unknown needs dispatch evidence")
        attempt.state, attempt.unknown = "unknown", record
    elif record.kind == "op_completed":
        require(attempt.state in {"planned", "started", "parked", "unknown"}, "result after completion")
        if (
            op.kind != "model"
            and isinstance(p["result"], dict)
            and isinstance(p["result"].get("metadata"), dict)
            and "vv_artifact" in p["result"]["metadata"]
        ):
            from vv_agent.kernel._tool_values import ToolExecutionResult

            result = ToolExecutionResult.from_dict(p["result"])
            require(
                result.metadata["vv_artifact"]["source"]
                == {
                    "operation_id": record.operation_id,
                    "attempt": record.attempt,
                    "tool_call_id": execution_plan_payload["request"]["id"],
                    "arguments_sha256": digest(execution_plan_payload["request"]["arguments"]),
                },
                "artifact source does not match admitted operation",
            )
        require(
            p["request_digest"] == attempt.execution_plan._payload["request_digest"]
            and p["provider_binding"] == attempt.execution_plan._payload["provider_binding"],
            "result request/provider mismatch",
        )
        if strict_tool:
            if state.policy_feature_level == 6:
                require(
                    p.get("policy_decision") == attempt.execution_plan._payload.get("policy_decision")
                    and _valid_w6b_decision(p.get("policy_decision"), turn.start._payload.get("policy_digest")),
                    "level-6 tool result changed or omitted its retained decision",
                )
            else:
                require(
                    p.get("policy_decision") == attempt.execution_plan._payload.get("policy_decision"),
                    "strict tool result changed or omitted its retained baseline decision",
                )
        if strict_model:
            planned_policy = attempt.plan._payload.get("policy_decision")
            completed_policy = p.get("policy_decision")
            if state.policy_feature_level == 6:
                allow = attempt.plan._payload.get("policy_decision")
                deny = {
                    "policy_digest": turn.start._payload.get("policy_digest"),
                    "rule_id": "model_endpoint",
                    "effect": "deny",
                }
                require(
                    (
                        not attempt.started
                        and completed_policy == deny
                        and _valid_w6b_decision(allow, turn.start._payload.get("policy_digest"))
                    )
                    or (
                        attempt.started
                        and planned_policy == completed_policy == allow
                        and _valid_w6b_decision(completed_policy, turn.start._payload.get("policy_digest"))
                    ),
                    "level-6 model result changed or omitted its retained decision",
                )
            else:
                allow, deny = decision("W6A-07", "allow"), decision("W6A-06", "deny")
                require(
                    (planned_policy == completed_policy == allow)
                    or (not attempt.started and completed_policy == deny and planned_policy in (allow, deny)),
                    "strict model result changed or omitted its retained baseline decision",
                )
        require(p["execution_started"] == attempt.started, "execution_started disagrees with dispatch")
        if attempt.started:
            require(bool(p["evidence"]), "dispatched result requires authenticated evidence reference")
        yielded = p.get("yielded_by")
        if yielded is not None:
            steering = state.applied_inputs.get(yielded)
            retained_evidence = _is_retained(
                p["evidence"],
                "yield evidence contains a malformed ContentRef",
            )
            require(
                attempt.state == "parked"
                and attempt.wait is not None
                and attempt.wait.get("yield_on_steer") is True
                and steering is not None
                and steering.turn_id == op.turn_id
                and steering._payload["disposition"] == "applied"
                and steering._payload["input"]["kind"] == "steer"
                and (retained_evidence or f"steer/{yielded}" in p["evidence"])
                and not turn.cancelled
                and not turn.suspended
                and not turn.ended,
                "yield requires declared wait and applied active steering",
            )
            if attempt.child_handle:
                assert attempt.wait is not None
                require(
                    all(
                        h["session_id"] in attempt.wait["yieldable_children"]
                        or (oid, number, h["session_id"]) in (state.child_completions or {})
                        for h in child_handles(attempt.child_handle)
                    ),
                    "unfinished nonyieldable child blocks yielding",
                )
        if attempt.child_handle and not attempt.child_handle["background"] and yielded is None:
            evidence = p["evidence"]
            # Persisted S1 records retain evidence behind a committed ContentRef.
            # The producer validated the hydrated terminal marker before append.
            retained_evidence = declared_content_ref(evidence) is not None
            require(
                all(
                    state.child_completions is not None
                    and (receipt := state.child_completions.get((oid, number, h["session_id"]))) is not None
                    and (
                        retained_evidence
                        or (
                            f"child/{receipt._payload['input']['payload']['terminal_seq']}/"
                            f"{receipt._payload['input']['payload']['terminal_digest']}"
                        )
                        in evidence
                    )
                    for h in child_handles(attempt.child_handle)
                ),
                "child completion needs terminal input",
            )
        if attempt.wait and attempt.wait["handle"]["kind"] == "provider":
            parked_evidence = attempt.wait["handle"]["evidence"]
            result_evidence = p["evidence"]
            retained_evidence = (
                declared_content_ref(parked_evidence) is not None or declared_content_ref(result_evidence) is not None
            )
            if not retained_evidence:
                from vv_agent.kernel._provider_outcomes import _provider_evidence

                try:
                    bound = set(_provider_evidence(parked_evidence)).issubset(_provider_evidence(result_evidence))
                except (TypeError, ValueError):
                    bound = False
                require(bound, "result does not bind parked evidence")
        later_started = any(a.started for n, a in op.attempts.items() if n > number)
        audit = turn.cancelled or turn.ended or op.turn_id != state.active_turn_id or later_started
        context = "audit" if audit else "correction" if attempt.unknown_consumed else "normal"
        require(p["context"] == context, f"result context must be {context}")
        attempt.state, attempt.result, attempt.context, attempt.wait = "completed", record, context, None
        if not audit:
            op.selected_attempt = number
            for n, successor in op.attempts.items():
                if n > number:
                    require(not successor.started, "cannot supersede dispatched attempt")
                    successor.state, successor.superseded, successor.wait = "completed", True, None


def _schedule(state: ExecutionState) -> None:
    state.cancel_requested = state.suspend_requested = False
    state.due_ms = ()
    state.next_drive_ms = None
    if state.active_turn_id is None:
        state.phase = "closed" if state.closed else "idle"
        if not state.closed and any(
            input_id not in state.admitted_inputs and queued_input_starts_turn(applied)
            for input_id, applied in state.applied_inputs.items()
        ):
            state.due_ms = (0,)
            state.next_drive_ms = 0
        return
    turn = state.turns[state.active_turn_id]
    state.cancel_requested, state.suspend_requested = turn.cancelled, turn.suspended
    if turn.cancelled:
        state.due_ms = (0,)
        state.phase, state.next_drive_ms = "active", 0
        return
    if turn.suspended:
        state.phase = "suspended"
        return
    if turn.wait is not None:
        state.phase = "parked"
        return
    due: list[int] = []
    waiting = False
    unresolved = False
    for op in state.operations.values():
        if op.turn_id != state.active_turn_id:
            continue
        attempt = op.attempts[max(op.attempts)]
        if attempt.state == "completed":
            continue
        unresolved = True
        if attempt.state == "planned":
            if all(state.operations[dep].state == "completed" for dep in attempt.plan._payload["dependencies"]):
                due.append(attempt.plan._payload["not_before_ms"] or 0)
            else:
                waiting = True
        elif attempt.state == "started":
            due.append(0)
        elif attempt.state == "unknown":
            assert attempt.unknown is not None
            if attempt.unknown._payload["retry"] == "retry":
                due.append(attempt.unknown._payload["retry_at_ms"] or 0)
            elif attempt.unknown._payload["retry"] == "stop":
                due.append(0)  # Finalization still has to be committed.
            else:
                waiting = True
        else:
            assert attempt.wait is not None
            waiting = True
            due.extend(t for t in (attempt.wait["poll_at_ms"], attempt.wait["deadline_ms"]) if t is not None)
            if attempt.approval is not None:
                due.append(0)
    if not unresolved:
        due.append(0)  # Next model step or unfinished turn finalization.
    state.phase = "parked" if waiting and not due else "active"
    state.due_ms = tuple(due)
    state.next_drive_ms = min(state.due_ms) if state.due_ms else None


def _compacted(
    state: ExecutionState,
    record: Record,
    history: list[StoredRecord],
    *,
    normalize_memory_settings: NormalizeMemorySettings,
    _tokenizer_binding: dict[str, str] | None = None,
) -> Generator[TokenCount, int, list[Message] | None]:
    p, tid = record._payload, record.turn_id
    require(tid == state.active_turn_id and tid in state.turns, "compaction outside active turn")
    assert tid is not None
    require(not state.turns[tid].cancelled and not state.turns[tid].suspended, "compaction after cancel/suspend")
    start = state.turns[tid].start._payload
    definition = start["definition"]
    retained_definition = _is_retained(definition, "turn definition contains a malformed ContentRef")
    replacements = p["replacement"]
    retained_replacements = [
        _is_retained(value, "compaction replacement contains a malformed ContentRef") for value in replacements
    ]
    retained_evidence = _is_retained(p["evidence_manifest"], "compaction evidence contains a malformed ContentRef")
    require(
        not any(retained_replacements) or all(retained_replacements),
        "compaction replacement mixes retained and hydrated content",
    )
    if retained_definition or any(retained_replacements) or retained_evidence:
        # Raw replay can prove ownership and transition shape, while plaintext
        # project_context and receipt validation belong to logical hydration.
        require(all(retained_replacements), "retained compaction requires ContentRef replacements")
        require(retained_evidence, "retained compaction requires a ContentRef evidence manifest")
        if p["mode"] == "micro":
            require(p["summary_operation_id"] is None and bool(replacements), "invalid retained micro replacement")
        else:
            op = state.operations.get(p["summary_operation_id"])
            require(
                op is not None and op.turn_id == tid and op.kind == "model" and op.selected_attempt is not None,
                "summary has no adopted result",
            )
            assert op is not None and op.selected_attempt is not None
            attempt = op.attempts[op.selected_attempt]
            require(
                attempt.plan._payload["purpose"] == "compaction" and attempt.result is not None and attempt.context == "normal",
                "not a summary receipt",
            )
            assert attempt.result is not None
            require(
                _is_retained(attempt.plan._payload["request"], "summary request contains a malformed ContentRef"),
                "summary request must retain its ContentRef",
            )
            require(
                _is_retained(attempt.result._payload["result"], "summary result contains a malformed ContentRef"),
                "summary result must retain its ContentRef",
            )
        return None
    # The legacy count path cannot verify a frozen counting decision.
    require(
        start.get("tokenizer_binding") == _tokenizer_binding, "logical compaction replay requires the frozen tokenizer counter"
    )
    source = state._protection.messages if state._protection is not None else project_context(history, state)
    require(digest([m.to_dict() for m in source]) == p["source_digest"], "compaction source mismatch")
    replacement = [Message.from_dict(m) for m in p["replacement"]]
    ids = message_ids(source)
    protected = protected_start(history, state)
    try:
        settings = normalize_memory_settings(definition["memory_settings"], protected)
    except StopIteration as error:
        raise _StopIterationTransport(error) from error
    retained_start(source, replacement, protected)
    can_recover = any(t["function"]["name"] == "read_file" for t in definition["tools"])

    if p["mode"] == "micro":
        require(p["summary_operation_id"] is None and len(source) == len(replacement), "invalid micro replacement")
        removed = {i for i, (a, b) in enumerate(zip(source, replacement, strict=True)) if a != b}
        require(bool(removed), "empty micro replacement")
        if "micro_usage" in p:
            require(p["micro_usage"]["archived_count"] == len(removed), "micro archive count mismatch")
        current_tokens = yield TokenCount(source, settings["model"])
        prune = yield from plan_memory_microcompact(
            source,
            cycle_index=1,
            current_tokens=current_tokens,
            settings=settings,
            protected_start=protected,
            recovery_tool_available=can_recover,
            artifact_path_estimate_for=estimate_tool_artifact_path,
            model=settings["model"],
        )
        candidates = {c.message_index: c for c in prune.candidates} if prune else {}
        require(removed <= candidates.keys(), "micro changed ineligible messages")
        for i in removed:
            before, after, candidate = source[i], replacement[i], candidates[i]
            artifact = after.artifact_ref
            require(artifact is not None, "micro requires archived tool body")
            assert artifact is not None
            if candidate.existing_artifact is not None:
                require(artifact == candidate.existing_artifact, "micro changed existing artifact")
            else:
                data = before.content.encode("utf-8")
                require(
                    artifact.sha256 == sha256(data).hexdigest() and artifact.size_bytes == len(data),
                    "micro artifact does not bind original body",
                )
            excerpt = before.metadata.get(EXCERPT_METADATA_KEY)
            marker = build_compacted_tool_content(
                excerpt if isinstance(excerpt, str) else before.content,
                artifact_path=artifact.path,
                tool_name=candidate.tool_name,
                excerpt_head_chars=settings["tool_result_excerpt_head"],
                excerpt_tail_chars=settings["tool_result_excerpt_tail"],
            )
            require(
                after == replace_with_compacted_marker(before, candidate, artifact=artifact, marker=marker),
                "micro changed message skeleton or recovery marker",
            )
    else:
        op = state.operations.get(p["summary_operation_id"])
        require(
            op is not None and op.turn_id == tid and op.kind == "model" and op.selected_attempt is not None,
            "summary has no adopted result",
        )
        assert op is not None and op.selected_attempt is not None
        a = op.attempts[op.selected_attempt]
        require(
            a.plan._payload["purpose"] == "compaction" and a.result is not None and a.context == "normal", "not a summary receipt"
        )
        assert a.result is not None
        meta = a.plan._payload["request"]["metadata"]
        require(meta["source_digest"] == p["source_digest"] and meta["mode"] == p["mode"], "summary source or mode mismatch")
        plan = _summary_compaction.plan_summary(
            source,
            keep_recent=settings["keep_recent_messages"] if meta["keep_recent"] is None else meta["keep_recent"],
            drop_ratio=0,
            protected_start=protected,
            language=settings["language"],
            event_limit=settings["summary_event_limit"],
        )
        require(plan is not None, "invalid summary prefix")
        assert plan is not None
        require(a.plan._payload["request"]["messages"] == [Message("user", plan.prompt).to_dict()], "summary prompt mismatch")
        acceptance = yield from _summary_compaction.accept_summary(
            plan,
            a.result._payload["result"]["content"],
            protected_start=protected,
            recovery_tool_available=can_recover,
            effective_context_window=max(settings["model_context_window"] - settings["reserved_output_tokens"], 0),
            model=settings["model"],
            require_reduction=True,
        )
        expected, accepted = acceptance.messages, acceptance.accepted
        require(accepted and expected == replacement, "replacement differs from accepted receipt")
        prefix = {id(m) for m in [*plan.previous, *plan.prefix]}
        removed = {i for i, m in enumerate(source) if id(m) in prefix}
    require(
        p["prefix_ids"] == [v for i, v in enumerate(ids) if i in removed]
        and p["tail_ids"] == [v for i, v in enumerate(ids) if i not in removed],
        "compaction identities mismatch",
    )
    require(
        p["evidence_manifest"] == _summary_compaction.compaction_evidence(replacement, protected_start=protected),
        "compaction evidence mismatch",
    )
    return replacement


class Fold:
    """Disposable validated prefix; fork before extending a provisional transaction."""

    def __init__(
        self,
        *,
        normalize_memory_settings: NormalizeMemorySettings,
        count_messages: CountMessages,
    ) -> None:
        self._normalize_memory_settings = normalize_memory_settings
        self._count_messages = count_messages
        self.state = ExecutionState()
        self.seen: dict[str, bytes] = {}
        self.consumed: dict[str, InboxItem] = {}
        self.history: list[StoredRecord] = []
        self._messages = _MessageCache()
        self._shared_operations: set[str] = set()
        self._shared_turns: set[str] = set()

    def fork(self) -> Fold:
        result = type(self)(
            normalize_memory_settings=self._normalize_memory_settings,
            count_messages=self._count_messages,
        )
        result.state = copy(self.state)
        result.state._protection = self.state._protection.fork() if self.state._protection is not None else None
        result.state.operations = self.state.operations.copy()
        result.state.turns = self.state.turns.copy()
        result._shared_operations = set(self.state.operations)
        result._shared_turns = set(self.state.turns)
        result.state.applied_inputs = self.state.applied_inputs.copy()
        result.state.admitted_inputs = self.state.admitted_inputs.copy()
        result.state.child_completions = self.state.child_completions.copy() if self.state.child_completions else None
        result.state.usage_observations = self.state.usage_observations.copy()
        result.state.usage_values = self.state.usage_values.copy()
        result.state.compactions = self.state.compactions.copy()
        result.state.boundaries = self.state.boundaries.copy()
        result.seen, result.consumed = self.seen.copy(), self.consumed.copy()
        result.history = self.history.copy()
        result._messages = self._messages.copy()
        return result

    def _own_operation(self, oid: str | None) -> None:
        if oid in self._shared_operations:
            assert oid is not None
            op = self.state.operations[oid]
            self.state.operations[oid] = replace(
                op,
                attempts={n: replace(a, approval_votes=a.approval_votes.copy()) for n, a in op.attempts.items()},
            )
            self._shared_operations.remove(oid)

    def _own_turn(self, tid: str | None) -> None:
        if tid in self._shared_turns:
            assert tid is not None
            self.state.turns[tid] = copy(self.state.turns[tid])
            self._shared_turns.remove(tid)

    def snapshot(self) -> ExecutionState:
        # Detach state only; a snapshot does not need the fold's history or identity indexes.
        result = replace(
            self.state,
            operations={
                oid: replace(
                    op,
                    attempts={
                        n: replace(
                            a,
                            wait=copy_json(a.wait),
                            child_handle=copy_json(a.child_handle),
                            approval_votes=a.approval_votes.copy(),
                        )
                        for n, a in op.attempts.items()
                    },
                )
                for oid, op in self.state.operations.items()
            },
            turns={tid: copy(turn) for tid, turn in self.state.turns.items()},
            applied_inputs=self.state.applied_inputs.copy(),
            admitted_inputs=self.state.admitted_inputs.copy(),
            child_completions=self.state.child_completions.copy() if self.state.child_completions else None,
            usage_observations=self.state.usage_observations.copy(),
            usage_values=self.state.usage_values.copy(),
            compactions=self.state.compactions.copy(),
            boundaries=self.state.boundaries.copy(),
        )

        result._protection = self.state._protection.fork() if self.state._protection is not None else None
        return result

    def extend(
        self, records: Iterable[Record], *, consumed_inputs: Iterable[InboxItem] = (), bodies: Iterable[bytes] | None = None
    ) -> ExecutionState:
        """Synchronous convenience for a CPU-only counter; SDK adapters drive steps outside core."""
        steps = self.extend_steps(records, consumed_inputs=consumed_inputs, bodies=bodies)
        count = None
        try:
            while True:
                try:
                    request = next(steps) if count is None else steps.send(count)
                except StopIteration as done:
                    return done.value
                except _StopIterationTransport as transport:
                    raise transport.original from transport.original.__cause__
                messages = [request.messages] if isinstance(request.messages, Message) else request.messages
                count = self._count_messages([m.to_openai_message() for m in messages], model=request.model)
        finally:
            steps.close()

    def extend_steps(
        self, records: Iterable[Record], *, consumed_inputs: Iterable[InboxItem] = (), bodies: Iterable[bytes] | None = None
    ) -> Generator[TokenCount, int, ExecutionState]:
        state, seen, consumed = self.state, self.seen, self.consumed
        for item in consumed_inputs:
            item.encode()
            require(item.input_id not in consumed, "duplicate consumed input identity")
            consumed[item.input_id] = item
        seq, history = len(self.history), self.history
        try:
            encoded = iter(bodies) if bodies is not None else None
        except StopIteration as error:
            raise _StopIterationTransport(error) from error
        for record in records:
            try:
                body = next(encoded) if encoded is not None else record.encode()
            except StopIteration as error:
                raise _StopIterationTransport(error) from error
            if record.record_id in seen:
                require(seen[record.record_id] == body, "record identity conflict")
                continue
            record._share_messages(self._messages)
            seen[record.record_id] = body
            seq += 1
            p, kind, tid = record._payload, record.kind, record.turn_id
            if kind == "session_created":
                require(seq == 1, "session already created")
                state.session_id = record.session_id
                state.principal_tenant_id = p["principal"]["tenant_id"]
                state.principal_subject_id = p["principal"]["subject_id"]
                state.strict_policy = record.feature_level in {5, 6}
                state.policy_feature_level = record.feature_level if record.feature_level in {5, 6} else 0
                state._draft_counting_possible = record.feature_level == 2 and p["bootstrap"]["level"] >= 4
                if p["attributes"].get("seed", {}).get("unseen_input_protection", False):
                    state._protection = InputProtection()
                    state._protection.advance(StoredRecord(record, seq, "", 0, 0), state, self._messages)
                history.append(StoredRecord(record, seq, "", 0, 0))
                continue
            require(state.session_id == record.session_id, "missing creation or wrong session")
            if kind == "turn_started":
                require(
                    tid is not None and tid not in state.turns and state.active_turn_id is None and not state.closed,
                    "turn start requires idle open session and a new turn identity",
                )
                assert tid is not None
                if state.strict_policy:
                    if state.policy_feature_level == 6:
                        require(
                            isinstance(p["policy_digest"], str)
                            and len(p["policy_digest"]) == 64
                            and all(char in "0123456789abcdef" for char in p["policy_digest"]),
                            "level-6 turn requires the retained policy digest",
                        )
                    else:
                        require(p["policy_digest"] == BASELINE_DIGEST, "strict turn requires the retained baseline policy")
                    allowed_requirements = {1, 2, 3, 6} if state.policy_feature_level == 6 else {1, 2, 3}
                    require(
                        p["requirements"]["level"] in allowed_requirements,
                        "strict turn has an unsupported execution requirement",
                    )
                require(len(p["input_ids"]) == len(set(p["input_ids"])), "duplicate turn input")
                for input_id in p["input_ids"]:
                    require(input_id not in state.admitted_inputs, "input already admitted to a turn")
                    require(
                        input_id in state.applied_inputs
                        and state.applied_inputs[input_id]._payload["disposition"] in {"applied", "queued"},
                        "turn input not applied",
                    )
                    incoming = state.applied_inputs[input_id]._payload["input"]
                    require(
                        incoming["target_turn_id"] in {None, tid} and incoming["generation"] in {None, p["generation"]},
                        "turn input target mismatch",
                    )
                binding = p.get("tokenizer_binding")
                if binding is not None and binding["counting_method"] == "utf8_estimate":
                    require(p["requirements"]["level"] == 4, "UTF-8 capacity evidence requires a level-4 turn")
                if state._draft_counting_possible or p["requirements"]["level"] == 4:
                    from ._compaction_counting import _verify_fold_counting_authority

                    _verify_fold_counting_authority(state, history[0].record, record)
                state.admitted_inputs.update(p["input_ids"])
                state.turns[tid], state.active_turn_id = Turn(record), tid
            elif kind == "input_applied":
                incoming = p["input"]
                if (incoming.get("requirements") or {}).get("level", 1) == 4:
                    require(
                        not state.strict_policy or (p["input"].get("requirements") or {}).get("level") == 6,
                        "strict policy and retained counting require separate profiles",
                    )
                    state._draft_counting_possible = True
                self._own_turn(incoming["target_turn_id"])
                self._own_turn(state.active_turn_id)
                self._own_operation(incoming["payload"].get("operation_id"))
                _input(state, record, consumed)
            elif kind == "op_planned":
                # Retries keep their original request; later inputs remain unseen by that retry.
                if p["op_kind"] == "model" and p["purpose"] == "primary" and record.attempt == 1:
                    if history[0].record._payload["attributes"].get("seed", {}).get("unseen_input_protection", False):
                        version = p["context_version"]
                        require(
                            version.isascii()
                            and version.isdecimal()
                            and str(int(version)) == version
                            and 0 < int(version) <= history[-1].seq,
                            "invalid input-protection context version",
                        )
                    protection = (
                        protected_start(history, state)
                        if not _is_retained(p["request"], "model request contains a malformed ContentRef")
                        else None
                    )
                    if protection is not None:
                        assert state._protection is not None
                        retained_start(
                            state._protection.messages, [self._messages.parse(m) for m in p["request"]["messages"]], protection
                        )
                self._own_operation(record.operation_id)
                for ref in p["consumed_unknowns"]:
                    self._own_operation(ref["operation_id"])
                _plan(state, record, tenant_id=history[0].record._payload["principal"]["tenant_id"], history=history)
            elif kind.startswith("op_"):
                self._own_operation(record.operation_id)
                _operation(state, record)
                if (
                    kind == "op_completed"
                    and p["execution_started"]
                    and isinstance(p["result"], dict)
                    and not p["result"].get("error_code")
                ):
                    assert record.operation_id is not None and record.attempt is not None
                    op = state.operations[record.operation_id]
                    if op.kind == "model":
                        dispatch = op.attempts[record.attempt].dispatch
                        if dispatch and dispatch._payload.get("endpoint_id"):
                            state.preferred_endpoint_id = dispatch._payload["endpoint_id"]
            elif kind == "turn_parked":
                require(tid == state.active_turn_id and tid in state.turns, "wait outside active turn")
                assert tid is not None
                turn = state.turns[tid]
                require(turn.wait is None and not turn.cancelled and not turn.suspended, "invalid turn wait")
                source = state.operations.get(p["source_operation_id"])
                require(
                    source is not None and source.turn_id == tid and source.selected_attempt == p["source_attempt"],
                    "wait source mismatch",
                )
                assert source is not None
                result = source.attempts[p["source_attempt"]].result
                result_value = (_LOGICAL_WAIT_RESULTS.get() or {}).get(record.record_id)
                if type(result_value) is not dict:
                    result_value = result._payload["result"] if result is not None else None
                question = p["question"]
                logical_result = record.record_id in (_LOGICAL_WAIT_RESULTS.get() or {})
                if type(result_value) is dict and logical_result:
                    question = result_value.get("metadata", {}).get("question", result_value["content"])
                definition = turn.start._payload["definition"]
                retained_definition = _is_retained(definition, "turn definition contains a malformed ContentRef")
                retained_source = (
                    declared_content_ref(result_value) is not None
                    and declared_content_ref(question) is not None
                    and (
                        (
                            source.kind == "model"
                            and source.attempts[p["source_attempt"]].plan._payload["purpose"] == "primary"
                            and (retained_definition or definition["task"]["no_tool_policy"] == "wait_user")
                        )
                        or source.kind == "tool"
                    )
                )
                require(
                    result is not None
                    and type(result_value) is dict
                    and (
                        retained_source
                        or (
                            (
                                source.kind == "model"
                                and not result_value.get("tool_calls")
                                and not result_value.get("error_code")
                                and source.attempts[p["source_attempt"]].plan._payload["purpose"] == "primary"
                                and question == result_value["content"]
                                and (retained_definition or definition["task"]["no_tool_policy"] == "wait_user")
                            )
                            or (
                                source.kind == "tool"
                                and result_value.get("directive") == "wait_user"
                                and question == result_value.get("metadata", {}).get("question", result_value["content"])
                            )
                        )
                    ),
                    "invalid user wait source",
                )
                require(
                    all(op.state == "completed" for op in state.operations.values() if op.turn_id == tid),
                    "wait has unfinished operations",
                )
                self._own_turn(tid)
                state.turns[tid].wait = record
            elif kind == "turn_ended":
                require(tid == state.active_turn_id and tid in state.turns, "end outside active turn")
                assert tid is not None
                require(
                    not state.turns[tid].cancelled or p["status"] in {"cancelled", "aborted"},
                    "cancelled turn cannot end successfully",
                )
                attempts = [
                    (oid, attempt)
                    for oid, op in state.operations.items()
                    if op.turn_id == tid
                    for attempt in op.attempts.values()
                    if attempt.state != "completed"
                ]
                require(all(attempt.started for _, attempt in attempts), "undispatched work requires explicit closure")
                require(
                    p["status"] != "completed"
                    or not any(a.child_handle and not a.child_handle["background"] for _, a in attempts),
                    "HasLiveDescendants: waiting child has no terminal evidence",
                )
                unresolved = {oid for oid, attempt in attempts if attempt.unconfirmed}
                historical_unresolved = {oid for oid, _ in attempts}
                require(
                    set(p["unconfirmed_operations"]) in (unresolved, historical_unresolved),
                    "terminal unresolved operations mismatch",
                )
                for ref in p["adopted_results"]:
                    op = state.operations.get(ref["operation_id"])
                    require(
                        op is not None and op.turn_id == tid and op.selected_attempt == ref["attempt"],
                        "terminal result not adopted",
                    )
                self._own_turn(tid)
                state.turns[tid].ended = True
                state.active_turn_id, state.terminal_seq = None, seq
            elif kind == "usage_observed":
                require(tid is None or tid in state.turns, "usage for unknown turn")
                previous = state.usage_observations.get(p["meter_id"], 0)
                require(p["observation"] > previous, "usage observation must increase")
                state.usage_observations[p["meter_id"]] = p["observation"]
                state.usage_values[p["meter_id"]] = record
            elif kind == "boundary_recorded":
                p = (_LOGICAL_BOUNDARY_PAYLOADS.get() or {}).get(record.record_id, p)
                context_source = None
                require(tid == state.active_turn_id and tid in state.turns, "boundary outside active turn")
                assert tid is not None
                require(not state.turns[tid].cancelled and not state.turns[tid].suspended, "boundary after cancel/suspend")
                key = (tid, p["stage"], p["boundary_id"])
                require(key not in state.boundaries, "boundary recorded twice")
                retained_context = _is_retained(
                    state.turns[tid].start._payload["definition"],
                    "turn definition contains a malformed ContentRef",
                )
                if p["source_digest"] is not None:
                    context_source = (_LOGICAL_BOUNDARY_SOURCES.get() or {}).get(record.record_id)
                    if context_source is None and state._protection is not None:
                        context_source = state._protection.messages
                    if context_source is None and not retained_context:
                        context_source = project_context(history, state, _message_cache=self._messages)
                    if context_source is not None:
                        require(
                            self._messages.source_digest(context_source) == p["source_digest"],
                            "boundary source mismatch",
                        )
                oid = p["source_operation_id"]
                if oid is not None:
                    require(oid in state.operations and state.operations[oid].turn_id == tid, "boundary operation mismatch")
                if p["stage"] == "before_memory":
                    require(p["source_digest"] is not None and oid is None, "memory hook needs a context source")
                    if retained_context:
                        pass
                    elif state._protection is not None:
                        replacement = [self._messages.parse(m) for m in p["data"]["messages"]]
                        replacement = label_context_replacement(record, replacement, strict_policy=state.strict_policy)
                        state._protection.replace(filter_empty_assistant_messages(replacement))
                    else:
                        for message in p["data"]["messages"]:
                            self._messages.parse(message)
                elif p["stage"] == "session_memory_saved" and oid is not None:
                    require(
                        state.operations[oid].kind == "model"
                        and state.operations[oid].attempts[1].plan._payload["purpose"] == "session_memory"
                        and state.operations[oid].selected_attempt is not None,
                        "session memory needs a logged extraction result",
                    )
                elif p["stage"] == "after_cycle":
                    from vv_agent.kernel._cycle_values import AfterCycleDecision, AfterCycleStop

                    data = p["data"]
                    retained_content = any(
                        (
                            any(
                                _is_retained(message, "after-cycle steering contains a malformed ContentRef")
                                for message in data["steering_messages"]
                            ),
                            (
                                data["stop"] is not None
                                and _is_retained(data["stop"]["message"], "after-cycle stop contains a malformed ContentRef")
                            ),
                            (
                                data["error"] is not None
                                and _is_retained(data["error"], "after-cycle error contains a malformed ContentRef")
                            ),
                            _is_retained(data["shared_state"], "after-cycle shared state contains a malformed ContentRef"),
                        )
                    )
                    if not retained_content:
                        # Raw boundaries retain content as refs; the logical fold parses and validates plaintext values.
                        AfterCycleDecision(
                            data["action"],
                            tuple(data["steering_messages"]),
                            tuple(data["disallow_tools"]),
                            AfterCycleStop(**data["stop"]) if data["stop"] else None,
                        )
                    require(
                        oid is not None and state.operations[oid].selected_attempt is not None,
                        "cycle decision needs an adopted model result",
                    )
                    require(
                        all(
                            op.state == "completed"
                            or any(
                                a.wait and a.wait["handle"]["kind"] == "user" and "interaction_result" in a.wait
                                for a in op.attempts.values()
                            )
                            for op in state.operations.values()
                            if op.turn_id == tid and op.kind != "model" and op.attempts[1].plan._payload["dependencies"] == [oid]
                        ),
                        "cycle decision before tool batch completion",
                    )
                elif p["stage"] == "budget":
                    from vv_agent.kernel._budget_values import BudgetExhaustion, BudgetUsageSnapshot

                    usage = p["data"]["usage"]
                    if not _is_retained(usage, "budget usage contains a malformed ContentRef"):
                        # Raw boundaries retain usage/exhaustion as refs; the logical fold parses their exact schema.
                        require(
                            BudgetUsageSnapshot.from_dict(usage).to_dict() == usage,
                            "budget snapshot contains unknown or incomplete fields",
                        )
                    exhaustion = p["data"]["exhaustion"]
                    if exhaustion and not _is_retained(exhaustion, "budget exhaustion contains a malformed ContentRef"):
                        require(
                            BudgetExhaustion.from_dict(exhaustion).to_dict() == exhaustion,
                            "budget exhaustion contains unknown or incomplete fields",
                        )
                elif p["stage"] in {"memory_started", "memory_completed"}:
                    from vv_agent.kernel._event_validation import validate_retained_event

                    event = p["data"]["event"]
                    if not _is_retained(event, "memory event contains a malformed ContentRef"):
                        validate_retained_event(event)
                        require(
                            event["type"]
                            == ("memory_compact_started" if p["stage"] == "memory_started" else "memory_compact_completed"),
                            "memory lifecycle type mismatch",
                        )
                        require(
                            event["run_id"] == tid and event["session_id"] == state.session_id,
                            "memory lifecycle identity mismatch",
                        )
                    if p["stage"] == "memory_completed":
                        require((tid, "memory_started", p["boundary_id"]) in state.boundaries, "memory completion without start")
                state.boundaries[key] = record
            elif kind == "context_compacted":
                turn = state.turns.get(state.active_turn_id) if state.active_turn_id is not None else None
                if turn is not None and turn.start._payload["requirements"]["level"] == 4:
                    require(record.turn_id == state.active_turn_id, "compaction outside active turn")
                    from ._compaction_counting import _counting_replacement

                    replacement = _counting_replacement(self, record)
                    if replacement is None:
                        # Preserve the same structural checks on the raw ledger.
                        yield from _compacted(state, record, history, normalize_memory_settings=self._normalize_memory_settings)
                else:
                    require(record.feature_level != 4, "level-4 compaction requires an authorized active turn")
                    replacement = yield from _compacted(
                        state,
                        record,
                        history,
                        normalize_memory_settings=self._normalize_memory_settings,
                    )
                if replacement is not None and state._protection is not None:
                    replacement = label_context_replacement(record, replacement, strict_policy=state.strict_policy)
                    state._protection.replace(filter_empty_assistant_messages(replacement))
                state.compactions.append(record)
            history.append(StoredRecord(record, seq, "", 0, 0))
            if state._protection is not None:
                state._protection.advance(history[-1], state, self._messages)
        require(set(consumed) == set(state.applied_inputs), "consumed input without input_applied")
        _schedule(state)
        return state


def fold(
    records: Iterable[Record],
    *,
    normalize_memory_settings: NormalizeMemorySettings,
    count_messages: CountMessages,
    consumed_inputs: Iterable[InboxItem] = (),
) -> ExecutionState:
    return Fold(normalize_memory_settings=normalize_memory_settings, count_messages=count_messages).extend(
        records,
        consumed_inputs=consumed_inputs,
    )
