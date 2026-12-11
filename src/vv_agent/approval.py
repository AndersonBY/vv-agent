from __future__ import annotations

import threading
import uuid
from collections.abc import Collection, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

if TYPE_CHECKING:
    from vv_agent.runtime.cancellation import CancellationToken


class ApprovalError(RuntimeError):
    pass


ApprovalAction = Literal["allow_session", "deny", "timeout"]
PrincipalInput = Mapping[str, Any]


def _principal_identity(value: PrincipalInput) -> tuple[str, str, str]:
    to_dict = getattr(value, "to_dict", None)
    payload = to_dict() if callable(to_dict) else value
    if not isinstance(payload, Mapping):
        raise ValueError("approval actor must be a complete Principal")
    required = {"tenant_id", "subject_id", "subject_kind", "attributes"}
    if set(payload) != required:
        raise ValueError("approval actor must be a complete Principal")
    tenant_id, subject_id, subject_kind = (payload.get(key) for key in ("tenant_id", "subject_id", "subject_kind"))
    if any(type(item) is not str or not item for item in (tenant_id, subject_id, subject_kind)):
        raise ValueError("approval Principal identity fields must be non-empty strings")
    tenant_id = cast(str, tenant_id)
    subject_id = cast(str, subject_id)
    subject_kind = cast(str, subject_kind)
    if subject_kind not in {"user", "service", "agent"}:
        raise ValueError("approval Principal subject_kind is invalid")
    if not isinstance(payload["attributes"], Mapping) and not hasattr(payload["attributes"], "to_dict"):
        raise ValueError("approval Principal must include attributes")
    return tenant_id, subject_id, subject_kind


@dataclass(frozen=True, slots=True)
class ApprovalBinding:
    """S1 approval identity retained by a W6b session grant.

    The request digest is always required.  The policy fields remain nullable
    for non-policy-managed approvals, matching the existing S1 slots.
    """

    request_digest: str
    policy_digest: str | None = None
    rule_id: str | None = None
    expires_ms: int | None = None
    tenant_id: str | None = None
    session_id: str | None = None
    scope_digest: str | None = None

    def __post_init__(self) -> None:
        if type(self.request_digest) is not str or not self.request_digest:
            raise ValueError("request_digest must be a non-empty string")
        if self.policy_digest is not None and (type(self.policy_digest) is not str or not self.policy_digest):
            raise ValueError("policy_digest must be a non-empty string or None")
        if self.rule_id is not None and (type(self.rule_id) is not str or not self.rule_id):
            raise ValueError("rule_id must be a non-empty string or None")
        if self.expires_ms is not None and (type(self.expires_ms) is not int or self.expires_ms < 0):
            raise ValueError("expires_ms must be a non-negative integer or None")
        for field_name in ("tenant_id", "session_id", "scope_digest"):
            value = getattr(self, field_name)
            if value is not None and (type(value) is not str or not value):
                raise ValueError(f"{field_name} must be a non-empty string or None")

    def matches(self, other: ApprovalBinding) -> bool:
        return self == other


@dataclass(frozen=True, slots=True)
class ApprovalVote:
    """One authenticated approver's decision over an exact binding."""

    actor: str | PrincipalInput
    binding: ApprovalBinding
    decision: ApprovalAction = "allow_session"
    received_ms: int | None = None
    principal: PrincipalInput | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.actor, str):
            actor_principal = self.actor
            identity = _principal_identity(actor_principal)
            if self.principal is not None and _principal_identity(self.principal) != identity:
                raise ValueError("approval actor does not match the Principal subject")
            object.__setattr__(self, "actor", identity[1])
            object.__setattr__(self, "principal", actor_principal)
        if type(self.actor) is not str or not self.actor:
            raise ValueError("actor must be a non-empty string")
        if self.decision not in {"allow_session", "deny", "timeout"}:
            raise ValueError(f"unsupported session approval decision: {self.decision}")
        if self.received_ms is not None and (type(self.received_ms) is not int or self.received_ms < 0):
            raise ValueError("received_ms must be a non-negative integer or None")
        if self.principal is not None:
            tenant_id, subject_id, _ = _principal_identity(self.principal)
            if self.binding.tenant_id is not None and tenant_id != self.binding.tenant_id:
                raise ValueError("approval actor tenant does not match the request tenant")
            if subject_id != self.actor:
                raise ValueError("approval actor does not match the Principal subject_id")


@dataclass(frozen=True, slots=True)
class ApprovalGrant:
    """A quorum-backed, request-scoped session authorization."""

    binding: ApprovalBinding
    approvers: tuple[str, ...]
    granted_ms: int | None = None
    principals: tuple[PrincipalInput, ...] = ()

    @property
    def actor(self) -> str:
        """Return the first approver for S1-shaped consumers."""

        return self.approvers[0]

    def valid_for(
        self,
        binding: ApprovalBinding,
        *,
        now_ms: int | None = None,
        policy_digest: str | None = None,
    ) -> bool:
        if not self.binding.matches(binding):
            return False
        if policy_digest is not None and policy_digest != self.binding.policy_digest:
            return False
        return binding.expires_ms is None or now_ms is None or now_ms < binding.expires_ms


class ScopedApprovalSession:
    """Collect quorum approvals for one exact request/policy binding.

    This pure state machine is deliberately independent of the S1 reducer. A
    caller persists votes and the resulting grant in its Contract 45 slots
    when those slots are adopted.
    """

    def __init__(
        self,
        binding: ApprovalBinding,
        *,
        requester_actor: str | PrincipalInput | None = None,
        approvers: Collection[str] | None = None,
        quorum: int = 1,
        reject_self_approval: bool = True,
        require_principal: bool = False,
    ) -> None:
        if type(quorum) is not int or quorum < 1:
            raise ValueError("quorum must be a positive integer")
        allowed = frozenset(approvers or ())
        if any(type(actor) is not str or not actor for actor in allowed):
            raise ValueError("approvers must contain non-empty actor names")
        if allowed and quorum > len(allowed):
            raise ValueError("quorum cannot exceed the number of approvers")
        if requester_actor is not None and not isinstance(requester_actor, str):
            requester_tenant, requester_id, _ = _principal_identity(requester_actor)
            if binding.tenant_id is not None and requester_tenant != binding.tenant_id:
                raise ValueError("requester actor tenant does not match the request tenant")
            requester_actor = requester_id
        if requester_actor is not None and (type(requester_actor) is not str or not requester_actor):
            raise ValueError("requester_actor must be a non-empty string or Principal")
        self.binding = binding
        self.requester_actor = requester_actor
        self.approvers = allowed
        self.quorum = quorum
        self.reject_self_approval = reject_self_approval
        self.require_principal = require_principal
        self._votes: dict[str, ApprovalVote] = {}

    @property
    def votes(self) -> tuple[ApprovalVote, ...]:
        return tuple(self._votes.values())

    @property
    def approved_actors(self) -> frozenset[str]:
        return frozenset(actor for actor, vote in self._votes.items() if vote.decision == "allow_session")

    @property
    def denied(self) -> bool:
        return any(vote.decision != "allow_session" for vote in self._votes.values())

    @property
    def granted(self) -> bool:
        return not self.denied and len(self.approved_actors) >= self.quorum

    def submit(self, vote: ApprovalVote) -> None:
        if not isinstance(vote, ApprovalVote):
            raise TypeError("vote must be an ApprovalVote")
        if not vote.binding.matches(self.binding):
            raise ApprovalError("approval binding does not match the pending request")
        if vote.actor in self._votes:
            raise ApprovalError("approver has already voted")
        if self.reject_self_approval and vote.actor == self.requester_actor:
            raise ApprovalError("requester cannot approve its own request")
        if self.approvers and vote.actor not in self.approvers:
            raise ApprovalError("actor is not an eligible approver")
        if self.require_principal and vote.principal is None:
            raise ApprovalError("a complete Principal is required for durable approval")
        if self.granted or self.denied:
            raise ApprovalError("approval session is already resolved")
        self._votes[cast(str, vote.actor)] = vote

    def approve(self, actor: str, *, received_ms: int | None = None) -> None:
        self.submit(ApprovalVote(actor, self.binding, received_ms=received_ms))

    def deny(self, actor: str, *, received_ms: int | None = None) -> None:
        self.submit(ApprovalVote(actor, self.binding, decision="deny", received_ms=received_ms))

    def grant(self, *, granted_ms: int | None = None, policy_digest: str | None = None) -> ApprovalGrant | None:
        if policy_digest is not None and policy_digest != self.binding.policy_digest:
            return None
        if self.binding.expires_ms is not None and granted_ms is not None and granted_ms >= self.binding.expires_ms:
            return None
        if not self.granted:
            return None
        actors = tuple(sorted(self.approved_actors))
        principals = tuple(
            cast(PrincipalInput, self._votes[actor].principal) for actor in actors if self._votes[actor].principal is not None
        )
        return ApprovalGrant(self.binding, actors, granted_ms, principals)


class SessionApprovalRegistry:
    """In-memory grant index for callers that do not yet have Contract 45 slots."""

    def __init__(self) -> None:
        self._grants: dict[str, ApprovalGrant] = {}

    def add(self, grant: ApprovalGrant) -> None:
        self._grants[grant.binding.request_digest] = grant

    def revoke_policy(self, policy_digest: str) -> None:
        for request_digest, grant in list(self._grants.items()):
            if grant.binding.policy_digest != policy_digest:
                del self._grants[request_digest]

    invalidate_policy = revoke_policy

    def grant_for(
        self,
        binding: ApprovalBinding,
        *,
        now_ms: int | None = None,
        policy_digest: str | None = None,
    ) -> ApprovalGrant | None:
        grant = self._grants.get(binding.request_digest)
        if grant is None or not grant.valid_for(binding, now_ms=now_ms, policy_digest=policy_digest):
            if grant is not None:
                self._grants.pop(binding.request_digest, None)
            return None
        return grant


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    action: Literal["allow", "deny", "allow_session", "timeout"]
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def allow(cls) -> ApprovalDecision:
        return cls(action="allow")

    @classmethod
    def allow_session(cls) -> ApprovalDecision:
        return cls(action="allow_session")

    @classmethod
    def deny(cls, reason: str = "") -> ApprovalDecision:
        return cls(action="deny", reason=reason)

    @classmethod
    def timeout(cls, reason: str = "") -> ApprovalDecision:
        return cls(action="timeout", reason=reason)

    @classmethod
    def from_input(cls, decision: ApprovalDecision | str) -> ApprovalDecision:
        if isinstance(decision, ApprovalDecision):
            return decision
        normalized = decision.strip().lower()
        if normalized in {"allow", "approve", "approved"}:
            return cls.allow()
        if normalized in {"deny", "reject", "rejected"}:
            return cls.deny()
        if normalized == "allow_session":
            return cls(action="allow_session")
        if normalized == "timeout":
            return cls.timeout()
        raise ValueError(f"Unknown approval decision: {decision}")


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    request_id: str
    tool_name: str
    tool_call_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    run_id: str = ""
    trace_id: str = ""
    agent_name: str = ""
    cycle_index: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    request_digest: str | None = None
    policy_digest: str | None = None
    rule_id: str | None = None
    expires_ms: int | None = None
    tenant_id: str | None = None
    session_id: str | None = None
    scope_digest: str | None = None

    @classmethod
    def create(
        cls,
        *,
        tool_name: str,
        tool_call_id: str,
        arguments: dict[str, Any],
        run_id: str,
        trace_id: str,
        agent_name: str,
        cycle_index: int | None,
        metadata: dict[str, Any] | None = None,
        request_digest: str | None = None,
        policy_digest: str | None = None,
        rule_id: str | None = None,
        expires_ms: int | None = None,
        tenant_id: str | None = None,
        session_id: str | None = None,
        scope_digest: str | None = None,
    ) -> ApprovalRequest:
        return cls(
            request_id=f"approval_{uuid.uuid4().hex}",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
            arguments=deepcopy(arguments),
            run_id=run_id,
            trace_id=trace_id,
            agent_name=agent_name,
            cycle_index=cycle_index,
            metadata=deepcopy(metadata or {}),
            request_digest=request_digest,
            policy_digest=policy_digest,
            rule_id=rule_id,
            expires_ms=expires_ms,
            tenant_id=tenant_id,
            session_id=session_id,
            scope_digest=scope_digest,
        )

    @property
    def binding(self) -> ApprovalBinding:
        if self.request_digest is None:
            raise ApprovalError("approval request has no request_digest binding")
        return ApprovalBinding(
            self.request_digest,
            self.policy_digest,
            self.rule_id,
            self.expires_ms,
            self.tenant_id,
            self.session_id,
            self.scope_digest,
        )


class ApprovalProvider(Protocol):
    def should_request(self, request: ApprovalRequest) -> bool:
        raise NotImplementedError

    def decide(self, request: ApprovalRequest) -> ApprovalDecision | None:
        raise NotImplementedError


class ApprovalBroker:
    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: dict[str, ApprovalRequest] = {}
        self._decisions: dict[str, ApprovalDecision] = {}
        self._session_allowed_tools: set[str] = set()
        self._cancel_decision: ApprovalDecision | None = None

    def is_session_allowed(self, tool_name: str) -> bool:
        with self._condition:
            return tool_name in self._session_allowed_tools

    def session_allowed_tools(self) -> frozenset[str]:
        with self._condition:
            return frozenset(self._session_allowed_tools)

    def pending_request(self, request_id: str) -> ApprovalRequest | None:
        with self._condition:
            return self._pending.get(request_id)

    def register(self, request: ApprovalRequest) -> None:
        with self._condition:
            if self._cancel_decision is not None:
                self._decisions[request.request_id] = self._cancel_decision
                self._condition.notify_all()
                return
            self._pending[request.request_id] = request

    def resolve(self, request_id: str, decision: ApprovalDecision | str) -> bool:
        with self._condition:
            request = self._pending.get(request_id)
            if request is None:
                return False
            normalized = ApprovalDecision.from_input(decision)
            self._pending.pop(request_id, None)
            if normalized.action == "allow_session":
                self._session_allowed_tools.add(request.tool_name)
            self._decisions[request_id] = normalized
            self._condition.notify_all()
            return True

    def discard(self, request_id: str) -> bool:
        with self._condition:
            removed = self._pending.pop(request_id, None) is not None
            self._decisions.pop(request_id, None)
            if removed:
                self._condition.notify_all()
            return removed

    def cancel_pending(self, reason: str = "Run was cancelled.") -> int:
        decision = ApprovalDecision.deny(reason)
        with self._condition:
            self._cancel_decision = decision
            request_ids = list(self._pending)
            for request_id in request_ids:
                self._pending.pop(request_id, None)
                self._decisions[request_id] = decision
            if request_ids:
                self._condition.notify_all()
            return len(request_ids)

    def reset_cancelled(self) -> None:
        with self._condition:
            self._cancel_decision = None

    def wait(self, request_id: str, timeout: float | None) -> ApprovalDecision:
        with self._condition:
            resolved = self._condition.wait_for(lambda: request_id in self._decisions, timeout=timeout)
            if not resolved:
                self._pending.pop(request_id, None)
                return ApprovalDecision.timeout("Approval request timed out.")
            decision = self._decisions.pop(request_id)
            self._pending.pop(request_id, None)
            return decision


def bind_request_cancellation(
    broker: ApprovalBroker,
    request_id: str,
    cancellation_token: CancellationToken | None,
) -> None:
    if cancellation_token is None:
        return

    def cancel_request() -> None:
        broker.resolve(
            request_id,
            ApprovalDecision.deny(cancellation_token.reason or "Operation was cancelled"),
        )

    cancellation_token.on_cancel(cancel_request)
