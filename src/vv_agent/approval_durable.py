"""Contract 45 approval-vote shape and deterministic replay boundary.

The active S1 wire contract has one ``approval_answer`` input.  Contract 45
also defines this isolated vote payload in the shared session schema.  This
module provides the durable vote shape and replay helpers used by hosts.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from vv_agent.approval import ApprovalBinding, ApprovalError, ApprovalGrant, ApprovalVote, PrincipalInput, ScopedApprovalSession

CONTRACT45_APPROVAL_VOTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "operation_id": {"type": "string", "minLength": 1},
        "attempt": {"type": "integer", "minimum": 1},
        "request_id": {"type": "string", "minLength": 1},
        "request_digest": {"type": "string", "minLength": 1},
        "decision": {"enum": ["allow_session", "deny", "timeout"]},
        "scope": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "session_id": {"type": "string", "minLength": 1},
                "turn_id": {"type": "string", "minLength": 1},
                "operation_id": {"type": "string", "minLength": 1},
                "attempt": {"type": "integer", "minimum": 1},
                "request_digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "tool": {"type": "string", "minLength": 1},
                "arguments_digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "policy_digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                "rule_id": {"type": "string", "minLength": 1},
                "expires_ms": {"type": "integer", "minimum": 0},
            },
            "required": [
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
            ],
        },
        "policy_digest": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
        "rule_id": {"type": "string", "minLength": 1},
        "expires_ms": {"type": "integer", "minimum": 0},
        "quorum": {"type": "integer", "minimum": 1},
        "approved_ms": {"type": "integer", "minimum": 0},
    },
    "required": [
        "operation_id",
        "attempt",
        "request_id",
        "request_digest",
        "decision",
        "scope",
        "policy_digest",
        "rule_id",
        "expires_ms",
        "quorum",
        "approved_ms",
    ],
}


def _text(value: Any, field: str) -> str:
    if type(value) is not str or not value:
        raise ValueError(f"{field} must be non-empty text")
    return value


@dataclass(frozen=True, slots=True)
class DurableApprovalVote:
    operation_id: str
    attempt: int
    request_id: str
    request_digest: str
    vote: ApprovalVote
    quorum: int
    scope: Mapping[str, Any]

    def __post_init__(self) -> None:
        _text(self.operation_id, "operation_id")
        if type(self.attempt) is not int or self.attempt < 1:
            raise ValueError("attempt must be a positive integer")
        _text(self.request_id, "request_id")
        _text(self.request_digest, "request_digest")
        if type(self.quorum) is not int or self.quorum < 1:
            raise ValueError("quorum must be a positive integer")
        if self.vote.binding.request_digest != self.request_digest:
            raise ApprovalError("vote request identity does not match its binding")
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
        if set(self.scope) != required:
            raise ValueError("approval scope must match the Contract 45 closed shape")
        if self.scope["operation_id"] != self.operation_id or self.scope["attempt"] != self.attempt:
            raise ApprovalError("vote scope does not match operation identity")
        if self.scope["request_digest"] != self.request_digest:
            raise ApprovalError("vote scope does not match request identity")
        binding = self.vote.binding
        if self.scope["policy_digest"] != binding.policy_digest or self.scope["rule_id"] != binding.rule_id:
            raise ApprovalError("vote scope does not match policy binding")
        if self.scope["expires_ms"] != binding.expires_ms:
            raise ApprovalError("vote scope does not match expiry")

    @property
    def actor(self) -> str:
        return cast(str, self.vote.actor)

    def to_payload(self) -> dict[str, Any]:
        binding = self.vote.binding
        return {
            "operation_id": self.operation_id,
            "attempt": self.attempt,
            "request_id": self.request_id,
            "request_digest": self.request_digest,
            "decision": self.vote.decision,
            "scope": dict(self.scope),
            "policy_digest": binding.policy_digest,
            "rule_id": binding.rule_id,
            "expires_ms": binding.expires_ms,
            "quorum": self.quorum,
            "approved_ms": self.vote.received_ms if self.vote.received_ms is not None else 0,
        }


class DurableApprovalLedger:
    """Replay Contract 45 votes and emit at most one quorum grant."""

    def __init__(
        self,
        binding: ApprovalBinding,
        *,
        requester_actor: str | PrincipalInput | None = None,
        approvers: Iterable[str] | None = None,
        quorum: int = 1,
        reject_self_approval: bool = True,
    ) -> None:
        self.session = ScopedApprovalSession(
            binding,
            requester_actor=requester_actor,
            approvers=tuple(approvers) if approvers is not None else None,
            quorum=quorum,
            reject_self_approval=reject_self_approval,
            require_principal=True,
        )
        self._grant: ApprovalGrant | None = None
        self._identity: tuple[str, int, str] | None = None

    @property
    def grant(self) -> ApprovalGrant | None:
        return self._grant

    def apply(self, item: DurableApprovalVote) -> ApprovalGrant | None:
        if self._grant is not None:
            raise ApprovalError("approval quorum already granted")
        if item.quorum != self.session.quorum:
            raise ApprovalError("vote quorum does not match the retained approval policy")
        identity = (item.operation_id, item.attempt, item.request_id)
        if self._identity is None:
            self._identity = identity
        elif self._identity != identity:
            raise ApprovalError("vote operation or request identity does not match the pending approval")
        self.session.submit(item.vote)
        self._grant = self.session.grant(granted_ms=item.vote.received_ms)
        return self._grant

    @classmethod
    def replay(
        cls,
        binding: ApprovalBinding,
        votes: Iterable[DurableApprovalVote],
        *,
        requester_actor: str | PrincipalInput | None = None,
        approvers: Iterable[str] | None = None,
        quorum: int = 1,
        reject_self_approval: bool = True,
    ) -> DurableApprovalLedger:
        ledger = cls(
            binding,
            requester_actor=requester_actor,
            approvers=tuple(approvers) if approvers is not None else None,
            quorum=quorum,
            reject_self_approval=reject_self_approval,
        )
        for vote in votes:
            ledger.apply(vote)
        return ledger


__all__ = ["CONTRACT45_APPROVAL_VOTE_SCHEMA", "DurableApprovalLedger", "DurableApprovalVote"]
