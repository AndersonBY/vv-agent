from __future__ import annotations

import pytest

from vv_agent.approval import ApprovalBinding, ApprovalError, ApprovalVote
from vv_agent.approval_durable import CONTRACT45_APPROVAL_VOTE_SCHEMA, DurableApprovalLedger, DurableApprovalVote


def _principal(tenant: str, subject: str) -> dict[str, object]:
    return {
        "tenant_id": tenant,
        "subject_id": subject,
        "subject_kind": "user",
        "attributes": {"role": "security"},
    }


def _vote(binding: ApprovalBinding, actor: str, *, tenant: str = "tenant-a") -> DurableApprovalVote:
    scope = {
        "session_id": "session-a",
        "turn_id": "turn-a",
        "operation_id": "op-1",
        "attempt": 1,
        "request_digest": binding.request_digest,
        "tool": "approved",
        "arguments_digest": "c" * 64,
        "policy_digest": binding.policy_digest,
        "rule_id": binding.rule_id,
        "expires_ms": binding.expires_ms,
    }
    return DurableApprovalVote(
        "op-1",
        1,
        "request-1",
        binding.request_digest,
        ApprovalVote(actor, binding, principal=_principal(tenant, actor), received_ms=10),
        2,
        scope,
    )


def test_contract45_vote_replay_grants_once_after_quorum() -> None:
    binding = ApprovalBinding("request-digest", "policy-1", "rule-1", 100, "tenant-a", "session-a", "scope-1")
    ledger = DurableApprovalLedger(
        binding,
        requester_actor=_principal("tenant-a", "requester"),
        approvers={"alice", "bob"},
        quorum=2,
    )

    assert ledger.apply(_vote(binding, "alice")) is None
    grant = ledger.apply(_vote(binding, "bob"))
    assert grant is not None
    assert grant.approvers == ("alice", "bob")
    with pytest.raises(ApprovalError, match="already granted"):
        ledger.apply(_vote(binding, "carol"))

    replayed = DurableApprovalLedger.replay(
        binding,
        [_vote(binding, "alice"), _vote(binding, "bob")],
        requester_actor=_principal("tenant-a", "requester"),
        approvers={"alice", "bob"},
        quorum=2,
    )
    assert replayed.grant == grant


def test_contract45_vote_rejects_tenant_and_duplicate_actor() -> None:
    binding = ApprovalBinding("request-digest", "policy-1", "rule-1", 100, "tenant-a", "session-a", "scope-1")
    ledger = DurableApprovalLedger(binding, approvers={"alice", "bob"}, quorum=2)
    with pytest.raises(ValueError, match="tenant"):
        ledger.apply(_vote(binding, "alice", tenant="tenant-b"))
    ledger.apply(_vote(binding, "alice"))
    with pytest.raises(ApprovalError, match="already voted"):
        ledger.apply(_vote(binding, "alice"))

    mismatched = DurableApprovalVote(
        "other-op",
        1,
        "request-1",
        binding.request_digest,
        ApprovalVote("bob", binding, principal=_principal("tenant-a", "bob"), received_ms=11),
        2,
        dict(_vote(binding, "bob").scope) | {"operation_id": "other-op"},
    )
    with pytest.raises(ApprovalError, match="operation or request"):
        ledger.apply(mismatched)


def test_contract45_payload_shape_is_closed_and_binding_fields_are_retained() -> None:
    binding = ApprovalBinding("request-digest", "policy-1", "rule-1", 100, "tenant-a", "session-a", "scope-1")
    item = _vote(binding, "alice")
    payload = item.to_payload()
    assert set(payload) == set(CONTRACT45_APPROVAL_VOTE_SCHEMA["properties"])
    assert payload["scope"]["operation_id"] == "op-1"
    assert payload["policy_digest"] == "policy-1"
