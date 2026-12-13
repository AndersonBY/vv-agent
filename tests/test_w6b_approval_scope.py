from __future__ import annotations

import pytest

from vv_agent.approval import (
    ApprovalBinding,
    ApprovalError,
    ApprovalGrant,
    ApprovalVote,
    ScopedApprovalSession,
    SessionApprovalRegistry,
)


def _binding(*, policy_digest: str = "policy-1", expires_ms: int | None = 100) -> ApprovalBinding:
    return ApprovalBinding("request-1", policy_digest, "rule-1", expires_ms)


def test_scoped_session_requires_distinct_approvers_for_quorum() -> None:
    session = ScopedApprovalSession(_binding(), requester_actor="requester", approvers={"alice", "bob"}, quorum=2)

    session.approve("alice", received_ms=10)
    assert session.granted is False
    with pytest.raises(ApprovalError, match="already voted"):
        session.approve("alice", received_ms=11)
    with pytest.raises(ApprovalError, match="cannot approve"):
        session.approve("requester")

    session.approve("bob", received_ms=12)
    grant = session.grant(granted_ms=13)
    assert grant is not None
    assert grant.approvers == ("alice", "bob")
    assert grant.valid_for(_binding(), now_ms=99, policy_digest="policy-1")


def test_scoped_session_rejects_mismatched_binding_and_unknown_actor() -> None:
    session = ScopedApprovalSession(_binding(), approvers={"alice"})
    with pytest.raises(ApprovalError, match="binding"):
        session.submit(ApprovalVote("alice", _binding(policy_digest="policy-2")))
    with pytest.raises(ApprovalError, match="eligible"):
        session.approve("bob")


def test_expiry_and_policy_change_fail_closed() -> None:
    session = ScopedApprovalSession(_binding(expires_ms=10))
    session.approve("alice")
    assert session.grant(granted_ms=10) is None

    live = ScopedApprovalSession(_binding(expires_ms=100))
    live.approve("alice")
    grant = live.grant(granted_ms=20)
    assert grant is not None
    registry = SessionApprovalRegistry()
    registry.add(grant)
    assert registry.grant_for(_binding(), now_ms=50, policy_digest="policy-1") == grant
    changed = _binding(policy_digest="policy-2")
    assert registry.grant_for(changed, now_ms=50, policy_digest="policy-2") is None
    assert registry.grant_for(_binding(), now_ms=50, policy_digest="policy-1") is None


def test_registry_revoke_policy_removes_only_matching_grants() -> None:
    registry = SessionApprovalRegistry()
    first = ApprovalGrant(_binding(policy_digest="policy-1"), ("alice",))
    second = ApprovalGrant(ApprovalBinding("request-2", "policy-2", "rule-2", 100), ("bob",))
    registry.add(first)
    registry.add(second)

    registry.revoke_policy("policy-1")

    assert registry.grant_for(_binding(), now_ms=50, policy_digest="policy-1") is None
    assert registry.grant_for(second.binding, now_ms=50, policy_digest="policy-2") == second


def test_deny_prevents_a_session_grant() -> None:
    session = ScopedApprovalSession(_binding(), quorum=2)
    session.approve("alice")
    session.deny("bob")
    assert session.denied is True
    assert session.grant(granted_ms=1) is None


def test_durable_scope_requires_a_complete_same_tenant_principal() -> None:
    binding = ApprovalBinding("request-1", "policy-1", "rule-1", 100, "tenant-a", "session-a", "scope-1")
    requester = {
        "tenant_id": "tenant-a",
        "subject_id": "requester",
        "subject_kind": "user",
        "attributes": {},
    }
    session = ScopedApprovalSession(binding, requester_actor=requester, approvers={"alice"}, require_principal=True)
    with pytest.raises(ApprovalError, match="complete Principal"):
        session.approve("alice")

    with pytest.raises(ValueError, match="tenant"):
        session.submit(
            ApprovalVote(
                "alice",
                binding,
                principal={
                    "tenant_id": "tenant-b",
                    "subject_id": "alice",
                    "subject_kind": "user",
                    "attributes": {},
                },
            )
        )

    session.submit(
        ApprovalVote(
            {
                "tenant_id": "tenant-a",
                "subject_id": "alice",
                "subject_kind": "user",
                "attributes": {"role": "approver"},
            },
            binding,
        )
    )
    grant = session.grant(granted_ms=10)
    assert grant is not None and grant.binding.scope_digest == "scope-1"
    assert grant.principals[0]["tenant_id"] == "tenant-a"
