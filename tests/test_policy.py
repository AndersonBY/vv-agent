from types import SimpleNamespace

import pytest

from vv_agent.policy import (
    PolicyDocument,
    evaluate_policy,
    explain_operation_policy,
    normalize_policy_document,
    policy_document_digest,
)
from vv_agent.run_config import ToolPolicy
from vv_agent.session.runtime import Runtime
from vv_agent.tools import ToolSideEffect


def test_policy_document_normalizes_and_freezes_digest() -> None:
    source = {
        "version": "2026-11-01",
        "default": "deny",
        "rules": [
            {
                "id": "read",
                "effect": "allow",
                "match": {"side_effect": ["read", "none"]},
            }
        ],
    }
    document = normalize_policy_document(source)
    assert isinstance(document, PolicyDocument)
    assert document.to_dict()["rules"][0]["match"]["side_effect"] == ["none", "read"]
    assert document.digest == policy_document_digest(source)
    assert document.digest == policy_document_digest(document.to_dict())


def test_policy_matcher_handles_environment_context_and_principal() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "test",
            "default": "deny",
            "rules": [
                {
                    "id": "security",
                    "effect": "require_approval",
                    "match": {
                        "tool": "bash",
                        "environment_isolation": "none",
                        "context_contains": "untrusted",
                        "principal_attributes": {"role": "operator"},
                    },
                }
            ],
        }
    )
    facts = {
        "tool": "bash",
        "environment": {"isolation": "none"},
        "context": {"contains": ["untrusted"]},
        "principal": {"attributes": {"role": "operator", "team": "ops"}},
    }
    assert evaluate_policy(document, facts)["effect"] == "require_approval"


def test_policy_network_match_is_retained_validated_and_not_a_wildcard() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "network-match",
            "default": "deny",
            "rules": [{"id": "offline", "effect": "allow", "match": {"network": "none"}}],
        }
    )
    assert document.to_dict()["rules"][0]["match"]["network"] == "none"
    assert evaluate_policy(document, {"network": "none"})["effect"] == "allow"
    assert evaluate_policy(document, {"network": "open"})["effect"] == "deny"
    with pytest.raises(ValueError, match=r"match.network must be one of"):
        PolicyDocument.from_dict(
            {
                "version": "invalid-network-match",
                "default": "deny",
                "rules": [{"id": "bad", "effect": "allow", "match": {"network": "egress"}}],
            }
        )


def test_can_use_tool_only_tightens_allow() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "test",
            "default": "deny",
            "rules": [{"id": "allow-read", "effect": "allow", "match": {"tool": "read"}}],
        }
    )
    denied = evaluate_policy(document, {"tool": "read"}, can_use_tool=lambda *_: False)
    assert denied == {"policy_digest": document.digest, "rule_id": "can_use_tool", "effect": "deny"}
    unchanged = evaluate_policy(document, {"tool": "other"}, can_use_tool=lambda *_: True)
    assert unchanged["effect"] == "deny"


def test_tool_policy_conversion_keeps_deny_before_allow() -> None:
    policy = ToolPolicy(
        allowed_tools=["read"],
        disallowed_tools=["read"],
        denied_side_effects=[ToolSideEffect.NETWORK],
        approval="always",
    )
    document = policy.to_policy_document()
    assert evaluate_policy(document, {"tool": "read"})["effect"] == "deny"
    assert evaluate_policy(document, {"tool": "other"})["effect"] == "deny"
    assert evaluate_policy(document, {"tool": "read", "side_effect": "network"})["effect"] == "deny"


def test_operation_explanation_reads_decision_and_approval_from_ledger() -> None:
    text = explain_operation_policy(
        {
            "session_id": "session-1",
            "payload": {
                "policy_decision": {"policy_digest": "a" * 64, "rule_id": "r2", "effect": "require_approval"}
            },
        },
        approval={"actor": "security-user", "received_ms": 123},
    )
    assert "session-1" in text
    assert "r2" in text
    assert "security-user" in text
    assert "123" in text


def test_operation_explanation_does_not_require_content_bodies() -> None:
    text = explain_operation_policy({"session_id": "s"})
    assert text == "Session s has no recorded policy decision for this operation."


def test_operation_explanation_correlates_durable_votes_from_session_log() -> None:
    operation_id = "s/turn/initial/tool/1"
    operation = {
        "session_id": "s",
        "kind": "op_completed",
        "operation_id": operation_id,
        "payload": {
            "request_digest": "a" * 64,
            "policy_decision": {"policy_digest": "b" * 64, "rule_id": "security", "effect": "require_approval"},
        },
    }

    def vote(input_id: str, subject_id: str, approved_ms: int) -> dict[str, object]:
        return {
            "session_id": "s",
            "kind": "input_applied",
            "payload": {
                "target_operation_id": operation_id,
                "input": {
                    "kind": "approval_vote",
                    "actor": {"subject_id": subject_id},
                    "payload": {
                        "operation_id": operation_id,
                        "request_digest": "a" * 64,
                        "policy_digest": "b" * 64,
                        "rule_id": "security",
                        "decision": "allow_session",
                        "quorum": 2,
                        "approved_ms": approved_ms,
                    },
                },
            },
        }

    text = explain_operation_policy(
        operation,
        session_log=(vote("vote-a", "alice", 50), vote("vote-b", "bob", 60)),
    )
    assert text == (
        "Session s used policy " + "b" * 64 + " and matched rule security, resulting in require_approval. "
        "Approved by alice at 50, bob at 60."
    )


def test_operation_explanation_accepts_a_session_log_sequence() -> None:
    operation_id = "s/turn/initial/tool/1"
    completed = {
        "session_id": "s",
        "kind": "op_completed",
        "operation_id": operation_id,
        "payload": {
            "request_digest": "a" * 64,
            "policy_decision": {"policy_digest": "b" * 64, "rule_id": "security", "effect": "require_approval"},
        },
    }
    vote = {
        "session_id": "s",
        "kind": "approval_vote",
        "operation_id": operation_id,
        "payload": {
            "decision": "allow_session",
            "request_digest": "a" * 64,
            "policy_digest": "b" * 64,
            "rule_id": "security",
            "approved_ms": 0,
            "actor": {"subject_id": "alice"},
        },
    }
    assert "Approved by alice at 0." in explain_operation_policy((completed, vote))
    assert "Approved by alice at 0." in explain_operation_policy({"records": (completed, vote)})


def test_runtime_policy_decision_point_is_called_once_for_a_frozen_decision() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "test-runtime",
            "default": "deny",
            "rules": [{"id": "allow-read", "effect": "allow", "match": {"tool": "read"}}],
        }
    )

    class CountingPoint:
        calls = 0

        def decide(self, policy, facts):
            self.calls += 1
            return {"policy_digest": policy.digest, "rule_id": "allow-read", "effect": "allow"}

    point = CountingPoint()
    runtime = Runtime.__new__(Runtime)
    runtime.config = SimpleNamespace(policy_document=document, policy_decision_point=point, tool_policy=None)
    decision = runtime.evaluate_tool_policy({"name": "read", "arguments": {}}, {})
    assert decision == {"policy_digest": document.digest, "rule_id": "allow-read", "effect": "allow"}
    retained = dict(decision)
    assert retained == decision
    assert point.calls == 1


def test_tool_plan_reuses_retained_policy_without_a_second_decision_point_request() -> None:
    from types import SimpleNamespace

    from vv_agent.kernel._driver_planning import EvaluateToolPolicy, ProviderAvailable, plan

    start = SimpleNamespace(_payload={"environment": None})
    state = SimpleNamespace(
        active_turn_id="turn-1",
        strict_policy=False,
        turns={"turn-1": SimpleNamespace(start=start)},
        operations={},
    )
    view = SimpleNamespace(
        state=state,
        sid="session-1",
        records=(SimpleNamespace(seq=0),),
        policy_enabled=True,
    )
    request = {"id": "call-1", "name": "read", "arguments": {"path": "/tmp/x"}}
    first = plan(view, "tool-1", request, "tool", capability={"side_effect": "read"})
    assert isinstance(next(first), ProviderAvailable)
    policy_request = first.send(True)
    assert isinstance(policy_request, EvaluateToolPolicy)
    decision = {"policy_digest": "a" * 64, "rule_id": "read", "effect": "allow"}
    try:
        first.send(decision)
    except StopIteration as done:
        record = done.value
    else:
        raise AssertionError("planning did not complete")
    state.operations["tool-1"] = SimpleNamespace(
        attempts={1: SimpleNamespace(plan=record)},
    )
    replay = plan(view, "tool-1", request, "tool", capability={"side_effect": "read"}, number=2)
    assert isinstance(next(replay), ProviderAvailable)
    try:
        replay.send(True)
    except StopIteration as done:
        assert done.value._payload["policy_decision"] == decision
    else:
        raise AssertionError("replay unexpectedly requested a policy evaluation")
