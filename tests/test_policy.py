from vv_agent.policy import (
    PolicyDocument,
    evaluate_policy,
    explain_operation_policy,
    normalize_policy_document,
    policy_document_digest,
)
from vv_agent.run_config import ToolPolicy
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
