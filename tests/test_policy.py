from types import SimpleNamespace
from typing import Any, cast

import pytest

from vv_agent.policy import (
    PolicyAdmission,
    PolicyDocument,
    evaluate_policy,
    explain_operation_policy,
    normalize_policy_document,
    policy_document_digest,
)
from vv_agent.run_config import ToolPolicy
from vv_agent.session.runtime import Runtime
from vv_agent.tools import ToolSideEffect


def _record(
    kind: str,
    *,
    session_id: str = "session-1",
    turn_id: str | None = None,
    operation_id: str | None = None,
    attempt: int | None = None,
    payload: dict[str, object] | None = None,
):
    from vv_agent.kernel._records import Record

    return Record(
        f"{kind}:{session_id}:{operation_id or ''}:{attempt or ''}",
        kind,
        session_id,
        turn_id,
        operation_id,
        attempt,
        payload or {},
    )


def _principal(subject_id: str, tenant_id: str = "tenant-a") -> dict[str, object]:
    return {
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "subject_kind": "user",
        "attributes": {"role": "security"},
    }


def _contract45_records(*, disposition: str = "applied", approved_ms: int = 50, tenant_id: str = "tenant-a"):
    operation_id = "session-1/turn-1/tool/1"
    request_digest = "a" * 64
    policy_digest = "b" * 64
    scope = {
        "session_id": "session-1",
        "turn_id": "turn-1",
        "operation_id": operation_id,
        "attempt": 1,
        "request_digest": request_digest,
        "tool": "read_file",
        "arguments_digest": "c" * 64,
        "policy_digest": policy_digest,
        "rule_id": "security",
        "expires_ms": 100,
    }
    session = _record("session_created", payload={"principal": _principal("requester", tenant_id)})
    completed = _record(
        "op_completed",
        turn_id="turn-1",
        operation_id=operation_id,
        attempt=1,
        payload={
            "request_digest": request_digest,
            "policy_decision": {"policy_digest": policy_digest, "rule_id": "security", "effect": "require_approval"},
        },
    )

    def vote(subject_id: str):
        return _record(
            "input_applied",
            payload={
                "disposition": disposition,
                "input": {
                    "kind": "approval_vote",
                    "actor": _principal(subject_id, tenant_id),
                    "payload": {
                        "operation_id": operation_id,
                        "attempt": 1,
                        "request_id": "request-1",
                        "request_digest": request_digest,
                        "decision": "allow_session",
                        "scope": scope,
                        "policy_digest": policy_digest,
                        "rule_id": "security",
                        "expires_ms": 100,
                        "quorum": 2,
                        "approved_ms": approved_ms,
                    },
                },
            },
        )

    return operation_id, session, completed, vote("alice"), vote("bob")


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


def test_level6_strict_policy_denies_missing_tool_metadata() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "metadata-required",
            "default": "allow",
            "rules": [],
        }
    )
    config = SimpleNamespace(
        policy_document=document,
        strict_policy=True,
        policy_decision_point=None,
        tool_policy=None,
    )
    result = Runtime.evaluate_tool_policy(
        cast(Any, SimpleNamespace(config=config)),
        {"name": "undeclared"},
        None,
    )
    assert result == {
        "policy_digest": document.digest,
        "rule_id": "tool_metadata_required",
        "effect": "deny",
    }


def test_external_policy_decision_failure_denies_without_raising() -> None:
    document = PolicyDocument.from_dict(
        {
            "version": "external-failure",
            "default": "allow",
            "rules": [],
        }
    )

    class FailingDecisionPoint:
        def decide(self, _policy, _facts):
            raise RuntimeError("policy service unavailable")

    result = evaluate_policy(document, {}, decision_point=cast(Any, FailingDecisionPoint()))
    assert result == {
        "policy_digest": document.digest,
        "rule_id": "policy_decision_unavailable",
        "effect": "deny",
    }


def test_recovery_policy_principal_hydrates_creation_attributes() -> None:
    from vv_agent.session._recovery_phase import _session_policy_principal

    attributes_ref = {"content_id": "content/principal", "mac": "a" * 64, "size": 2, "key_id": "key/test"}
    created = SimpleNamespace(
        record=SimpleNamespace(
            _payload={
                "principal": {
                    "tenant_id": "tenant-a",
                    "subject_id": "requester",
                    "subject_kind": "user",
                    "attributes": attributes_ref,
                }
            }
        )
    )
    driver = SimpleNamespace(
        state=SimpleNamespace(principal_tenant_id="tenant-a", principal_subject_id="requester"),
        records=(created,),
        read_content_json=lambda owner, slot, ref: {"role": "security"},
    )
    assert _session_policy_principal(cast(Any, driver)) == {
        "tenant_id": "tenant-a",
        "subject_id": "requester",
        "subject_kind": "user",
        "attributes": {"role": "security"},
    }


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
            "payload": {"policy_decision": {"policy_digest": "a" * 64, "rule_id": "r2", "effect": "require_approval"}},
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


def test_operation_explanation_accepts_record_wrappers_and_selects_explicit_attempt() -> None:
    from vv_agent.kernel._store import StoredRecord

    operation_id, session, completed, alice, bob = _contract45_records()
    other = _record(
        "op_completed",
        turn_id="turn-2",
        operation_id="session-1/turn-2/tool/1",
        attempt=1,
        payload={
            "request_digest": "d" * 64,
            "policy_decision": {"policy_digest": "e" * 64, "rule_id": "other", "effect": "deny"},
        },
    )
    rows = tuple(
        StoredRecord(record, seq, f"commit-{seq}", 1, seq)
        for seq, record in enumerate((session, completed, other, alice, bob), 1)
    )
    text = explain_operation_policy(rows, operation_id=operation_id, attempt=1)
    assert "Approved by alice at 50, bob at 50." in text
    assert "Session principal requester (user) belongs to tenant tenant-a." in text
    assert "other" not in text
    assert "Approved by alice" in explain_operation_policy(rows[1], session_log=rows)


def test_operation_explanation_rejects_unapplied_or_invalid_contract45_votes() -> None:
    from vv_agent.kernel._store import StoredRecord

    operation_id, session, completed, alice, bob = _contract45_records(disposition="rejected")
    rows = tuple(
        StoredRecord(record, seq, f"commit-{seq}", 1, seq) for seq, record in enumerate((session, completed, alice, bob), 1)
    )
    assert "Approved by" not in explain_operation_policy(rows, operation_id=operation_id, attempt=1)

    operation_id, session, completed, alice, bob = _contract45_records()
    del alice.payload["input"]["payload"]["scope"]["turn_id"]
    rows = tuple(
        StoredRecord(record, seq, f"commit-{seq}", 1, seq) for seq, record in enumerate((session, completed, alice, bob), 1)
    )
    assert "Approved by" not in explain_operation_policy(rows, operation_id=operation_id, attempt=1)

    operation_id, session, completed, alice, bob = _contract45_records(approved_ms=100)
    rows = tuple(
        StoredRecord(record, seq, f"commit-{seq}", 1, seq) for seq, record in enumerate((session, completed, alice, bob), 1)
    )
    assert "Approved by" not in explain_operation_policy(rows, operation_id=operation_id, attempt=1)

    operation_id, session, completed, alice, bob = _contract45_records()
    alice.payload["input"]["actor"]["tenant_id"] = "tenant-b"
    rows = tuple(
        StoredRecord(record, seq, f"commit-{seq}", 1, seq) for seq, record in enumerate((session, completed, alice, bob), 1)
    )
    assert "Approved by" not in explain_operation_policy(rows, operation_id=operation_id, attempt=1)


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
    runtime.config = SimpleNamespace(
        policy_document=document,
        policy_decision_point=point,
        policy_admission=PolicyAdmission(document, point),
        tool_policy=None,
    )
    decision = runtime.evaluate_tool_policy({"name": "read", "arguments": {}}, {})
    assert decision == {"policy_digest": document.digest, "rule_id": "allow-read", "effect": "allow"}
    retained = dict(decision)
    assert retained == decision
    assert point.calls == 1


def test_tool_plan_reuses_retained_policy_without_a_second_decision_point_request() -> None:
    from types import SimpleNamespace

    from vv_agent.kernel._driver_planning import EvaluateToolPolicy, ProviderAvailable, plan

    policy = PolicyDocument.from_dict(
        {
            "version": "planning-replay",
            "default": "deny",
            "rules": [{"id": "read", "effect": "allow", "match": {"tool": "read"}}],
        }
    )
    admission = PolicyAdmission(policy)
    start = SimpleNamespace(_payload={"environment": None})
    state = SimpleNamespace(
        active_turn_id="turn-1",
        strict_policy=False,
        policy_feature_level=6,
        turns={"turn-1": SimpleNamespace(start=start)},
        operations={},
    )
    view = SimpleNamespace(
        state=state,
        sid="session-1",
        records=(SimpleNamespace(seq=0),),
        policy_enabled=True,
        runtime=SimpleNamespace(config=SimpleNamespace(policy_admission=admission)),
    )
    request = {"id": "call-1", "name": "read", "arguments": {"path": "/tmp/x"}}
    first = plan(cast(Any, view), "tool-1", request, "tool", capability={"side_effect": "read"})
    assert isinstance(next(first), ProviderAvailable)
    policy_request = first.send(True)
    assert isinstance(policy_request, EvaluateToolPolicy)
    decision = {"policy_digest": policy.digest, "rule_id": "read", "effect": "allow"}
    try:
        first.send(decision)
    except StopIteration as done:
        record = done.value
    else:
        raise AssertionError("planning did not complete")
    state.operations["tool-1"] = SimpleNamespace(
        attempts={1: SimpleNamespace(plan=record)},
    )
    replay = plan(cast(Any, view), "tool-1", request, "tool", capability={"side_effect": "read"}, number=2)
    assert isinstance(next(replay), ProviderAvailable)
    try:
        replay.send(True)
    except StopIteration as done:
        assert done.value._payload["policy_decision"] == decision
    else:
        raise AssertionError("replay unexpectedly requested a policy evaluation")


def test_tool_plan_rejects_level6_replay_without_an_admitted_policy() -> None:
    from vv_agent.kernel._driver_planning import ProviderAvailable, plan

    start = SimpleNamespace(_payload={"environment": None})
    state = SimpleNamespace(
        active_turn_id="turn-1",
        strict_policy=False,
        policy_feature_level=6,
        turns={"turn-1": SimpleNamespace(start=start)},
        operations={
            "tool-1": SimpleNamespace(
                attempts={1: SimpleNamespace(plan=SimpleNamespace(_payload={"policy_decision": {"effect": "allow"}}))}
            )
        },
    )
    view = SimpleNamespace(
        state=state,
        sid="session-1",
        records=(SimpleNamespace(seq=0),),
        policy_enabled=True,
        runtime=SimpleNamespace(config=SimpleNamespace(policy_admission=None, policy_document=None)),
    )
    generator = plan(
        cast(Any, view),
        "tool-1",
        {"id": "call-1", "name": "read", "arguments": {}},
        "tool",
        capability={"side_effect": "read"},
    )
    assert isinstance(next(generator), ProviderAvailable)
    with pytest.raises(ValueError, match="admitted policy"):
        generator.send(True)
