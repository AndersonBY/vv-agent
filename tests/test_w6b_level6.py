from __future__ import annotations

from hashlib import sha256

from vv_agent.kernel._records import SessionSpec
from vv_agent.policy import PolicyAdmission, PolicyDocument
from vv_agent.session.records import InboxItem


def _ref(name: str) -> dict[str, object]:
    raw = name.encode()
    return {
        "content_id": f"content/{name}",
        "mac": sha256(raw).hexdigest(),
        "size": len(raw),
        "key_id": "key/test",
        "labels": {"source": [], "classification": "internal"},
    }


def _principal() -> dict[str, object]:
    return {
        "tenant_id": "default",
        "subject_id": "operator",
        "subject_kind": "user",
        "attributes": _ref("principal"),
    }


def _policy() -> PolicyDocument:
    return PolicyDocument.from_dict(
        {
            "schema_version": "vv-agent.policy.v1",
            "version": "2026-11-01",
            "default": "deny",
            "rules": [{"id": "allow-read", "effect": "allow", "match": {"tool": "read_file"}}],
        }
    )


def test_level_five_skips_level_six_policy_admission() -> None:
    calls = 0

    class CountingPdp:
        def decide(self, policy, facts):
            del policy, facts
            nonlocal calls
            calls += 1
            raise AssertionError("level five must not invoke the W6b PDP")

    admission = PolicyAdmission(_policy(), CountingPdp())
    assert admission.turn_fields(feature_level=5) == {}
    assert admission.operation_fields({"tool": "read_file"}, feature_level=5) == {}
    assert calls == 0


def test_level_six_decision_is_frozen_and_replay_does_not_call_pdp() -> None:
    calls = 0

    class CountingPdp:
        def decide(self, policy, facts):
            nonlocal calls
            calls += 1
            return {"policy_digest": policy.digest, "rule_id": "allow-read", "effect": "allow"}

    admission = PolicyAdmission(_policy(), CountingPdp())
    fields = admission.operation_fields({"tool": "read_file"}, feature_level=6)
    assert fields["policy_decision"]["policy_digest"] == admission.policy_digest
    assert calls == 1

    replay = admission.replay_decision(fields["policy_decision"])
    assert replay == fields["policy_decision"]
    assert calls == 1


def test_level_six_session_creation_is_a_distinct_wire_level() -> None:
    record = SessionSpec(
        "level-six",
        _principal(),
        _ref("workspace"),
        attributes=_ref("attributes"),
        feature_level=6,
        bootstrap={"level": 1, "handler_version": "1", "capabilities": []},
    ).record()
    assert record.feature_level == 6
    assert record.parse(record.encode()).to_dict() == record.to_dict()

    level_five = SessionSpec(
        "level-five",
        _principal(),
        _ref("workspace"),
        attributes=_ref("attributes"),
        feature_level=5,
        bootstrap={"level": 1, "handler_version": "1", "capabilities": []},
    ).record()
    assert level_five.encode() != record.encode()


def test_level_six_approval_vote_has_a_closed_forward_wire_shape() -> None:
    scope = {
        "session_id": "level-six",
        "turn_id": "turn-1",
        "operation_id": "op-1",
        "attempt": 1,
        "request_digest": "a" * 64,
        "tool": "approved",
        "arguments_digest": "c" * 64,
        "policy_digest": "b" * 64,
        "rule_id": "r2",
        "expires_ms": 100,
    }
    item = InboxItem(
        "vote-1",
        "approval_vote",
        {
            "operation_id": "op-1",
            "attempt": 1,
            "request_id": "request-1",
            "request_digest": "a" * 64,
            "decision": "allow_session",
            "scope": scope,
            "policy_digest": "b" * 64,
            "rule_id": "r2",
            "expires_ms": 100,
            "quorum": 2,
            "approved_ms": 50,
        },
        target_turn_id="turn-1",
        actor=_principal(),
        feature_level=6,
    )
    assert InboxItem.parse(item.encode()).to_dict() == item.to_dict()
