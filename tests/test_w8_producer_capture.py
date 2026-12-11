from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from support.contract import fixture_root

from vv_agent.policy import PolicyDocument, evaluate_policy
from vv_agent.session.audit import encode_audit_envelope, verify_audit_chain

PRODUCER_FIXTURE = Path(__file__).parent / "fixtures" / "producer" / "w8_audit_protocol.json"
PRODUCER_SCHEMA = PRODUCER_FIXTURE.with_suffix(".schema.json")


def test_w8_audit_capture_is_schema_valid_and_covers_both_sql_backends() -> None:
    fixture = json.loads(PRODUCER_FIXTURE.read_text(encoding="utf-8"))
    schema = json.loads(PRODUCER_SCHEMA.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(fixture), key=lambda error: list(error.path))
    assert not errors, [error.message for error in errors]
    assert len(fixture["producer_tests"]) == 4
    assert {
        (case["node"], case["backend"])
        for case in fixture["producer_tests"]
    } == {
        (
            "tests/session/test_audit.py::test_real_sql_store_produces_auditable_skeleton[sqlite]",
            "sqlite",
        ),
        (
            "tests/session/test_audit.py::test_real_sql_store_produces_auditable_skeleton[postgres]",
            "postgres",
        ),
        (
            "tests/session/test_content_trust_acceptance.py::test_level6_quorum_uses_durable_approval_votes_before_tool_dispatch[sqlite]",
            "sqlite",
        ),
        (
            "tests/session/test_content_trust_acceptance.py::test_level6_quorum_uses_durable_approval_votes_before_tool_dispatch[postgres]",
            "postgres",
        ),
    }
    assert fixture["provenance"]["source_revision"] == "e7aecd3988bd3de588ad32e21d2c74ebbcdd4b83"
    assert fixture["provenance"]["source_tree"] == "d69af6068e5c5df3035a3f7174711373a6f9e575"
    assert fixture["provenance"]["source_worktree_dirty"] is True
    assert fixture["provenance"]["recapture_pending"] is True
    assert fixture["provenance"]["adoption_evidence"] is False


def test_w8_canonical_audit_and_policy_vectors_execute_without_mutating_contract_fixtures() -> None:
    audit = json.loads((fixture_root() / "audit_protocol.json").read_text(encoding="utf-8"))
    accepted = []
    for vector in audit["events"]:
        event = vector["event"]
        canonical = base64.b64decode(vector["canonical_bytes_base64"])
        assert hashlib.sha256(canonical).hexdigest() == vector["event_digest"]
        if vector["accepted"]:
            encode_audit_envelope(event)
            accepted.append(event)

    assert verify_audit_chain(accepted)
    rejected = next(vector["event"] for vector in audit["events"] if not vector["accepted"])
    with pytest.raises(ValueError, match="chain digest mismatch"):
        verify_audit_chain([accepted[0], rejected])

    policy_fixture = json.loads((fixture_root() / "policy_w6b.json").read_text(encoding="utf-8"))
    policy = PolicyDocument.from_dict(policy_fixture["policy"])
    assert policy.digest == policy_fixture["policy"]["digest"]
    for case in policy_fixture["decision_cases"]:
        assert evaluate_policy(policy, case["request"]) == case["expected"]


def test_w8_capture_preserves_canonical_allocation_boundaries() -> None:
    audit = json.loads((fixture_root() / "audit_protocol.json").read_text(encoding="utf-8"))
    policy = json.loads((fixture_root() / "policy_w6b.json").read_text(encoding="utf-8"))
    assert audit["status"] == "contract-allocation-only"
    assert policy["status"] == "contract-allocation-only"
    assert audit["status"] != "producer-captured"
    assert policy["status"] != "producer-captured"
