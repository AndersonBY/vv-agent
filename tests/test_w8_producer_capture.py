from __future__ import annotations

import base64
import hashlib
import json
import subprocess
from pathlib import Path
from xml.etree import ElementTree

import pytest
from jsonschema import Draft202012Validator
from support.contract import fixture_root

from scripts import capture_w8_producer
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
    assert {(case["node"], case["backend"]) for case in fixture["producer_tests"]} == {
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
    assert len(fixture["provenance"]["source_revision"]) == 40
    assert len(fixture["provenance"]["source_tree"]) == 40
    assert fixture["provenance"]["source_worktree_dirty"] is False
    assert fixture["provenance"]["contract_version"] == "45.0.0"
    assert len(fixture["provenance"]["contract_revision"]) == 40
    assert len(fixture["provenance"]["contract_fixture_manifest_sha256"]) == 64
    assert fixture["provenance"]["adoption_evidence"] is False
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[1], text=True).strip()
    assert (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", fixture["provenance"]["source_revision"], head],
            cwd=Path(__file__).parents[1],
            check=False,
        ).returncode
        == 0
    )
    lock = json.loads((Path(__file__).parents[1] / "contract.lock.json").read_text(encoding="utf-8"))
    assert fixture["provenance"]["contract_revision"] == lock["contract_revision"]
    assert fixture["provenance"]["contract_fixture_manifest_sha256"] == lock["fixture_manifest_sha256"]
    for case in fixture["producer_tests"]:
        if "level6_audit" in case:
            assert case["level6_audit"]["distinct_approvers"] == 2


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


def test_w8_capture_is_derived_from_junit_nodes_and_level6_properties(tmp_path, monkeypatch) -> None:
    properties = {
        "schema_version": "vv-agent.audit-protocol.level6-producer.v1",
        "backend": "{backend}",
        "quorum": 2,
        "approval_votes": [
            {"actor": {"subject_id": "alice"}, "payload": {"operation_id": "op-1"}},
            {"actor": {"subject_id": "bob"}, "payload": {"operation_id": "op-1"}},
        ],
        "tool_operation_id": "op-1",
        "audit_envelopes": 4,
        "audit_tool_seq": 3,
        "sink_rejection_keeps_cursor": True,
        "redelivery_deduplicates": True,
        "chain_verified": True,
        "approval_correlation": capture_w8_producer.EXPECTED_CORRELATION,
    }
    suite = ElementTree.Element("testsuite")
    for item in capture_w8_producer.expected_nodes():
        module = item["node"].split("::", 1)[0]
        function = item["node"].split("::", 1)[1]
        testcase = ElementTree.SubElement(
            suite,
            "testcase",
            classname=module.removesuffix(".py").replace("/", "."),
            name=function,
        )
        if item["kind"] == "level6":
            value = json.dumps({**properties, "backend": item["backend"]})
            ElementTree.SubElement(
                ElementTree.SubElement(testcase, "properties"),
                "property",
                name=capture_w8_producer.LEVEL6_PROPERTY,
                value=value,
            )
    junit = tmp_path / "producer.xml"
    ElementTree.ElementTree(suite).write(junit, encoding="unicode")
    monkeypatch.setattr(
        capture_w8_producer,
        "source_identity",
        lambda _repo: {"source_revision": "a" * 40, "source_tree": "b" * 40, "source_worktree_dirty": False},
    )
    monkeypatch.setattr(
        capture_w8_producer,
        "contract_identity",
        lambda _repo: {
            "contract_version": "45.0.0",
            "contract_revision": "c" * 40,
            "contract_fixture_manifest_sha256": "d" * 64,
        },
    )
    capture = capture_w8_producer.build_capture(junit)
    schema = json.loads(PRODUCER_SCHEMA.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(capture), key=lambda error: list(error.path))
    assert not errors, [error.message for error in errors]
    assert {row["node"] for row in capture["producer_tests"]} == {item["node"] for item in capture_w8_producer.expected_nodes()}
    level6 = [row for row in capture["producer_tests"] if "level6_audit" in row]
    assert {row["level6_audit"]["distinct_approvers"] for row in level6} == {2}
    assert capture["provenance"]["contract_fixture_manifest_sha256"] == "d" * 64


def test_w8_capture_rejects_skipped_or_missing_producer_nodes(tmp_path, monkeypatch) -> None:
    suite = ElementTree.Element("testsuite")
    ElementTree.SubElement(suite, "testcase", name=capture_w8_producer.expected_nodes()[0]["node"])
    junit = tmp_path / "producer.xml"
    ElementTree.ElementTree(suite).write(junit, encoding="unicode")
    monkeypatch.setattr(
        capture_w8_producer,
        "source_identity",
        lambda _repo: {"source_revision": "a" * 40, "source_tree": "b" * 40, "source_worktree_dirty": False},
    )
    monkeypatch.setattr(
        capture_w8_producer,
        "contract_identity",
        lambda _repo: {
            "contract_version": "45.0.0",
            "contract_revision": "c" * 40,
            "contract_fixture_manifest_sha256": "d" * 64,
        },
    )
    with pytest.raises(ValueError, match="exactly the four W8 nodes"):
        capture_w8_producer.build_capture(junit)
