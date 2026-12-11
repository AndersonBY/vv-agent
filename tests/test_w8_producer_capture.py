from __future__ import annotations

import json
from pathlib import Path

from jsonschema import Draft202012Validator
from support.contract import fixture_root

PRODUCER_FIXTURE = Path(__file__).parent / "fixtures" / "producer" / "w8_audit_protocol.json"
PRODUCER_SCHEMA = PRODUCER_FIXTURE.with_suffix(".schema.json")


def test_w8_audit_capture_is_schema_valid_and_covers_both_sql_backends() -> None:
    fixture = json.loads(PRODUCER_FIXTURE.read_text(encoding="utf-8"))
    schema = json.loads(PRODUCER_SCHEMA.read_text(encoding="utf-8"))
    errors = sorted(Draft202012Validator(schema).iter_errors(fixture), key=lambda error: list(error.path))
    assert not errors, [error.message for error in errors]
    assert {case["backend"] for case in fixture["producer_tests"]} == {"sqlite", "postgres"}
    assert fixture["provenance"]["source_revision"] == "f1d3135e3879785528de4221aceecf2d6b4f8d4f"
    assert fixture["provenance"]["adoption_evidence"] is False


def test_w8_capture_preserves_canonical_allocation_boundaries() -> None:
    audit = json.loads((fixture_root() / "audit_protocol.json").read_text(encoding="utf-8"))
    policy = json.loads((fixture_root() / "policy_w6b.json").read_text(encoding="utf-8"))
    assert audit["status"] == "contract-allocation-only"
    assert policy["status"] == "contract-allocation-only"
    assert audit["status"] != "producer-captured"
    assert policy["status"] != "producer-captured"
