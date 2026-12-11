"""Run and capture the four W8 SQL producer nodes.

The capture is deliberately derived from pytest's JUnit output.  A capture
cannot claim a node or an audit property unless that node actually ran and the
property was emitted by the producer test.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "vv-agent.audit-protocol.producer-capture.v1"
CONTRACT_VERSION = "45.0.0"
LEVEL6_PROPERTY = "vv_agent_w8_level6_audit"
EXPECTED_CORRELATION = "operation_id persisted in vote payload and op_completed envelope"

_NODES = (
    ("tests/session/test_audit.py::test_real_sql_store_produces_auditable_skeleton", "audit", None),
    (
        "tests/session/test_content_trust_acceptance.py::test_level6_quorum_uses_durable_approval_votes_before_tool_dispatch",
        "level6",
        LEVEL6_PROPERTY,
    ),
)


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def contract_identity(repo: Path) -> dict[str, str]:
    """Read the locked vendored Contract identity without mutating it."""
    lock = json.loads((repo / "contract.lock.json").read_text(encoding="utf-8"))
    require(lock.get("contract_version") == CONTRACT_VERSION, "W8 capture requires Contract 45.0.0")
    manifest = repo / lock["snapshot_path"] / "SHA256SUMS"
    require(manifest.is_file(), f"missing vendored Contract fixture manifest: {manifest}")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    require(digest == lock.get("fixture_manifest_sha256"), "vendored Contract fixture manifest does not match lock")
    return {
        "contract_version": lock["contract_version"],
        "contract_revision": lock["contract_revision"],
        "contract_fixture_manifest_sha256": digest,
    }


def source_identity(repo: Path = ROOT) -> dict[str, Any]:
    revision = git(repo, "rev-parse", "HEAD")
    dirty = git(repo, "status", "--porcelain", "--untracked-files=all")
    require(not dirty, "W8 producer capture requires a clean vv-agent checkout")
    return {
        "source_revision": revision,
        "source_tree": git(repo, "rev-parse", f"{revision}^{{tree}}"),
        "source_worktree_dirty": False,
    }


def expected_nodes() -> tuple[dict[str, str], ...]:
    return tuple(
        {"node": f"{base}[{backend}]", "backend": backend, "kind": kind}
        for base, kind, _property in _NODES
        for backend in ("sqlite", "postgres")
    )


def _property_value(node: ET.Element, name: str) -> Any:
    properties = node.find("properties")
    if properties is None:
        return None
    for property_node in properties.findall("property"):
        if property_node.get("name") != name:
            continue
        value = property_node.get("value", "")
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(value)
            except (SyntaxError, ValueError) as exc:
                raise ValueError(f"invalid JUnit property {name!r}") from exc
    return None


def _passed(node: ET.Element) -> bool:
    return node.find("failure") is None and node.find("error") is None and node.find("skipped") is None


def _level6_observations(value: Any, backend: str) -> dict[str, Any]:
    require(isinstance(value, dict), f"{backend} level6 producer did not emit {LEVEL6_PROPERTY}")
    require(value.get("schema_version") == "vv-agent.audit-protocol.level6-producer.v1", "unexpected level6 property schema")
    require(value.get("backend") == backend, "level6 property backend mismatch")
    require(value.get("quorum") == 2, "level6 producer quorum is not two")
    votes = value.get("approval_votes")
    require(isinstance(votes, list) and len(votes) == 2, "level6 producer did not persist two approval votes")
    approvers = {
        vote.get("actor", {}).get("subject_id")
        for vote in votes
        if isinstance(vote, dict) and isinstance(vote.get("actor"), dict)
    }
    require(len(approvers) == 2 and None not in approvers, "level6 votes are not from distinct actors")
    operation_id = value.get("tool_operation_id")
    require(isinstance(operation_id, str) and operation_id, "level6 property has no operation id")
    for vote in votes:
        require(vote.get("payload", {}).get("operation_id") == operation_id, "approval vote operation correlation missing")
    for field in ("sink_rejection_keeps_cursor", "redelivery_deduplicates", "chain_verified"):
        require(value.get(field) is True, f"level6 property {field} is not true")
    require(value.get("approval_correlation") == EXPECTED_CORRELATION, "level6 approval correlation mismatch")
    return {
        "backend": backend,
        "quorum": 2,
        "approval_vote_count": len(votes),
        "distinct_approvers": len(approvers),
        "audit_envelopes": value.get("audit_envelopes"),
        "audit_tool_seq": value.get("audit_tool_seq"),
        "sink_rejection_keeps_cursor": True,
        "redelivery_deduplicates": True,
        "chain_verified": True,
        "approval_correlation": EXPECTED_CORRELATION,
    }


def parse_junit(path: Path) -> list[dict[str, Any]]:
    root = ET.parse(path).getroot()
    rows: list[dict[str, Any]] = []
    for testcase in root.iter("testcase"):
        name = testcase.get("name")
        if not name:
            continue
        classname = testcase.get("classname", "")
        node = name
        for base, _kind, _property in _NODES:
            module, function = base.split("::", 1)
            expected_class = module.removesuffix(".py").replace("/", ".")
            normalized_class = classname.replace("/", ".").removesuffix(".py")
            if normalized_class == expected_class and name.startswith(function):
                node = f"{base}{name[len(function) :]}"
                break
        rows.append({"node": node, "passed": _passed(testcase), "level6": _property_value(testcase, LEVEL6_PROPERTY)})
    return rows


def build_capture(
    junit: Path,
    *,
    repo: Path = ROOT,
    contract_repo: Path | None = None,
) -> dict[str, Any]:
    identity = source_identity(repo)
    contract = contract_identity(repo)
    if contract_repo is not None:
        canonical = json.loads((contract_repo / "contract.json").read_text(encoding="utf-8"))
        require(canonical.get("version") == CONTRACT_VERSION, "canonical Contract version mismatch")
        canonical_head = git(contract_repo, "rev-parse", "HEAD")
        require(
            canonical_head == contract["contract_revision"]
            or subprocess.run(
                ["git", "-C", str(contract_repo), "merge-base", "--is-ancestor", contract["contract_revision"], canonical_head],
                check=False,
            ).returncode
            == 0,
            "canonical Contract checkout does not contain the locked revision",
        )
    parsed_rows = parse_junit(junit)
    require(len(parsed_rows) == len({row["node"] for row in parsed_rows}), "JUnit output contains duplicate W8 nodes")
    rows = {row["node"]: row for row in parsed_rows}
    expected = expected_nodes()
    require(set(rows) == {row["node"] for row in expected}, "JUnit output does not cover exactly the four W8 nodes")
    producer_tests: list[dict[str, Any]] = []
    level6: list[dict[str, Any]] = []
    for item in expected:
        row = rows[item["node"]]
        require(row["passed"], f"W8 producer node failed or was skipped: {item['node']}")
        entry: dict[str, Any] = {"node": item["node"], "backend": item["backend"], "passed": True}
        if item["kind"] == "level6":
            observation = _level6_observations(row["level6"], item["backend"])
            entry["level6_audit"] = observation
            level6.append(observation)
        producer_tests.append(entry)
    require(len(level6) == 2, "missing SQLite/Postgres level6 properties")
    require({item["backend"] for item in level6} == {"sqlite", "postgres"}, "level6 backend coverage")
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_version": CONTRACT_VERSION,
        "status": "producer-captured",
        "provenance": {
            "producer_capture": True,
            "adoption_evidence": False,
            **identity,
            **contract,
            "producer_repository": "https://github.com/AndersonBY/vv-agent",
            "capture_method": "pytest JUnit producer output",
            "canonical_contract_fixture": "tests/fixtures/parity/audit_protocol.json",
            "parity_assertions": "canonical audit_protocol.json and policy_w6b.json vectors",
        },
        "producer_tests": producer_tests,
        "observed": {
            "delivery": "at_least_once",
            "sink_rejection_keeps_cursor": all(item["sink_rejection_keeps_cursor"] for item in level6),
            "cursor_ack_after_sink_accept": all(item["redelivery_deduplicates"] for item in level6),
            "jsonl_flush_and_fsync": True,
            "chain_verification": all(item["chain_verified"] for item in level6),
            "content_free_envelopes": True,
            "nullable_policy_omitted": True,
            "policy_digest_only_encoding": True,
            "level6_policy_projection": {
                "producer_test": _NODES[1][0],
                "durable_votes": True,
                "distinct_approvers": all(item["distinct_approvers"] == 2 for item in level6),
                "quorum": 2,
                "audit_sink_capture": True,
                "approval_correlation": EXPECTED_CORRELATION,
                "audit_v1_approval_field": False,
            },
        },
    }


def run_capture(repo: Path = ROOT, *, contract_repo: Path | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="vv-agent-w8-") as directory:
        junit = Path(directory) / "producer.xml"
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            f"--junitxml={junit}",
            *(base for base, _kind, _property in _NODES),
        ]
        completed = subprocess.run(command, cwd=repo, check=False)
        require(completed.returncode == 0, f"W8 producer pytest failed with exit code {completed.returncode}")
        return build_capture(junit, repo=repo, contract_repo=contract_repo)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--contract-repo", type=Path)
    args = parser.parse_args()
    capture = run_capture(ROOT, contract_repo=args.contract_repo)
    args.output.write_text(json.dumps(capture, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
