"""Generate host-summary facts from real kernel producers and fake transport."""

from __future__ import annotations

import argparse
import base64
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from tests.session.helpers import create_fixture_session, push_fixture_input, wrap_fixture_store
from tests.session.test_compaction import SUMMARY
from tests.session.test_recovery_matrix import MODEL_USAGE
from tests.session.test_summary_requests import (
    call,
    configured,
    drive_session,
    hydrated_input_payload,
    records_of,
    summary_plans,
)
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.session.records import InboxItem, digest
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.types import LLMResponse, Message


def start_fixture(store) -> None:
    content_store = wrap_fixture_store(store)
    create_fixture_session(
        content_store,
        "s",
        attributes={
            "seed": {
                "messages": [
                    Message("user", "original request").to_dict(),
                    Message("assistant", "old facts " * 200).to_dict(),
                ],
                "shared_state": {},
                "unseen_input_protection": False,
                "response_rejection": True,
            }
        },
    )
    push_fixture_input(content_store, "s", InboxItem("initial", "user", {"content": "go"}))


def historical_record(record) -> dict:
    """Project an S1 record back to the frozen Contract 39 wire shape."""

    value = record.to_dict()
    value["schema_version"] = 1
    value.pop("feature_level", None)
    payload = value.get("payload")
    if isinstance(payload, dict):
        payload = dict(payload)
        payload.pop("policy_decision", None)
        if value.get("kind") == "op_planned":
            payload["request_digest"] = digest(payload["request"])
        value["payload"] = payload
    return value


def produce() -> dict:
    scenarios = []
    for child in (False, True):
        with TemporaryDirectory(prefix="host-summary-") as tmp:
            db = Path(tmp) / "session.sqlite"
            with SQLiteStore.standalone(str(db)) as store:
                store.install_schema()
                start_fixture(store)
                rt = configured(
                    store,
                    db,
                    [
                        call("child_task" if child else "compact"),
                        LLMResponse(SUMMARY, raw={"usage": MODEL_USAGE}),
                        LLMResponse("done"),
                    ],
                    child=child,
                )
                rt.config = replace(
                    rt.config,
                    initial_messages=[Message("user", "original request"), Message("assistant", "old facts " * 200)],
                )
                drive_session(store, rt)
                plans = summary_plans(store)
                assert len(plans) == 1
                receipt = next(r for r in records_of(store, "op_completed") if r.operation_id == plans[0].operation_id)
                compactions = records_of(store, "context_compacted")
                assert len(compactions) == (0 if child else 1)
                wire = {
                    "id": "child_summary" if child else "tool_compaction",
                    "summary_plan": historical_record(plans[0]),
                    "summary_result": receipt.payload["result"],
                    "summary_usage": {k: v for k, v in receipt.payload["usage"].items() if not k.startswith("session_")},
                    "context_replacements": [historical_record(r) for r in compactions],
                    "child_input": hydrated_input_payload(store, "child")["content"] if child else None,
                    "tool_result": next(
                        r.payload["result"]
                        for r in records_of(store, "op_completed")
                        if r.payload["result"].get("tool_call_id") == "request"
                    ),
                }
                encoded = canonical_json_bytes(wire)
                scenarios.append(
                    {"wire": wire, "bytes_base64": base64.b64encode(encoded).decode(), "sha256": sha256(encoded).hexdigest()}
                )
    return {
        "historical_contract_version": "39.0.0",
        "historical_record_schema_version": 1,
        "historical_inbox_schema_version": 3,
        "schema_version": 1,
        "record_schema_version": 1,
        "inbox_schema_version": 3,
        "parent_replaced_for_child": False,
        "terminal_precedence": ["finish", "wait_user"],
        "batch_requests_coalesce": True,
        "vectors": scenarios,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.write_text(json.dumps(produce(), indent=2, ensure_ascii=False) + "\n")
