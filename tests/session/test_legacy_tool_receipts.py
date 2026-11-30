"""Archived tool outputs remain verifiable through the S1 provider boundary."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.session.kernel import drive
from vv_agent.session.providers import Definitive
from vv_agent.session.records import InboxItem, Record, RecordError
from vv_agent.session.tool_results import project_tool_result, provider_result_identity
from vv_agent.types import LLMResponse, ToolArtifactRef, ToolCall, ToolExecutionResult
from vv_agent.workspace import LocalWorkspaceBackend
from vv_agent.workspace.artifacts import verify_text_artifact

from .helpers import push_fixture_input, read_fixture_state, wrap_fixture_store
from .test_recovery_matrix import effect_tool, runtime, start

FIXTURE = Path(__file__).with_name("fixtures") / "tool_result_0341.json"


def test_s1_rejects_the_0341_record_envelope():
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["producer"] == "0.34.1"
    with pytest.raises(RecordError, match="invalid session schema"):
        Record.parse(canonical_json_bytes(fixture["records"][0]))


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "body",
        "length",
        "metadata",
        "tool_call_id",
        "directive",
        "status_code",
        "error_code",
        "image_url",
        "image_path",
        "usage",
    ],
)
def test_0341_original_receipt_uses_saved_artifact_without_rewriting(store, database, tmp_path, mutation):
    fixture = json.loads(FIXTURE.read_text())
    assert fixture["producer"] == "0.34.1"
    selected = next(
        r["payload"]["result"]
        for r in fixture["records"]
        if r["kind"] == "op_completed" and r["payload"]["result"].get("tool_call_id") == "a"
    )
    artifact = ToolArtifactRef.from_dict(selected["artifact"])
    payload = fixture["callback"]["payload"]
    original_body = payload["result"]["content"]
    backend = LocalWorkspaceBackend(tmp_path / "workspace")
    backend.write_text_exclusive(artifact.path, original_body)
    verify_text_artifact(backend, artifact)
    files = {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in backend._artifact_root.rglob("*.txt")}

    submitted = []

    class ReceiptProvider:
        def authenticate(self, item, plan):
            return canonical_json_bytes(item.payload) == canonical_json_bytes(payload)

        def submit(self, plan, *, context):
            assert not submitted, "completed effect must not execute again"
            submitted.append(plan.operation_id)
            return Definitive(provider_result_identity(selected), tuple(payload["evidence"]), usage=payload["usage"])

        def query(self, *args, **kwargs):
            raise AssertionError("completed effect must not be queried")

    provider = ReceiptProvider()
    store = wrap_fixture_store(store)
    start(store)
    rt = runtime(
        database,
        [LLMResponse("", [ToolCall("a", "effect", {})]), LLMResponse("done")],
        [effect_tool()],
        providers={"effect": provider},
    )
    rt.config = replace(rt.config, workspace_backend=backend)
    rt.workspace_backend = backend
    drive(store, "s", runtime=rt)

    before = [row.record.encode() for row in store.read("s").records]
    state, retained, _ = read_fixture_state(store, "s")
    completion = next(
        r for r in retained if r.record.kind == "op_completed" and r.record.payload["result"].get("tool_call_id") == "a"
    )
    assert completion.record.operation_id is not None
    plan = state.operations[completion.record.operation_id].attempts[1].execution_plan
    stored = completion.record.payload["result"]
    assert stored["artifact"] == selected["artifact"]
    assert project_tool_result(completion)["resources"][0]["status"] == "retained"
    payload.update(request_digest=plan.payload["request_digest"], provider_binding=plan.payload["provider_binding"])
    if mutation == "body":
        payload["result"]["content"] = original_body[:15000] + "Q" + original_body[15001:]
    elif mutation == "length":
        payload["result"]["content"] += "P"
    elif mutation == "metadata":
        payload["result"][mutation] = {"different": True}
    elif mutation == "tool_call_id":
        payload["result"]["tool_call_id"] = "other"
    elif mutation == "usage":
        payload["usage"] = {"prompt_tokens": 1}
    elif mutation == "directive":
        payload["result"][mutation] = "finish"
    elif mutation == "status_code":
        payload["result"][mutation] = "ERROR"
    elif mutation == "error_code":
        payload["result"].update(status_code="ERROR", error_code="different")
    elif mutation in {"image_url", "image_path"}:
        payload["result"][mutation] = "different"
    ToolExecutionResult.from_dict(payload["result"])

    push_fixture_input(store, "s", InboxItem("repeat-original", "provider_result", payload, plan.turn_id, 0))
    drive(store, "s", runtime=rt)
    state, after, _ = read_fixture_state(store, "s")
    applied = state.applied_inputs["repeat-original"].payload
    print(
        "LEGACY_DUPLICATE",
        {"producer": "0.34.1", "mutation": mutation, "disposition": applied["disposition"], "reason": applied["reason"]},
    )
    assert (applied["disposition"], applied["reason"]) == (
        ("noop", "retained result") if mutation is None else ("rejected", "result conflict")
    )
    assert [row.record.encode() for row in store.read("s").records[: len(before)]] == before
    assert submitted == [completion.record.operation_id]
    assert len([r for r in after if r.record.kind == "op_completed"]) == len(
        [r for r in retained if r.record.kind == "op_completed"]
    )
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in backend._artifact_root.rglob("*.txt")} == files
