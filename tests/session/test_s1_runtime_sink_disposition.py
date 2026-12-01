"""Exercise S1-A2 sinks through a local worker with synthetic content."""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Iterator
from contextlib import ExitStack, closing
from pathlib import Path
from typing import Never
from unittest.mock import patch

import pytest

from vv_agent import (
    Agent,
    ApprovalDecision,
    InteractionAnswer,
    InteractionReplyTarget,
    JsonlTraceExporter,
    RunConfig,
    ScriptedModelProvider,
    Span,
    function_tool,
)
from vv_agent.kernel._content import ExportContentMode, Principal
from vv_agent.llm.base import LlmRequest
from vv_agent.llm.errors import ModelRequestRejected
from vv_agent.llm.scripted import ScriptStep
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.export import export_session
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import AgentStatus, LLMResponse, Message, ToolCall

SESSION_ID = "s1-runtime-sinks"
MARKERS = {
    name: f"s1_a2_synthetic_{name}"
    for name in (
        "agent_name",
        "tool_name",
        "prompt",
        "user_input",
        "user_reply",
        "tool_args",
        "tool_result",
        "attributes",
        "seed",
        "model",
        "route",
        "approval_reason",
        "question",
        "memory",
        "final_output",
        "model_error",
        "model_cause",
        "tool_cause",
    )
}
SHORT_TOOL_ERROR = "\x1d"
PRODUCT_TEXT = MARKERS["tool_result"] + "x" * 12_000


def _markers_in(data: bytes, markers: dict[str, str]) -> set[str]:
    found = {name for name, value in markers.items() if value.encode() in data}
    if b"\\u001d" in data or b"\\x1d" in data:
        found.add("one_byte_error")
    return found


def _sql_tables(store) -> list[str]:
    if isinstance(store, SQLiteStore):
        query = "SELECT name FROM sqlite_schema WHERE type='table' AND name GLOB 'sk_*'"
    else:
        query = "SELECT tablename FROM pg_tables WHERE schemaname=current_schema() AND left(tablename, 3)='sk_'"
    return [name for (name,) in store._rows(query)]


def test_s1_real_driver_content_disposition(store, tmp_path: Path, monkeypatch, caplog, capfd) -> None:
    workspace = tmp_path / "workspace"
    worker_temp = tmp_path / "worker-temp"
    debug = tmp_path / "provider-debug"
    private_artifacts = tmp_path / "private-artifacts"
    for directory in (workspace, worker_temp, debug):
        directory.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(worker_temp))
    monkeypatch.setenv("VV_AGENT_PRIVATE_ARTIFACT_ROOT", str(private_artifacts))
    caplog.set_level(logging.DEBUG, logger="vv_agent")

    @function_tool(name=MARKERS["tool_name"], needs_approval=True, failure_error_function=str)
    def guarded(value: str) -> str:
        assert value == MARKERS["tool_args"]
        try:
            raise ValueError(MARKERS["tool_cause"])
        except ValueError as exc:
            raise ValueError(SHORT_TOOL_ERROR) from exc

    @function_tool
    def produce_workspace_artifact() -> str:
        return PRODUCT_TEXT

    def reject_request(_request: LlmRequest) -> Never:
        try:
            raise ValueError(MARKERS["model_cause"])
        except ValueError as exc:
            raise ModelRequestRejected(400, MARKERS["model_error"]) from exc

    primary_steps: Iterator[ScriptStep] = iter(
        [
            reject_request,
            LLMResponse("", [ToolCall("guarded", MARKERS["tool_name"], {"value": MARKERS["tool_args"]})]),
            LLMResponse("", [ToolCall("artifact", "produce_workspace_artifact", {})]),
            LLMResponse("", [ToolCall("question", "ask_user", {"question": MARKERS["question"]})]),
            LLMResponse(MARKERS["final_output"]),
        ]
    )

    def scripted_model(request: LlmRequest) -> LLMResponse:
        if request.metadata["purpose"] == "session_memory":
            return LLMResponse(json.dumps([{"category": "key_fact", "content": MARKERS["memory"], "importance": 8}]))
        step = next(primary_steps)
        return step if isinstance(step, LLMResponse) else step(request)

    trace_path = tmp_path / "telemetry.jsonl"
    exporter = JsonlTraceExporter(trace_path)
    processed = []

    class Processor:
        def on_span_start(self, span: Span) -> None:
            processed.append(("span_start", span.to_dict()))

        def on_span_end(self, span: Span) -> None:
            processed.append(("span_end", span.to_dict()))

    config = RunConfig(
        workspace=workspace,
        model_provider=ScriptedModelProvider.from_callback(MARKERS["route"], MARKERS["model"], scripted_model),
        tracing={"processors": [Processor(), exporter]},
        debug_dump_dir=str(debug),
        session_memory_enabled=True,
        metadata={"session_memory_min_tokens": 1, "session_memory_min_text_messages": 1},
    )
    with ExitStack() as stack:
        event_projection = stack.enter_context(patch("vv_agent.session.surfaces._project_record_page"))
        stack.enter_context(closing(exporter._file))
        keys = stack.enter_context(closing(LocalKeyProvider(b"a" * 32, state_path=worker_temp / "key-state.sqlite")))
        driver = SessionDriver(store=store.for_tenant("default"), content_key_provider=keys)
        stack.callback(driver.close)
        driver.create(
            SESSION_ID,
            str(workspace),
            {
                "private_attribute": MARKERS["attributes"],
                "seed": {"messages": [Message("user", MARKERS["seed"]).to_dict()], "shared_state": {}},
            },
            principal={"tenant_id": "default", "subject_id": "synthetic-user", "subject_kind": "user", "attributes": {}},
        )
        agent = Agent(MARKERS["agent_name"], MARKERS["prompt"], tools=[guarded, produce_workspace_artifact])
        with driver.start(SESSION_ID, agent, config, "Trigger a rejected model request", input_id="rejected") as rejected:
            assert rejected.result(timeout=30).error_code == "model_request_rejected"
        handle = driver.start(SESSION_ID, agent, config, MARKERS["user_input"], input_id="initial")

        (approval,) = handle.result(timeout=30).metadata["session_waits"]
        handle.approve(approval["request_id"], ApprovalDecision("allow", reason=MARKERS["approval_reason"]))
        (waiting,) = handle.result(timeout=30).metadata["session_waits"]
        form = waiting["interaction"]
        assert form["prompt"] == MARKERS["question"]
        target = InteractionReplyTarget.from_dict({k: v for k, v in form.items() if k not in {"kind", "prompt", "answerSpec"}})
        driver.answer(SESSION_ID, handle.runtime, target, InteractionAnswer("text", text=MARKERS["user_reply"]), "reply")
        result = handle.result(timeout=30)
        assert result.status is AgentStatus.COMPLETED
        assert result.final_output == MARKERS["final_output"]
        assert next(primary_steps, None) is None

        actor = Principal.from_dict(driver.store.read(SESSION_ID, limit=1).records[0].record.payload["principal"])
        skeleton = b"".join(export_session(driver.store, SESSION_ID).iter_jsonl())
        with pytest.raises(PermissionError):
            export_session(driver.store, SESSION_ID, content_mode=ExportContentMode.INCLUDE_CONTENT, actor=actor)
        full = export_session(
            driver.store,
            SESSION_ID,
            content_mode=ExportContentMode.INCLUDE_CONTENT,
            actor=actor,
            authorize=lambda principal, sid, action: (principal, sid, action) == (actor, SESSION_ID, "export"),
        )
        body_export = b"".join(full.iter_jsonl())
        assert b"model_request_rejected" in body_export
        assert b"tool_execution_failed" in body_export
        assert b"session_memory_saved" in skeleton
        assert b"\\u001d" in body_export

    event_projection.assert_not_called()

    artifacts = [path for path in private_artifacts.rglob("*") if path.is_file()]
    (artifact,) = [path for path in artifacts if ".vv-agent/artifacts/" in path.as_posix()]
    archive_path = ".vv-agent/artifacts/" + artifact.as_posix().split("/.vv-agent/artifacts/", 1)[1]
    markers = MARKERS | {"archive_path": archive_path}
    assert artifact.read_text(encoding="utf-8") == PRODUCT_TEXT
    discarded_errors = {"model_error", "model_cause", "tool_cause"}
    assert _markers_in(body_export, markers) == (set(markers) - discarded_errors) | {"one_byte_error"}
    assert not _markers_in(skeleton, markers)

    tables = _sql_tables(store)
    assert {"sk_record", "sk_inbox", "sk_content", "sk_content_link"} <= set(tables)
    for table in tables:
        for row in store._rows(f'SELECT * FROM "{table}"'):
            for value in row:
                data = bytes(value) if isinstance(value, (bytes, memoryview)) else repr(value).encode()
                leaks = _markers_in(data, markers)
                assert not leaks, (table, leaks)

    formatted_logs = [logging.Formatter().format(record) + repr(record.__dict__) for record in caplog.records]
    assert any("session transaction phase" in log for log in formatted_logs)
    stdout, stderr = capfd.readouterr()
    assert not _markers_in("\n".join([*formatted_logs, stdout, stderr]).encode(), markers)
    for root in (workspace, worker_temp, debug, private_artifacts):
        for path in root.rglob("*"):
            if path == artifact:
                continue  # Product-visible retained tool output and its workspace-owned path.
            assert not _markers_in(str(path.relative_to(root)).encode(), markers)
            if path.is_file():
                assert not _markers_in(path.read_bytes(), markers), path.relative_to(root)

    trace_rows = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
    assert processed == [(row["event"], row["span"]) for row in trace_rows]
    spans = {(row["event"], row["span"]["name"]) for row in trace_rows}
    assert spans == {(edge, kind) for edge in ("span_start", "span_end") for kind in ("run", "agent", "tool")}
    assert all(row["span"]["metadata"] == {} for row in trace_rows if row["event"] == "span_start")
    ended = [row["span"] for row in trace_rows if row["event"] == "span_end"]
    assert all(set(span["metadata"]) == {"status"} for span in ended)
    terminal_spans = [(span["name"], span["metadata"]["status"]) for span in ended if span["name"] in {"run", "agent"}]
    assert terminal_spans == [(kind, status) for status in ("failed", "completed") for kind in ("agent", "run")]
    assert all(span["metadata"] == {"status": "completed"} for span in ended if span["name"] == "tool")
    assert not _markers_in(trace_path.read_bytes(), markers)
