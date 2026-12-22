"""Compaction receipts and context projections across session stores."""

import json
from dataclasses import replace

import pytest

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.memory import MemoryManager
from vv_agent.session.kernel import drive, read_state
from vv_agent.session.projection import hydration_for_session_store, project_records
from vv_agent.session.records import InboxItem, digest
from vv_agent.session.reducer import TransitionError
from vv_agent.session.result import project_result
from vv_agent.types import LLMResponse, Message

from .conftest import open_store
from .helpers import create_fixture_session, push_fixture_input, read_fixture_state, wrap_fixture_store
from .test_recovery_matrix import kill, receive, records_of, runtime, spawn_worker
from .test_s1_checkpoint_signer_acceptance import _rewrite_keyless_chain

SUMMARY = json.dumps({"original_user_messages": ["original request"], "current_work_state": "Continue the task"})


def start(store, sid="s", *, messages=None):
    # These fixtures exercise the previously frozen policy on imported history.
    fixture_store = wrap_fixture_store(store)
    if messages is None:
        messages = history()
    create_fixture_session(
        fixture_store,
        sid,
        consumers=("events",),
        attributes={
            "seed": {
                "messages": [message.to_dict() for message in messages],
                "shared_state": {},
                "unseen_input_protection": False,
                "response_rejection": True,
            }
        },
    )
    push_fixture_input(fixture_store, sid, InboxItem("initial", "user", {"content": "go"}))


def history():
    return [Message("system", "Frozen system"), Message("user", "original request"), Message("assistant", "old facts " * 4000)]


def compiled_system():
    return Message(
        "system",
        "Be precise.",
        metadata={
            "session_memory_enabled": False,
            "trace_id": "s/turn/initial",
            "_vv_agent_tool_use_behavior": "run_llm_again",
            "_vv_agent_tool_policy_approval": "default",
        },
    )


def configured(database, steps, **kwargs):
    rt = runtime(database, steps, **kwargs)
    rt.config = replace(rt.config, initial_messages=history())
    rt.memory_manager = MemoryManager(compact_threshold=1000, keep_recent_messages=1)
    return rt


def test_threshold_summary_is_logged_and_applied(store, database):
    seen = []

    def summary(request):
        seen.append(request)
        assert request.metadata["purpose"] == "compaction"
        assert "old facts" in request.messages[0].content
        assert not request.tools
        return LLMResponse(SUMMARY)

    def answer(request):
        seen.append(request)
        assert [m.name for m in request.messages].count("memory_summary") == 1
        assert request.messages[-1].content == "go"
        assert request.messages[0].role == "system"
        assert request.messages[0].content == "Be precise."
        return LLMResponse("done")

    start(store)
    drive(store, "s", runtime=configured(database, [summary, answer]))
    compact = records_of(store, "context_compacted")
    assert len(compact) == 1 and compact[0].payload["mode"] == "summary"
    assert len(seen) == 2
    plans = records_of(store, "op_planned")
    assert [p.payload["purpose"] for p in plans] == ["compaction", "primary"]
    assert compact[0].payload["summary_operation_id"] == plans[0].operation_id
    started = records_of(store, "turn_started")[0]
    assert "old facts" in started.payload["definition"]["task"]["initial_messages"][2]["content"]
    assert b"old facts" not in started.encode()


@pytest.mark.parametrize("compacted", [False, True])
def test_cold_read_of_frozen_tokenizer_history(store, database, compacted):
    start(store)
    steps = [LLMResponse(SUMMARY), LLMResponse("first")] if compacted else [LLMResponse("first")]
    first = configured(database, steps)
    if not compacted:
        first.memory_manager.compact_threshold = 999_999
    assert drive(wrap_fixture_store(store), "s", runtime=first, _one_turn=True)
    rows = store.read("s").records
    assert any(row.record.kind == "context_compacted" for row in rows) == compacted
    started = next(row for row in rows if row.record.kind == "turn_started")
    tid = started.record.turn_id
    assert tid is not None
    assert project_result(store, "s", tid).final_output == "first"
    expected_events = project_records(rows, hydration=hydration_for_session_store(store, "s"))

    # Import a Contract 41 binding into a hash-only fixture with a real compaction
    # receipt. This runtime has no producer for the fixture's counting method.
    frozen = {
        "model_identity": "model/fixture",
        "counting_method": "tokenizer",
        "implementation_id": "tokenizer/fixture",
        "asset_identity": "asset/fixture",
        "normalization_id": "normalization/fixture",
    }
    value = started.record.to_dict()
    value["payload"]["tokenizer_binding"] = frozen
    _rewrite_keyless_chain(store, {started.seq: canonical_json_bytes(value)})

    with open_store(database) as reopened:
        thin = wrap_fixture_store(reopened)
        reopened.configure_worker(handler_versions=("different-handler",), capabilities=())
        lease_status = thin.lease_status("s")
        retained = thin.read("s").records
        assert retained[started.seq - 1].record.payload["tokenizer_binding"] == frozen
        assert project_records(retained, hydration=hydration_for_session_store(thin, "s")) == expected_events
        if compacted:
            with pytest.raises(TransitionError, match="requires the frozen tokenizer counter"):
                project_result(thin, "s", tid)
        else:
            assert project_result(thin, "s", tid).final_output == "first"
        assert thin.lease_status("s") == lease_status

        reopened.configure_worker(handler_versions=(first.handler_version,), capabilities=())
        push_fixture_input(thin, "s", InboxItem("next", "follow_up", {"content": "again"}))
        second = runtime(database, [LLMResponse("second")])
        if compacted:
            with pytest.raises(TransitionError, match="requires the frozen tokenizer counter"):
                drive(thin, "s", runtime=second, _one_turn=True)
            assert len(second.llm.steps) == 1
            assert thin.read("s").head_seq == retained[-1].seq
            next_input = thin.read_input("s", "next")
            assert next_input is not None and next_input.consumed_seq is None
        else:
            assert drive(thin, "s", runtime=second, _one_turn=True)
            assert project_result(thin, "s", "s/turn/next").final_output == "second"


def summary_recovery_runtime(database, pipe):
    def summary(request):
        assert request.metadata["purpose"] == "compaction"
        with open_store(database) as counter:
            counter.connection.execute("INSERT INTO summary_calls VALUES (1)")
        return LLMResponse(SUMMARY)

    def hook(point, record):
        if point == "after_commit" and record.kind == "op_completed":
            pipe.send(("barrier", None))
            assert pipe.recv() == "continue"

    return configured(database, [summary], hook=hook)


@pytest.mark.persistent_store
def test_kill_after_summary_receipt_reuses_result_once(store, database):
    start(store)
    store.connection.execute("CREATE TABLE summary_calls (n integer)")
    proc, pipe = spawn_worker(database, make_runtime=summary_recovery_runtime)
    try:
        receive(pipe, "barrier")
        kill(proc, pipe, database)
        assert not records_of(store, "context_compacted")
        receipts = records_of(store, "op_completed")
        assert len(receipts) == 1 and receipts[0].payload["result"]["content"] == SUMMARY
        drive(store, "s", runtime=configured(database, [LLMResponse("done")]))
        drive(store, "s", runtime=configured(database, []))
        assert store.connection.execute("SELECT count(*) FROM summary_calls").fetchone()[0] == 1
        compact = records_of(store, "context_compacted")
        assert len(compact) == 1 and compact[0].payload["summary_operation_id"] == receipts[0].operation_id
        assert records_of(store, "turn_ended")[0].payload["status"] == "completed"
    finally:
        if proc.is_alive():
            kill(proc, pipe, database)
        else:
            proc.join(5)
            pipe.close()


def test_rejected_summary_preserves_history_and_continues(store, database):
    seen = []

    def answer(request):
        seen.extend(request.messages)
        return LLMResponse("done")

    start(store)
    drive(store, "s", runtime=configured(database, [LLMResponse('{"user_constraints":["alone"]}'), answer]))
    assert seen == [compiled_system(), *history()[1:], Message("user", "go")]
    assert not records_of(store, "context_compacted")
    assert len(records_of(store, "op_planned")) == 2


@pytest.mark.parametrize("accepted", [True, False])
def test_prompt_too_long_emergency_and_exhaustion(store, database, accepted):
    def too_long(_request):
        raise RuntimeError("maximum context length exceeded")

    start(store)
    steps = (
        [too_long, LLMResponse(SUMMARY), LLMResponse("done")]
        if accepted
        else [
            too_long,
            LLMResponse("invalid"),
            too_long,
            LLMResponse("invalid"),
            too_long,
            too_long,
        ]
    )
    rt = configured(database, steps)
    rt.memory_manager.compact_threshold = 999999
    rt.memory_manager.keep_recent_messages = 2
    drive(store, "s", runtime=rt)
    terminal = records_of(store, "turn_ended")[-1].payload
    assert terminal["status"] == ("completed" if accepted else "failed")
    if accepted:
        # First PTL retry keeps the configured tail, as Runner force compaction does.
        assert not records_of(store, "context_compacted")
    else:
        assert terminal["reason"] == "CompactionExhaustedError"
        assert not records_of(store, "context_compacted")
        plans = records_of(store, "op_planned")
        assert sum(p.payload["purpose"] == "primary" for p in plans) == 4
        assert sum(p.payload["purpose"] == "compaction" for p in plans) == 2


def test_retry_after_compaction_keeps_frozen_context_with_late_steer(store, database):
    seen = []

    def lost(request):
        seen.append([m.to_dict() for m in request.messages])
        push_fixture_input(store, "s", InboxItem("late", "steer", {"content": "late input"}, "s/turn/initial"))
        raise TimeoutError("lost receipt")

    def retry(request):
        seen.append([m.to_dict() for m in request.messages])
        return LLMResponse("first answer")

    start(store)
    drive(store, "s", runtime=configured(database, [LLMResponse(SUMMARY), lost, retry, LLMResponse("steered answer")]))
    assert len(seen) == 2 and seen[0] == seen[1]
    plans = [p for p in records_of(store, "op_planned") if p.payload["purpose"] == "primary"]
    assert plans[0].payload["context_version"] == plans[1].payload["context_version"]
    assert digest(plans[0].payload["request"]) == digest(plans[1].payload["request"])
    wire_a, wire_b = [json.loads(plan.encode())["payload"] for plan in plans[:2]]
    assert wire_a["request"] == wire_b["request"]
    assert wire_a["request_digest"] == wire_b["request_digest"]
    assert plans[2].payload["request"]["messages"][-1]["content"] == "late input"
    assert read_state(store, "s")[0].active_turn_id is None


def tool_history():
    return [
        Message("system", "Frozen system"),
        Message("user", "original request"),
        Message(
            "assistant",
            "",
            tool_calls=[{"id": "old", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"old.txt"}'}}],
        ),
        Message("tool", "durable old facts " * 5000, tool_call_id="old"),
        Message("assistant", "recent reply"),
    ]


def micro_runtime(database, root, steps, **kwargs):
    from pathlib import Path

    from vv_agent.microcompaction import MicrocompactionPolicy
    from vv_agent.workspace.local import LocalWorkspaceBackend

    class CountedBackend(LocalWorkspaceBackend):
        def write_text_chunks_exclusive(self, path, chunks):
            count = super().write_text_chunks_exclusive(path, chunks)
            with open_store(database) as counter:
                counter.connection.execute("INSERT INTO artifact_writes VALUES (1)")
            return count

    rt = configured(database, steps, **kwargs)
    rt.config = replace(rt.config, workspace_backend=CountedBackend(Path(root)))
    rt.memory_manager.microcompaction_policy = MicrocompactionPolicy(keep_recent_cycles=1)
    return rt


def micro_recovery_runtime(database, pipe, *, root):
    def hook(point, record):
        if point == "after_microcompact_artifacts":
            pipe.send(("barrier", record.payload))
            assert pipe.recv() == "continue"

    return micro_runtime(database, root, [], hook=hook)


@pytest.mark.persistent_store
def test_micro_artifact_reused_after_kill_before_log_commit(store, database, tmp_path):
    start(store, messages=tool_history())
    store.connection.execute("CREATE TABLE artifact_writes (n integer)")
    proc, pipe = spawn_worker(database, make_runtime=micro_recovery_runtime, root=str(tmp_path))
    try:
        proposed = receive(pipe, "barrier")
        kill(proc, pipe, database)
        assert not records_of(store, "context_compacted")
        rt = micro_runtime(database, str(tmp_path), [LLMResponse("done")])
        drive(store, "s", runtime=rt)
        assert store.connection.execute("SELECT count(*) FROM artifact_writes").fetchone()[0] == 1
        accepted = records_of(store, "context_compacted")
        assert len(accepted) == 1 and accepted[0].payload == proposed
        artifact = accepted[0].payload["replacement"][3]["artifact_ref"]
        assert rt.config.workspace_backend.read_bytes(artifact["path"]) == tool_history()[3].content.encode()
        assert len(records_of(store, "op_planned")) == 1
    finally:
        if proc.is_alive():
            kill(proc, pipe, database)
        else:
            proc.join(5)
            pipe.close()


def test_two_successive_summaries_keep_artifact_and_cursor_evidence(store, database, tmp_path):
    from vv_agent.microcompaction import MicrocompactionPolicy
    from vv_agent.tools.function import function_tool
    from vv_agent.tools.outputs import ToolOutputText
    from vv_agent.types import ToolArtifactRef, ToolCall, ToolExecutionResult, ToolResultCursor
    from vv_agent.workspace.local import LocalWorkspaceBackend

    artifact = ToolArtifactRef(".vv-agent/artifacts/previous.txt", "text/plain", "utf-8", 5, "a" * 64)
    original = tool_history()
    original[3].artifact_ref = artifact
    cursor = ToolResultCursor("read_file", "continued.txt", 7, "b" * 64)
    original[3] = ToolExecutionResult(
        "old",
        original[3].content,
        truncated=True,
        truncation_reason="read_limit",
        original_bytes=len(original[3].content.encode()) + 7,
        visible_bytes=len(original[3].content.encode()),
        cursor=cursor,
    ).to_tool_message()
    original[3].artifact_ref = artifact

    @function_tool
    def more() -> ToolOutputText:
        return ToolOutputText("new facts " * 5000)

    seen = []

    def summary(request):
        seen.append(request)
        return LLMResponse(SUMMARY)

    start(store, messages=original)
    rt = configured(
        database, [summary, LLMResponse("", [ToolCall("new", "more", {})]), summary, LLMResponse("done")], tools=[more]
    )
    rt.config = replace(rt.config, workspace_backend=LocalWorkspaceBackend(tmp_path))
    rt.memory_manager.microcompaction_policy = MicrocompactionPolicy(min_result_chars=999999)

    # Keep the new completed tool block out of the next raw tail by steering after its result.
    def hook(point, record):
        if point == "after_commit" and record.kind == "op_completed" and "/tool/" in (record.operation_id or ""):
            push_fixture_input(store, "s", InboxItem("continue", "steer", {"content": "continue"}, "s/turn/initial"))

    rt.hook = hook
    drive(store, "s", runtime=rt)
    accepted = records_of(store, "context_compacted")
    assert len(accepted) == 2
    assert len(seen) == 2 and "Previous Summary" in seen[1].messages[0].content
    first, second = [r.payload["evidence_manifest"] for r in accepted]
    assert second["artifacts"][: len(first["artifacts"])] == first["artifacts"]
    assert first["artifacts"][0]["artifact_ref"] == artifact.to_dict()
    new_artifact = second["artifacts"][-1]
    assert new_artifact["tool_call_id"] == "new" and new_artifact["tool_name"] == "more"
    assert rt.workspace_backend.read_text(new_artifact["artifact_ref"]["path"]) == "new facts " * 5000
    assert second["cursors"] == first["cursors"]
    assert first["cursors"][0]["cursor"] == cursor.to_dict()
    plans = [r for r in records_of(store, "op_planned") if r.payload["purpose"] == "primary"]
    assert plans[-1].payload["request"]["messages"][1]["metadata"]["_vv_agent_compaction"] == second


@pytest.mark.parametrize(
    "field", ["source_digest", "prefix_ids", "tail_ids", "replacement", "evidence_manifest", "summary_operation_id"]
)
def test_compaction_log_rejects_forged_source_or_replacement(store, database, field):
    from vv_agent.kernel._boundary_hydration import _retain_record_payload, fold_hydrated_records
    from vv_agent.session.reducer import Fold, TransitionError

    start(store)
    drive(store, "s", runtime=configured(database, [LLMResponse(SUMMARY), LLMResponse("done")]))
    raw_log = read_state(store, "s")[1]
    _, hydrated, _ = read_fixture_state(store, "s")
    log = list(hydrated)
    index = next(i for i, row in enumerate(log) if row.record.kind == "context_compacted")
    record = log[index].record
    changes = {
        "source_digest": ("0" * 64, "compaction source mismatch"),
        "prefix_ids": (["forged"], "compaction identities mismatch"),
        "tail_ids": (["forged"], "compaction identities mismatch"),
        "replacement": ([], "replacement differs from accepted receipt"),
        "evidence_manifest": ({"artifacts": [], "cursors": [], "forged": True}, "compaction evidence mismatch"),
        "summary_operation_id": (None, "summary has no adopted result"),
    }
    value, reason = changes[field]
    payload = record.payload | {field: value}
    forged = replace(record, payload=payload)
    # Modify the logical projection while keeping the authenticated S1 body intact.
    _retain_record_payload(forged, record.encode(), payload)
    log[index] = replace(log[index], record=forged)
    with pytest.raises(TransitionError, match=reason):
        fold_hydrated_records(tuple(log), raw_log, Fold, hydration_for_session_store(store, "s"))


def test_rejected_summary_receipt_after_restart_is_not_called_again(store, database):
    class Crash(BaseException):
        pass

    def hook(point, record):
        if point == "after_commit" and record.kind == "op_completed":
            raise Crash

    start(store)
    with pytest.raises(Crash):
        drive(store, "s", runtime=configured(database, [LLMResponse("not a summary")], hook=hook))
    seen = []

    def primary(request):
        seen.extend(request.messages)
        return LLMResponse("done")

    drive(store, "s", runtime=configured(database, [primary]))
    assert seen == [compiled_system(), *history()[1:], Message("user", "go")]
    assert not records_of(store, "context_compacted")
    assert len([r for r in records_of(store, "op_planned") if r.payload["purpose"] == "compaction"]) == 1


def test_summary_provider_failure_keeps_history_and_continues(store, database):
    def unavailable(_request):
        raise TimeoutError("provider unavailable")

    start(store)
    drive(store, "s", runtime=configured(database, [unavailable, unavailable, LLMResponse("done")]))
    assert records_of(store, "turn_ended")[-1].payload["status"] == "completed"
    assert not records_of(store, "context_compacted")
    assert len(records_of(store, "op_unknown")) == 2


def test_summary_input_window_rejects_without_truncating_or_calling(store, database):
    seen = []

    def primary(request):
        seen.extend(request.messages)
        return LLMResponse("done")

    start(store)
    rt = configured(database, [primary])
    rt.memory_manager.model_context_window = 1000
    drive(store, "s", runtime=rt)
    assert seen == [compiled_system(), *history()[1:], Message("user", "go")]
    assert [r.payload["purpose"] for r in records_of(store, "op_planned")] == ["primary"]


def test_summary_is_internal_telemetry_not_an_app_answer(store, database):
    from vv_agent.events import ModelCallCompletedEvent, RunCompletedEvent
    from vv_agent.session.projection import project_records
    from vv_agent.types import ModelCallOperation

    start(store)
    drive(store, "s", runtime=configured(database, [LLMResponse(SUMMARY), LLMResponse("done")]))
    events = project_records(read_state(store, "s")[1], hydration=hydration_for_session_store(store, "s"))
    assert [e.final_output for e in events if isinstance(e, RunCompletedEvent)] == ["done"]
    assert [e.operation for e in events if isinstance(e, ModelCallCompletedEvent)] == [
        ModelCallOperation.MEMORY_COMPACTION,
        ModelCallOperation.AGENT_CYCLE,
    ]


def test_prompt_too_long_does_not_spend_successful_cycle_limit(store, database):
    def too_long(_request):
        raise RuntimeError("maximum context length exceeded")

    start(store)
    rt = configured(database, [too_long, LLMResponse(SUMMARY), LLMResponse("done")])
    rt.config = replace(rt.config, max_cycles=1)
    rt.memory_manager.compact_threshold = 999999
    drive(store, "s", runtime=rt)
    assert records_of(store, "turn_ended")[-1].payload["status"] == "completed"


def test_emergency_resummarizes_previous_summary_with_smaller_raw_tail(store, database):
    def too_long(_request):
        raise RuntimeError("maximum context length exceeded")

    requests = []

    def summary(request):
        requests.append(request)
        return LLMResponse(SUMMARY)

    rt = configured(database, [summary, too_long, too_long, summary, LLMResponse("done")])
    start(
        store,
        messages=[*history(), Message("assistant", "tail one " * 2000), Message("assistant", "tail two " * 2000)],
    )
    rt.memory_manager.keep_recent_messages = 3
    drive(store, "s", runtime=rt)
    records = records_of(store, "context_compacted")
    assert [r.payload["mode"] for r in records] == ["summary", "emergency"]
    assert len(records[1].payload["tail_ids"]) < len(records[0].payload["tail_ids"])
    assert "Compressed Agent Memory" in requests[1].messages[0].content
    assert "tail one" in requests[1].messages[0].content
    assert records_of(store, "turn_ended")[-1].payload["status"] == "completed"


@pytest.mark.parametrize("source", ["manager", "tool_metadata"])
def test_preserve_retention_blocks_micro_but_allows_summary(store, database, tmp_path, source):
    from vv_agent.tools.function import function_tool
    from vv_agent.tools.metadata import ToolMetadata, ToolResultRetention

    @function_tool(
        tool_metadata=ToolMetadata(
            result_retention=(ToolResultRetention.PRESERVE if source == "tool_metadata" else ToolResultRetention.ARCHIVE)
        )
    )
    def protected(path: str) -> str:
        return path

    store.connection.execute("CREATE TABLE artifact_writes (n integer)")
    messages = tool_history()
    messages[2].tool_calls[0]["function"]["name"] = "protected"
    start(store, messages=messages)
    rt = micro_runtime(
        database,
        str(tmp_path),
        [LLMResponse(SUMMARY), LLMResponse("done")],
        tools=[protected],
    )
    if source == "manager":
        rt.memory_manager.tool_result_retentions = {"protected": ToolResultRetention.PRESERVE}
    drive(store, "s", runtime=rt)
    assert [r.payload["mode"] for r in records_of(store, "context_compacted")] == ["summary"]
    assert store.connection.execute("SELECT count(*) FROM artifact_writes").fetchone()[0] == 0
    assert records_of(store, "turn_ended")[-1].payload["status"] == "completed"


def test_invalid_blocks_below_summary_threshold_do_not_prune_or_abort_turn(store, database, tmp_path):
    from vv_agent.memory.token_utils import estimate_message_pressure

    store.connection.execute("CREATE TABLE artifact_writes (n integer)")
    seen = []

    def primary(request):
        seen.extend(request.messages)
        return LLMResponse("done")

    rt = micro_runtime(database, str(tmp_path), [primary])
    messages = tool_history()
    messages.insert(4, Message("tool", messages[3].content, tool_call_id="old"))
    start(store, messages=messages)
    source = [compiled_system(), *messages[1:], Message("user", "go")]
    rt.memory_manager.compact_threshold = estimate_message_pressure([m.to_openai_message() for m in source]) + 1
    drive(store, "s", runtime=rt)
    assert seen == source
    assert not records_of(store, "context_compacted")
    assert store.connection.execute("SELECT count(*) FROM artifact_writes").fetchone()[0] == 0
    assert records_of(store, "turn_ended")[-1].payload["status"] == "completed"


@pytest.mark.parametrize("provider_input", [None, 25, 5000])
def test_capacity_uses_only_a_matching_primary_prefix(store, database, monkeypatch, provider_input):
    from vv_agent.session import compaction

    observed = []
    original = compaction.estimate_message_pressure

    def observe(messages, *, model):
        observed.append([message["role"] for message in messages])
        return original(messages, model=model)

    monkeypatch.setattr(compaction, "estimate_message_pressure", observe)
    usage = {} if provider_input is None else {"prompt_tokens": provider_input, "completion_tokens": 12}
    requests = []

    def respond(request):
        requests.append(request.metadata["purpose"])
        if request.metadata["purpose"] == "compaction":
            return LLMResponse(SUMMARY)
        return LLMResponse("response", raw={"usage": usage})

    start(store, messages=[Message("system", "Frozen system"), Message("user", "task"), Message("assistant", "facts " * 300)])
    rt = runtime(database, [respond] * 5)
    rt.config = replace(
        rt.config,
        no_tool_policy="continue",
        max_cycles=2,
        initial_messages=[Message("user", "task"), Message("assistant", "facts " * 300)],
    )
    rt.memory_manager = MemoryManager(model="scripted", compact_threshold=1500, keep_recent_messages=1)
    assert drive(wrap_fixture_store(store), "s", runtime=rt)
    assert requests.count("primary") == 2
    assert ("compaction" in requests) is (provider_input == 5000)
    assert (["assistant", "user"] in observed) is (provider_input is not None), observed


@pytest.mark.parametrize("change", ["same", "edited", "model", "selection", "replacement", "strict", "failed", "missing"])
def test_primary_capacity_invalidates_untrusted_prefix(change):
    from types import SimpleNamespace
    from typing import Any

    from vv_agent.kernel._compaction_phase import _measured_prefix
    from vv_agent.kernel._state import Attempt, Operation

    original = Message("user", "keep this prefix")
    request = {"model": "qwen4-max", "messages": [original.to_dict()]}
    plan: Any = SimpleNamespace(record_id="plan", _payload={"request": request})
    usage = {} if change == "missing" else {"prompt_tokens": 87, "completion_tokens": 11}
    receipt: Any = SimpleNamespace(_payload={"usage": usage, "result": {"error_code": "failed"} if change == "failed" else {}})
    attempt = Attempt(plan=plan, result=receipt, state="completed", context="normal")
    primary = Operation("turn", "model", selected_attempt=1, attempts={1: attempt})
    rows = [SimpleNamespace(record=plan)]
    if change in {"selection", "replacement"}:
        rows.append(
            SimpleNamespace(
                record=SimpleNamespace(
                    record_id="later",
                    kind="input_applied" if change == "selection" else "context_compacted",
                    _payload={"input": {"kind": "model_selection"}},
                )
            )
        )
    driver = SimpleNamespace(state=SimpleNamespace(strict_policy=change == "strict"), records=rows)
    source = [Message("user", "changed") if change == "edited" else original, Message("tool", "大" * 4000)]
    model = "qwen4-35b-a3b" if change == "model" else "qwen4-max"
    assert _measured_prefix(driver, source, model, [primary]) == ((1, 87) if change == "same" else None)
