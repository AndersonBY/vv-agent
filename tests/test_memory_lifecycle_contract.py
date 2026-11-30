from __future__ import annotations

import json
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from support import FixedModelProvider, ModelMapProvider, model_call_context
from support.compaction import run_model_turn
from support.kernel_runtime import KernelRuntime

from vv_agent import Agent, RunConfig, Runner
from vv_agent.config import ResolvedModelConfig
from vv_agent.events import MemoryCompactCompleted, MemoryCompactStarted
from vv_agent.llm import LlmRequest, ScriptedLLM
from vv_agent.memory import (
    COMPACT_MARKER_OPENING,
    MemoryManager,
    MemoryProviderResult,
    MemorySaveResult,
    SessionMemory,
    SessionMemoryConfig,
    SessionMemoryEntry,
)
from vv_agent.memory.manager import build_memory_manager
from vv_agent.microcompaction import MicrocompactionPolicy
from vv_agent.model_settings import ModelSettings
from vv_agent.prompt import build_raw_system_prompt_bundle
from vv_agent.runtime.context import ExecutionContext
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import build_default_registry
from vv_agent.types import AgentStatus, AgentTask, LLMResponse, Message
from vv_agent.workspace import MemoryWorkspaceBackend

_FIXTURE_PATH = Path(__file__).parent / "fixtures" / "parity" / "memory_lifecycle.json"
_CONTRACT = json.loads(_FIXTURE_PATH.read_text(encoding="utf-8"))


def _summary_payload() -> str:
    return json.dumps(
        {
            "summary_version": "2.0",
            "original_user_messages": ["original"],
            "user_constraints": [],
            "decisions": [],
            "files_examined_or_modified": [],
            "errors_and_fixes": [],
            "progress": ["done"],
            "key_facts": [],
            "open_issues": [],
            "current_work_state": "done",
            "next_steps": [],
        },
        ensure_ascii=False,
    )


@pytest.mark.parametrize(
    "case",
    _CONTRACT["capacity_contract"]["cases"],
    ids=[case["name"] for case in _CONTRACT["capacity_contract"]["cases"]],
)
def test_runtime_resolves_memory_capacity_from_contract_cases(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capacity = _CONTRACT["capacity_contract"]
    inputs = case["input"]
    expected = case["expected"]
    monkeypatch.setattr(
        "vv_agent.memory.manager.resolve_model_token_limits",
        lambda _model: (None, None),
    )
    metadata: dict[str, Any] = {
        "model_context_window": inputs["model_context_window"],
        "model_max_output_tokens": inputs["model_max_output_tokens"],
        "autocompact_buffer_tokens": inputs["autocompact_buffer_tokens"],
        "session_memory_enabled": False,
    }
    if inputs["task_metadata_reserved_output_tokens"] is not None:
        metadata["reserved_output_tokens"] = inputs["task_metadata_reserved_output_tokens"]
    settings = (
        ModelSettings(max_tokens=inputs["effective_model_max_tokens"])
        if inputs["effective_model_max_tokens"] is not None
        else None
    )
    task = AgentTask(
        task_id=case["name"],
        model="capacity-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="run",
        memory_compact_threshold=inputs["configured_threshold"],
        model_settings=settings,
        metadata=metadata,
    )
    ctx = ExecutionContext(metadata={"_vv_agent_model_settings": settings} if settings is not None else {})
    runtime = KernelRuntime(
        llm_client=ScriptedLLM(),
        tool_registry=build_default_registry(),
        default_workspace=tmp_path,
    )

    manager = build_memory_manager(tool_registry=runtime.tool_registry, task=task, workspace_path=tmp_path, ctx=ctx)

    assert manager.compact_threshold == inputs["configured_threshold"]
    assert manager.model_context_window == inputs["model_context_window"]
    assert manager.model_max_output_tokens == inputs["model_max_output_tokens"]
    assert manager.reserved_output_tokens == expected["reserved_output_tokens"]
    assert manager.reserved_output_source == expected["reserved_output_source"]
    assert manager.autocompact_buffer_tokens == capacity["autocompact_buffer_tokens_default"]
    assert manager.autocompact_threshold == expected["effective_threshold"]
    assert manager.microcompact_trigger_threshold == expected["microcompact_threshold"]


def test_omitted_memory_compact_threshold_defaults_match_contract() -> None:
    expected = _CONTRACT["capacity_contract"]["configured_default_threshold"]
    task = AgentTask(
        task_id="default-capacity",
        model="capacity-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="run",
    )
    restored = AgentTask.from_dict(
        {
            "task_id": "restored-default-capacity",
            "model": "capacity-model",
            "prompt_bundle": build_raw_system_prompt_bundle("system").to_dict(),
            "user_prompt": "run",
            "microcompaction_policy": MicrocompactionPolicy().to_dict(),
        }
    )

    assert task.memory_compact_threshold == expected
    assert restored.memory_compact_threshold == expected
    assert MemoryManager().compact_threshold == expected


@pytest.mark.parametrize(
    "case",
    _CONTRACT["capacity_contract"]["context_window_resolution"]["cases"],
    ids=[case["name"] for case in _CONTRACT["capacity_contract"]["context_window_resolution"]["cases"]],
)
def test_runtime_context_window_resolution_matches_contract(
    case: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = case["input"]
    monkeypatch.setattr(
        "vv_agent.memory.manager.resolve_model_token_limits",
        lambda _model: (inputs["resolved_model_context_window"], 32_000),
    )
    task = AgentTask(
        task_id=case["name"],
        model="capacity-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="run",
        metadata={
            "model_context_window": inputs["task_metadata_model_context_window"],
            "session_memory_enabled": False,
        },
    )
    runtime = KernelRuntime(
        llm_client=ScriptedLLM(),
        tool_registry=build_default_registry(),
        default_workspace=tmp_path,
    )

    manager = build_memory_manager(tool_registry=runtime.tool_registry, task=task, workspace_path=tmp_path)

    assert manager.model_context_window == case["expected_model_context_window"]


def test_runtime_routes_summary_through_configured_backend_model_pair(tmp_path: Path) -> None:
    contract = _CONTRACT["summary_route"]
    requests: list[LlmRequest] = []

    def summarize(request: LlmRequest) -> LLMResponse:
        requests.append(request)
        return LLMResponse(content=_summary_payload())

    summary_llm = ScriptedLLM(steps=[summarize])
    resolved = ResolvedModelConfig(
        backend=contract["backend"],
        requested_model=contract["model"],
        selected_model=contract["model"],
        model_id=contract["model"],
        endpoint_options=[],
    )
    model_provider = ModelMapProvider(
        routes={
            contract["model"]: (summary_llm, resolved),
            "main-model": (
                ScriptedLLM([LLMResponse("done")]),
                ResolvedModelConfig(
                    backend="test",
                    requested_model="main-model",
                    selected_model="main-model",
                    model_id="main-model",
                    endpoint_options=[],
                ),
            ),
        },
        default_model=contract["model"],
    )
    runtime = KernelRuntime(
        llm_client=ScriptedLLM(steps=[LLMResponse(content="done")]),
        model_provider=model_provider,
        tool_registry=build_default_registry(),
        default_workspace=tmp_path,
    )
    task = AgentTask(
        task_id="memory_route",
        model="main-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="continue",
        initial_messages=[
            Message(role="system", content="system"),
            Message(role="user", content="u " * 1000),
            Message(role="assistant", content="a " * 1000),
            Message(role="user", content="c" * 160),
        ],
        max_cycles=1,
        no_tool_policy="finish",
        memory_compact_threshold=40,
        metadata={
            "memory_summary_backend": contract["backend"],
            "memory_summary_model": contract["model"],
            "model_context_window": 4000,
            "memory_keep_recent_messages": 1,
            "reserved_output_tokens": 10,
            "autocompact_buffer_tokens": 10,
            "session_memory_enabled": False,
        },
    )

    result = runtime.run(task)

    assert result.status == AgentStatus.COMPLETED
    assert set(model_provider.resolved_models) == {"main-model", contract["model"]}
    assert [request.model for request in requests] == [contract["request_model"]]


def test_runtime_routes_session_extraction_through_its_own_backend_model_pair(
    tmp_path: Path,
) -> None:
    contract = _CONTRACT["session_extraction_route"]
    extraction_requests: list[LlmRequest] = []
    primary_requests: list[LlmRequest] = []

    def extract(request: LlmRequest) -> LLMResponse:
        extraction_requests.append(request)
        return LLMResponse(content='[{"category":"decision","content":"route extraction separately","importance":8}]')

    def answer(request: LlmRequest) -> LLMResponse:
        primary_requests.append(request)
        return LLMResponse("done")

    extraction_llm = ScriptedLLM(steps=[extract])
    resolved = ResolvedModelConfig(
        backend=contract["backend"],
        requested_model=contract["model"],
        selected_model=contract["model"],
        model_id=contract["model"],
        endpoint_options=[],
    )
    model_provider = ModelMapProvider(
        routes={
            contract["model"]: (extraction_llm, resolved),
            "main-model": (
                ScriptedLLM([answer, answer]),
                ResolvedModelConfig(
                    backend="test",
                    requested_model="main-model",
                    selected_model="main-model",
                    model_id="main-model",
                    endpoint_options=[],
                ),
            ),
        },
        default_model=contract["model"],
    )

    agent = Agent("memory-route", build_raw_system_prompt_bundle("system"), model="main-model")
    config = RunConfig(
        model_provider=model_provider,
        workspace=tmp_path,
        max_cycles=1,
        no_tool_policy="finish",
        session_memory_enabled=True,
        metadata={
            "session_memory_min_tokens": 250,
            "session_memory_min_text_messages": 1,
            "session_memory_extraction_backend": contract["backend"],
            "session_memory_extraction_model": contract["model"],
            "model_context_window": 20_000,
            "reserved_output_tokens": 0,
            "autocompact_buffer_tokens": 0,
        },
    )

    driver = SessionDriver()
    sid = "session_memory_route"
    try:
        driver.create(sid, str(tmp_path))
        result = driver.start(sid, agent, config, "remember this decision. " * 100, input_id="first").result(timeout=30)
        follow_up = driver.start(sid, agent, config, "continue", input_id="second").result(timeout=30)
        saved = [
            row.record
            for row in driver.store.read(sid).records
            if row.record.kind == "boundary_recorded" and row.record.payload["stage"] == "session_memory_saved"
        ]
    finally:
        driver.close()

    assert result.status == AgentStatus.COMPLETED, result.raw_result.error
    assert follow_up.status == AgentStatus.COMPLETED, follow_up.raw_result.error
    assert set(model_provider.resolved_models) == {"main-model", contract["model"]}
    assert [request.model for request in extraction_requests] == [contract["request_model"]]
    assert extraction_requests[0].metadata["vv_session"]["model_binding"]["backend"] == contract["backend"]
    assert extraction_requests[0].tools == []
    assert [request.model for request in primary_requests] == ["main-model", "main-model"]
    first, second = (request.messages[0].content for request in primary_requests)
    assert "route extraction separately" not in first
    assert second.count("route extraction separately") == 1
    assert len(saved) == 1 and "route extraction separately" not in saved[0].encode().decode()
    assert not (tmp_path / ".memory").exists()


class RecordingMemoryProvider:
    def __init__(self, *, fail_before: bool = False, fail_after: bool = False) -> None:
        self.fail_before = fail_before
        self.fail_after = fail_after
        self.started: list[Any] = []
        self.completed: list[Any] = []

    def search(self, request):
        del request
        return []

    def save(self, request):
        del request
        return MemorySaveResult()

    def before_compact(self, event):
        self.started.append(event)
        if self.fail_before:
            raise RuntimeError("before exploded")
        return MemoryProviderResult(metadata={"phase": "before"})

    def after_compact(self, event):
        self.completed.append(event)
        if self.fail_after:
            raise RuntimeError("after exploded")


def _ptl_memory_manager() -> MemoryManager:
    return MemoryManager(
        compact_threshold=10_000,
        keep_recent_messages=1,
        model="main-model",
        model_context_window=20_000,
        reserved_output_tokens=0,
        autocompact_buffer_tokens=0,
        summary_callback=lambda _prompt, _backend, _model: _summary_payload(),
    )


def _ptl_task() -> AgentTask:
    return AgentTask(
        task_id="memory_ptl",
        model="main-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="continue",
        no_tool_policy="finish",
    )


def test_ptl_forced_and_emergency_attempts_notify_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = _CONTRACT["provider_attempts"]
    emitted: list[Any] = []
    provider = RecordingMemoryProvider()
    emergency_drop_ratios: list[float] = []
    original_emergency_compact = MemoryManager.emergency_compact

    def tracking_emergency_compact(self, messages, *, cycle_index=None, drop_ratio=0.2):
        emergency_drop_ratios.append(drop_ratio)
        return original_emergency_compact(
            self,
            messages,
            cycle_index=cycle_index,
            drop_ratio=drop_ratio,
        )

    monkeypatch.setattr(MemoryManager, "emergency_compact", tracking_emergency_compact)

    def prompt_too_long(_request: LlmRequest) -> LLMResponse:
        raise RuntimeError("Prompt is too long for this model")

    runner = partial(
        run_model_turn,
        llm=ScriptedLLM(
            steps=[
                prompt_too_long,
                prompt_too_long,
                LLMResponse(content="done"),
            ]
        ),
        tool_registry=build_default_registry(),
    )
    result = runner(
        task=_ptl_task(),
        messages=[
            Message(role="system", content="system"),
            Message(role="user", content="first " * 1000),
            Message(role="assistant", content="working " * 1000),
            Message(role="user", content="continue"),
        ],
        memory_manager=_ptl_memory_manager(),
        ctx=model_call_context(
            event_handler=emitted.append,
            metadata={
                "_vv_agent_memory_providers": [provider],
                "_vv_agent_run_id": "run_memory",
                "_vv_agent_trace_id": "trace_memory",
                "_vv_agent_agent_name": "assistant",
            },
        ),
    )
    next_messages = result.messages
    cycle = result.cycles[0]

    assert cycle.memory_compacted is True
    assert next_messages[-1].content == "done"
    assert len(provider.started) == contract["started_count"]
    assert len(provider.completed) == contract["completed_count"]
    assert [event.type for event in emitted] == [
        "memory_compact_started",
        "memory_compact_completed",
        "memory_compact_started",
        "memory_compact_completed",
    ]
    assert emitted[0].metadata["memory_provider_results"]["RecordingMemoryProvider"] == contract["result_metadata"]
    assert emergency_drop_ratios == []  # The kernel logs emergency summary operations.
    assert [event.trigger for event in provider.started] == ["prompt_too_long", "prompt_too_long"]
    assert [event.mode for event in provider.completed] == ["summary", "summary"]
    assert [event.changed for event in provider.completed] == [True, True]


def _microcompact_messages(recent_tool_chars: int = 800) -> list[Message]:
    return [
        Message(role="system", content="system"),
        Message(role="user", content="start"),
        Message(
            role="assistant",
            content="old tool call",
            tool_calls=[
                {
                    "id": "call_old",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        ),
        Message(role="tool", content="你" * 800, tool_call_id="call_old"),
        Message(role="assistant", content="cycle two"),
        Message(role="user", content="continue"),
        Message(
            role="assistant",
            content="recent tool call",
            tool_calls=[
                {
                    "id": "call_recent",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        ),
        Message(role="tool", content="好" * recent_tool_chars, tool_call_id="call_recent"),
    ]


@pytest.mark.parametrize(
    ("messages", "expected_mode", "expected_changed"),
    [
        (_microcompact_messages(), "micro", True),
        (
            [
                Message(role="system", content="system"),
                Message(role="user", content="continue"),
            ],
            "none",
            False,
        ),
    ],
    ids=["same-count-content-change", "trigger-without-change"],
)
def test_preemptive_compaction_producer_reports_content_aware_outcome(
    messages: list[Message],
    expected_mode: str,
    expected_changed: bool,
) -> None:
    emitted: list[Any] = []
    manager = MemoryManager(
        compact_threshold=4_000,
        model="main-model",
        model_context_window=4_000,
        model_max_output_tokens=1_000,
        reserved_output_tokens=0,
        reserved_output_source="task_metadata",
        autocompact_buffer_tokens=0,
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
    )
    runner = partial(
        run_model_turn,
        llm=ScriptedLLM(steps=[LLMResponse(content="done")]),
        tool_registry=build_default_registry(),
    )

    result = runner(
        task=_ptl_task(),
        messages=[replace(m, content=m.content * 3) if m.tool_call_id == "call_old" else m for m in messages],
        memory_manager=manager,
        ctx=model_call_context(event_handler=emitted.append),
    )
    next_messages = result.messages

    if not expected_changed:
        assert emitted == []
        assert next_messages[-1].content == "done"
        return

    started, completed = emitted
    assert started.trigger == "micro_threshold"
    assert started.effective_threshold == 4_000
    assert started.microcompact_threshold == 3_000
    assert completed.mode == expected_mode
    assert completed.changed is expected_changed
    assert completed.before_count == completed.after_count
    if expected_changed:
        assert any(message.content.startswith(COMPACT_MARKER_OPENING) for message in next_messages)


def test_preemptive_microcompact_runs_before_optional_warning() -> None:
    contract = _CONTRACT["compaction_events"]["simultaneous_warning_and_microcompact"]
    emitted: list[Any] = []
    manager = MemoryManager(
        compact_threshold=4_000,
        model="main-model",
        model_context_window=4_000,
        reserved_output_tokens=0,
        reserved_output_source="task_metadata",
        autocompact_buffer_tokens=0,
        include_memory_warning=True,
        language="en-US",
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
    )
    runner = partial(
        run_model_turn,
        llm=ScriptedLLM(steps=[LLMResponse(content="done")]),
        tool_registry=build_default_registry(),
    )

    result = runner(
        task=_ptl_task(),
        messages=[replace(m, content=m.content * 3) if m.tool_call_id == "call_old" else m for m in _microcompact_messages()],
        memory_manager=manager,
        ctx=model_call_context(event_handler=emitted.append),
    )
    next_messages = result.messages

    assert contract["order"] == [
        "microcompact_eligible_old_tool_results",
        "recalculate_effective_length",
        "append_memory_warning_only_if_post_microcompact_length_remains_eligible",
    ]
    assert any(message.content.startswith(COMPACT_MARKER_OPENING) for message in next_messages)
    assert all("current memory usage has exceeded" not in message.content for message in next_messages)
    completed = emitted[-1]
    assert completed.mode == "micro"
    assert completed.changed is True


@pytest.mark.parametrize(
    ("initial_usage", "expected_mode", "expected_warning"),
    [(3_800, "micro", False), (4_200, "structural", True)],
)
def test_public_memory_manager_microcompacts_before_warning_on_both_threshold_paths(
    initial_usage: int,
    expected_mode: str,
    expected_warning: bool,
) -> None:
    manager = MemoryManager(
        compact_threshold=4_000,
        keep_recent_messages=2,
        model="main-model",
        model_context_window=4_000,
        reserved_output_tokens=0,
        autocompact_buffer_tokens=0,
        include_memory_warning=True,
        language="en-US",
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
        recovery_tool_available=True,
    )

    result = manager.compact_with_result(
        _microcompact_messages(),
        cycle_index=4,
        total_tokens=initial_usage,
    )

    assert result.changed is True
    assert result.mode == expected_mode
    assert any(message.content.startswith(COMPACT_MARKER_OPENING) for message in result.messages)
    assert any("current memory usage has exceeded" in message.content for message in result.messages) is expected_warning


def test_microcompaction_preserves_provider_usage_baseline_for_full_compaction() -> None:
    summary_calls: list[str] = []

    def summarize(prompt: str, backend: str | None, model: str | None) -> str:
        del backend, model
        summary_calls.append(prompt)
        return _summary_payload()

    manager = MemoryManager(
        compact_threshold=4_000,
        keep_recent_messages=2,
        model="main-model",
        model_context_window=4_000,
        reserved_output_tokens=0,
        autocompact_buffer_tokens=0,
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
        recovery_tool_available=True,
        summary_callback=summarize,
    )

    result = manager.compact_with_result(
        _microcompact_messages(),
        cycle_index=4,
        total_tokens=10_000,
    )

    assert result.archived_count == 1
    assert result.mode == "summary"
    assert len(summary_calls) == 1


def test_public_memory_manager_reports_structural_as_stronger_than_microcompact() -> None:
    messages = _microcompact_messages()
    messages.insert(2, Message(role="assistant", content=""))
    manager = MemoryManager(
        compact_threshold=4_000,
        model="main-model",
        model_context_window=4_000,
        reserved_output_tokens=0,
        autocompact_buffer_tokens=0,
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
        recovery_tool_available=True,
    )

    result = manager.compact_with_result(
        messages,
        cycle_index=4,
        total_tokens=3_800,
    )

    assert result.changed is True
    assert result.mode == "structural"
    assert any(message.content.startswith(COMPACT_MARKER_OPENING) for message in result.messages)
    assert all(message.role != "assistant" or message.content for message in result.messages)


def test_public_memory_manager_keeps_warning_when_post_microcompact_usage_requires_it() -> None:
    messages = _microcompact_messages(recent_tool_chars=8_000)
    manager = MemoryManager(
        compact_threshold=4_000,
        model_context_window=4_000,
        reserved_output_tokens=0,
        autocompact_buffer_tokens=0,
        include_memory_warning=True,
        language="en-US",
        microcompaction_policy=MicrocompactionPolicy(
            keep_recent_cycles=1,
            min_result_chars=500,
        ),
        workspace_backend=MemoryWorkspaceBackend(),
        recovery_tool_available=True,
    )
    plan = manager.plan_microcompaction(
        messages,
        cycle_index=4,
        current_tokens=3_800,
    )
    assert plan is not None
    applied = manager.apply_microcompaction(messages, plan=plan)
    assert applied.archived_count == 1
    post_tokens = manager._calculate_message_length(applied.messages)
    assert post_tokens > 900
    full_threshold = post_tokens + 100
    manager.compact_threshold = full_threshold
    manager.model_context_window = full_threshold

    result = manager.compact_with_result(
        messages,
        cycle_index=4,
        total_tokens=full_threshold,
    )

    assert result.changed is True
    assert result.mode == "structural"
    assert any(message.content.startswith(COMPACT_MARKER_OPENING) for message in result.messages)
    assert any("current memory usage has exceeded" in message.content for message in result.messages)


def test_runner_memory_provider_runtime_payload_and_journal_share_identity(
    tmp_path: Path,
) -> None:
    requests: list[LlmRequest] = []

    def summarize(request: LlmRequest) -> LLMResponse:
        requests.append(request)
        return LLMResponse(content=_summary_payload())

    def finish(request: LlmRequest) -> LLMResponse:
        requests.append(request)
        return LLMResponse(content="done")

    llm = ScriptedLLM(steps=[summarize, finish])

    resolved = ResolvedModelConfig(
        backend="test",
        requested_model="capacity-model",
        selected_model="capacity-model",
        model_id="capacity-model",
        endpoint_options=[],
        context_length=64_000,
        max_output_tokens=8_192,
    )
    model_provider = FixedModelProvider(llm, resolved)

    provider = RecordingMemoryProvider()
    observed_events: list[Any] = []
    observer_order: list[str] = []

    def typed_observer(event: Any) -> None:
        if isinstance(event, (MemoryCompactStarted, MemoryCompactCompleted)):
            observed_events.append(event)
            observer_order.append(event.type)
        if isinstance(event, MemoryCompactStarted):
            raise RuntimeError("typed memory observer failed")

    result = Runner.run_sync(
        Agent(
            name="capacity-agent",
            instructions="Finish.",
            model="capacity-model",
            metadata={"model_context_window": 0},
        ),
        "finish",
        run_config=RunConfig(
            workspace=tmp_path,
            model_provider=model_provider,
            no_tool_policy="finish",
            initial_messages=[
                Message(role="user", content="token " * 50_000),
                Message(role="assistant", content="working"),
            ],
            memory_providers=[provider],
            stream=typed_observer,
        ),
    )

    assert result.status == AgentStatus.COMPLETED
    assert requests[-1].metadata["model_context_window"] == 64_000
    assert provider.started[0].model_context_window == 64_000
    for provider_events, event_type in (
        (provider.started, MemoryCompactStarted),
        (provider.completed, MemoryCompactCompleted),
    ):
        observed = [event for event in observed_events if isinstance(event, event_type)]
        journal_events = [event for event in result.events if isinstance(event, event_type)]
        assert len(observed) == len(provider_events) == len(journal_events) == 1
        provider_event = provider_events[0]
        assert observed[0].event_id == provider_event.event_id
        assert observed[0].created_at == provider_event.created_at
        assert journal_events[0].event_id == provider_event.event_id
        assert journal_events[0].created_at == provider_event.created_at
    assert observer_order == [
        "memory_compact_started",
        "memory_compact_completed",
    ]


def test_direct_runtime_memory_logs_are_emitted_and_observer_failures_are_isolated(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    runtime_logs: list[str] = []

    def runtime_observer(event: Any) -> None:
        runtime_logs.append(event.type)
        if isinstance(event, MemoryCompactStarted):
            raise RuntimeError("direct memory observer failed")

    runtime = KernelRuntime(
        llm_client=ScriptedLLM(
            steps=[
                LLMResponse(content=_summary_payload()),
                LLMResponse(content="done"),
            ]
        ),
        tool_registry=build_default_registry(),
        default_workspace=tmp_path,
        event_handler=runtime_observer,
    )
    task = AgentTask(
        task_id="direct-memory-observer",
        model="capacity-model",
        prompt_bundle=build_raw_system_prompt_bundle("system"),
        user_prompt="finish",
        initial_messages=[
            Message(role="user", content="u" * 120),
            Message(role="assistant", content="a" * 120),
            Message(role="user", content="c" * 120),
        ],
        max_cycles=1,
        no_tool_policy="finish",
        memory_compact_threshold=40,
        metadata={
            "model_context_window": 4000,
            "memory_keep_recent_messages": 1,
            "reserved_output_tokens": 10,
            "autocompact_buffer_tokens": 10,
            "session_memory_enabled": False,
        },
    )

    result = runtime.run(task)

    assert result.status == AgentStatus.COMPLETED
    assert runtime_logs.count("memory_compact_started") == 1
    assert runtime_logs.count("memory_compact_completed") == 1
    assert "direct memory observer failed" not in caplog.text


def test_memory_provider_attempt_errors_are_fail_open() -> None:
    contract = _CONTRACT["provider_attempts"]
    emitted: list[Any] = []
    provider = RecordingMemoryProvider(fail_before=True, fail_after=True)
    runner = partial(
        run_model_turn,
        llm=ScriptedLLM(steps=[LLMResponse(content="done")]),
        tool_registry=build_default_registry(),
    )

    with pytest.warns(RuntimeWarning) as warnings:
        result = runner(
            task=_ptl_task(),
            messages=[
                Message(role="system", content="system"),
                Message(role="user", content="u " * 1000),
                Message(role="assistant", content="a " * 1000),
                Message(role="user", content="c" * 120),
            ],
            memory_manager=MemoryManager(
                compact_threshold=40,
                model="main-model",
                model_context_window=4000,
                keep_recent_messages=1,
                reserved_output_tokens=10,
                autocompact_buffer_tokens=10,
                summary_callback=lambda _prompt, _backend, _model: _summary_payload(),
            ),
            ctx=model_call_context(
                event_handler=emitted.append,
                metadata={
                    "_vv_agent_memory_providers": [provider],
                },
            ),
        )
        next_messages = result.messages
        cycle = result.cycles[0]

    assert len(warnings) == 2
    assert cycle.memory_compacted is True
    assert next_messages[-1].content == "done"
    before_error = emitted[0].metadata["memory_provider_errors"][0]
    after_error = emitted[1].metadata["memory_provider_errors"][0]
    assert before_error["stage"] == contract["before_error"]["stage"]
    assert before_error["error"] == contract["before_error"]["error"]
    assert after_error["stage"] == contract["after_error"]["stage"]
    assert after_error["error"] == contract["after_error"]["error"]


def test_session_memory_compaction_does_not_refresh_the_current_prompt() -> None:
    contract = _CONTRACT["session_memory"]
    session_memory = SessionMemory(SessionMemoryConfig())
    session_memory.state.entries = [SessionMemoryEntry("decision", contract["stale_fact"], source_cycle=1)]
    manager = MemoryManager(
        compact_threshold=40,
        model="main-model",
        model_context_window=4000,
        keep_recent_messages=1,
        reserved_output_tokens=10,
        autocompact_buffer_tokens=10,
        base_system_prompt="system",
        session_memory=session_memory,
        summary_callback=lambda _prompt, _backend, _model: _summary_payload(),
    )
    messages = [
        Message(role="system", content="system"),
        Message(role="user", content="u " * 1000),
        Message(role="assistant", content="a " * 1000),
        Message(role="user", content="c" * 120),
    ]
    session_memory.state.entries = [SessionMemoryEntry("decision", contract["fresh_fact"], source_cycle=2)]

    compacted, changed = manager.compact(messages, cycle_index=3, force=True)
    expected_baseline = manager._calculate_message_length(compacted)

    assert changed is True
    assert session_memory.state.initialized is contract["initialized_after_compaction"]
    assert session_memory.state.tokens_at_last_extraction == expected_baseline
    assert contract["fresh_fact"] not in compacted[0].content


@pytest.mark.parametrize("case", _CONTRACT["emergency_cases"], ids=lambda case: case["name"])
def test_emergency_requires_summary_before_removing_more_tail(case: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from support.compaction import assert_case, case_manager, messages

    manager, captured = case_manager(case, monkeypatch)
    original = messages(case["input"]["messages"])
    result = manager.emergency_compact(original, cycle_index=1000, drop_ratio=case["input"]["drop_ratio"])
    assert_case(case, result, result != original, captured)


def test_prune_only_keeps_complete_history_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    from support.compaction import messages, prune_case_manager

    case = _CONTRACT["summary_pipeline"]["prune_only_case"]
    manager = prune_case_manager(case, monkeypatch)
    result = manager.compact_with_result(messages(case["input"]["messages"]), cycle_index=case["input"]["cycle_index"])
    expected = case["expected"]
    assert [m.to_dict() for m in result.messages] == expected["messages"]
    for key in ("mode", "changed", "archived_count", "reclaimed_tokens"):
        assert getattr(result, key) == expected[key]


def test_summary_input_window_too_small_has_no_dispatch(tmp_path: Path) -> None:
    from support.compaction import fixture, messages

    case = next(
        case
        for case in fixture("memory_local")["summary_compaction"]["cases"]
        if case["name"] == "summarizer_failure_preserves_history"
    )
    requests = []
    resolved = ResolvedModelConfig(
        backend="test",
        requested_model="small-summary",
        selected_model="small-summary",
        model_id="small-summary",
        endpoint_options=[],
        context_length=10,
    )
    llm = ScriptedLLM(steps=[lambda request: requests.append(request) or LLMResponse(content=_summary_payload())])
    runtime = KernelRuntime(
        llm_client=llm,
        model_provider=FixedModelProvider(llm, resolved),
        tool_registry=build_default_registry(),
        default_workspace=tmp_path,
    )
    ctx = model_call_context(metadata={"_vv_agent_active_cycle_index": 1})
    task = _ptl_task()
    task.metadata.update(
        memory_summary_model="small-summary",
        memory_keep_recent_messages=case["input"]["keep_recent_messages"],
        model_context_window=100000,
        reserved_output_tokens=0,
    )
    manager = build_memory_manager(tool_registry=runtime.tool_registry, task=task, workspace_path=tmp_path, ctx=ctx)
    original = messages(case["input"]["messages"])
    manager.recovery_tool_available = True
    output, changed = manager.compact(original, force=True)
    assert output == original and not changed
    assert requests == []
