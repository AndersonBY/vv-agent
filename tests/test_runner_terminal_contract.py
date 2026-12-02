from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from threading import Event
from typing import Any

import pytest

from vv_agent import Agent, RunBudgetLimits, RunConfig, Runner, output_guardrail
from vv_agent.event_store import RunEventReplayQuery
from vv_agent.events import RunEvent
from vv_agent.guardrails import GuardrailResult
from vv_agent.llm import ScriptedLLM
from vv_agent.model import ScriptedModelProvider
from vv_agent.runtime import CancellationToken
from vv_agent.session import surfaces
from vv_agent.tools import build_default_registry
from vv_agent.types import AgentStatus, CompletionReason, LLMResponse, ToolCall, ToolDirective, ToolExecutionResult

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "parity" / "runner_terminal.json"
TERMINAL_TYPES = {"run_completed", "run_failed", "run_cancelled"}


def _contract() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_bytes())


def _agent(
    *,
    output_guardrails=None,
    final_message: str = "done",
) -> tuple[Agent, ScriptedModelProvider]:
    llm = ScriptedLLM(steps=[LLMResponse(content=final_message)])
    return (
        Agent(
            name="terminal-agent",
            instructions="Finish.",
            model="terminal-model",
            output_guardrails=list(output_guardrails or []),
        ),
        ScriptedModelProvider(
            backend="test",
            default_model="terminal-model",
            llm=llm,
        ),
    )


def test_session_persists_before_the_only_success_terminal() -> None:
    expected = _contract()["success_with_session"]
    agent, _ = _agent()
    registry = build_default_registry()
    registry.register_tool(
        "handoff_result",
        lambda _context, _arguments: ToolExecutionResult(tool_call_id="", content="done", directive=ToolDirective.FINISH),
        "Return the delegated result.",
    )
    provider = ScriptedModelProvider.from_steps(
        "test",
        "terminal-model",
        [LLMResponse(content="done", tool_calls=[ToolCall(id="result", name="handoff_result", arguments={})])],
    )
    result = Runner.run_sync(
        agent,
        "go",
        run_config=RunConfig(
            model_provider=provider,
            tool_registry_factory=lambda: registry,
        ),
    )
    types = [event.type for event in result.events]

    assert types[-len(expected["tail"]) :] == expected["tail"]
    assert [event.type for event in result.events if event.type in TERMINAL_TYPES] == [expected["terminal"]]
    assert result.status.value == expected["status"]
    assert result.completion_reason == CompletionReason(expected["completion_reason"])


def test_output_guardrail_block_short_circuits_and_owns_final_terminal() -> None:
    expected = _contract()["output_guardrail_block"]
    later_calls = 0

    @output_guardrail
    def block(_context, _output):
        return GuardrailResult.block(str(expected["error"]))

    @output_guardrail
    def later(_context, output):
        nonlocal later_calls
        later_calls += 1
        return GuardrailResult.rewrite(output)

    agent, provider = _agent(
        output_guardrails=[block, later],
        final_message=expected["partial_output"],
    )
    result = Runner.run_sync(
        agent,
        "go",
        run_config=RunConfig(
            model_provider=provider,
        ),
    )
    types = [event.type for event in result.events]

    assert types[-len(expected["tail"]) :] == expected["tail"]
    assert [event.type for event in result.events if event.type in TERMINAL_TYPES] == [expected["terminal"]]
    assert result.status == AgentStatus(expected["status"])
    assert result.final_output == expected["error"]
    assert result.raw_result.final_answer is None
    assert result.raw_result.error == {
        "code": "agent_failed",
        "message": expected["error"],
        "retryable": False,
    }
    assert result.completion_reason == CompletionReason(expected["completion_reason"])
    assert result.partial_output == expected["partial_output"]
    assert (later_calls > 0) is expected["later_guardrails_run"]


def test_max_cycles_preserves_partial_output_and_typed_reason() -> None:
    expected = _contract()["max_cycles"]
    result = Runner.run_sync(
        Agent(
            name="max-cycles-agent",
            instructions="Continue until stopped.",
            model="max-cycles-model",
            no_tool_policy="continue",
        ),
        "go",
        run_config=RunConfig(
            model_provider=ScriptedModelProvider.from_steps(
                "test",
                "max-cycles-model",
                [LLMResponse(content=expected["partial_output"])],
            ),
            max_cycles=1,
        ),
    )

    assert result.status == AgentStatus(expected["status"])
    assert result.completion_reason == CompletionReason(expected["completion_reason"])
    assert result.partial_output == expected["partial_output"]
    assert result.events[-1].type == expected["terminal"]


def test_cancellation_has_typed_reason_and_single_terminal() -> None:
    expected = _contract()["cancellation"]
    cancellation = CancellationToken()
    cancellation.cancel("test cancellation")
    result = Runner.run_sync(
        Agent(
            name="cancelled-agent",
            instructions="This model must not be called.",
            model="cancelled-model",
        ),
        "go",
        run_config=RunConfig(
            model_provider=ScriptedModelProvider.from_steps("test", "cancelled-model", []),
            cancellation_token=cancellation,
        ),
    )
    terminals = [event for event in result.events if event.type in TERMINAL_TYPES]

    assert len(terminals) == expected["terminal_count"]
    assert terminals[0].type == expected["terminal"]
    assert result.completion_reason == CompletionReason(expected["completion_reason"])


def test_cancellation_reason_precedes_output_guardrail_failure() -> None:
    cancellation = CancellationToken()
    cancellation.cancel("test cancellation")
    guardrail_calls = 0

    @output_guardrail
    def block(_context, _output):
        nonlocal guardrail_calls
        guardrail_calls += 1
        return GuardrailResult.block("guardrail also blocked")

    result = Runner.run_sync(
        Agent(
            name="cancelled-guardrail-agent",
            instructions="This model must not be called.",
            model="cancelled-model",
            output_guardrails=[block],
        ),
        "go",
        run_config=RunConfig(
            model_provider=ScriptedModelProvider.from_steps("test", "cancelled-model", []),
            cancellation_token=cancellation,
        ),
    )

    assert result.status == AgentStatus.FAILED
    assert result.completion_reason == CompletionReason.CANCELLED
    assert result.raw_result.error is not None
    assert result.final_output is None
    assert "cancel" in result.raw_result.error["message"].lower()
    assert guardrail_calls == 0
    assert result.events[-1].type == "run_cancelled"


def test_budget_exhaustion_emits_observation_before_the_only_terminal() -> None:
    expected = _contract()["budget_exhausted"]
    result = Runner.run_sync(
        Agent(
            name="budget-terminal-agent",
            instructions="Return the scripted draft.",
            model="budget-model",
            no_tool_policy="finish",
        ),
        "go",
        run_config=RunConfig(
            model_provider=ScriptedModelProvider.from_steps(
                "test",
                "budget-model",
                [
                    LLMResponse(
                        content=expected["partial_output"],
                        raw={
                            "usage": {
                                "prompt_tokens": 12,
                                "completion_tokens": 0,
                                "total_tokens": 12,
                                "prompt_tokens_details": {"cached_tokens": 0},
                            }
                        },
                    )
                ],
            ),
            budget_limits=RunBudgetLimits(max_total_tokens=10),
        ),
    )
    terminals = [event for event in result.events if event.type in TERMINAL_TYPES]

    assert [event.type for event in result.events[-2:]] == expected["events_tail"]
    assert len(terminals) == expected["terminal_count"]
    assert terminals[0].type == expected["terminal"]
    assert result.status == AgentStatus(expected["status"])
    assert result.completion_reason == CompletionReason(expected["completion_reason"])
    assert result.completion_tool_name == expected["completion_tool_name"]
    assert result.partial_output == expected["partial_output"]
    assert result.raw_result.error == {
        "code": "run_budget_exhausted",
        "message": expected["error"],
        "retryable": False,
    }
    assert result.budget_usage is not None
    assert result.budget_exhaustion is not None


def test_event_store_fail_closed_is_a_normal_runner_error() -> None:
    agent, provider = _agent()
    with pytest.raises(RuntimeError, match="store down"):
        Runner.run_sync(
            agent,
            "go",
            run_config=RunConfig(
                model_provider=provider,
                event_store=_FailingStore(),
                event_store_fail_closed=True,
            ),
        )


def test_event_store_failure_survives_successful_drive_completion(monkeypatch: pytest.MonkeyPatch) -> None:
    failure_observed = Event()
    error = RuntimeError("store down")
    retained_at_drive_end: list[BaseException | None] = []

    class FailOnceAtTerminal:
        failed = False

        def append(self, event: RunEvent) -> None:
            if event.type == "run_completed" and not self.failed:
                self.failed = True
                raise error

    sink = FailOnceAtTerminal()
    deliver = surfaces.SessionDriver._deliver_projected_events
    drive = surfaces.kernel_module.drive
    drive_session = surfaces.SessionDriver._drive_worker_session

    def observe(driver, store, sid, registration):
        deliver(driver, store, sid, registration)
        failure = driver._terminal_failure(sid, None, any_turn=True)
        if failure is not None and failure.error is error:
            failure_observed.set()

    def finish_after_observation(*args, **kwargs):
        result = drive(*args, **kwargs)
        assert failure_observed.wait(20), "the observer did not record the terminal append failure"
        return result

    def capture_drive_end(driver, store, sid, *, lease):
        drive_session(driver, store, sid, lease=lease)
        failure = driver._terminal_failure(sid, None, any_turn=True)
        retained_at_drive_end.append(None if failure is None else failure.error)

    monkeypatch.setattr(surfaces.SessionDriver, "_deliver_projected_events", observe)
    monkeypatch.setattr(surfaces.kernel_module, "drive", finish_after_observation)
    monkeypatch.setattr(surfaces.SessionDriver, "_drive_worker_session", capture_drive_end)
    agent, provider = _agent()
    with pytest.raises(RuntimeError, match="store down") as raised:
        Runner.run_sync(
            agent,
            "go",
            run_config=RunConfig(model_provider=provider, event_store=sink, event_store_fail_closed=True),
        )
    assert raised.value is error
    assert retained_at_drive_end == [error]


class _FailingStore:
    def append(self, event: RunEvent) -> None:
        del event
        raise RuntimeError("store down")

    def replay(
        self,
        query: RunEventReplayQuery | None = None,
        *,
        run_id: str | None = None,
    ) -> Iterator[RunEvent]:
        del query, run_id
        return iter(())
