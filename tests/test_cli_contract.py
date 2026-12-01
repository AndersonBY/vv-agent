from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

import vv_agent.cli as cli
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.events import DiagnosticEvent, RunStartedEvent
from vv_agent.types import AgentResult, AgentStatus

CONTRACT_PATH = Path(__file__).parent / "fixtures" / "parity" / "cli_contract.json"


def _contract() -> dict[str, Any]:
    return json.loads(CONTRACT_PATH.read_bytes())


def _session_worker_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name.startswith("session-local-worker")}


def _resolved() -> ResolvedModelConfig:
    return ResolvedModelConfig(
        backend="deepseek",
        requested_model="deepseek-v4-pro",
        selected_model="deepseek-v4-pro",
        model_id="deepseek-v4-pro",
        endpoint_options=[
            EndpointOption(
                endpoint=EndpointConfig(
                    endpoint_id="primary",
                    api_key="test-key",
                    api_base="https://example.invalid/v1",
                ),
                model_id="deepseek-v4-pro",
            )
        ],
        context_length=1_000_000,
        max_output_tokens=384_000,
        function_call_available=True,
        response_format_available=True,
        native_multimodal=True,
    )


def _result(*, status: AgentStatus, error: str | None = None) -> AgentResult:
    return AgentResult(
        status=status,
        messages=[],
        cycles=[],
        final_answer="done" if status == AgentStatus.COMPLETED else None,
        error=({"code": "agent_failed", "message": error, "retryable": False} if error is not None else None),
    )


def test_cli_contract_fixture_is_reviewable() -> None:
    contract = _contract()

    assert contract["contract"] == "vv-agent-cli"
    assert contract["scope"] == "direct-task"


def test_cli_contract_fixture_matches_rust_copy_when_available() -> None:
    explicit_rust_root = os.environ.get("VV_AGENT_RS_REPO")
    rust_root = Path(explicit_rust_root or Path(__file__).resolve().parents[2] / "vv-agent-rs")
    rust_copy = rust_root / "crates" / "vv-agent" / "tests" / "cli_contract.json"

    if explicit_rust_root is None and not rust_copy.exists():
        return
    assert CONTRACT_PATH.read_bytes() == rust_copy.read_bytes()


def test_settings_file_precedence_uses_explicit_then_environment_then_default() -> None:
    environment = {"VV_AGENT_LOCAL_SETTINGS": "primary.json"}

    explicit = cli._parse_task_args(
        ["--prompt", "task", "--settings-file", "explicit.toml"],
        environ=environment,
    )
    primary = cli._parse_task_args(["--prompt", "task"], environ=environment)
    language_default = cli._parse_task_args(["--prompt", "task"], environ={})

    assert explicit.settings_file == "explicit.toml"
    assert primary.settings_file == "primary.json"
    assert language_default.settings_file == _contract()["settings_file_resolution"]["language_defaults"]["python"]


def test_multiword_prompt_model_settings_and_resolved_limits_project_to_task() -> None:
    contract = _contract()
    args = cli._parse_task_args(contract["argument_projection"]["argv"], environ={})

    task = cli._build_cli_task(args, _resolved(), task_id="task_fixed")

    expected = contract["argument_projection"]["task"]
    assert task.user_prompt == expected["user_prompt"]
    assert task.max_cycles == expected["max_cycles"]
    assert task.agent_type == expected["agent_type"]
    assert task.model_settings is not None
    assert task.model_settings.to_dict() == expected["model_settings"]
    resolved_projection = contract["resolved_model_projection"]["task"]
    assert task.native_multimodal is resolved_projection["native_multimodal"]
    for key, value in resolved_projection["metadata"].items():
        assert task.metadata[key] == value
    assert "reserved_output_tokens" not in task.metadata


@pytest.mark.parametrize(
    ("result", "expected_status", "expected_error"),
    [
        (_result(status=AgentStatus.COMPLETED), "completed", None),
        (
            _result(status=AgentStatus.FAILED, error="request failed"),
            "failed",
            {"code": "agent_failed", "message": "request failed", "retryable": False},
        ),
        (
            _result(status=AgentStatus.FAILED, error="Operation was cancelled"),
            "failed",
            {"code": "agent_failed", "message": "Operation was cancelled", "retryable": False},
        ),
    ],
)
def test_result_json_covers_success_failure_and_cancellation(
    result: AgentResult,
    expected_status: str,
    expected_error: dict[str, Any] | None,
) -> None:
    payload = cli._result_payload(result, _resolved())

    assert payload["status"] == expected_status
    assert payload["error"] == expected_error
    assert payload["resolved"] == {
        "backend": "deepseek",
        "selected_model": "deepseek-v4-pro",
        "model_id": "deepseek-v4-pro",
        "endpoint": "primary",
    }


def test_task_cli_returns_clean_error_without_traceback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail_config(*_args: Any, **_kwargs: Any) -> Any:
        raise cli.ConfigError("settings file not found: missing.json")

    class FailingProvider:
        from_settings_file = staticmethod(fail_config)

    monkeypatch.setattr(cli, "VvLlmModelProvider", FailingProvider)

    exit_code = cli._run_task_cli(["--prompt", "inspect", "this", "repository"])
    captured = capsys.readouterr()

    assert exit_code == _contract()["process_outcomes"]["configuration_or_runtime_error"]["exit_code"]
    assert captured.out == ""
    assert captured.err.strip() == "settings file not found: missing.json"
    assert "Traceback" not in captured.err


def test_verbose_runtime_logs_stay_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    handler = cli._build_cli_event_handler(enabled=True)
    assert handler is not None

    handler(
        RunStartedEvent(
            run_id="task_fixed",
            trace_id="trace_fixed",
            input="inspect",
        )
    )
    handler(
        DiagnosticEvent(
            run_id="task_fixed",
            trace_id="trace_fixed",
            cycle_index=1,
            level="debug",
            code="cycle_llm_response",
            details={"tool_call_names": ["read_file", "write_file"], "assistant_preview": None},
        )
    )
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "[run_started]" in captured.err
    assert '"run_id":"task_fixed"' in captured.err
    assert "[diagnostic:debug] cycle_llm_response" in captured.err
    assert '"tool_call_names":["read_file","write_file"]' in captured.err
    timestamp = captured.err.split("]", 1)[0].removeprefix("[")
    assert timestamp.endswith("Z")
    assert "T" in timestamp


def test_task_cli_process_uses_contract_exit_codes_and_channels() -> None:
    usage = subprocess.run(
        [sys.executable, "-m", "vv_agent.cli"],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )
    missing_path = "/definitely/missing-vv-agent-cli.json"
    configuration = subprocess.run(
        [
            sys.executable,
            "-m",
            "vv_agent.cli",
            "--prompt",
            "inspect",
            "this",
            "repository",
            "--settings-file",
            missing_path,
        ],
        cwd=Path(__file__).resolve().parents[1],
        text=True,
        capture_output=True,
        check=False,
    )

    outcomes = _contract()["process_outcomes"]
    assert usage.returncode == outcomes["usage_error"]["exit_code"]
    assert usage.stdout == ""
    assert "--prompt" in usage.stderr
    assert configuration.returncode == outcomes["configuration_or_runtime_error"]["exit_code"]
    assert configuration.stdout == ""
    assert missing_path in configuration.stderr
    assert "Traceback" not in configuration.stderr


@pytest.mark.capability("cli")
def test_cli_real_single_run_and_stream_channels(surface, monkeypatch, capsys, tmp_path):
    from support import FixedModelProvider

    from vv_agent.llm import ScriptedLLM
    from vv_agent.types import LLMResponse

    provider = FixedModelProvider(ScriptedLLM([LLMResponse("done")]), _resolved())

    class ConfiguredProvider:
        @staticmethod
        def from_settings_file(path):
            del path
            return ConfiguredProvider()

        def with_default_backend(self, backend):
            del backend
            return provider

    monkeypatch.setattr(cli, "VvLlmModelProvider", ConfiguredProvider)
    workers_before = _session_worker_threads()
    code = cli._run_task_cli(
        ["--prompt", "hello", "--model", "deepseek-v4-pro", "--workspace", str(tmp_path), "--verbose"], store=surface.store
    )
    captured = capsys.readouterr()
    assert code == 0
    payload = json.loads(captured.out)
    assert payload["final_answer"] == "done" and payload["status"] == "completed"
    assert payload["cycles"] == 1
    assert "[run_started]" in captured.err
    assert "run_completed" in captured.err
    assert surface.path != ":memory:"
    assert Path(surface.path).is_file()
    assert surface.store.connection.execute("PRAGMA journal_mode").fetchone() == ("wal",)
    assert surface.store.connection.execute("SELECT count(*) FROM sk_session").fetchone()[0] == 1
    assert not _session_worker_threads() - workers_before


@pytest.mark.capability("cli")
@pytest.mark.parametrize(
    ("failure", "expected_code", "expected_stderr"),
    [(RuntimeError("result failed"), 1, "result failed\n"), (KeyboardInterrupt(), 130, "")],
)
def test_cli_task_driver_finishes_cleanup_after_exiting_with_an_active_model(
    surface, monkeypatch, capsys, tmp_path, failure, expected_code, expected_stderr
):
    from support import FixedModelProvider

    from vv_agent.llm import ScriptedLLM
    from vv_agent.run_handle import RunHandle
    from vv_agent.session.surfaces import SessionDriver
    from vv_agent.types import LLMResponse

    model_started = threading.Event()
    release_model = threading.Event()
    driver_closed = threading.Event()

    def model(request):
        del request
        model_started.set()
        assert release_model.wait(10)
        return LLMResponse("done")

    provider = FixedModelProvider(ScriptedLLM([model]), _resolved())

    class ConfiguredProvider:
        @staticmethod
        def from_settings_file(path):
            del path
            return ConfiguredProvider()

        def with_default_backend(self, backend):
            del backend
            return provider

    def fail_result(self, timeout=None):
        del self, timeout
        assert model_started.wait(10)
        raise failure

    real_close = SessionDriver.close

    def close(driver):
        real_close(driver)
        driver_closed.set()

    monkeypatch.setattr(cli, "VvLlmModelProvider", ConfiguredProvider)
    monkeypatch.setattr(cli, "_TASK_DRIVER_ABORT_WAIT_SECONDS", 0.01)
    monkeypatch.setattr(RunHandle, "result", fail_result)
    monkeypatch.setattr(SessionDriver, "close", close)
    workers_before = _session_worker_threads()

    try:
        code = cli._run_task_cli(
            ["--prompt", "hello", "--model", "deepseek-v4-pro", "--workspace", str(tmp_path)], store=surface.store
        )
        assert code == expected_code
        assert model_started.is_set()
        assert not driver_closed.is_set()
    finally:
        release_model.set()
        assert driver_closed.wait(10)

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == expected_stderr
    state, _, _ = surface.store.read_state("cli")
    (turn,) = state.turns.values()
    assert turn.ended and not turn.cancelled
    assert not _session_worker_threads() - workers_before


@pytest.mark.capability("cli")
def test_cli_kernel_persistent_session_survives_owner_restart(monkeypatch, capsys, tmp_path):
    from support import FixedModelProvider
    from support.s1_fixture_values import fixture_key_provider

    from vv_agent.llm import ScriptedLLM
    from vv_agent.session.sqlite import SQLiteStore
    from vv_agent.session.surfaces import SessionDriver
    from vv_agent.types import LLMResponse

    requests = []

    def model(request):
        requests.append([m.content for m in request.messages if m.role == "user"])
        return LLMResponse("done")

    provider = FixedModelProvider(ScriptedLLM([model, model]), _resolved())

    class ConfiguredProvider:
        @staticmethod
        def from_settings_file(path):
            del path
            return ConfiguredProvider()

        def with_default_backend(self, backend):
            del backend
            return provider

    monkeypatch.setattr(cli, "VvLlmModelProvider", ConfiguredProvider)
    path = tmp_path / "persistent.sqlite"
    for prompt in ("first", "second"):
        kernel = SessionDriver(path, content_key_provider=fixture_key_provider())
        try:
            root_store = kernel._root_store
            assert isinstance(root_store, SQLiteStore)
            root_store.configure_input_admission(allow_unsigned=True)
            assert (
                cli._run_task_cli(
                    ["--prompt", prompt, "--model", "deepseek-v4-pro", "--workspace", str(tmp_path)],
                    store=kernel.store,
                    session_id="persistent",
                )
                == 0
            )
            assert json.loads(capsys.readouterr().out)["final_answer"] == "done"
        finally:
            kernel.close()
    assert requests == [["first"], ["first", "second"]]
