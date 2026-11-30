"""Capture current cycle records for replay with only stdlib and kernel imports."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vv_agent.kernel._reducer import Fold


def write_cycle_history(tmp_path: Path) -> Path:
    from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
    from vv_agent.session.kernel import drive
    from vv_agent.session.projection import hydrate_records, hydration_for_session_store
    from vv_agent.session.records import InboxItem
    from vv_agent.session.surfaces import SessionDriver
    from vv_agent.types import LLMResponse, ToolCall

    @function_tool
    def echo() -> str:
        return "Verified evidence: 中文 and English."

    surface = SessionDriver()
    try:
        surface.create("cycle", str(tmp_path))
        surface.push("cycle", InboxItem("initial", "user", {"content": "go"}))
        runtime = surface.runtime(
            Agent("cycle", "Answer.", tools=[echo]),
            RunConfig(
                workspace=tmp_path,
                model_provider=ScriptedModelProvider.from_steps(
                    "test", "m", [LLMResponse("working", [ToolCall("echo", "echo", {})]), LLMResponse("done")]
                ),
            ),
        )
        drive(surface.store, "cycle", runtime=runtime)
        _, rows, _ = surface.store.read_state("cycle")
        hydrated = hydrate_records(rows, hydration_for_session_store(surface.store, "cycle"))
        captures = [[raw.record.encode().decode(), logical.record.payload] for raw, logical in zip(rows, hydrated, strict=True)]
    finally:
        surface.close()
    path = tmp_path / "s1-cycle-history.json"
    path.write_text(json.dumps(captures), encoding="utf-8")
    return path


def fold_cycle_history(path: Path, *, unfinished: bool = False) -> Fold:
    from vv_agent.kernel._boundary_hydration import _retain_record_payload, hydrate_and_fold_records
    from vv_agent.kernel._execution_values import AgentTask
    from vv_agent.kernel._records import Record
    from vv_agent.kernel._reducer import Fold
    from vv_agent.kernel._store import StoredRecord

    def unused(*args, **kwargs):
        raise AssertionError("this retained history has no compaction")

    def fold_factory() -> Fold:
        return Fold(normalize_memory_settings=unused, count_messages=unused)

    sources = []
    hydrated = []
    for seq, (wire, payload) in enumerate(json.loads(path.read_text(encoding="utf-8")), 1):
        body = wire.encode()
        raw = Record.parse(body)
        if unfinished and raw.kind == "turn_ended":
            break
        logical = replace(raw, payload=payload)
        _retain_record_payload(logical, body, payload)
        if logical.kind == "turn_started":
            object.__setattr__(logical, "_task_value", AgentTask.from_dict(payload["definition"]["task"]))
        source = StoredRecord(raw, seq, "retained", 1, 0)
        sources.append(source)
        hydrated.append(replace(source, record=logical))
    return hydrate_and_fold_records(sources, fold_factory, None, hydrated_records=hydrated).fold
