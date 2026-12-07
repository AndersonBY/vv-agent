from dataclasses import replace
from pathlib import Path

import pytest

from vv_agent import Agent
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST
from vv_agent.kernel._content import Classification, ContentRef, SourceKind
from vv_agent.tools.function import function_tool
from vv_agent.tools.metadata import ToolMetadata, ToolSideEffect
from vv_agent.types import AgentStatus

from .conftest import Database
from .test_content_trust_acceptance import _SESSION, _call, _config, _create_command_session, _driver, _local_model
from .test_w3_command_producer import _binding


@pytest.mark.parametrize("w3", [False, True], ids=["inline", "w3"])
def test_strict_child_admission_and_delivery_keep_their_own_floor_and_result_labels(database: Database, tmp_path: Path, w3: bool):
    @function_tool(
        tool_metadata=ToolMetadata(
            side_effect=ToolSideEffect.READ,
            output_source=SourceKind.UNTRUSTED,
            output_classification=Classification.CONFIDENTIAL,
        )
    )
    def read_child_source() -> str:
        return "Child source fixture."

    child = Agent("child", "Read and summarize one source.", tools=[read_child_source])
    delegate = replace(
        child.as_tool(name="delegate"),
        tool_metadata=ToolMetadata(side_effect=ToolSideEffect.NONE, output_source=SourceKind.INTERNAL),
    )
    parent = Agent("parent", "Delegate, then report the result.", tools=[delegate])
    with _local_model(
        _call("delegate", task_description="Summarize the child source."),
        _call("read_child_source"),
        {"content": "Child summary."},
        {"content": "Parent done."},
    ) as (model_url, requests):
        config = _config(tmp_path, model_url)
        child_attachments: list[str] = []
        with _driver(
            database,
            tmp_path,
            parent,
            config,
            environment=_binding() if w3 else None,
            child_attachments=child_attachments,
        ) as driver:
            if w3:
                _create_command_session(driver, parent, config)
            else:
                driver.create(_SESSION, str(tmp_path), strict_policy=True)
            handle = driver.start(_SESSION, parent, config, "Summarize the source.")
            result = handle.result(timeout=30)
            assert result.status == AgentStatus.COMPLETED
            assert result.final_output == "Parent done."

            _, parent_records, _ = driver.store.read_state(_SESSION)
            (delivery,) = [
                row.record.payload["input"]
                for row in parent_records
                if row.record.kind == "input_applied"
                and row.record.payload["input"]["kind"] == "child_result"
                and row.record.payload["disposition"] == "applied"
            ]
            child_id = delivery["payload"]["session_id"]
            child_state, child_records, _ = driver.store.read_state(child_id)
            assert child_state.strict_policy and child_records[0].record.feature_level == 5
            assert child_records[0].record.payload["bootstrap"]["level"] == (3 if w3 else 2)
            (started,) = [row.record for row in child_records if row.record.kind == "turn_started"]
            assert started.feature_level == (3 if w3 else 1)
            assert started.payload["requirements"]["level"] == (3 if w3 else 2)
            assert started.payload["policy_digest"] == BASELINE_DIGEST
            if w3:
                assert child_attachments and set(child_attachments) == {child_id}
                (parent_started,) = [row.record for row in parent_records if row.record.kind == "turn_started"]
                assert started.payload["environment"]["environment_id"] == parent_started.payload["environment"]["environment_id"]
            else:
                assert not child_attachments

            terminal = next(row.record for row in child_records if row.record.kind == "turn_ended")
            retained = ContentRef.from_dict(terminal.payload["result"])
            delivered = ContentRef.from_dict(delivery["payload"]["result"])
            assert delivery["feature_level"] == 1
            assert delivery["payload"]["terminal_digest"] == terminal.digest
            assert delivered.labels == retained.labels
            assert SourceKind.UNTRUSTED in delivered.labels.source
            assert delivered.labels.classification == Classification.CONFIDENTIAL
            assert len(requests) == 4
            assert any(
                message["role"] == "tool"
                and "<untrusted-content>" in message["content"]
                and "Child summary." in message["content"]
                for message in requests[-1][1]["messages"]
            )
