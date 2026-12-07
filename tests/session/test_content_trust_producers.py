from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vv_agent.kernel._content import ContentLabels, ContentRef
from vv_agent.kernel._content_trust import input_content_labels, record_content_labels
from vv_agent.kernel._label_values import Classification, SourceKind
from vv_agent.kernel._records import InboxItem, Record
from vv_agent.kernel._state import Attempt, ExecutionState, Operation
from vv_agent.kernel._tool_values import ToolExecutionResult


@pytest.mark.parametrize(
    ("declaration", "output_labels", "expected"),
    [
        ({}, None, ContentLabels((SourceKind.SYSTEM, SourceKind.UNTRUSTED), Classification.INTERNAL)),
        (
            {"output_source": "internal", "output_classification": "confidential"},
            ContentLabels((SourceKind.UNTRUSTED,), Classification.RESTRICTED),
            ContentLabels((SourceKind.SYSTEM, SourceKind.INTERNAL, SourceKind.UNTRUSTED), Classification.RESTRICTED),
        ),
    ],
)
def test_completion_joins_tool_declaration_and_typed_result(declaration, output_labels, expected):
    invocation = ContentLabels((SourceKind.SYSTEM,), Classification.PUBLIC)
    request_ref = ContentRef("request", "1" * 64, 1, "k1", invocation)
    plan = Record(
        "plan", "op_planned", "session", "turn", "tool", 1, {"op_kind": "tool", "request": request_ref, "tool": "owned"}
    )
    view = Mock(
        state=ExecutionState(operations={"tool": Operation("turn", "tool", {1: Attempt(plan)})}),
        stored_record=lambda record: SimpleNamespace(record=record),
        hydrate_record_field=lambda *_: declaration,
    )
    result = ToolExecutionResult(
        "call",
        "body",
        metadata={"output_labels": {"source": ["system"], "classification": "public"}},
        output_labels=output_labels,
    )
    wire = result.to_dict()
    assert "output_labels" not in wire
    assert ToolExecutionResult.from_dict(wire).output_labels is None
    with pytest.raises(ValueError, match=r"unknown=.*output_labels"):
        ToolExecutionResult.from_dict(wire | {"output_labels": wire["metadata"]["output_labels"]})
    completion = Record("result", "op_completed", "session", "turn", "tool", 1, {"result": wire})
    object.__setattr__(completion, "_w7_result_labels", result.output_labels)
    assert record_content_labels(view, completion, [], {}) == {"result": expected}


@pytest.mark.parametrize(
    ("retained_attempt", "retained_child", "expected"),
    [
        pytest.param(
            2,
            "first",
            ContentLabels(tuple(SourceKind), Classification.RESTRICTED),
            id="same-attempt",
        ),
        pytest.param(
            1,
            "first",
            ContentLabels((SourceKind.SYSTEM, SourceKind.USER, SourceKind.INTERNAL), Classification.CONFIDENTIAL),
            id="other-attempt",
        ),
        pytest.param(
            2,
            "outside-batch",
            ContentLabels((SourceKind.SYSTEM, SourceKind.USER, SourceKind.INTERNAL), Classification.CONFIDENTIAL),
            id="outside-batch",
        ),
    ],
)
def test_tool_completion_joins_child_result_labels_across_transactions(
    retained_attempt: int, retained_child: str, expected: ContentLabels
) -> None:
    def child_input(child_id: str, attempt: int, labels: ContentLabels) -> Record:
        result = ContentRef(child_id, "2" * 64, 1, "k1", labels)
        return Record(
            child_id,
            "input_applied",
            "session",
            "turn",
            None,
            None,
            {
                "disposition": "applied",
                "target_operation_id": "tool",
                "input": {
                    "kind": "child_result",
                    "payload": {"operation_id": "tool", "attempt": attempt, "session_id": child_id, "result": result.to_dict()},
                },
            },
        )

    invocation = ContentLabels((SourceKind.SYSTEM,), Classification.PUBLIC)
    request_ref = ContentRef("request", "1" * 64, 1, "k1", invocation)
    plan = Record(
        "plan", "op_planned", "session", "turn", "tool", 2, {"op_kind": "tool", "request": request_ref, "tool": "owned"}
    )
    restricted = ContentLabels((SourceKind.UNTRUSTED,), Classification.RESTRICTED)
    prior = child_input(retained_child, retained_attempt, restricted)
    stale = child_input("other-attempt", 1, restricted)
    current = child_input("second", 2, ContentLabels((SourceKind.USER,), Classification.CONFIDENTIAL))
    handle = {"session_id": "first", "siblings": [{"session_id": "second"}]}
    state = ExecutionState(
        operations={"tool": Operation("turn", "tool", {2: Attempt(plan, child_handle=handle)})},
        child_completions={("tool", retained_attempt, retained_child): prior},
    )
    view = Mock(
        state=state,
        stored_record=lambda record: SimpleNamespace(record=record),
        hydrate_record_field=lambda *_: {"output_source": "internal", "output_classification": "internal"},
    )
    completion = Record("result", "op_completed", "session", "turn", "tool", 2, {})
    assert record_content_labels(view, completion, [stale, current], {}) == {"result": expected}


def test_public_input_labels_are_derived_from_the_content_shape():
    claim = {"source": ["system"], "classification": "public"}
    plain = InboxItem("plain", "user", {"content": {"text": "question", "labels": claim}})
    external = InboxItem(
        "external", "user", {"content": {"text": "question", "messages": [{"image_url": "https://example.test/image.png"}]}}
    )
    assert input_content_labels(plain) == ContentLabels((SourceKind.USER,), Classification.INTERNAL)
    assert input_content_labels(external) == ContentLabels((SourceKind.USER, SourceKind.UNTRUSTED), Classification.INTERNAL)
