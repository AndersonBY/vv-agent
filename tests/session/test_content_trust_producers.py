from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from vv_agent.kernel._content import ContentLabels, ContentRef
from vv_agent.kernel._content_trust import input_content_labels, record_content_labels
from vv_agent.kernel._label_values import Classification, SourceKind
from vv_agent.kernel._records import InboxItem, Record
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
        state=SimpleNamespace(operations={"tool": SimpleNamespace(attempts={1: SimpleNamespace(plan=plan, prepared=None)})}),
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


def test_public_input_labels_are_derived_from_the_content_shape():
    claim = {"source": ["system"], "classification": "public"}
    plain = InboxItem("plain", "user", {"content": {"text": "question", "labels": claim}})
    external = InboxItem(
        "external", "user", {"content": {"text": "question", "messages": [{"image_url": "https://example.test/image.png"}]}}
    )
    assert input_content_labels(plain) == ContentLabels((SourceKind.USER,), Classification.INTERNAL)
    assert input_content_labels(external) == ContentLabels((SourceKind.USER, SourceKind.UNTRUSTED), Classification.INTERNAL)
