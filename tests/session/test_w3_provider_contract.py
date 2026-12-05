"""The locked W3 provider vectors exercise the authenticated lookup boundary."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from vv_agent.kernel._provider_outcomes import (
    Accepted,
    Definitive,
    ProviderResultInvalid,
    Unknown,
    validate_provider_handle,
    validate_provider_result,
)
from vv_agent.session.environments import (
    InvalidProviderLookupResult,
    LookupBinding,
    LookupStatus,
    ProviderLookupResult,
    execution_id_for,
    stable_operation_key,
)
from vv_agent.session.providers import lookup_provider
from vv_agent.types import ToolExecutionResult

REQUEST_DIGEST = "5" * 64
EXECUTION_ID = "1" * 64
COMMAND_DIGEST = "3" * 64
W3_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures/parity/execution_worker_w3.json"


def _plan(*, feature_level: int) -> Any:
    payload: dict[str, Any] = {
        "provider_binding": "provider-remote-1",
        "request_digest": REQUEST_DIGEST,
        "op_kind": "tool",
        "request": {"id": "call-1"},
    }
    if feature_level == 3:
        payload.update(
            execution_identity={
                "operation_key": "sess-1/op-bg-1",
                "tenant_id": "tenant-a",
                "environment_id": "env-remote-1",
                "session_id": "sess-1",
                "operation_id": "op-bg-1",
                "execution_id": EXECUTION_ID,
            },
            command_digest=COMMAND_DIGEST,
        )
    return SimpleNamespace(
        feature_level=feature_level,
        session_id="sess-1",
        operation_id="op-bg-1",
        attempt=1,
        _payload=payload,
    )


def _handle() -> dict[str, Any]:
    return {
        "kind": "provider",
        "provider": "provider-remote-1",
        "job_id": "job-remote-1",
        "operation_id": "op-bg-1",
        "attempt": 1,
        "request_digest": REQUEST_DIGEST,
        "evidence": ["provider-registry:running"],
        "query_ref": "query-remote-1",
        "cancel_ref": "cancel-remote-1",
    }


def _binding() -> LookupBinding:
    operation_key = stable_operation_key("sess-1", "op-bg-1")
    return LookupBinding(
        tenant_id="tenant-a",
        session_id="sess-1",
        operation_id="op-bg-1",
        attempt=1,
        request_digest=REQUEST_DIGEST,
        idempotency_key=operation_key,
        execution_id=execution_id_for("tenant-a", "env-remote-1", operation_key),
        command_digest=COMMAND_DIGEST,
        environment_id="env-remote-1",
        generation=7,
        provider_id="provider-remote-1",
    )


def _w3_result(status: LookupStatus) -> dict[str, Any]:
    vectors = json.loads(W3_FIXTURE.read_text(encoding="utf-8"))["lookup_results"]
    return next(vector["result"] for vector in vectors if vector["result"]["status"] == status.value)


def test_contract_40_handle_stays_closed_and_level_three_is_explicitly_gated() -> None:
    ordinary = _handle()
    validate_provider_handle(_plan(feature_level=1), ordinary)
    validate_provider_handle(_plan(feature_level=3), ordinary)

    extended = ordinary | {
        "execution_id": EXECUTION_ID,
        "command_digest": COMMAND_DIGEST,
        "environment_id": "env-remote-1",
        "generation": 7,
    }
    with pytest.raises(ProviderResultInvalid):
        validate_provider_handle(_plan(feature_level=1), extended)

    with pytest.raises(ProviderResultInvalid):
        validate_provider_handle(_plan(feature_level=3), extended)


def test_canonical_execution_identity_stays_stable_across_attempts() -> None:
    fixture = json.loads(W3_FIXTURE.read_text(encoding="utf-8"))
    vector = fixture["identity_vectors"][0]
    for context in vector["excluded_context_variants"]:
        binding = LookupBinding.from_dict(
            fixture["lookup_binding"] | {"attempt": context["attempt"], "request_digest": context["request_digest"]}
        )
        assert binding.idempotency_key == vector["identity"]["operation_key"]
        assert binding.execution_id == vector["execution_id"]


@pytest.mark.parametrize("status", list(LookupStatus))
def test_canonical_level_three_binding_and_outcome_validate_together(status: LookupStatus) -> None:
    vector = _w3_result(status)
    binding = LookupBinding.from_dict(vector["binding"])
    value = vector["outcome"]
    outcome: Accepted | Definitive | Unknown | None
    match status:
        case LookupStatus.NOT_STARTED:
            assert value is None
            outcome = None
        case LookupStatus.RUNNING:
            outcome = Accepted(value["handle"], value["yield_on_steer"])
        case LookupStatus.EXITED:
            # Encode the allocated terminal facts with the current producer's mandatory directive.
            body = ToolExecutionResult(**value["result"]).to_dict()
            outcome = Definitive(body, tuple(value["evidence"]), value["usage"], value["shared_state"])
        case LookupStatus.UNKNOWN:
            outcome = Unknown(value["reason"])

    expected = ProviderLookupResult(binding, status, outcome, tuple(vector["evidence"]), feature_level=3)
    provider = SimpleNamespace(lookup=Mock(return_value=expected), submit=Mock())

    assert lookup_provider(provider, binding.execution_id, binding) is expected
    provider.lookup.assert_called_once_with(binding.execution_id, binding)
    provider.submit.assert_not_called()


def test_cross_execution_handle_is_rejected_at_the_lookup_boundary() -> None:
    vector = _w3_result(LookupStatus.RUNNING)
    binding = LookupBinding.from_dict(vector["binding"])
    handle = vector["outcome"]["handle"]
    result = ProviderLookupResult(
        binding,
        LookupStatus.RUNNING,
        Accepted(handle, vector["outcome"]["yield_on_steer"]),
        tuple(vector["evidence"]),
        feature_level=3,
    )
    handle["execution_id"] = "f" * 64

    with pytest.raises(InvalidProviderLookupResult, match="provider lookup result is invalid") as caught:
        lookup_provider(SimpleNamespace(lookup=Mock(return_value=result)), binding.execution_id, binding)

    assert isinstance(caught.value.__cause__, ProviderResultInvalid)


def test_mutated_terminal_usage_is_rejected_at_the_lookup_boundary() -> None:
    binding = _binding()
    evidence = ("provider-process:exited",)
    usage: dict[str, Any] = {}
    outcome = Definitive(ToolExecutionResult("call-1", "terminal").to_dict(), evidence, usage)
    result = ProviderLookupResult(binding, LookupStatus.EXITED, outcome, evidence, feature_level=3)
    usage["units"] = object()

    with pytest.raises(InvalidProviderLookupResult, match="provider lookup result is invalid"):
        lookup_provider(SimpleNamespace(lookup=Mock(return_value=result)), binding.execution_id, binding)


def test_lookup_terminal_tool_result_requires_directive() -> None:
    body = ToolExecutionResult("call-1", "terminal").to_dict()
    del body["directive"]
    evidence = ("provider-process:exited",)

    with pytest.raises(InvalidProviderLookupResult, match=r"missing=\['directive'\]"):
        ProviderLookupResult(_binding(), LookupStatus.EXITED, Definitive(body, evidence), evidence, feature_level=3)


def test_terminal_result_must_keep_acceptance_evidence_and_tool_result_shape() -> None:
    handle = _handle()
    result = ToolExecutionResult("call-1", "terminal").to_dict()

    with pytest.raises(ProviderResultInvalid) as caught:
        validate_provider_result(
            _plan(feature_level=1),
            Definitive(result, ("provider-process:exited",), usage={}),
            handle,
        )
    assert str(caught.value.__cause__) == "provider result lost acceptance evidence"

    binding = _binding()
    with pytest.raises(InvalidProviderLookupResult, match="tool_result_invalid") as malformed:
        ProviderLookupResult(
            binding,
            LookupStatus.EXITED,
            Definitive({"session_id": "bg_1", "status": "completed"}, ("terminal",), usage={}),
            ("terminal",),
        )
    assert isinstance(malformed.value.__cause__, ProviderResultInvalid)
