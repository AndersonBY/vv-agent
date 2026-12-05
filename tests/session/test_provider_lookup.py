"""Provider lookup authenticates recovery evidence without submitting work."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

from vv_agent.session.environments import (
    InvalidLookupBinding,
    InvalidProviderLookupResult,
    LookupBinding,
    LookupStatus,
    ProviderLookupResult,
    execution_id_for,
    stable_operation_key,
)
from vv_agent.session.providers import FunctionProvider, ProviderResultInvalid, Unknown, lookup_provider
from vv_agent.tools.orchestrator import ToolOrchestrator


def _binding(*, tenant_id: str = "tenant-a", environment_id: str = "environment-a") -> LookupBinding:
    operation_key = stable_operation_key("session-a", "operation-start")
    return LookupBinding(
        tenant_id=tenant_id,
        session_id="session-a",
        operation_id="operation-start",
        attempt=1,
        request_digest="5" * 64,
        idempotency_key=operation_key,
        execution_id=execution_id_for(tenant_id, environment_id, operation_key),
        command_digest="3" * 64,
        environment_id=environment_id,
        generation=0,
        provider_id="provider-test",
    )


def test_lookup_validates_stable_identity_before_calling_provider() -> None:
    binding = _binding()
    provider = SimpleNamespace(lookup=Mock())

    with pytest.raises(InvalidProviderLookupResult, match="complete LookupBinding"):
        lookup_provider(provider, binding.execution_id, cast(Any, binding.to_dict()))
    with pytest.raises(InvalidProviderLookupResult, match="execution_id"):
        lookup_provider(provider, "f" * 64, binding)
    with pytest.raises(InvalidLookupBinding, match="stable session/operation key"):
        LookupBinding.from_dict(binding.to_dict() | {"idempotency_key": "another-operation"})
    with pytest.raises(InvalidLookupBinding, match="authenticated tenant, environment and operation key"):
        LookupBinding.from_dict(binding.to_dict() | {"execution_id": "f" * 64})

    provider.lookup.assert_not_called()


@pytest.mark.parametrize(
    "other_binding",
    [
        _binding(tenant_id="tenant-b"),
        _binding(environment_id="environment-b"),
        replace(_binding(), command_digest="7" * 64),
        replace(_binding(), generation=1),
        replace(_binding(), attempt=2),
        replace(_binding(), request_digest="6" * 64),
        replace(_binding(), provider_id="provider-other"),
    ],
)
def test_lookup_rejects_absence_proof_for_a_different_binding(other_binding: LookupBinding) -> None:
    binding = _binding()
    result = ProviderLookupResult(other_binding, LookupStatus.NOT_STARTED, None, ("registry:absent",), feature_level=3)
    provider = SimpleNamespace(lookup=Mock(return_value=result))

    with pytest.raises(InvalidProviderLookupResult, match="does not match the authenticated binding"):
        lookup_provider(provider, binding.execution_id, binding)

    provider.lookup.assert_called_once_with(binding.execution_id, binding)


@pytest.mark.parametrize("provider", [object(), SimpleNamespace(lookup=lambda *_: None)])
def test_lookup_without_provable_evidence_is_unknown(provider: object) -> None:
    binding = _binding()
    result = lookup_provider(provider, binding.execution_id, binding)

    assert result.binding == binding
    assert result.feature_level == 3
    assert result.status is LookupStatus.UNKNOWN
    assert isinstance(result.outcome, Unknown)
    assert result.evidence == ("provider-lookup-unavailable",)


def test_synchronous_function_provider_cannot_prove_absence() -> None:
    binding = _binding()
    provider = FunctionProvider(ToolOrchestrator.from_tools([]))

    result = lookup_provider(provider, binding.execution_id, binding)

    assert result.status is LookupStatus.UNKNOWN
    assert isinstance(result.outcome, Unknown)


def test_lookup_rejects_malformed_or_downgraded_evidence() -> None:
    binding = _binding()
    malformed = SimpleNamespace(lookup=Mock(return_value={"status": "not_started"}))
    downgraded = SimpleNamespace(
        lookup=Mock(return_value=ProviderLookupResult(binding, LookupStatus.NOT_STARTED, None, ("registry:absent",)))
    )

    with pytest.raises(InvalidProviderLookupResult, match="must return ProviderLookupResult"):
        lookup_provider(malformed, binding.execution_id, binding)
    with pytest.raises(InvalidProviderLookupResult, match="feature level does not match"):
        lookup_provider(downgraded, binding.execution_id, binding)


@pytest.mark.parametrize("failure", [TimeoutError("registry unavailable"), ProviderResultInvalid()])
def test_lookup_preserves_failures_for_the_recovery_boundary(failure: Exception) -> None:
    binding = _binding()
    provider = SimpleNamespace(lookup=Mock(side_effect=failure))

    with pytest.raises(type(failure)) as caught:
        lookup_provider(provider, binding.execution_id, binding)

    assert caught.value is failure
    provider.lookup.assert_called_once_with(binding.execution_id, binding)
