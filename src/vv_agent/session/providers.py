"""Provider-owned evidence, independent of the session execution log."""

from __future__ import annotations

from typing import Any, Protocol

from vv_agent.kernel import _driver_dispatch as dispatch
from vv_agent.kernel._provider_outcomes import Accepted as Accepted
from vv_agent.kernel._provider_outcomes import Definitive as Definitive
from vv_agent.kernel._provider_outcomes import Outcome as Outcome
from vv_agent.kernel._provider_outcomes import ProviderResultInvalid as ProviderResultInvalid
from vv_agent.kernel._provider_outcomes import Unknown as Unknown
from vv_agent.kernel._provider_outcomes import validate_acceptance as validate_acceptance
from vv_agent.kernel._provider_outcomes import validate_lookup_provider_result
from vv_agent.kernel._provider_outcomes import validate_provider_result as validate_provider_result
from vv_agent.runtime.cancellation import CancelledError
from vv_agent.tools.base import ToolContext
from vv_agent.tools.orchestrator import ToolOrchestrator
from vv_agent.tools.outcomes import HostToolOutcome
from vv_agent.types import ToolCall, ToolExecutionResult, ToolResultStatus

from .environments import InvalidLookupBinding, InvalidProviderLookupResult, LookupBinding, LookupStatus, ProviderLookupResult
from .records import InboxItem, Record


class Provider(Protocol):
    def submit(self, plan: Record, *, context: ToolContext) -> Outcome: ...
    def query(self, handle: dict[str, Any]) -> Outcome: ...
    def cancel(self, handle: dict[str, Any]) -> Outcome: ...
    def authenticate(self, item: InboxItem, plan: Record) -> bool: ...


def lookup_provider(
    provider: object,
    execution_id: str,
    binding: LookupBinding,
    *,
    feature_level: int = 3,
) -> ProviderLookupResult:
    """Request evidence from a trusted adapter for the original, fully bound execution."""
    if not isinstance(binding, LookupBinding):
        raise InvalidProviderLookupResult("lookup requires a complete LookupBinding")
    if not isinstance(execution_id, str) or execution_id != binding.execution_id:
        raise InvalidProviderLookupResult("lookup execution_id does not match the authenticated binding")
    if type(feature_level) is not int or feature_level not in {1, 2, 3}:
        raise InvalidProviderLookupResult("lookup feature level is not supported")

    lookup = getattr(provider, "lookup", None)
    result = lookup(execution_id, binding) if callable(lookup) else None
    if result is None:
        return ProviderLookupResult(
            binding,
            LookupStatus.UNKNOWN,
            Unknown("provider lookup could not prove execution state"),
            ("provider-lookup-unavailable",),
            feature_level=feature_level,
        )
    return validate_bound_provider_lookup(result, binding, feature_level=feature_level)


def validate_bound_provider_lookup(result: object, binding: LookupBinding, *, feature_level: int = 3) -> ProviderLookupResult:
    if not isinstance(result, ProviderLookupResult):
        raise InvalidProviderLookupResult("provider lookup must return ProviderLookupResult")
    try:
        result.assert_matches(binding)
    except InvalidLookupBinding as exc:
        raise InvalidProviderLookupResult("provider lookup result does not match the authenticated binding") from exc
    if result.feature_level != feature_level:
        raise InvalidProviderLookupResult("provider lookup feature level does not match the caller")

    # A typed result can still carry a mutable handle or terminal payload.
    try:
        validate_lookup_provider_result(
            binding, result.status.value, result.outcome, result.evidence, feature_level=feature_level
        )
    except ProviderResultInvalid as exc:
        raise InvalidProviderLookupResult("provider lookup result is invalid") from exc
    return result


class DispatchReady(BaseException):
    """Private preflight exit, deliberately outside the handler Exception catch."""


def _ready(_call: ToolCall) -> None:
    raise DispatchReady


class FunctionProvider:
    """Core admission owns decisions; the orchestrator supplies concrete tool leaves."""

    def __init__(self, orchestrator: ToolOrchestrator):
        self.orchestrator = orchestrator

    def preflight(self, plan: Record, context: ToolContext) -> ToolExecutionResult | None:
        from ._dispatch_tools import PreflightHost

        return PreflightHost(self.orchestrator, context).run(dispatch.preflight(plan))

    def submit(self, plan: Record, *, context: ToolContext) -> Outcome:
        def check(_call: ToolCall) -> None:
            assert context.ctx is not None
            context.ctx.check_cancelled()

        context.metadata["_vv_agent_tool_dispatch_callback"] = check
        try:
            result = self.orchestrator.run_one(
                ToolCall.from_dict(plan.payload["request"]),
                context=context,
                allowed_tool_names=context.metadata["session_tool_names"],
            )
        except CancelledError:
            return Definitive(
                ToolExecutionResult(
                    tool_call_id=plan.payload["request"]["id"],
                    content="Cooperative cancellation confirmed.",
                    status_code=ToolResultStatus.ERROR,
                    error_code="tool_cancelled",
                    metadata={"definitive_outcome": True},
                ).to_dict(),
                ("cooperative-stop",),
            )
        if isinstance(result, HostToolOutcome):
            return Unknown("host interaction outcome requires a session provider adapter")
        if result.error_code == "tool_timeout":
            return Unknown("handler timeout; thread may still be running")
        return Definitive(result.to_dict(), output_labels=result.output_labels)

    def query(self, handle: dict[str, Any]) -> Outcome:
        return Unknown("ordinary synchronous handlers have no query handle")

    def cancel(self, handle: dict[str, Any]) -> Outcome:
        return Unknown("ordinary synchronous handlers have no provider cancellation handle")

    def authenticate(self, item: InboxItem, plan: Record) -> bool:
        return False  # Ordinary handlers cannot authenticate an external callback.
