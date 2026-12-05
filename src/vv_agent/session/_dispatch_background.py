"""Observe or stop an already exposed W3 execution through its attached environment."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vv_agent.kernel import _driver_planning as planning
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_recovery import _committed_lookup_binding
from vv_agent.kernel._provider_outcomes import _provider_evidence
from vv_agent.kernel._state import queued_input_starts_turn
from vv_agent.kernel._tool_names import STOP_BACKGROUND_COMMAND_TOOL_NAME
from vv_agent.kernel._tool_result_checks import provider_result_identity
from vv_agent.runtime.remote_output import CommandOutputPage
from vv_agent.tools.handlers.background import background_command_result
from vv_agent.tools.handlers.common import builtin_error
from vv_agent.types import ToolExecutionResult, ToolResultStatus

from .environments import EnvironmentCapabilities, InvalidProviderLookupResult, LookupBinding, LookupStatus
from .providers import (
    Accepted,
    Definitive,
    ProviderResultInvalid,
    lookup_provider,
    validate_bound_provider_lookup,
    validate_provider_result,
)
from .records import Record, copy_json
from .runtime import TrustedEnvironmentBinding

if TYPE_CHECKING:
    from vv_agent.runtime.remote_environment import SandboxHostCommandProvider

    from .kernel import _Driver
    from .runtime import AttachedEnvironment


@dataclass(frozen=True, slots=True)
class OriginalBackgroundCommand:
    plan: Record
    binding: LookupBinding
    environment: TrustedEnvironmentBinding


def _turn_principal(driver: _Driver, turn_id: str) -> Principal | None:
    input_id = driver.state.turns[turn_id].start._payload["input_ids"][0]
    admitted = driver.state.applied_inputs.get(input_id)
    if admitted is None or input_id not in driver.state.admitted_inputs or not queued_input_starts_turn(admitted):
        return None
    return Principal.from_dict(admitted._payload["input"]["actor"])


def original_background_command(
    driver: _Driver, plan: Record, current: TrustedEnvironmentBinding
) -> OriginalBackgroundCommand | None:
    execution_id = plan._payload["request"]["arguments"].get("session_id")
    if not isinstance(execution_id, str) or len(execution_id) != 64 or plan.turn_id is None:
        return None
    for operation in reversed(driver.state.operations.values()):
        if operation.kind != "tool":
            continue
        for attempt in reversed(operation.attempts.values()):
            identity = attempt.plan._payload.get("execution_identity")
            if not isinstance(identity, dict) or identity.get("execution_id") != execution_id:
                continue
            receipt = attempt.result
            if not attempt.started or receipt is None or receipt._payload["context"] not in ("normal", "correction"):
                continue
            # The authenticated logical fold holds the tool receipt already shown to the model.
            result = receipt._payload["result"]
            metadata = result.get("metadata", {})
            if (
                result.get("status_code") != ToolResultStatus.SUCCESS.value
                or metadata.get("status") not in ("running", "stopping", "unknown")
                or metadata.get("session_id") != execution_id
            ):
                continue
            prior, active = _turn_principal(driver, operation.turn_id), _turn_principal(driver, plan.turn_id)
            if prior is None or prior != active or prior.tenant_id != driver.tenant_id:
                return None
            source = driver.hydrate_plan(attempt.execution_plan)
            binding = _committed_lookup_binding(driver, source)
            if binding is None or binding.session_id != plan.session_id:
                return None
            descriptor, capabilities, policy = planning._frozen_environment(driver, source.turn_id)
            original = TrustedEnvironmentBinding(EnvironmentCapabilities.from_dict(capabilities), descriptor, policy)
            if (
                original.capabilities != current.capabilities
                or canonical_json_bytes(original.descriptor) != canonical_json_bytes(current.descriptor)
                or original.operational_policy != current.operational_policy
            ):
                return None
            return OriginalBackgroundCommand(source, binding, original)
    return None


def background_denied(plan: Record, message: str, code: str = "background_execution_denied") -> Definitive:
    result = builtin_error(message, code)
    result.tool_call_id = plan._payload["request"]["id"]
    return Definitive(result.to_dict(), ("host:background-execution-denied",))


def manage_background_execution(
    environment: AttachedEnvironment | SandboxHostCommandProvider,
    original: OriginalBackgroundCommand,
    plan: Record,
    *,
    authorized: Callable[[], bool],
) -> Definitive:
    request = plan._payload["request"]
    binding = original.binding
    stop = request["name"] == STOP_BACKGROUND_COMMAND_TOOL_NAME
    stop_execution = getattr(environment, "stop", None)

    def observation(status: str, evidence: tuple[str, ...]) -> Definitive:
        projected = background_command_result({"session_id": binding.execution_id, "status": status})
        projected.tool_call_id = request["id"]
        return Definitive(projected.to_dict(), evidence)

    read_output = getattr(environment, "observe_output", None)
    if not stop and callable(read_output):
        if not authorized():
            return observation("unknown", ("host:background-authorization-expired",))
        try:
            page = read_output(binding.execution_id, binding)
            if not isinstance(page, CommandOutputPage):
                raise ValueError("Invalid provider command output")
            page.binding.assert_matches(binding)
        except PermissionError:
            return background_denied(plan, "Background execution output is no longer authorized.")
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            return observation("unknown", ("provider:background-output-unconfirmed",))
        if not authorized():
            return observation("unknown", ("host:background-authorization-expired",))
        if page.state == "UNKNOWN":
            return observation("unknown", ("provider:background-output-unconfirmed",))
        incomplete = page.truncated
        try:
            output = page.output.decode("utf-8")
        except UnicodeDecodeError:
            output = page.output.decode("utf-8", errors="replace")
            incomplete = True
        projected = background_command_result(
            {
                "session_id": binding.execution_id,
                "status": {"RUNNING": "running", "SUCCEEDED": "completed", "FAILED": "failed"}[page.state],
                "output": output,
                "exit_code": page.exit_code,
            },
            capture_incomplete=incomplete,
        )
        projected.tool_call_id = request["id"]
        projected.metadata["output_truncated"] = incomplete
        return Definitive(projected.to_dict(), ("provider:original-command-output",))

    if not callable(getattr(environment, "lookup", None)) or (stop and not callable(stop_execution)):
        return background_denied(
            plan, "The attached environment cannot manage this execution.", "background_execution_unsupported"
        )

    try:
        lookup = lookup_provider(environment, binding.execution_id, binding)
    except (InvalidProviderLookupResult, ProviderResultInvalid, PermissionError):
        return background_denied(plan, "Background execution evidence does not match the original command.")
    except (OSError, RuntimeError):
        return observation("unknown", ("provider:background-lookup-unavailable",))

    acceptance_evidence: tuple[str, ...] = ()
    if stop and lookup.status is LookupStatus.RUNNING:
        if not authorized():
            return observation("unknown", ("host:background-authorization-expired",))
        assert isinstance(lookup.outcome, Accepted) and callable(stop_execution)
        handle = lookup.outcome.handle
        acceptance_evidence = _provider_evidence(handle["evidence"])
        try:
            lookup = validate_bound_provider_lookup(stop_execution(copy_json(handle), binding), binding)
        except (InvalidProviderLookupResult, ProviderResultInvalid, OSError, RuntimeError):
            return observation("unknown", ("provider:background-stop-unconfirmed",))
        if isinstance(lookup.outcome, Accepted) and lookup.outcome.handle["job_id"] != handle["job_id"]:
            return observation("unknown", ("provider:background-stop-unconfirmed",))

    if lookup.status is LookupStatus.EXITED:
        assert isinstance(lookup.outcome, Definitive)
        if not set(acceptance_evidence).issubset(lookup.outcome.evidence):
            return observation("unknown", ("provider:background-terminal-unconfirmed",))
        try:
            validate_provider_result(original.plan, lookup.outcome)
        except ProviderResultInvalid:
            return observation("unknown", ("provider:background-terminal-unconfirmed",))
        result = ToolExecutionResult.from_dict(provider_result_identity(lookup.outcome.result))
        result.tool_call_id = request["id"]
        result.metadata["session_id"] = binding.execution_id
        if result.metadata.get("status") not in ("completed", "failed", "timeout", "stopped"):
            result.metadata["status"] = "completed" if result.status_code is ToolResultStatus.SUCCESS else "failed"
        return Definitive(result.to_dict(), lookup.evidence)
    if lookup.status is LookupStatus.RUNNING:
        return observation("stopping" if stop else "running", lookup.evidence)
    return observation("unknown", lookup.evidence)
