"""Pull-only W3 command provider for an explicitly authorized Sandbox Host runtime."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Any, Literal, Protocol, cast

from vv_agent.kernel._canonical_json import canonical_json_bytes, validate_sha256
from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_planning import W3_COMMAND_BINDING, W3_COMMAND_TOOL
from vv_agent.runtime.remote_output import MAX_W3_OUTPUT_BYTES, CommandOutputPage, W3HostOutputTransport
from vv_agent.session.content_runtime import read_record_json
from vv_agent.session.environments import (
    CommandSpec,
    InvalidProviderLookupResult,
    LookupBinding,
    LookupStatus,
    ProviderLookupResult,
)
from vv_agent.session.providers import Accepted, Definitive, Outcome, Unknown
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.store import SessionStore
from vv_agent.tools.base import ToolContext
from vv_agent.tools.handlers.background import background_command_result
from vv_agent.tools.handlers.common import builtin_error
from vv_agent.types import ToolExecutionResult, ToolResultStatus

_Action = Literal["start", "lookup", "stop", "initial"]
_POLICY_FIELDS = {"network_policy_digest", "isolation_policy_digest"}
_NO_START_PROOF_PREFIX = "host_w3_no_start_sha256:"
_REJECTION_PROOF_PREFIX = "host_w3_rejection_sha256:"


class W3HostTransport(Protocol):
    """Authenticated Host client method with the runtime identity and grant issuer bound."""

    def __call__(
        self,
        *,
        execution_id: str,
        action: _Action,
        binding: dict[str, Any],
        command_spec: dict[str, Any] | None,
        yield_time_ms: int | None = None,
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class _CommittedCommand:
    binding: LookupBinding
    operational_policy: dict[str, str]
    spec: CommandSpec
    call_id: str
    yield_time_ms: int

    @property
    def acceptance(self) -> str:
        return f"sandbox-host:accepted:{self.binding.execution_id}"

    def handle(self, *, bound: bool) -> dict[str, Any]:
        binding = self.binding
        handle = {
            "kind": "provider",
            "provider": binding.provider_id,
            "job_id": binding.execution_id,
            "operation_id": binding.operation_id,
            "attempt": binding.attempt,
            "request_digest": binding.request_digest,
            "evidence": [self.acceptance],
            "query_ref": binding.execution_id,
            "cancel_ref": binding.execution_id,
        }
        if bound:
            handle.update(
                execution_id=binding.execution_id,
                command_digest=binding.command_digest,
                environment_id=binding.environment_id,
                generation=binding.generation,
            )
        return handle


class SandboxHostCommandProvider:
    """Supply this provider as Runtime.providers["bash"] on an authorized level-3 route.

    The host supplies one session principal, one Host runtime identity, a fresh
    S1 store factory with key access, and the corresponding grant-bound transport.
    """

    def __init__(
        self,
        *,
        principal: Principal,
        session_id: str,
        runtime_id: str,
        generation: int,
        open_store: Callable[[], AbstractContextManager[SessionStore]],
        execute: W3HostTransport,
        read_output: W3HostOutputTransport | None = None,
    ) -> None:
        self._principal = principal
        self._session_id = session_id
        self._runtime_id = runtime_id
        self._generation = generation
        self._open_store = open_store
        self._execute = execute
        self._read_output = read_output

    def __deepcopy__(self, _memo: dict[int, Any]) -> SandboxHostCommandProvider:
        return self

    def _committed(self, operation_id: str, number: int, *, starting: Record | None = None) -> _CommittedCommand:
        if type(operation_id) is not str or type(number) is not int:
            raise ValueError("Invalid W3 attempt identity.")
        tenant_id, session_id = self._principal.tenant_id, self._session_id
        with self._open_store() as connection:
            store = connection.for_tenant(tenant_id)
            state, records, _ = store.read_state(session_id)
            created = records[0].record if records else None
            if (
                created is None
                or created.kind != "session_created"
                or Principal.from_dict(created._payload["principal"]) != self._principal
            ):
                raise ValueError("The W3 session principal differs from the Host authorization.")
            operation = state.operations[operation_id]
            attempt = operation.attempts[number]
            plan = attempt.execution_plan
            if (
                not attempt.started
                or plan.feature_level != 3
                or plan.session_id != session_id
                or plan.turn_id != operation.turn_id
                or plan._payload["op_kind"] != "tool"
                or plan._payload["provider_binding"] != W3_COMMAND_TOOL
            ):
                raise ValueError("The W3 command dispatch has not committed.")
            turn = state.turns[operation.turn_id]
            if starting is not None and (
                starting.record_id != plan.record_id
                or starting.session_id != session_id
                or attempt.state != "started"
                or number != max(operation.attempts)
                or state.active_turn_id != operation.turn_id
                or turn.cancelled
                or turn.suspended
            ):
                raise ValueError("The W3 start no longer matches the active dispatch.")
            owners = {item.record.record_id: item.seq for item in records}

            def read(owner: Record, slot: str, ref: Any) -> Any:
                return read_record_json(
                    store, tenant_id=tenant_id, session_id=session_id, record_seq=owners[owner.record_id], slot=slot, ref=ref
                )

            prepared = attempt.prepared or attempt.plan
            request = read(prepared, "request", prepared._payload["request"])
            if starting is not None and canonical_json_bytes(starting._payload["request"]) != canonical_json_bytes(request):
                raise ValueError("The W3 start differs from the retained request.")
            environment = dict(turn.start._payload["environment"])
            descriptor = read(turn.start, "environment_descriptor", environment.pop("descriptor"))
            policy = read(turn.start, "environment_operational_policy", environment.pop("operational_policy"))

        identity = plan._payload["execution_identity"]
        binding = LookupBinding(
            tenant_id=tenant_id,
            session_id=session_id,
            operation_id=operation_id,
            attempt=number,
            request_digest=plan._payload["request_digest"],
            idempotency_key=plan._payload["idempotency_key"],
            execution_id=identity["execution_id"],
            command_digest=plan._payload["command_digest"],
            environment_id=environment["environment_id"],
            generation=environment["generation"],
            provider_id=plan._payload["provider_binding"],
        )
        envelope = request[W3_COMMAND_BINDING]
        if (
            binding.environment_id != self._runtime_id
            or binding.generation != self._generation
            or identity
            != {
                "tenant_id": tenant_id,
                "session_id": session_id,
                "operation_id": operation_id,
                "environment_id": binding.environment_id,
                "execution_id": binding.execution_id,
                "operation_key": binding.idempotency_key,
            }
            or envelope["execution_identity"] != identity
            or envelope["command_digest"] != binding.command_digest
            or envelope["environment"] != environment
            or envelope["descriptor"] != descriptor
            or envelope["operational_policy"] != policy
            or type(policy) is not dict
            or set(policy) != _POLICY_FIELDS
            or request["name"] != binding.provider_id
            or type(request["id"]) is not str
            or not request["id"]
        ):
            raise ValueError("The original W3 command differs from the Host authorization.")
        for field in _POLICY_FIELDS:
            validate_sha256(policy[field], field)
        yield_time_ms = request["arguments"].get("yield_time_ms", 1000)
        if type(yield_time_ms) is not int or not 0 <= yield_time_ms <= 10_000:
            raise ValueError("Invalid original W3 observation window.")
        return _CommittedCommand(binding, policy, CommandSpec.from_dict(envelope["command_spec"]), request["id"], yield_time_ms)

    def _observe(
        self, action: _Action, command: _CommittedCommand, *, bound: bool
    ) -> tuple[LookupStatus, Outcome | None, tuple[str, ...]]:
        wire_binding = command.binding.to_dict() | {"operational_policy": dict(command.operational_policy)}
        raw_reply = self._execute(
            execution_id=command.binding.execution_id,
            action=action,
            binding=wire_binding,
            command_spec=command.spec.to_dict() if action == "start" else None,
            yield_time_ms=command.yield_time_ms if action == "start" else None,
        )
        if type(raw_reply) is not dict:
            raise ValueError("Invalid W3 Host receipt shape.")
        reply = cast(dict[str, Any], raw_reply)
        if type(reply.get("contract_version")) is not int or reply["contract_version"] != 1:
            raise ValueError("Invalid W3 Host receipt version.")
        admitted = action == "start" and reply["status"] == "accepted"
        rejected = action == "start" and reply["status"] == "rejected"
        status = LookupStatus.UNKNOWN if rejected else (LookupStatus.RUNNING if admitted else LookupStatus(reply["status"]))
        if action == "start" and not (admitted or rejected) and status is not LookupStatus.UNKNOWN:
            raise ValueError("The W3 Host did not admit the original observation window.")
        fields = {"contract_version", "binding", "status", "evidence"}
        if rejected:
            fields.add("rejection")
        elif action == "initial" and status in {LookupStatus.RUNNING, LookupStatus.EXITED}:
            fields.add("initial")
        elif status is LookupStatus.EXITED:
            fields.add("result")
        if set(reply) != fields or type(reply["binding"]) is not dict:
            raise ValueError("Invalid W3 Host receipt shape.")
        echoed = dict(reply["binding"])
        if echoed.pop("operational_policy") != command.operational_policy:
            raise ValueError("The W3 Host receipt changed operational policy.")
        LookupBinding.from_dict(echoed).assert_matches(command.binding)
        values = reply["evidence"]
        if type(values) is not list or not values or any(type(value) is not str or not value.strip() for value in values):
            raise ValueError("Invalid W3 Host receipt evidence.")
        evidence = tuple(values)
        canonical_json_bytes(evidence)
        if rejected:
            # Only submit can receive this receipt, and it consumes the outcome directly.
            return status, self._start_rejection(command, reply["rejection"], evidence), evidence
        if admitted and "host_original_admitted" not in evidence:
            raise ValueError("The W3 Host did not prove the admitted start.")
        if status is LookupStatus.NOT_STARTED:
            proofs = [
                value.removeprefix(_NO_START_PROOF_PREFIX) for value in evidence if value.startswith(_NO_START_PROOF_PREFIX)
            ]
            if (
                action != "lookup"
                or command.binding.attempt != 1
                or "host_attempt_1_prohibited" not in evidence
                or len(proofs) != 1
            ):
                raise ValueError("The W3 Host did not prove the original attempt was prohibited.")
            validate_sha256(proofs[0], "original no-start proof")
            return status, None, evidence
        if status is LookupStatus.UNKNOWN:
            return status, Unknown("Sandbox Host could not prove execution state"), evidence

        # The admitted, running and exited receipts all prove acceptance of this execution.
        if command.acceptance not in evidence:
            evidence += (command.acceptance,)
        if action == "initial":
            return status, Definitive(self._initial_result(command, status, reply["initial"], evidence), evidence), evidence
        if status is LookupStatus.RUNNING:
            return status, Accepted(command.handle(bound=bound)), evidence
        result = reply["result"]
        if type(result) is not dict or set(result) != {"exit_code", "output", "truncated"}:
            raise ValueError("Invalid W3 Host terminal result shape.")
        tool_result = self._terminal_result(command, result)
        return status, Definitive(tool_result, evidence), evidence

    @staticmethod
    def _start_rejection(command: _CommittedCommand, rejection: Any, evidence: tuple[str, ...]) -> Definitive:
        if (
            type(rejection) is not dict
            or set(rejection) != {"code", "action", "body_sha256"}
            or rejection["action"] != "start"
            or rejection["code"] != "binding_mismatch"
            or len(evidence) != 2
            or evidence[0] != "host_start_prohibited"
            or not evidence[1].startswith(_REJECTION_PROOF_PREFIX)
        ):
            raise ValueError("Invalid permanent W3 Host start rejection.")
        # The authenticated transport verifies this digest against the actual signed request bytes.
        validate_sha256(rejection["body_sha256"], "original start body")
        validate_sha256(evidence[1].removeprefix(_REJECTION_PROOF_PREFIX), "original start prohibition proof")
        result = builtin_error(
            "Sandbox Host rejected the frozen execution environment before command admission.",
            "binding_mismatch",
            details={"retryable": False},
        )
        result.tool_call_id = command.call_id
        return Definitive(result.to_dict(), evidence)

    @staticmethod
    def _terminal_result(command: _CommittedCommand, result: dict[str, Any]) -> dict[str, Any]:
        code, output, truncated = result["exit_code"], result["output"], result["truncated"]
        if (
            type(code) is not int
            or not 0 <= code <= 255
            or type(output) is not str
            or len(output.encode("utf-8")) > command.spec.output_bytes
            or type(truncated) is not bool
        ):
            raise ValueError("Invalid W3 Host terminal result values.")
        metadata: dict[str, Any] = {"exit_code": code, "output_truncated": truncated}
        if truncated:
            projection = background_command_result(
                {"status": "completed" if code == 0 else "failed", "exit_code": code, "output": output},
                capture_incomplete=True,
            )
            output = projection.content
            metadata["retention"] = projection.metadata["retention"]
        tool_result = ToolExecutionResult(
            tool_call_id=command.call_id,
            content=output if output or code == 0 else f"command exited with code {code}",
            status_code=ToolResultStatus.SUCCESS if code == 0 else ToolResultStatus.ERROR,
            error_code=None if code == 0 else "command_failed",
            metadata=metadata,
        ).to_dict()
        canonical_json_bytes(tool_result)
        return tool_result

    def _initial_result(
        self, command: _CommittedCommand, status: LookupStatus, initial: object, evidence: tuple[str, ...]
    ) -> dict[str, Any]:
        if type(initial) is not dict or "host_original_initial_observation" not in evidence:
            raise ValueError("The W3 Host did not prove an original initial observation.")
        result = cast(dict[str, Any], initial)
        fields = {"yield_time_ms", "output", "truncated"}
        if status is LookupStatus.EXITED:
            fields.add("exit_code")
        if set(result) != fields or type(result["yield_time_ms"]) is not int or result["yield_time_ms"] != command.yield_time_ms:
            raise ValueError("The W3 Host returned a different initial observation window.")
        if status is LookupStatus.EXITED:
            return self._terminal_result(command, result)
        output, truncated = result["output"], result["truncated"]
        if type(output) is not str or len(output.encode("utf-8")) > command.spec.output_bytes or type(truncated) is not bool:
            raise ValueError("Invalid W3 Host initial preview.")
        tool_result = background_command_result(
            {
                "status": "running",
                "session_id": command.binding.execution_id,
                "output": output,
                "output_truncated": truncated,
            },
            capture_incomplete=truncated,
        )
        tool_result.tool_call_id = command.call_id
        return tool_result.to_dict()

    def submit(self, plan: Record, *, context: ToolContext) -> Outcome:
        if context.principal != self._principal or plan.operation_id is None or plan.attempt is None:
            return Unknown("W3 command submission lacks the authorized session principal")
        try:
            command = self._committed(plan.operation_id, plan.attempt, starting=plan)
            token = context.ctx.cancellation_token if context.ctx is not None else None
            if token is None or token.cancelled:
                return Unknown("W3 command authorization expired before submission")
            _, outcome, _ = self._observe("start", command, bound=False)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            return Unknown("Sandbox Host did not confirm command submission")
        return outcome if outcome is not None else Unknown("Sandbox Host did not confirm command acceptance")

    def lookup(self, execution_id: str, binding: LookupBinding) -> ProviderLookupResult:
        if execution_id != binding.execution_id:
            raise InvalidProviderLookupResult("execution ID differs from the original W3 binding")
        try:
            command = self._committed(binding.operation_id, binding.attempt)
            binding.assert_matches(command.binding)
            status, outcome, evidence = self._observe("lookup", command, bound=True)
            return ProviderLookupResult(binding, status, outcome, evidence, feature_level=3)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            return ProviderLookupResult(
                binding,
                LookupStatus.UNKNOWN,
                Unknown("Sandbox Host did not prove the original execution state"),
                ("sandbox-host:lookup-unconfirmed",),
                feature_level=3,
            )

    def _parked(self, handle: dict[str, Any], action: Literal["initial", "stop"]) -> Outcome:
        try:
            command = self._committed(handle["operation_id"], handle["attempt"])
            self._assert_parked_handle(command, handle)
            _, outcome, _ = self._observe(action, command, bound=True)
            if isinstance(outcome, Definitive):
                return outcome
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            pass
        return Unknown("Sandbox Host did not prove the parked execution outcome")

    @staticmethod
    def _assert_parked_handle(command: _CommittedCommand, handle: dict[str, Any]) -> None:
        if (
            type(handle) is not dict
            or handle != command.handle(bound=True)
            or type(handle["attempt"]) is not int
            or type(handle["generation"]) is not int
        ):
            raise ValueError("The W3 handle differs from the original execution.")

    def query(self, handle: dict[str, Any]) -> Outcome:
        return self._parked(handle, "initial")

    def observe_output(self, execution_id: str, binding: LookupBinding) -> CommandOutputPage:
        """Read one bounded prefix through the currently authorized attachment."""
        if self._read_output is None or execution_id != binding.execution_id:
            raise PermissionError("W3 command output is not authorized")
        command = self._committed(binding.operation_id, binding.attempt)
        binding.assert_matches(command.binding)
        budget = min(command.spec.output_bytes, MAX_W3_OUTPUT_BYTES)
        raw = self._read_output(
            execution_id=execution_id,
            binding=command.binding.to_dict() | {"operational_policy": dict(command.operational_policy)},
            offset=0,
            limit=budget,
            max_output_bytes=budget,
        )
        if type(raw) is not dict or set(raw) != {"state", "output", "next_offset", "exit_code", "truncated"}:
            raise ValueError("Invalid W3 output page shape")
        reply = cast(dict[str, Any], raw)
        page = CommandOutputPage(command.binding, reply["state"], reply["output"], reply["exit_code"], reply["truncated"])
        if type(reply["next_offset"]) is not int or reply["next_offset"] != len(page.output) or len(page.output) > budget:
            raise ValueError("W3 output page exceeds the committed command budget")
        return page

    def cancel(self, handle: dict[str, Any]) -> Outcome:
        return self._parked(handle, "stop")

    def stop(self, handle: dict[str, Any], binding: LookupBinding) -> ProviderLookupResult:
        """Stop through the authorized attachment without treating acknowledgement as exit."""
        try:
            command = self._committed(binding.operation_id, binding.attempt)
            binding.assert_matches(command.binding)
            self._assert_parked_handle(command, handle)
            status, outcome, evidence = self._observe("stop", command, bound=True)
            return ProviderLookupResult(binding, status, outcome, evidence, feature_level=3)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError):
            return ProviderLookupResult(
                binding,
                LookupStatus.UNKNOWN,
                Unknown("Sandbox Host did not prove the original execution stopped"),
                ("sandbox-host:stop-unconfirmed",),
                feature_level=3,
            )

    def authenticate(self, item: InboxItem, plan: Record) -> bool:
        return False
