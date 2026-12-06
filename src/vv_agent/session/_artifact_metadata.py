"""Host-mediated metadata for one preauthorized artifact."""

from __future__ import annotations

import http.client
import json
from collections.abc import Callable
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_planning import _frozen_environment
from vv_agent.tools.base import ToolContext
from vv_agent.tools.function import FunctionTool
from vv_agent.tools.handlers.common import builtin_error
from vv_agent.tools.metadata import ToolIdempotency, ToolMetadata, ToolSideEffect
from vv_agent.types import ToolExecutionResult

from ._driver_scope import _invoke
from .environments import EnvironmentCapabilities
from .providers import Definitive, Outcome, Unknown
from .records import InboxItem, Record
from .runtime import InvalidTrustedEnvironmentBinding, RuntimeNotReady, TrustedEnvironmentBinding

if TYPE_CHECKING:
    from .kernel import _Driver


_TOOL = "artifact_metadata"
_SERVICE = "artifact_store"
_ACTION = "head"
_HEAD_SECONDS = 5.0
_DENIED = "The host did not authorize metadata access for this operation."


def _identity(principal: Principal) -> tuple[str, str, str]:
    return principal.tenant_id, principal.subject_kind, principal.subject_id


@dataclass(frozen=True, slots=True)
class _ArtifactScope:
    principal: Principal
    session_principal: Principal
    session_id: str
    operation_id: str
    attempt: int
    input_id: str
    environment_id: str
    generation: int
    service: str = _SERVICE
    action: str = _ACTION


def _error(plan: Record, message: str, code: str) -> Definitive:
    result = builtin_error(message, code)
    result.tool_call_id = plan._payload["request"]["id"]
    return Definitive(result.to_dict(), (f"host:{code}",))


def artifact_metadata_tool() -> FunctionTool:
    def denied(_context, _arguments):
        return builtin_error(_DENIED, "artifact_metadata_denied")

    return FunctionTool(
        name=_TOOL,
        description="Read the size and existence of the one artifact approved for this Task.",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke=denied,
        tool_metadata=ToolMetadata(side_effect=ToolSideEffect.NETWORK, idempotency=ToolIdempotency.SUPPORTED),
    )


class ArtifactMetadataProvider:
    """Opt-in Provider for one fixed host-authorized artifact metadata operation."""

    def __init__(
        self,
        *,
        principal: tuple[str, str, str],
        session_id: str,
        environment_id: str,
        generation: int,
        artifact_url: str | None = None,
        bearer: str | None = None,
        head: Callable[[_ArtifactScope, float], dict] | None = None,
    ) -> None:
        if len(principal) != 3 or any(not isinstance(part, str) or not part for part in principal):
            raise ValueError("artifact mediation requires a tenant and principal identity")
        if not session_id or not environment_id or type(generation) is not int or generation < 0:
            raise ValueError("artifact mediation requires a fixed session and environment generation")
        self._principal = tuple(principal)
        self._session_id = session_id
        self._environment_id = environment_id
        self._generation = generation
        self._slot = BoundedSemaphore()
        if head is not None:
            if not callable(head) or artifact_url is not None or bearer is not None:
                raise ValueError("artifact mediation requires exactly one fixed host operation")
            self._head = head
        elif artifact_url is not None and bearer is not None:
            self._head = self._fixed_http_head(artifact_url, bearer)
        else:
            raise ValueError("artifact mediation requires a fixed host operation")

    @staticmethod
    def _fixed_http_head(artifact_url: str, bearer: str) -> Callable[[_ArtifactScope, float], dict]:
        try:
            parsed = urlsplit(artifact_url)
            port = parsed.port
        except ValueError:
            raise ValueError("invalid host artifact service destination") from None
        hostname = parsed.hostname
        secure = parsed.scheme == "https"
        local = parsed.scheme == "http" and hostname in {"127.0.0.1", "::1"}
        if (
            not (secure or local)
            or not hostname
            or parsed.username is not None
            or parsed.query
            or parsed.fragment
            or not parsed.path.startswith("/")
            or len(artifact_url) > 2048
            or any(not 32 < ord(char) < 127 for char in artifact_url)
        ):
            raise ValueError("artifact mediation requires a fixed HTTPS artifact URL or a loopback test service")
        if not bearer or len(bearer) > 4096 or any(not 32 < ord(char) < 127 for char in bearer):
            raise ValueError("invalid host artifact service credential")
        connect = http.client.HTTPSConnection if secure else http.client.HTTPConnection

        def head(_scope: _ArtifactScope, timeout: float) -> dict:
            connection = connect(hostname, port, timeout=timeout)
            try:
                connection.request("HEAD", parsed.path, headers={"Authorization": f"Bearer {bearer}"})
                with connection.getresponse() as response:
                    if response.status == 404:
                        return {"exists": False}
                    if response.status != 200:
                        raise ValueError("artifact service rejected metadata access")
                    (length,) = response.headers.get_all("Content-Length", [])
                    if not length.isascii() or not length.isdecimal() or len(length) > 16:
                        raise ValueError("invalid artifact size")
                    return {"exists": True, "size_bytes": int(length)}
            finally:
                connection.close()

        return head

    def __deepcopy__(self, memo: dict[int, object]) -> ArtifactMetadataProvider:
        del memo
        return self

    def submit(self, plan: Record, *, context: ToolContext) -> Definitive:
        del context
        return _error(plan, _DENIED, "artifact_metadata_denied")

    def query(self, handle: dict) -> Unknown:
        del handle
        return Unknown("artifact metadata does not issue asynchronous handles")

    def cancel(self, handle: dict) -> Unknown:
        del handle
        return Unknown("artifact metadata does not issue asynchronous handles")

    def authenticate(self, item: InboxItem, plan: Record) -> bool:
        del item, plan
        return False

    def _submit_authorized(self, plan: Record, scope: _ArtifactScope, *, timeout: float) -> Definitive:
        request = plan._payload["request"]
        if (
            _identity(scope.principal) != self._principal
            or _identity(scope.session_principal) != self._principal
            or scope.session_id != self._session_id
            or scope.session_id != plan.session_id
            or scope.operation_id != plan.operation_id
            or scope.attempt != plan.attempt
            or scope.environment_id != self._environment_id
            or scope.generation != self._generation
            or (scope.service, scope.action) != (_SERVICE, _ACTION)
            or plan._payload["provider_binding"] != _TOOL
            or request["name"] != _TOOL
            or request["arguments"] != {}
        ):
            return _error(plan, _DENIED, "artifact_metadata_denied")
        if not timeout > 0 or not self._slot.acquire(blocking=False):
            return _error(plan, "The host artifact service is unavailable.", "artifact_metadata_unavailable")
        try:
            metadata = self._head(scope, min(timeout, _HEAD_SECONDS))
            if type(metadata) is not dict:
                raise ValueError("invalid artifact metadata")
            size = metadata.get("size_bytes")
            if metadata.get("exists") is True:
                if set(metadata) != {"exists", "size_bytes"} or type(size) is not int or not 0 <= size < 1 << 53:
                    raise ValueError("invalid artifact size")
            elif metadata.get("exists") is not False or set(metadata) != {"exists"}:
                raise ValueError("invalid artifact metadata")
        except PermissionError:
            return _error(plan, _DENIED, "artifact_metadata_denied")
        except (http.client.HTTPException, OSError, TypeError, ValueError):
            return _error(plan, "The host artifact service is unavailable.", "artifact_metadata_unavailable")
        finally:
            self._slot.release()
        result = ToolExecutionResult(tool_call_id=request["id"], content=json.dumps(metadata, separators=(",", ":")))
        return Definitive(result.to_dict(), ("host:artifact-metadata",))


@dataclass(frozen=True, slots=True)
class _PreparedArtifactMetadata:
    scope: _ArtifactScope
    deadline: float


def prepare_artifact_metadata(
    driver: _Driver,
    plan: Record,
    *,
    session_principal: Principal | None,
) -> _PreparedArtifactMetadata | Definitive | Unknown | RuntimeNotReady:
    state = driver.state
    turn = state.turns.get(plan.turn_id or "")
    if (
        session_principal is None
        or turn is None
        or turn.start.feature_level != 3
        or state.active_turn_id != plan.turn_id
        or plan.operation_id is None
        or plan.attempt is None
    ):
        return _error(plan, _DENIED, "artifact_metadata_denied")
    input_ids = turn.start._payload["input_ids"]
    if len(input_ids) != 1:
        return _error(plan, _DENIED, "artifact_metadata_denied")
    actor = driver.store.read_input(driver.sid, input_ids[0])
    if actor is None or actor.consumed_seq is None or actor.item.actor is None or actor.item.admission_proof is None:
        return _error(plan, _DENIED, "artifact_metadata_denied")
    principal = Principal.from_dict(actor.item.actor)
    if _identity(principal) != _identity(session_principal) or principal.tenant_id != driver.tenant_id:
        return _error(plan, _DENIED, "artifact_metadata_denied")
    descriptor, capabilities, policy = _frozen_environment(driver, plan.turn_id)
    frozen = TrustedEnvironmentBinding(EnvironmentCapabilities.from_dict(capabilities), descriptor, policy)
    runtime = driver.runtime
    session_id = driver.sid
    operation_id = plan.operation_id
    attempt_number = plan.attempt
    input_id = input_ids[0]
    token = driver.scope.token
    deadline = runtime.clock.monotonic() + min(runtime.tool_timeout, _HEAD_SECONDS)

    def attach() -> _PreparedArtifactMetadata | Definitive | RuntimeNotReady:
        if token.cancelled or runtime.clock.monotonic() >= deadline:
            return _error(plan, _DENIED, "artifact_metadata_denied")
        try:
            attached = runtime._attach_turn_environment_with_readiness(frozen, principal=session_principal, session_id=session_id)
        except InvalidTrustedEnvironmentBinding:
            return _error(plan, _DENIED, "artifact_metadata_denied")
        except RuntimeNotReady as exc:
            attached = exc
        if token.cancelled or runtime.clock.monotonic() >= deadline:
            return _error(plan, _DENIED, "artifact_metadata_denied")
        if isinstance(attached, RuntimeNotReady):
            return attached
        return _PreparedArtifactMetadata(
            _ArtifactScope(
                principal=principal,
                session_principal=attached.principal,
                session_id=session_id,
                operation_id=operation_id,
                attempt=attempt_number,
                input_id=input_id,
                environment_id=attached.capabilities.environment_id,
                generation=attached.capabilities.generation,
            ),
            deadline,
        )

    return cast(
        _PreparedArtifactMetadata | Definitive | Unknown | RuntimeNotReady,
        _invoke(driver.scope, cast(Callable[[], Outcome], attach), min(runtime.tool_timeout, _HEAD_SECONDS)),
    )


def invoke_artifact_metadata(
    driver: _Driver,
    provider: ArtifactMetadataProvider,
    plan: Record,
    started: Record,
    prepared: _PreparedArtifactMetadata | Definitive | Unknown,
) -> Outcome:
    if isinstance(prepared, (Definitive, Unknown)):
        return prepared
    operation = driver.state.operations.get(plan.operation_id or "")
    attempt = operation.attempts.get(plan.attempt or 0) if operation is not None else None
    if (
        driver.state.active_turn_id != plan.turn_id
        or attempt is None
        or attempt.dispatch is None
        or attempt.dispatch.record_id != started.record_id
    ):
        return _error(plan, _DENIED, "artifact_metadata_denied")
    clock = driver.runtime.clock
    token = driver.scope.token
    remaining = prepared.deadline - clock.monotonic()
    if token.cancelled or not remaining > 0:
        return _error(plan, _DENIED, "artifact_metadata_denied")

    def submit() -> Outcome:
        timeout = prepared.deadline - clock.monotonic()
        if token.cancelled or not timeout > 0:
            return _error(plan, _DENIED, "artifact_metadata_denied")
        return provider._submit_authorized(plan, prepared.scope, timeout=timeout)

    return _invoke(driver.scope, submit, remaining)
