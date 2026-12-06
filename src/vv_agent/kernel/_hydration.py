"""Typed, dependency-injected hydration for S1 content references.

This module is the kernel-side boundary between encrypted content readers and
runtime values. It does not own a database connection, key, or execution state:
the caller supplies a reader already scoped to one tenant, session, and owner.
"""

from __future__ import annotations

import hmac
import json
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Any, Protocol, cast, runtime_checkable

from ._budget_values import RunBudgetLimits
from ._canonical_json import canonical_json_bytes, utf16_sort_key, validate_sha256
from ._content import (
    ContentBindingMismatch,
    ContentRef,
    KeyUnavailable,
)
from ._content import (
    ContentIntegrityError as _BackendContentIntegrityError,
)
from ._content import (
    ContentUnavailable as _BackendContentUnavailable,
)
from ._execution_values import AgentTask
from ._message_values import Message
from ._record_codec import RecordError, validate
from ._record_schema import CHILD_ADMISSION, DEFINITION_MODEL_BINDING, SEED


class HydrationError(RuntimeError):
    """Base class for failures while turning an encrypted slot into a value."""


class MissingContent(HydrationError):
    """The linked content object does not exist or is no longer readable."""


class MissingContentLink(HydrationError):
    """The tenant/session/owner/slot link is absent or does not name this ref."""


class IntegrityFailure(HydrationError):
    """Content metadata, ciphertext, authentication, or claimed size is invalid."""


class TypedSchemaFailure(HydrationError):
    """The decrypted bytes are not valid current, canonical typed content."""


class ReferenceDigestMismatch(HydrationError):
    """The ContentRef does not match the reference digest recorded by its owner."""


class UnsupportedHydrationSlot(HydrationError):
    """The requested content shape has no complete typed parser in this phase."""


@runtime_checkable
class ContentReader(Protocol):
    """Read one owner-bound content link and return its decrypted bytes.

    Implementations must verify the session, owner, slot, and ``ref`` link
    binding before decrypting. They must raise :class:`MissingContentLink` for
    an absent or mismatched link and :class:`MissingContent` for a present link
    whose content object is unavailable. Key and integrity failures may use
    the content-store exceptions and are translated by ``SessionHydrator``.
    """

    def read(
        self,
        tenant_id: str,
        session_id: str,
        owner: str,
        slot: str,
        ref: ContentRef,
    ) -> bytes: ...


class HydrationSlot(StrEnum):
    CONTENT_REF = "content_ref"
    PRINCIPAL_ATTRIBUTES = "principal.attributes"
    WORKSPACE = "workspace"
    DEFINITION = "definition"
    INPUT = "input"
    TASK = "task"
    BUDGET = "budget"
    REQUEST = "request"
    RESULT = "result"
    USAGE = "usage"
    EVIDENCE = "evidence"
    MESSAGES = "messages"


@dataclass(frozen=True, slots=True)
class DefinitionContent:
    """The current definition container with its embedded task parsed strictly."""

    agent_name: str
    memory_settings: dict[str, Any]
    child_tools: tuple[str, ...]
    model_binding: dict[str, Any]
    capabilities: dict[str, dict[str, Any]]
    task: AgentTask
    tools: tuple[dict[str, Any], ...]
    policy_authority: dict[str, Any] | None = None


_BUDGET_FIELDS = frozenset(
    {
        "max_total_tokens",
        "max_uncached_input_tokens",
        "max_tool_calls",
        "max_tool_calls_by_name",
        "max_wall_time_ms",
        "max_host_cost",
        "unavailable_metric_policy",
    }
)
_DEFINITION_FIELDS = frozenset(
    {
        "agent_name",
        "memory_settings",
        "child_tools",
        "model_binding",
        "capabilities",
        "task",
        "tools",
    }
)
_HOST_COST_FIELDS = frozenset({"unit", "currency", "amount_microunits"})


def reference_digest(ref: ContentRef) -> str:
    """Return ``SHA256(JCS(ref.to_dict()))`` for a committed reference form.

    ``ContentRef.mac`` authenticates plaintext with the session content key.
    This digest authenticates only the canonical reference object and is kept in
    a separate domain.
    """

    if not isinstance(ref, ContentRef):
        raise TypeError("ref must be ContentRef")
    return sha256(canonical_json_bytes(ref.to_dict(), "ContentRef reference form")).hexdigest()


def _non_empty(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate field: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number: {value}")


def _decode_json(
    body: bytes,
    slot: HydrationSlot | str,
    *,
    canonical_checked: bool = False,
) -> Any:
    label = slot.value if isinstance(slot, HydrationSlot) else slot
    if type(body) is not bytes:
        raise TypedSchemaFailure(f"{label} reader must return bytes")
    try:
        text = body.decode("utf-8", errors="strict")
        value = json.loads(text, object_pairs_hook=_pairs, parse_constant=_reject_constant)
        canonical = None if canonical_checked else canonical_json_bytes(value, label)
    except (UnicodeError, ValueError, TypeError) as exc:
        raise TypedSchemaFailure(f"{label} is not valid canonical JSON") from exc
    if canonical is not None and canonical != body:
        raise TypedSchemaFailure(f"{label} is not canonical JSON")
    return value


def _object(value: Any, slot: HydrationSlot) -> dict[str, Any]:
    if type(value) is not dict:
        raise TypedSchemaFailure(f"{slot.value} must be a JSON object")
    return value


def _exact_object(value: Any, fields: frozenset[str], label: str) -> dict[str, Any]:
    if type(value) is not dict or set(value) != fields:
        actual = set(value) if type(value) is dict else set()
        missing = sorted(fields - actual)
        unknown = sorted(actual - fields)
        raise TypedSchemaFailure(f"{label} fields are invalid: missing={missing}, unknown={unknown}")
    return value


def _validate_shared(value: Any, schema: dict[str, Any], label: str) -> None:
    try:
        validate(value, schema, canonical=True)
    except RecordError as exc:
        raise TypedSchemaFailure(f"{label} does not match its current schema") from exc


def _parse_agent_task(value: Any) -> AgentTask:
    data = _object(value, HydrationSlot.TASK)
    try:
        return AgentTask.from_dict(data)
    except (TypeError, ValueError) as exc:
        raise TypedSchemaFailure("task does not match the current AgentTask schema") from exc


def _parse_definition(value: Any) -> DefinitionContent:
    fields = _DEFINITION_FIELDS
    if type(value) is dict and "policy_authority" in value:
        fields = fields | {"policy_authority"}
    data = _exact_object(value, fields, "definition")
    agent_name = data["agent_name"]
    if not isinstance(agent_name, str) or not agent_name:
        raise TypedSchemaFailure("definition.agent_name must be a non-empty string")
    for field_name in ("memory_settings", "model_binding", "capabilities", "task"):
        if type(data[field_name]) is not dict:
            raise TypedSchemaFailure(f"definition.{field_name} must be a JSON object")
    child_tools = data["child_tools"]
    if type(child_tools) is not list or not all(isinstance(item, str) and item for item in child_tools):
        raise TypedSchemaFailure("definition.child_tools must be an array of non-empty strings")
    if child_tools != sorted(set(child_tools)):
        raise TypedSchemaFailure("definition.child_tools must be sorted and duplicate-free")
    capabilities = data["capabilities"]
    if not all(isinstance(key, str) and key and type(item) is dict for key, item in capabilities.items()):
        raise TypedSchemaFailure("definition.capabilities must map non-empty names to objects")
    tools = data["tools"]
    if type(tools) is not list or not all(type(item) is dict for item in tools):
        raise TypedSchemaFailure("definition.tools must be an array of objects")
    _validate_shared(data["model_binding"], DEFINITION_MODEL_BINDING, "definition.model_binding")
    authority = data.get("policy_authority")
    if "policy_authority" in data:
        authority = _exact_object(authority, frozenset({"allow_tools", "model_endpoints"}), "definition.policy_authority")
        model_authority = _exact_object(
            authority["model_endpoints"], frozenset({"allowed_regions"}), "definition.policy_authority.model_endpoints"
        )
        check = [authority["allow_tools"]]
        if model_authority["allowed_regions"] is not None:
            check.append(model_authority["allowed_regions"])
        if any(
            type(values) is not list
            or any(type(item) is not str or not item for item in values)
            or values != sorted(set(cast(list[str], values)), key=utf16_sort_key)
            for values in check
        ):
            raise TypedSchemaFailure("definition.policy_authority requires sorted, unique trusted names")
    return DefinitionContent(
        agent_name=agent_name,
        memory_settings=data["memory_settings"],
        child_tools=tuple(child_tools),
        model_binding=data["model_binding"],
        capabilities=capabilities,
        task=_parse_agent_task(data["task"]),
        tools=tuple(tools),
        policy_authority=authority,
    )


def _parse_principal_attributes(value: Any) -> dict[str, Any]:
    data = _object(value, HydrationSlot.PRINCIPAL_ATTRIBUTES)
    if "seed" in data:
        _validate_shared(data["seed"], SEED, "principal attributes seed")
    if "child_admission" in data:
        _validate_shared(data["child_admission"], CHILD_ADMISSION, "principal child admission")
    return data


def _parse_budget(value: Any) -> RunBudgetLimits:
    data = _exact_object(value, _BUDGET_FIELDS, "budget")
    host_cost = data["max_host_cost"]
    if host_cost is not None:
        _exact_object(host_cost, _HOST_COST_FIELDS, "budget.max_host_cost")
    try:
        return RunBudgetLimits.from_dict(data)
    except (TypeError, ValueError) as exc:
        raise TypedSchemaFailure("budget does not match RunBudgetLimits") from exc


def _parse_messages(value: Any) -> list[Message]:
    if type(value) is not list:
        raise TypedSchemaFailure("messages must be a JSON array")
    result: list[Message] = []
    for index, item in enumerate(value):
        if type(item) is not dict:
            raise TypedSchemaFailure(f"messages[{index}] must be an object")
        try:
            result.append(Message.from_dict(cast(dict[str, Any], item)))
        except (TypeError, ValueError) as exc:
            raise TypedSchemaFailure(f"messages[{index}] does not match the current Message schema") from exc
    return result


def _translate_backend_error(exc: Exception) -> HydrationError:
    if isinstance(exc, _BackendContentUnavailable):
        return MissingContent("content is unavailable")
    if isinstance(exc, _BackendContentIntegrityError):
        return IntegrityFailure("content failed integrity validation")
    if isinstance(exc, ContentBindingMismatch):
        return MissingContentLink("content link binding does not match the requested owner or slot")
    return HydrationError("content reader failed")


class SessionHydrator:
    """Hydrate explicitly typed slots from one tenant/session/owner binding."""

    def __init__(
        self,
        reader: ContentReader,
        *,
        tenant_id: str,
        session_id: str,
        owner: str,
        validated_json_refs: set[ContentRef] | None = None,
    ) -> None:
        try:
            self._tenant_id = _non_empty(tenant_id, "tenant_id")
            self._session_id = _non_empty(session_id, "session_id")
            self._owner = _non_empty(owner, "owner")
        except ValueError as exc:
            raise TypedSchemaFailure(str(exc)) from exc
        if not isinstance(reader, ContentReader):
            raise TypeError("reader must implement ContentReader")
        self._reader = reader
        self._validated_json_refs = validated_json_refs

    @property
    def binding(self) -> tuple[str, str, str]:
        return self._tenant_id, self._session_id, self._owner

    def _read(self, slot: HydrationSlot, ref: ContentRef, expected_reference_digest: str | None) -> Any:
        return self._read_link(slot.value, ref, expected_reference_digest)

    def _read_link(self, slot: str, ref: ContentRef, expected_reference_digest: str | None = None) -> Any:
        return self._decode_link(slot, ref, self._read_owned_bytes(slot, ref, expected_reference_digest))

    def _read_owned_bytes(self, slot: str, ref: ContentRef, expected_reference_digest: str | None) -> bytes:
        if not isinstance(ref, ContentRef):
            raise TypedSchemaFailure(f"{slot} requires ContentRef")
        if expected_reference_digest is not None:
            try:
                expected_reference_digest = validate_sha256(
                    expected_reference_digest,
                    f"{slot} expected reference digest",
                )
            except ValueError as exc:
                raise TypedSchemaFailure(str(exc)) from exc
            actual = reference_digest(ref)
            if not hmac.compare_digest(actual, expected_reference_digest):
                raise ReferenceDigestMismatch(f"{slot} reference digest does not match")
        try:
            body = self._reader.read(self._tenant_id, self._session_id, self._owner, slot, ref)
        except (MissingContent, MissingContentLink, KeyUnavailable, IntegrityFailure):
            raise
        except (
            _BackendContentUnavailable,
            _BackendContentIntegrityError,
            ContentBindingMismatch,
        ) as exc:
            raise _translate_backend_error(exc) from exc
        if type(body) is not bytes:
            raise IntegrityFailure(f"{slot} reader returned a non-bytes value")
        if len(body) != ref.size:
            raise IntegrityFailure(f"{slot} size does not match ContentRef")
        return body

    def _decode_link(self, slot: str, ref: ContentRef, body: bytes) -> Any:
        validated_refs = self._validated_json_refs
        canonical_checked = validated_refs is not None and ref in validated_refs
        value = _decode_json(body, slot, canonical_checked=canonical_checked)
        if validated_refs is not None:
            validated_refs.add(ref)
        return value

    def nested(self, kind: str, source: Mapping[str, Any], outer_slot: str, value: Any) -> Any:
        """Hydrate only the nested links declared by the closed publication inventory."""

        from ._content_publication import (
            _MISSING,
            _content_slot_specs,
            _expand_nested_slots,
            _set_path,
            declared_content_ref,
        )

        nested = next((slot.nested for slot in _content_slot_specs(kind, dict(source)) if slot.slot == outer_slot), ())
        if not nested:
            return value
        hydrated = deepcopy(value)
        for path, nested_slot, nested_value in _expand_nested_slots(hydrated, nested, outer_slot):
            if nested_value is _MISSING or nested_value is None:
                continue
            try:
                nested_ref = declared_content_ref(nested_value)
            except ValueError as exc:
                raise TypedSchemaFailure(f"{kind}/{nested_slot} contains a malformed ContentRef") from exc
            if nested_ref is None:
                raise TypedSchemaFailure(f"{kind}/{nested_slot} must be a ContentRef, not plaintext")
            _set_path(hydrated, path, self._read_link(nested_slot, nested_ref))
        return hydrated

    def hydrate(
        self,
        slot: HydrationSlot | str,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> Any:
        """Dispatch only statically declared slots and reject all others."""

        try:
            selected = HydrationSlot(slot)
        except ValueError as exc:
            raise UnsupportedHydrationSlot(f"unsupported hydration slot: {slot!r}") from exc
        if selected is HydrationSlot.CONTENT_REF:
            return self.content_ref(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.PRINCIPAL_ATTRIBUTES:
            return self.principal_attributes(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.WORKSPACE:
            return self.workspace(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.DEFINITION:
            return self.definition(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.INPUT:
            return self.input_content(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.TASK:
            return self.task(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.BUDGET:
            return self.budget(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.REQUEST:
            return self.request(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.RESULT:
            return self.result(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.USAGE:
            return self.usage(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.EVIDENCE:
            return self.evidence(ref, expected_reference_digest=expected_reference_digest)
        if selected is HydrationSlot.MESSAGES:
            return self.messages(ref, expected_reference_digest=expected_reference_digest)
        raise UnsupportedHydrationSlot(f"unsupported hydration slot: {selected.value}")

    def content_ref(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> ContentRef:
        value = _object(self._read(HydrationSlot.CONTENT_REF, ref, expected_reference_digest), HydrationSlot.CONTENT_REF)
        try:
            return ContentRef.from_dict(value)
        except (TypeError, ValueError) as exc:
            raise TypedSchemaFailure("content_ref does not match the current ContentRef schema") from exc

    def principal_attributes(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> dict[str, Any]:
        return _parse_principal_attributes(self._read(HydrationSlot.PRINCIPAL_ATTRIBUTES, ref, expected_reference_digest))

    def workspace(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> Any:
        return self._read(HydrationSlot.WORKSPACE, ref, expected_reference_digest)

    def definition(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> DefinitionContent:
        value = self._read(HydrationSlot.DEFINITION, ref, expected_reference_digest)
        return _parse_definition(self.nested("turn_started", value, "definition", value))

    def input_content(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> Any:
        """Return one explicitly declared input value without recursing into it."""

        return self._read(HydrationSlot.INPUT, ref, expected_reference_digest)

    def task(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> AgentTask:
        return _parse_agent_task(self._read(HydrationSlot.TASK, ref, expected_reference_digest))

    def budget(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> RunBudgetLimits:
        return _parse_budget(self._read(HydrationSlot.BUDGET, ref, expected_reference_digest))

    def request(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> dict[str, Any]:
        """Return the declared request object without guessing nested C slots."""

        return _object(self._read(HydrationSlot.REQUEST, ref, expected_reference_digest), HydrationSlot.REQUEST)

    def result(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> dict[str, Any]:
        """Return a result envelope; operation-kind decoders remain caller-owned."""

        return _object(self._read(HydrationSlot.RESULT, ref, expected_reference_digest), HydrationSlot.RESULT)

    def usage(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> dict[str, Any]:
        return _object(self._read(HydrationSlot.USAGE, ref, expected_reference_digest), HydrationSlot.USAGE)

    def evidence(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> Any:
        return self._read(HydrationSlot.EVIDENCE, ref, expected_reference_digest)

    def messages(
        self,
        ref: ContentRef,
        *,
        expected_reference_digest: str | None = None,
    ) -> list[Message]:
        return _parse_messages(self._read(HydrationSlot.MESSAGES, ref, expected_reference_digest))


__all__ = [
    "ContentReader",
    "DefinitionContent",
    "HydrationError",
    "HydrationSlot",
    "IntegrityFailure",
    "KeyUnavailable",
    "MissingContent",
    "MissingContentLink",
    "ReferenceDigestMismatch",
    "SessionHydrator",
    "TypedSchemaFailure",
    "UnsupportedHydrationSlot",
    "reference_digest",
]
