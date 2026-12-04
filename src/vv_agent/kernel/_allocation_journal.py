"""Values and errors shared by the external content journals."""

from __future__ import annotations

from dataclasses import astuple, dataclass
from typing import Literal

from ._content import ContentBindingMismatch, ContentUnavailable, _ExactKeyIntent

_LOCATOR_VERSION = b"\x01"


@dataclass(frozen=True, slots=True)
class JournalIdentity:
    journal_id: str
    database_id: str
    namespace: str

    def __post_init__(self) -> None:
        _require_text(*astuple(self))


@dataclass(frozen=True, slots=True)
class AllocationOwner:
    tenant_id: str
    session_id: str
    content_id: str
    admission_session_id: str
    admission_id: str
    provider_instance_id: str
    key_id: str

    def __post_init__(self) -> None:
        _require_text(*astuple(self))


@dataclass(frozen=True, slots=True)
class Allocation:
    journal_id: str
    allocation_id: bytes
    state: Literal["unbound", "bound", "reaping"]
    pin_until_ms: int
    owner: AllocationOwner | None = None
    reservation_etag: str | None = None
    delete_confirmed: bool = False
    put_confirmed: bool = False


@dataclass(frozen=True, slots=True)
class KeyIntent:
    journal_id: str
    intent: _ExactKeyIntent
    state: Literal["reserved", "allocating", "reaping", "retired"]
    pin_until_ms: int
    evidence_id: str | None = None


def _require_text(*values: str) -> None:
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("journal identifiers and ETags must be non-empty text")


def _require_id(allocation_id: bytes) -> None:
    if not isinstance(allocation_id, bytes) or len(allocation_id) != 32:
        raise ValueError("allocation ID must be 32 bytes")


def _allocation_id_from_locator(locator: bytes) -> bytes:
    if not isinstance(locator, bytes) or len(locator) != 33 or not locator.startswith(_LOCATOR_VERSION):
        raise ContentBindingMismatch("external ciphertext locator is invalid")
    return locator[1:]


class _JournalTemporarilyUnavailable(ContentUnavailable):
    """A journal operation failed before producing a reliable answer."""
