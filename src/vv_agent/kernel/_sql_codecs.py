"""Shared SQL constants, error types, ledger proofs, and prefix data structures."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Protocol

from vv_agent.kernel._canonical_json import canonical_json_bytes, validate_sha256
from vv_agent.kernel._content import ContentBindingMismatch, SessionHead
from vv_agent.kernel._records import InboxItem, Record, copy_json
from vv_agent.kernel._reducer import Fold
from vv_agent.kernel._requirements import SessionRequirements, normalize_requirements
from vv_agent.kernel._store import Conflict, StoredInput, StoredRecord, WorkerSupports
from vv_agent.kernel._store import _supports_required_level as _supports_required_level

type _WorkerObservationProfiles = tuple[WorkerSupports, ...] | Mapping[str, tuple[WorkerSupports, ...]]

_DRIVE_DUE_SQL = """
    (s.next_drive_ms<=t.ms OR EXISTS (
        SELECT 1 FROM sk_inbox i
        WHERE i.tenant_id=s.tenant_id AND i.session_id=s.session_id
        AND i.consumed_seq IS NULL AND i.available_ms<=t.ms))
"""
_DRIVE_RUNNABLE_SQL = f"""
    (s.lease_until_ms IS NULL OR s.lease_until_ms<=t.ms)
    AND s.drive_retry_at_ms<=t.ms
    AND {_DRIVE_DUE_SQL}
"""
_STRICT_WRITES_ENABLED_SQL = "EXISTS (SELECT 1 FROM sk_settings WHERE singleton=1 AND storage_major='S1' AND write_level>=5)"
_W6B_WRITES_ENABLED_SQL = "EXISTS (SELECT 1 FROM sk_settings WHERE singleton=1 AND storage_major='S1' AND write_level>=6)"

_INPUT_ADMISSION_DOMAIN = "vv-agent/S1/input"
_CHAIN_DOMAIN = b"vv-agent/S1"
_CHECKPOINT_DOMAIN = "vv-agent/S1/checkpoint"
_CHECKPOINT_PREIMAGE_CACHE_LIMIT = 1024
_CACHEABLE_PROOF_BYTES = 1024
_PROOF_ID = rb'"[A-Za-z0-9._:/-]+"'
_PROOF_UINT = rb"(?:0|[1-9][0-9]{0,15})"
_PROOF_DIGEST = rb'"[0-9a-f]{64}"'
_CACHEABLE_CHECKPOINT_PROOF = re.compile(
    rb'\{"chain_digest":%s,"domain":"%s","key_id":%s,"seq":%s,"session_id":%s,"signed_ms":%s,"tenant_id":%s\}'
    % (_PROOF_DIGEST, re.escape(_CHECKPOINT_DOMAIN.encode()), _PROOF_ID, _PROOF_UINT, _PROOF_ID, _PROOF_UINT, _PROOF_ID)
)
_RECORD_READ_PAGE_SIZE = 256
_COMMIT_PARSE_CACHE_LIMIT = 1024
_INPUT_ITEM_PARSE_CACHE_LIMIT = 4096
_CONFIGURED_VERIFIER = object()


@dataclass(frozen=True)
class _RoutingCache:
    requirements: SessionRequirements
    active_turn_id: str | None
    route_level: int | None = None
    has_model_selection: bool = False
    next_input_id: str | None = None


@dataclass(slots=True)
class _TransactionState:
    depth: int = 0
    epoch: int = 0
    commit_fence: Callable[[], None] | None = None


class InputAdmissionProofError(Conflict):
    """A signed inbox row no longer matches its original trusted admission."""


class LedgerIntegrityError(Conflict):
    """Stored ledger bytes, chain positions, commit metadata or checkpoints do not agree."""


# Static legacy registrations may infer levels 1 and 2. W3 execution is an explicit opt-in.
MAX_WORKER_FEATURE_LEVEL = 2


def _supports_worker_level(level: int) -> bool:
    return 1 <= level <= 6


class UnsupportedFeatureLevel(Conflict):
    """A producer cannot publish work above the database's write-level ceiling."""


class UnsupportedWorkerCapabilities(UnsupportedFeatureLevel):
    """A worker lacks the handler or capability required by active work."""


class SessionNotLive(Conflict):
    """Normal execution is closed while a session is being forgotten or purged."""


class ConsumerNotRegistered(Conflict):
    """The session exists without the requested consumer."""


class LedgerSigner(Protocol):
    """The minimum signing capability used by transactional input admission."""

    def bind_key(self) -> Any:
        """Return an immutable binding exposing ``key_id`` and ``sign(message)``."""
        ...

    def verify(self, key_id: str, message: bytes, signature: bytes) -> bool: ...


def _positive(value: int, name: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _natural(value: int, name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _level(value: Any, name: str) -> int:
    _positive(value, name)
    return value


def _record_level(record: Record) -> int:
    required = _level(record.feature_level, "record feature_level")
    if record.kind == "turn_started":
        requirements = record._payload.get("requirements")
        if isinstance(requirements, dict):
            required = max(required, _level(requirements.get("level", 1), "turn requirement level"))
    elif record.kind == "input_applied":
        input_item = record._payload.get("input")
        if isinstance(input_item, dict):
            required = max(required, _level(input_item.get("feature_level", 1), "input feature_level"))
    return required


def _w3_declaration(feature_level: int, requirements: SessionRequirements | dict[str, Any] | None) -> bool:
    return feature_level == 3 or (requirements is not None and normalize_requirements(requirements).level == 3)


def _w3_record(record: Record) -> bool:
    if record.kind == "input_applied":
        item = record._payload["input"]
        return _w3_declaration(item["feature_level"], item.get("requirements"))
    return _w3_declaration(record.feature_level, record._payload.get("requirements") if record.kind == "turn_started" else None)


def _identity(value: str) -> None:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("identity must be nonempty text without NUL")


def _tenant(value: str) -> None:
    if not isinstance(value, str) or not value or "\x00" in value:
        raise ValueError("tenant_id must be nonempty text without NUL")


def _length_prefixed(value: str) -> bytes:
    encoded = value.encode("utf-8")
    if len(encoded) > 0xFFFFFFFF:
        raise ValueError("chain identity exceeds U32 length framing")
    return len(encoded).to_bytes(4, "big") + encoded


def _initial_chain_digest(tenant_id: str, session_id: str) -> str:
    return sha256(_CHAIN_DOMAIN + _length_prefixed(tenant_id) + _length_prefixed(session_id)).hexdigest()


def _digest_bytes(value: str, name: str) -> bytes:
    try:
        validate_sha256(value, name)
    except ValueError as exc:
        raise LedgerIntegrityError(f"{name} must be a lowercase SHA-256 digest") from exc
    return bytes.fromhex(value)


def _extend_chain_digest(previous: str, seq: int, record_digest: str) -> str:
    _positive(seq, "chain seq")
    return sha256(
        _digest_bytes(previous, "previous chain digest") + seq.to_bytes(8, "big") + _digest_bytes(record_digest, "record digest")
    ).hexdigest()


def _checkpoint_message(
    tenant_id: str,
    session_id: str,
    seq: int,
    chain_digest: str,
    key_id: str,
    signed_ms: int,
) -> bytes:
    return canonical_json_bytes(
        {
            "domain": _CHECKPOINT_DOMAIN,
            "tenant_id": tenant_id,
            "session_id": session_id,
            "seq": seq,
            "chain_digest": chain_digest,
            "key_id": key_id,
            "signed_ms": signed_ms,
        }
    )


def _commit_manifest(
    *,
    head_seq: int,
    head_chain_digest: str,
    records: tuple[tuple[str, str], ...],
    consume_input_ids: tuple[str, ...],
    consumers: tuple[str, ...],
) -> bytes:
    return canonical_json_bytes(
        {
            "head_seq": head_seq,
            "head_chain_digest": head_chain_digest,
            "records": [{"record_id": record_id, "digest": digest} for record_id, digest in records],
            "consume_input_ids": list(consume_input_ids),
            "consumers": list(consumers),
        }
    )


def _input_admission_message(
    tenant_id: str,
    session_id: str,
    input_id: str,
    input_seq: int,
    received_ms: int,
    body_digest: str,
    key_id: str,
    signed_ms: int,
) -> bytes:
    return canonical_json_bytes(
        {
            "domain": _INPUT_ADMISSION_DOMAIN,
            "tenant_id": tenant_id,
            "session_id": session_id,
            "input_id": input_id,
            "input_seq": input_seq,
            "received_ms": received_ms,
            "body_digest": body_digest,
            "key_id": key_id,
            "signed_ms": signed_ms,
        }
    )


def _input_body(item: InboxItem) -> bytes:
    """Encode the clear input body; proof bytes live in SQL columns."""

    return replace(item, admission_proof=None).encode()


def _copy_input_item(item: InboxItem) -> InboxItem:
    return replace(
        item,
        payload=copy_json(item.payload),
        actor=copy_json(item.actor),
        requirements=copy_json(item.requirements),
        admission_proof=copy_json(item.admission_proof),
    )


def _verify_inbox_identity(row: tuple[Any, ...], stored: StoredInput) -> StoredInput:
    if row[8:] != (stored.item.input_id, stored.item.kind):
        raise InputAdmissionProofError(f"stored input SQL identity does not match its body at input_seq {stored.input_seq}")
    return stored


def _require_expected_head(
    expected_head: SessionHead | tuple[int, str] | None,
    *,
    tenant_id: str,
    session_id: str,
    head_seq: int,
    chain_digest: str,
) -> None:
    """Compare a caller-owned head anchor with the SQL row before trusting it."""

    if expected_head is None:
        return
    if isinstance(expected_head, SessionHead):
        expected = (
            expected_head.tenant_id,
            expected_head.session_id,
            expected_head.final_seq,
            expected_head.chain_digest,
        )
    elif (
        type(expected_head) is tuple
        and len(expected_head) == 2
        and type(expected_head[0]) is int
        and isinstance(expected_head[1], str)
    ):
        expected = (tenant_id, session_id, expected_head[0], expected_head[1])
    else:
        raise TypeError("expected_head must be SessionHead or (final_seq, chain_digest)")
    actual = (tenant_id, session_id, head_seq, chain_digest)
    if expected != actual:
        raise ContentBindingMismatch(f"ledger head does not match expected_head at seq {head_seq}")


def stored_input_proof(stored: StoredInput) -> dict[str, Any] | None:
    """Build the exact record proof copied from an authenticated inbox row."""

    proof = stored.item.admission_proof
    if proof is None:
        return None
    return {
        "input_seq": stored.input_seq,
        "received_ms": stored.received_ms,
        "key_id": proof["admission_key_id"],
        "signature": proof["admission_signature"],
        "signed_ms": proof["admission_signed_ms"],
    }


@dataclass(frozen=True, slots=True)
class _ProjectionIndexes:
    operations: dict[tuple[str, int], tuple[StoredRecord, ...]]
    turn_starts: dict[str, StoredRecord]
    turn_dependencies: dict[str, tuple[StoredRecord, ...]]
    inputs_by_id: dict[str, StoredInput]


@dataclass(frozen=True, slots=True)
class _CommitPayload:
    head_seq: int
    head_chain_digest: Any
    records: tuple[tuple[str, str], ...]
    sequences: tuple[tuple[str, int], ...]
    consume_input_ids: tuple[str, ...]
    consumers: tuple[str, ...]


@dataclass
class _Prefix:
    tenant_id: str
    session_id: str
    epoch: int
    head_digest: str
    reducer: Fold
    records: tuple[StoredRecord, ...]
    stored_inputs: tuple[StoredInput, ...] = ()
    inbox_seq: int = 0
    chains: tuple[str, ...] = ()
    read_policy_token: object | None = field(default=None, kw_only=True, repr=False)
    _projection_indexes: _ProjectionIndexes | None = field(default=None, init=False, repr=False)

    def projection_indexes(self) -> _ProjectionIndexes:
        if self._projection_indexes is not None:
            return self._projection_indexes
        operations: dict[tuple[str, int], list[StoredRecord]] = {}
        turn_starts: dict[str, StoredRecord] = {}
        dependencies: dict[str, list[StoredRecord]] = {}
        for stored in self.records:
            record = stored.record
            if (
                record.operation_id is not None
                and record.attempt is not None
                and record.kind
                in {
                    "op_planned",
                    "op_prepared",
                    "op_parked",
                }
            ):
                operations.setdefault((record.operation_id, record.attempt), []).append(stored)
            if record.kind == "turn_started" and record.turn_id is not None:
                turn_starts.setdefault(record.turn_id, stored)
            if record.kind == "boundary_recorded" and record.turn_id is not None:
                dependencies.setdefault(record.turn_id, []).append(stored)
            elif record.kind == "input_applied" and record.turn_id is not None:
                input_id = record._payload["input"]["input_id"]
                if input_id.startswith("compaction/"):
                    dependencies.setdefault(record.turn_id, []).append(stored)
        self._projection_indexes = _ProjectionIndexes(
            operations={key: tuple(values) for key, values in operations.items()},
            turn_starts=turn_starts,
            turn_dependencies={key: tuple(values) for key, values in dependencies.items()},
            inputs_by_id={stored.item.input_id: stored for stored in self.stored_inputs},
        )
        return self._projection_indexes

    @property
    def head_seq(self) -> int:
        return len(self.records)


@dataclass(frozen=True, slots=True)
class DeletionScopeEntry:
    tenant_id: str
    session_id: str
    parent_session_id: str | None
    head_seq: int
    inbox_seq: int
    deletion_state: str
    depth: int
