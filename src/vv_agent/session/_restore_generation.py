"""Independent host storage for one tenant's restore generations."""

from __future__ import annotations

import json
import os
import secrets
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256, validate_sha256
from vv_agent.kernel._content import ContentUnavailable


class _RestorePublicationBusy(ContentUnavailable):
    """A pending operation still owns the current publication generation."""


@dataclass(frozen=True, slots=True)
class _RestoreEvidence:
    primary: str
    journal: str
    provider: str
    objects: str


@dataclass(frozen=True, slots=True)
class _SealTicket:
    generation: int
    nonce: str


@dataclass(frozen=True, slots=True)
class _RestoreManifest:
    installation_id: str
    tenant_id: str
    ticket: _SealTicket
    target_id: str
    evidence: _RestoreEvidence
    signature: bytes

    def signing_bytes(self) -> bytes:
        if type(self.ticket.generation) is not int or not 1 <= self.ticket.generation < 2**53:
            raise ValueError("restore manifest generation is invalid")
        return canonical_json_bytes(
            [
                "vv-agent/host-restore-generation/v1",
                _identity(self.installation_id),
                _identity(self.tenant_id),
                self.ticket.generation,
                validate_sha256(self.ticket.nonce, "restore seal nonce"),
                _identity(self.target_id),
                validate_sha256(self.evidence.primary, "restore primary evidence"),
                validate_sha256(self.evidence.journal, "restore journal evidence"),
                validate_sha256(self.evidence.provider, "restore provider evidence"),
                validate_sha256(self.evidence.objects, "restore object evidence"),
            ]
        )


@dataclass(frozen=True, slots=True)
class _RestoreActivation:
    generation: int
    target_id: str
    nonce: str = field(repr=False)

    def _binding(self) -> tuple[int, str, str]:
        return self.generation, self.target_id, self.nonce


@dataclass(frozen=True, slots=True)
class _RestorePublicationSettlement:
    operation_id: str
    require_pending: Callable[[], None]
    settle: Callable[[], None]
    rollback_attempt_id: Callable[[str], str]

    def __call__(self) -> None:
        self.settle()


def _identity(value: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip() or "\x00" in value:
        raise ValueError("restore identity must be nonempty and canonical")
    return value


class _RestoreGenerationRegister:
    """Serialize cooperating hosts without using a connection or lease as durable ownership."""

    def __init__(self, path: Path, *, installation_id: str, tenant_id: str, verifier: Ed25519PublicKey) -> None:
        self._path = path.absolute()
        self._scope = (_identity(installation_id), _identity(tenant_id))
        self._verifier = verifier

    def provision(self) -> None:
        """Explicit initial creation. An unavailable or existing register is never replaced."""
        os.close(os.open(self._path, os.O_EXCL | os.O_CREAT | os.O_WRONLY, 0o600))
        with self._transaction(provision=True) as db:
            db.execute(
                """
                CREATE TABLE restore_generation(
                  singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                  installation_id TEXT NOT NULL, tenant_id TEXT NOT NULL, verifier BLOB NOT NULL,
                  generation INTEGER NOT NULL CHECK(generation>=1 AND generation<9007199254740992),
                  phase TEXT NOT NULL CHECK(phase IN ('drained','sealed','active')),
                  nonce TEXT NOT NULL, target_id TEXT, manifest BLOB, signature BLOB, pending TEXT, pending_nonce TEXT,
                  CHECK((phase='drained')=(target_id IS NULL)),
                  CHECK((phase='drained')=(manifest IS NULL)),
                  CHECK((manifest IS NULL)=(signature IS NULL)),
                  CHECK(pending IS NULL OR phase='active'),
                  CHECK((pending IS NULL)=(pending_nonce IS NULL))
                ) STRICT
                """
            )
            db.execute(
                "INSERT INTO restore_generation VALUES(1,?,?,?,1,'drained',?,NULL,NULL,NULL,NULL,NULL)",
                (*self._scope, self._verifier.public_bytes_raw(), secrets.token_hex(32)),
            )

    @contextmanager
    def _transaction(self, *, provision: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True, timeout=1.0)) as db:
                db.execute("PRAGMA synchronous=EXTRA")
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    if not provision and db.execute(
                        "SELECT installation_id,tenant_id,verifier FROM restore_generation WHERE singleton=1"
                    ).fetchone() != (*self._scope, self._verifier.public_bytes_raw()):
                        raise ContentUnavailable("restore generation register scope is unavailable")
                    yield db
        except sqlite3.Error:
            raise ContentUnavailable("restore generation register is unavailable") from None

    def seal_ticket(self) -> _SealTicket:
        """Obtain the drained generation before independently verifying component evidence."""
        with self._transaction() as db:
            row = db.execute("SELECT generation,nonce FROM restore_generation WHERE phase='drained'").fetchone()
            if row is None:
                raise ContentUnavailable("restore generation is not drained")
            return _SealTicket(*row)

    def _verify_manifest(self, manifest: _RestoreManifest) -> bytes:
        if (manifest.installation_id, manifest.tenant_id) != self._scope:
            raise ContentUnavailable("restore manifest scope does not match")
        try:
            message = manifest.signing_bytes()
            self._verifier.verify(manifest.signature, message)
        except (InvalidSignature, TypeError, ValueError):
            raise ContentUnavailable("restore manifest signature is invalid") from None
        return message

    def seal(self, manifest: _RestoreManifest) -> None:
        """Persist the authority's signed evidence for the exact drained generation."""
        message = self._verify_manifest(manifest)
        with self._transaction() as db:
            sealed = db.execute(
                "UPDATE restore_generation SET phase='sealed',target_id=?,manifest=?,signature=? "
                "WHERE phase='drained' AND generation=? AND nonce=?",
                (manifest.target_id, message, manifest.signature, manifest.ticket.generation, manifest.ticket.nonce),
            )
            if sealed.rowcount != 1:
                raise ContentUnavailable("restore seal ticket is not current")

    def activate(self, manifest: _RestoreManifest, *, target_id: str, observed: _RestoreEvidence) -> _RestoreActivation:
        """Consume the sealed manifest before this target may admit any publication."""
        message, active = self._verified_activation(manifest, target_id, observed)
        with self._transaction() as db:
            consumed = db.execute(
                "UPDATE restore_generation SET generation=?,target_id=?,nonce=?,phase='active' "
                "WHERE phase='sealed' AND manifest=? AND signature=?",
                (*active._binding(), message, manifest.signature),
            )
            if consumed.rowcount != 1:
                raise ContentUnavailable("sealed restore manifest is not current")
        return active

    def _verified_activation(
        self, manifest: _RestoreManifest, target_id: str, observed: _RestoreEvidence
    ) -> tuple[bytes, _RestoreActivation]:
        message = self._verify_manifest(manifest)
        if target_id != manifest.target_id or observed != manifest.evidence:
            raise ContentUnavailable("restore target or component evidence does not match")
        active = _RestoreActivation(manifest.ticket.generation + 1, target_id, secrets.token_hex(32))
        return message, active

    def _activate_drained(
        self,
        manifest: _RestoreManifest,
        *,
        target_id: str,
        observed: _RestoreEvidence,
        check_host_fence: Callable[[], None],
    ) -> _RestoreActivation:
        """Persist the signed manifest and consume the drained ticket in one transaction."""
        message, active = self._verified_activation(manifest, target_id, observed)
        with self._transaction() as db:
            consumed = db.execute(
                "UPDATE restore_generation SET generation=?,target_id=?,nonce=?,phase='active',manifest=?,signature=? "
                "WHERE phase='drained' AND generation=? AND nonce=?",
                (*active._binding(), message, manifest.signature, manifest.ticket.generation, manifest.ticket.nonce),
            )
            if consumed.rowcount != 1:
                raise ContentUnavailable("restore seal ticket is not current")
            check_host_fence()
        return active

    @contextmanager
    def publication(self, active: _RestoreActivation, operation_id: str) -> Iterator[None]:
        """Hold durable exclusion through the caller's acknowledged outer commit."""
        settle = self._reserve_publication(active, operation_id)
        # An exceptional exit leaves the original operation pending.
        yield
        settle()

    def _require_active(self, active: _RestoreActivation, *, scope: tuple[str, str], target_id: str) -> None:
        if scope != self._scope or target_id != active.target_id:
            raise ContentUnavailable("restore generation does not identify this publication target")
        with self._transaction() as db:
            if db.execute(
                "SELECT 1 FROM restore_generation WHERE phase='active' AND generation=? AND target_id=? AND nonce=?",
                active._binding(),
            ).fetchone() != (1,):
                raise ContentUnavailable("restore publication generation is no longer active")

    def _reserve_deletion_fence(self, active: _RestoreActivation, operation_id: str) -> Callable[[], None]:
        """Retain the deletion fence through COMMIT until verified retirement takes ownership."""
        self._reserve_publication(active, operation_id, resume=True)
        return lambda: None

    def _reserve_key_retirement(
        self, active: _RestoreActivation, session_id: str, key_id: str, tombstone_signature: str, committed_fence: str
    ) -> Callable[[], None]:
        """Advance a verified committed fence or resume the same signed retirement."""
        operation_id = canonical_json_bytes(["session/retire-key", session_id, key_id, tombstone_signature]).decode("utf-8")
        return self._reserve_publication(active, operation_id, resume=True, committed_fence=committed_fence)

    def _reserve_subtree_retirement(
        self, active: _RestoreActivation, session_id: str, scope_digest: str, committed_fence: str
    ) -> Callable[[], None]:
        operation_id = canonical_json_bytes(["session/retire-subtree", session_id, scope_digest]).decode("utf-8")
        return self._reserve_publication(active, operation_id, resume=True, committed_fence=committed_fence)

    def _pending_key_retirement(self, active: _RestoreActivation) -> tuple[str, str] | None:
        """Find an exact session and tombstone whose acknowledged SQL commit may still need settlement."""
        operation = self._pending_retirement(active)
        if operation is not None and len(operation) == 4 and operation[0] == "session/retire-key":
            return operation[1], operation[3]
        return None

    def _pending_subtree_retirement(self, active: _RestoreActivation) -> str | None:
        operation = self._pending_retirement(active)
        if operation is not None and len(operation) == 3 and operation[0] == "session/retire-subtree":
            return operation[1]
        return None

    def _pending_retirement(self, active: _RestoreActivation) -> list[str] | None:
        with self._transaction() as db:
            row = db.execute(
                "SELECT pending FROM restore_generation WHERE phase='active' AND generation=? AND target_id=? AND nonce=?",
                active._binding(),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        try:
            operation = json.loads(row[0])
        except json.JSONDecodeError:
            return None
        return operation if isinstance(operation, list) and all(isinstance(value, str) for value in operation) else None

    def _reserve_orphan_cleanup(
        self, active: _RestoreActivation, allocation_id: bytes, *, resume_only: bool
    ) -> Callable[[], None] | None:
        operation_id = canonical_json_bytes(["session/reap-s3-orphan", allocation_id.hex()]).decode("utf-8")
        if not resume_only:
            return self._reserve_publication(active, operation_id, resume=True)
        with self._transaction() as db:
            row = db.execute(
                "SELECT pending_nonce FROM restore_generation WHERE phase='active' AND generation=? AND target_id=? "
                "AND nonce=? AND pending=?",
                (*active._binding(), operation_id),
            ).fetchone()
        return self._publication_settlement(active, operation_id, row[0]) if row is not None else None

    def _reserve_publication(
        self, active: _RestoreActivation, operation_id: str, *, resume: bool = False, committed_fence: str | None = None
    ) -> Callable[[], None]:
        """Return the settlement callback only after the original operation is durably reserved."""
        nonce = secrets.token_hex(32)
        with self._transaction() as db:
            admitted = db.execute(
                "UPDATE restore_generation SET pending=?,pending_nonce=? WHERE phase='active' AND generation=? AND target_id=? "
                "AND nonce=? AND (pending IS NULL OR (? AND pending IN (?,?)))",
                (_identity(operation_id), nonce, *active._binding(), resume, operation_id, committed_fence),
            )
            if admitted.rowcount != 1:
                if db.execute(
                    "SELECT 1 FROM restore_generation WHERE phase='active' AND generation=? AND target_id=? AND nonce=? "
                    "AND pending IS NOT NULL",
                    active._binding(),
                ).fetchone() == (1,):
                    raise _RestorePublicationBusy("restore generation is unavailable for publication")
                raise ContentUnavailable("restore generation is unavailable for publication")

        return self._publication_settlement(active, operation_id, nonce)

    def _publication_settlement(self, active: _RestoreActivation, operation_id: str, nonce: str) -> _RestorePublicationSettlement:
        binding = (*active._binding(), operation_id, nonce)

        def require_pending() -> None:
            with self._transaction() as db:
                if db.execute(
                    "SELECT 1 FROM restore_generation WHERE phase='active' AND generation=? AND target_id=? "
                    "AND nonce=? AND pending=? AND pending_nonce=?",
                    binding,
                ).fetchone() != (1,):
                    raise ContentUnavailable("restore publication reservation is no longer current")

        def settle() -> None:
            with self._transaction() as db:
                settled = db.execute(
                    "UPDATE restore_generation SET pending=NULL,pending_nonce=NULL WHERE phase='active' AND generation=? "
                    "AND target_id=? AND nonce=? AND pending=? AND pending_nonce=?",
                    binding,
                )
                if settled.rowcount != 1:
                    raise ContentUnavailable("restore publication settlement could not be confirmed")

        def rollback_attempt_id(xid: str) -> str:
            return canonical_json_sha256(["vv-agent/S1/postgres-rollback-attempt/v1", *self._scope, *binding, xid])

        return _RestorePublicationSettlement(operation_id, require_pending, settle, rollback_attempt_id)

    def drain(self, active: _RestoreActivation) -> _SealTicket:
        """Stop new publication before collecting evidence for another manifest."""
        ticket = _SealTicket(active.generation + 1, secrets.token_hex(32))
        with self._transaction() as db:
            drained = db.execute(
                "UPDATE restore_generation SET phase='drained',generation=?,nonce=?,target_id=NULL,manifest=NULL,signature=NULL "
                "WHERE phase='active' AND generation=? AND target_id=? AND nonce=? AND pending IS NULL",
                (ticket.generation, ticket.nonce, *active._binding()),
            )
            if drained.rowcount != 1:
                raise ContentUnavailable("restore generation still owns publication or is no longer active")
        return ticket
