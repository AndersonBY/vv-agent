"""Persist one-shot S3 publication grants and their exact retirement evidence."""

from __future__ import annotations

import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple, dataclass, field
from hashlib import sha256
from pathlib import Path
from threading import RLock, local

from vv_agent.kernel._allocation_journal import Allocation, AllocationOwner, JournalIdentity, KeyIntent
from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256, validate_sha256
from vv_agent.kernel._content import ContentBindingMismatch, ContentUnavailable, _ExactKeyIntent

from ._s3_allocation_policy import _S3AllocationPolicy
from ._sqlite_allocation_journal import SQLiteAllocationJournal, _check_owner_only

_MAX_ADDRESS = (1 << 63) - 1
_SCHEMA = """CREATE TABLE issuer (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    identity BLOB NOT NULL CHECK (length(identity)=24),
    binding BLOB NOT NULL,
    high_water INTEGER NOT NULL CHECK (high_water>=0),
    send_stage INTEGER NOT NULL CHECK (send_stage IN (0,1,2))
) STRICT"""
_POLICY_SCHEMA = """CREATE TABLE policy (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    state TEXT NOT NULL CHECK (state IN ('opening','open','closing','closed'))
) STRICT"""
_OWNERSHIP_SCHEMA = (
    """CREATE TABLE allocation_owner (
        allocation_id BLOB PRIMARY KEY NOT NULL CHECK (length(allocation_id)=32),
        session_scope BLOB NOT NULL CHECK (length(session_scope)=32),
        admission_scope BLOB NOT NULL CHECK (length(admission_scope)=32),
        owner_digest BLOB NOT NULL CHECK (length(owner_digest)=32),
        put_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (put_confirmed IN (0,1)),
        absence_confirmed INTEGER NOT NULL DEFAULT 0 CHECK (absence_confirmed=0 OR (absence_confirmed=1 AND put_confirmed=1))
    ) STRICT""",
    "CREATE INDEX allocation_owner_session ON allocation_owner(session_scope)",
    "CREATE INDEX allocation_owner_admission ON allocation_owner(admission_scope)",
)
_PRIMARY_SCHEMA = """CREATE TABLE current_primary (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    target TEXT NOT NULL,
    current_digest BLOB NOT NULL CHECK (length(current_digest)=32),
    prepared_digest BLOB CHECK (length(prepared_digest)=32),
    commit_dispatched INTEGER NOT NULL DEFAULT 0 CHECK (
        commit_dispatched IN (0,1) AND (commit_dispatched=0 OR prepared_digest IS NOT NULL)
    )
) STRICT"""
_ROLLBACK_SCHEMA = """CREATE TABLE rolled_back_admission (
    scope BLOB UNIQUE NOT NULL CHECK (length(scope)=32),
    pin INTEGER NOT NULL CHECK (pin>0),
    tenant_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    journal_file TEXT NOT NULL,
    key_id TEXT NOT NULL,
    provider_instance_id TEXT NOT NULL,
    admission_root_id TEXT NOT NULL,
    admission_id TEXT NOT NULL,
    allocations BLOB NOT NULL CHECK (length(allocations)%32=0),
    retirement TEXT,
    PRIMARY KEY(pin,scope)
) STRICT"""
_ROOT_BEFORE_PUT_SCHEMA = """CREATE TABLE root_before_put (
    scope BLOB PRIMARY KEY NOT NULL CHECK (length(scope)=32)
) STRICT"""
_ERASURE_SCHEMA = """CREATE TABLE scoped_erasure (
    scope BLOB PRIMARY KEY NOT NULL CHECK (length(scope)=32),
    operation BLOB NOT NULL CHECK (length(operation)=32),
    key_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL
) STRICT"""
_CHILD_ERASURE_SCHEMA = """CREATE TABLE scoped_child_erasure (
    scope BLOB PRIMARY KEY NOT NULL CHECK (length(scope)=32),
    parent_session_id TEXT NOT NULL CHECK (length(parent_session_id)>0),
    admission_id TEXT NOT NULL CHECK (length(admission_id)>0)
) STRICT"""
_SUBTREE_ERASURE_SCHEMA = """CREATE TABLE subtree_erasure (
    scope BLOB PRIMARY KEY NOT NULL CHECK (length(scope)=32),
    operation BLOB NOT NULL CHECK (length(operation)=32),
    digest TEXT NOT NULL CHECK (length(digest)=64)
) STRICT"""
_INHERITED_ERASURE_SCHEMA = """CREATE TABLE subtree_inherited_erasure (
    scope BLOB NOT NULL CHECK (length(scope)=32),
    member_session_id TEXT NOT NULL CHECK (length(member_session_id)>0),
    PRIMARY KEY (scope,member_session_id)
) STRICT"""
_POSTGRES_ROLLBACK_ERASURE_SCHEMA = """CREATE TABLE postgres_rollback_erasure (
    key_id TEXT PRIMARY KEY NOT NULL,
    provider_instance_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    admission_root_id TEXT NOT NULL,
    admission_id TEXT NOT NULL,
    evidence_id TEXT NOT NULL CHECK (length(evidence_id)>0),
    attempt_id TEXT NOT NULL CHECK (length(attempt_id)=64)
) STRICT"""


def _scope_digest(tenant_id: str, session_id: str) -> bytes:
    return sha256(canonical_json_bytes([tenant_id, session_id])).digest()


def _erasure_id(session_id: str, tombstone_signature: str) -> bytes:
    return sha256(canonical_json_bytes([session_id, tombstone_signature])).digest()


def _subtree_erasure_digest(members: list[tuple[str, str, str, str, str]]) -> str:
    return canonical_json_sha256(["vv-agent/S1/s3-subtree-erasure/v1", sorted(members)])


def _owner_digests(owner: AllocationOwner) -> tuple[bytes, bytes, bytes]:
    return (
        _scope_digest(owner.tenant_id, owner.session_id),
        _scope_digest(owner.tenant_id, owner.admission_session_id),
        sha256(canonical_json_bytes(astuple(owner))).digest(),
    )


@dataclass(slots=True)
class _RollbackAttempt:
    checkpoint: bytes
    keys: list[KeyIntent] = field(default_factory=list)
    owners: dict[bytes, AllocationOwner | None] = field(default_factory=dict)
    bound: set[bytes] = field(default_factory=set)
    journal_file: str | None = None


@dataclass(frozen=True, slots=True)
class _RolledBackAdmission:
    intent: _ExactKeyIntent
    allocations: tuple[bytes, ...]
    retirement: str | None
    pin_until_ms: int
    before_put: bool


class _SQLiteAllocationIssuer:
    """Persist the address high-water mark and the current grant's state."""

    def __init__(
        self,
        path: Path,
        journal: JournalIdentity,
        storage: tuple[str, str, str],
        *,
        provision: bool = False,
        policy: _S3AllocationPolicy | None = None,
        sqlite_primary: bool = False,
    ) -> None:
        self._path = path.absolute()
        self._binding = canonical_json_bytes([journal.journal_id, journal.database_id, journal.namespace, *storage])
        self._identity = secrets.token_bytes(24) if provision else b""
        self._storage_root = storage[2]
        self._policy = policy
        self._live_file: tuple[int, int] | None = None
        self._schema = {_SCHEMA} if policy is None else {_SCHEMA, _POLICY_SCHEMA, _ERASURE_SCHEMA, *_OWNERSHIP_SCHEMA}
        if sqlite_primary:
            self._schema.add(_PRIMARY_SCHEMA)
        self._active_primary: str | None = None
        self._active_file: tuple[int, int] | None = None
        self._primary_transactions = RLock()
        self._rollback_attempt = local()
        if provision:
            if policy is not None:
                policy.require_fresh_bucket()
            try:
                _check_owner_only(self._path.parent, directory=True)
                os.close(os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except OSError as exc:
                raise ContentUnavailable("allocation issuer could not be provisioned") from exc
            with self._transaction(provision=True) as connection:
                connection.execute(_SCHEMA)
                connection.execute("INSERT INTO issuer VALUES (1,?, ?,0,2)", (self._identity, self._binding))
                if policy is not None:
                    connection.execute(_POLICY_SCHEMA)
                    if sqlite_primary:
                        connection.execute(_PRIMARY_SCHEMA)
                    connection.execute(_ERASURE_SCHEMA)
                    connection.execute("INSERT INTO policy VALUES (1,'closing')")
                    for statement in _OWNERSHIP_SCHEMA:
                        connection.execute(statement)
            if policy is not None:
                self._settle_policy(0, "closing", "closed", None, time.monotonic_ns() + 5_000_000_000)
        else:
            with self._transaction() as connection:
                self._identity, address = connection.execute("SELECT identity,high_water FROM issuer").fetchone()
                if policy is not None:
                    state = self._stable_policy_state(connection)
            if policy is not None:
                policy.require(self._object_key(address) if state == "open" else None)

    @property
    def identity(self) -> str:
        return self._identity.hex()

    @property
    def storage_prefix(self) -> str:
        return f"{self._storage_root}{self.identity}/alloc/"

    @property
    def policy_managed(self) -> bool:
        return self._policy is not None

    def pin_live_file(self) -> None:
        """Bind this live activation to the independently provisioned issuer file."""
        try:
            _check_owner_only(self._path)
            info = self._path.lstat()
        except OSError as exc:
            raise ContentUnavailable("allocation issuer is unavailable") from exc
        identity = (info.st_dev, info.st_ino)
        if self._active_file is not None and self._active_file != identity:
            raise ContentUnavailable("allocation issuer file changed during the live activation")
        self._live_file = identity

    @staticmethod
    def _primary_target(path: Path) -> str:
        canonical = path.resolve(strict=True)
        file = canonical.stat()
        return canonical_json_bytes([str(canonical), str(file.st_dev), str(file.st_ino)]).decode()

    @contextmanager
    def activate_primary(self, path: Path, digest: bytes, *, provision: bool, historical_digest: bytes | None) -> Iterator[None]:
        """Hold the issuer's exclusive live target through all primary transactions."""
        if self._policy is None:
            yield
            return
        try:
            import fcntl

            descriptor = os.open(self._path, os.O_RDONLY | os.O_NOFOLLOW)
        except (ImportError, OSError) as exc:
            raise ContentUnavailable("external content current primary activation is unavailable") from exc
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                target = self._primary_target(path)
            except OSError as exc:
                raise ContentUnavailable("external content current primary activation is unavailable") from exc
            with self._transaction() as connection:
                if provision:
                    connection.execute(
                        "INSERT INTO current_primary(target,current_digest,singleton) VALUES (?,?,1)", (target, digest)
                    )
                else:
                    self._require_primary(connection, target, digest, historical_digest=historical_digest)
            self._active_primary = target
            file = os.fstat(descriptor)
            self._active_file = (file.st_dev, file.st_ino)
            yield
        finally:
            with self._primary_transactions:
                self._active_file = None
                self._active_primary = None
                os.close(descriptor)

    @staticmethod
    def _require_primary(
        connection: sqlite3.Connection, target: str, digest: bytes, *, historical_digest: bytes | None = None
    ) -> None:
        row = connection.execute("SELECT target,current_digest,prepared_digest,commit_dispatched FROM current_primary").fetchone()
        if row == (target, digest, None, 0):
            return
        if row is not None and row[0] == target:
            _, current, prepared, dispatched = row
            expected = prepared if dispatched else current
            if expected == digest or (historical_digest is not None and expected == historical_digest):
                connection.execute(
                    "UPDATE current_primary SET current_digest=?,prepared_digest=NULL,commit_dispatched=0", (digest,)
                )
                return
        raise ContentUnavailable("external content current primary checkpoint does not match")

    def verify_primary(self, path: Path, digest: bytes) -> None:
        with self._transaction() as connection:
            target = self._primary_target(path)
            file = self._path.stat()
            if self._active_primary != target or self._active_file != (file.st_dev, file.st_ino):
                raise ContentUnavailable("external content current primary activation is unavailable")
            self._require_primary(connection, target, digest)

    def prepare_primary(self, previous: bytes, candidate: bytes) -> None:
        with self._transaction() as connection:
            if (
                connection.execute(
                    "UPDATE current_primary SET prepared_digest=? "
                    "WHERE target=? AND current_digest=? AND prepared_digest IS NULL",
                    (candidate, self._active_primary, previous),
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("external content current primary could not prepare its checkpoint")

    def mark_primary_commit(self, previous: bytes, candidate: bytes) -> None:
        with self._transaction() as connection:
            if (
                connection.execute(
                    "UPDATE current_primary SET commit_dispatched=1 WHERE target=? "
                    "AND current_digest=? AND prepared_digest=? AND commit_dispatched=0",
                    (self._active_primary, previous, candidate),
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("external content current primary could not record commit dispatch")

    def settle_primary(self, previous: bytes, candidate: bytes) -> None:
        with self._transaction() as connection:
            if (
                connection.execute(
                    "UPDATE current_primary SET current_digest=?,prepared_digest=NULL,commit_dispatched=0 WHERE target=? "
                    "AND current_digest=? AND prepared_digest=? AND commit_dispatched=1",
                    (candidate, self._active_primary, previous, candidate),
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("external content current primary could not settle its commit")

    def discard_primary(self, previous: bytes, candidate: bytes) -> None:
        with self._transaction() as connection:
            if (
                connection.execute(
                    "UPDATE current_primary SET prepared_digest=NULL,commit_dispatched=0 WHERE target=? "
                    "AND current_digest=? AND (prepared_digest=? OR prepared_digest IS NULL)",
                    (self._active_primary, previous, candidate),
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("external content current primary could not settle its rollback")

    def observe_key_reservation(self, key: KeyIntent, journal_file: str) -> None:
        attempt: _RollbackAttempt | None = getattr(self._rollback_attempt, "current", None)
        intent = key.intent
        if attempt is not None and (intent.admission_root_id != intent.session_id or intent.admission_id == "session/create"):
            if attempt.journal_file not in (None, journal_file):
                raise ContentUnavailable("rolled-back admission allocation journal changed")
            if intent.admission_root_id == intent.session_id:
                target = self._active_primary
                if target is None:
                    raise ContentUnavailable("root allocation requires the current SQLite primary")
                with self._transaction() as connection:
                    self._require_primary(connection, target, attempt.checkpoint)
                    connection.execute(_ROLLBACK_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
                    connection.execute(_ROOT_BEFORE_PUT_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
                    self._insert_rollback_row(connection, key, journal_file, b"")
                    scope = _scope_digest(intent.tenant_id, intent.session_id)
                    connection.execute("INSERT INTO root_before_put VALUES (?)", (scope,))
            attempt.journal_file = journal_file
            attempt.keys.append(key)

    def observe_journal_binding(self, address: bytes, owner: AllocationOwner) -> None:
        attempt: _RollbackAttempt | None = getattr(self._rollback_attempt, "current", None)
        if attempt is not None and attempt.owners.get(address) == owner:
            attempt.bound.add(address)

    def record_rolled_back_admissions(
        self, attempt: _RollbackAttempt, current: bytes, *, keys: list[KeyIntent] | None = None
    ) -> None:
        keys = attempt.keys if keys is None else keys
        if not keys or any(owner is None for owner in attempt.owners.values()):
            # A marker without an exact owner cannot be associated with a session.
            return
        target = self._active_primary
        if target is None or attempt.journal_file is None:
            raise ContentUnavailable("rolled-back admission requires the current SQLite primary and allocation journal")
        with self._transaction() as connection:
            self._require_primary(connection, target, current)
            connection.execute(_ROLLBACK_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
            for key in keys:
                intent = key.intent
                scope = _scope_digest(intent.tenant_id, intent.session_id)
                owned = sorted(
                    (address, owner)
                    for address, owner in attempt.owners.items()
                    if owner is not None and owner.key_id == intent.key_id
                )
                if any(address not in attempt.bound for address, _ in owned):
                    continue
                if intent.admission_root_id == intent.session_id and (
                    not owned
                    or connection.execute(
                        "SELECT allocation_id,session_scope,admission_scope,owner_digest,put_confirmed "
                        "FROM allocation_owner WHERE session_scope=? ORDER BY allocation_id",
                        (scope,),
                    ).fetchall()
                    != [(address, *_owner_digests(owner), 1) for address, owner in owned]
                ):
                    continue
                self._insert_rollback_row(connection, key, attempt.journal_file, b"".join(address for address, _ in owned))

    @staticmethod
    def _insert_rollback_row(connection: sqlite3.Connection, key: KeyIntent, journal_file: str, allocations: bytes) -> None:
        intent = key.intent
        connection.execute(
            "INSERT INTO rolled_back_admission VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
            (
                _scope_digest(intent.tenant_id, intent.session_id),
                key.pin_until_ms,
                intent.tenant_id,
                intent.session_id,
                journal_file,
                intent.key_id,
                intent.provider_instance_id,
                intent.admission_root_id,
                intent.admission_id,
                allocations,
            ),
        )

    @staticmethod
    def _has_rollback_table(connection: sqlite3.Connection) -> bool:
        return connection.execute("SELECT 1 FROM sqlite_schema WHERE name='rolled_back_admission'").fetchone() is not None

    @staticmethod
    def _root_before_put(connection: sqlite3.Connection, scope: bytes) -> bool:
        return (
            connection.execute("SELECT 1 FROM sqlite_schema WHERE name='root_before_put'").fetchone() is not None
            and connection.execute("SELECT 1 FROM root_before_put WHERE scope=?", (scope,)).fetchone() is not None
        )

    def rolled_back_candidates(self, limit: int, after: tuple[int, bytes]) -> list[tuple[int, bytes, str, str]]:
        with self._transaction() as connection:
            if not self._has_rollback_table(connection):
                return []
            return connection.execute(
                "SELECT pin,scope,tenant_id,session_id FROM rolled_back_admission WHERE (pin,scope)>(?,?) "
                "ORDER BY pin,scope LIMIT ?",
                (*after, limit),
            ).fetchall()

    @classmethod
    def _rolled_back_row(cls, connection: sqlite3.Connection, scope: bytes) -> tuple | None:
        if not cls._has_rollback_table(connection):
            return None
        return connection.execute(
            "SELECT tenant_id,session_id,journal_file,key_id,provider_instance_id,admission_root_id,admission_id,"
            "allocations,retirement,pin "
            "FROM rolled_back_admission WHERE scope=?",
            (scope,),
        ).fetchone()

    def rolled_back_admission(self, tenant_id: str, session_id: str, journal_file: str) -> _RolledBackAdmission | None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            row = self._rolled_back_row(connection, scope)
            before_put = self._root_before_put(connection, scope)
        if row is None:
            if before_put:
                raise ContentUnavailable("root allocation lacks its exact key evidence")
            return None
        tenant, session, saved_file, key, provider, parent, admission, packed, retirement, pin = row
        if (tenant, session, saved_file) != (tenant_id, session_id, journal_file):
            raise ContentUnavailable("rolled-back admission requires its original allocation journal file")
        if before_put != ((parent, admission, packed) == (session, "session/create", b"")):
            raise ContentUnavailable("root allocation lacks pre-PUT scope evidence")
        return _RolledBackAdmission(
            _ExactKeyIntent(key, provider, tenant_id, session_id, parent, admission),
            tuple(packed[offset : offset + 32] for offset in range(0, len(packed), 32)),
            retirement,
            pin,
            before_put,
        )

    def settle_rolled_back_admission(
        self, proof: _RolledBackAdmission, journal_file: str, retirement: str, *, released: bool = False
    ) -> None:
        intent = proof.intent
        scope = _scope_digest(intent.tenant_id, intent.session_id)
        with self._transaction() as connection:
            if self._rolled_back_row(connection, scope) != (
                intent.tenant_id,
                intent.session_id,
                journal_file,
                intent.key_id,
                intent.provider_instance_id,
                intent.admission_root_id,
                intent.admission_id,
                b"".join(proof.allocations),
                proof.retirement,
                proof.pin_until_ms,
            ) or proof.before_put != self._root_before_put(connection, scope):
                raise ContentUnavailable("rolled-back admission evidence changed")
            terminal = connection.execute(
                "SELECT allocation_id,put_confirmed,absence_confirmed FROM allocation_owner "
                "WHERE session_scope=? ORDER BY allocation_id",
                (scope,),
            ).fetchall()
            if terminal != [(address, 1, 1) for address in proof.allocations]:
                raise ContentUnavailable("rolled-back admission lacks terminal allocation evidence")
            if released:
                if proof.retirement != retirement:
                    raise ContentUnavailable("rolled-back admission lacks terminal key evidence")
                connection.execute("DELETE FROM allocation_owner WHERE session_scope=?", (scope,))
                connection.execute("DELETE FROM rolled_back_admission WHERE scope=?", (scope,))
                if proof.before_put:
                    connection.execute("DELETE FROM root_before_put WHERE scope=?", (scope,))
            else:
                connection.execute("UPDATE rolled_back_admission SET retirement=? WHERE scope=?", (retirement, scope))

    def _allocation_id(self, address: int) -> bytes:
        return self._identity + address.to_bytes(8, "big")

    def _object_key(self, address: int) -> str:
        return self.storage_prefix + self._allocation_id(address).hex()

    @contextmanager
    def _transaction(self, *, provision: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            _check_owner_only(self._path.parent, directory=True)
            _check_owner_only(self._path)
            if self._live_file is not None:
                info = self._path.lstat()
                if self._live_file != (info.st_dev, info.st_ino):
                    raise ContentUnavailable("allocation issuer file changed during the live activation")
            with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True, timeout=0.25)) as connection:
                if connection.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                    raise ContentUnavailable("allocation issuer requires durable rollback journaling")
                connection.execute("PRAGMA synchronous=EXTRA")
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if not provision:
                        schema = {row[0] for row in connection.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL")}
                        if self._policy is not None:
                            schema.difference_update((_CHILD_ERASURE_SCHEMA, _SUBTREE_ERASURE_SCHEMA, _INHERITED_ERASURE_SCHEMA))
                            if _PRIMARY_SCHEMA not in self._schema:
                                schema.discard(_POSTGRES_ROLLBACK_ERASURE_SCHEMA)
                        if _PRIMARY_SCHEMA in self._schema:
                            schema.difference_update((_ROLLBACK_SCHEMA, _ROOT_BEFORE_PUT_SCHEMA))
                        if schema != self._schema:
                            raise ContentUnavailable("allocation issuer schema does not match")
                        rows = connection.execute("SELECT identity,binding FROM issuer").fetchall()
                        if len(rows) != 1 or rows[0][1] != self._binding or (self._identity and rows[0][0] != self._identity):
                            raise ContentUnavailable("allocation issuer binding does not match")
                    yield connection
        except (OSError, sqlite3.Error) as exc:
            raise ContentUnavailable("allocation issuer is unavailable") from exc

    @staticmethod
    def _stable_policy_state(connection: sqlite3.Connection) -> str:
        row = connection.execute("SELECT state FROM policy").fetchone()
        if row is None or row[0] not in {"open", "closed"}:
            raise ContentUnavailable("external allocation policy update is pending authoritative settlement")
        return row[0]

    def _settle_policy(self, address: int, pending: str, settled: str, key: str | None, deadline_ns: int) -> None:
        policy = self._policy
        assert policy is not None
        policy.replace(key, deadline_ns=deadline_ns)
        with self._transaction() as connection:
            changed = connection.execute(
                "UPDATE policy SET state=? WHERE state=? AND ?=(SELECT high_water FROM issuer)",
                (settled, pending, address),
            )
            if changed.rowcount != 1:
                raise ContentUnavailable("external allocation policy update lost its issuance state")

    def issue(self, *, deadline_ns: int | None = None, owner: AllocationOwner | None = None) -> bytes:
        policy = self._policy
        if policy is not None and deadline_ns is None:
            raise ValueError("external allocation policy requires a request deadline")
        with self._transaction() as connection:
            if policy is not None:
                self._stable_policy_state(connection)
            if _PRIMARY_SCHEMA in self._schema:
                if owner is None:
                    raise ContentUnavailable("allocation address requires exact owner evidence")
                self._consume_root_before_put(connection, owner)
            row = connection.execute(
                "UPDATE issuer SET high_water=high_water+1,send_stage=0 WHERE high_water<? RETURNING high_water", (_MAX_ADDRESS,)
            ).fetchone()
            if row is None:
                raise ContentUnavailable("allocation issuer address space is exhausted")
            address = row[0]
            attempt: _RollbackAttempt | None = getattr(self._rollback_attempt, "current", None)
            if attempt is not None:
                attempt.owners[self._allocation_id(address)] = None
            if policy is not None:
                connection.execute("UPDATE policy SET state='opening'")
        if policy is not None:
            assert deadline_ns is not None
            self._settle_policy(address, "opening", "open", self._object_key(address), deadline_ns)
        return self._allocation_id(address)

    @classmethod
    def _consume_root_before_put(cls, connection: sqlite3.Connection, owner: AllocationOwner) -> None:
        scope = _scope_digest(owner.tenant_id, owner.session_id)
        if not cls._root_before_put(connection, scope):
            return
        # Retire the no-send proof before opening any grant, including an anonymous marker.
        deleted = connection.execute(
            "DELETE FROM rolled_back_admission WHERE scope=? AND tenant_id=? AND session_id=? "
            "AND key_id=? AND provider_instance_id=? AND admission_root_id=? AND admission_id=? "
            "AND allocations=x'' AND retirement IS NULL",
            (
                scope,
                owner.tenant_id,
                owner.session_id,
                owner.key_id,
                owner.provider_instance_id,
                owner.admission_session_id,
                owner.admission_id,
            ),
        )
        if deleted.rowcount != 1:
            raise ContentUnavailable("allocation address does not match its exact key evidence")
        connection.execute("DELETE FROM root_before_put WHERE scope=?", (scope,))

    def bind_owner(self, allocation_id: bytes, owner: AllocationOwner) -> None:
        if self._policy is None:
            return
        with self._transaction() as connection:
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if self._stable_policy_state(connection) != "open" or stage != 1 or allocation_id != self._allocation_id(address):
                raise ContentUnavailable("external allocation policy owner binding changed")
            connection.execute(
                "INSERT INTO allocation_owner(allocation_id,session_scope,admission_scope,owner_digest) VALUES (?,?,?,?)",
                (allocation_id, *_owner_digests(owner)),
            )
        attempt: _RollbackAttempt | None = getattr(self._rollback_attempt, "current", None)
        if attempt is not None:
            attempt.owners[allocation_id] = owner

    def consume_send(self, allocation_id: bytes, *, ciphertext: bool, owner: AllocationOwner | None = None) -> None:
        with self._transaction() as connection:
            (address, stage) = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if (
                not address
                or allocation_id != self._allocation_id(address)
                or stage != int(ciphertext)
                or (self._policy is not None and self._stable_policy_state(connection) != "open")
            ):
                raise ContentUnavailable("allocation issuer has no send grant for this request")
            if self._policy is not None and ciphertext:
                recorded = connection.execute(
                    "SELECT session_scope,admission_scope,owner_digest FROM allocation_owner WHERE allocation_id=?",
                    (allocation_id,),
                ).fetchone()
                if owner is None or recorded != _owner_digests(owner):
                    raise ContentUnavailable("external allocation owner was not durably bound before send")
            connection.execute("UPDATE issuer SET send_stage=send_stage+1")

    def require_retired_inventory(
        self,
        tenant_id: str,
        session_id: str | tuple[str, ...],
        allocations: tuple[Allocation, ...],
        *,
        deadline_ns: int,
        owned_only: bool = False,
        released_journal: tuple[str, ...] = (),
    ) -> frozenset[bytes]:
        """Compare independent owners, omitting only terminal rows after verified journal release."""
        policy = self._policy
        if policy is None:
            raise ContentUnavailable("external content requires an independent allocation inventory")
        sessions = (session_id,) if isinstance(session_id, str) else session_id
        released = {_scope_digest(tenant_id, sid) for sid in released_journal}
        with self._transaction() as connection:
            state = self._stable_policy_state(connection)
            (address,) = connection.execute("SELECT high_water FROM issuer").fetchone()
            recorded = set()
            for sid in sessions:
                scope = _scope_digest(tenant_id, sid)
                recorded.update(
                    connection.execute(
                        "SELECT allocation_id,session_scope,admission_scope,owner_digest,put_confirmed,absence_confirmed "
                        "FROM allocation_owner "
                        "WHERE session_scope=? OR (NOT ? AND admission_scope=?)",
                        (scope, owned_only, scope),
                    )
                )
            supplied = {
                (entry.allocation_id, *_owner_digests(entry.owner), int(entry.put_confirmed))
                for entry in allocations
                if entry.owner is not None
            }
            remaining = {row[:-1] for row in recorded if row[1] not in released or not row[-1]}
            if len(supplied) != len(allocations) or supplied != remaining:
                raise ContentUnavailable("external allocation inventory does not match its independent owner evidence")
            limit = self._allocation_id(address)
            if any(
                not entry.put_confirmed or entry.allocation_id > limit or (state == "open" and entry.allocation_id == limit)
                for entry in allocations
            ):
                raise ContentUnavailable("external allocation inventory has unconfirmed write retirement")
            policy.require(self._object_key(address) if state == "open" else None, deadline_ns=deadline_ns)
            return frozenset(row[0] for row in recorded if row[-1] == 1)

    def _restore_inventory_digest(
        self,
        allocations: tuple[Allocation, ...],
        *,
        tenant_id: str,
        erasures: dict[str, bytes],
        scope_roots: dict[str, str],
        deadline_ns: int,
    ) -> tuple[str, dict[str, tuple[str, str, tuple[str, str] | None]], dict[str, tuple[_ExactKeyIntent, str]]]:
        """Compare all live owner receipts under the host's separate restore fence."""
        policy = self._policy
        if policy is None:
            raise ContentUnavailable("restore requires an independent allocation inventory")
        with self._transaction() as connection:
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if self._stable_policy_state(connection) != "closed" or stage != 2:
                raise ContentUnavailable("restore allocation policy has an unsettled grant")
            issued = set()
            for entry in allocations:
                if (
                    entry.owner is None
                    or not entry.put_confirmed
                    or entry.state != "bound"
                    or entry.delete_confirmed
                    or not self._allocation_id(1) <= entry.allocation_id <= self._allocation_id(address)
                ):
                    raise ContentUnavailable("restore allocation inventory contains an unconfirmed object")
                issued.add((entry.allocation_id, *_owner_digests(entry.owner), 1, 0))
            recorded = set(
                connection.execute(
                    "SELECT allocation_id,session_scope,admission_scope,owner_digest,put_confirmed,absence_confirmed "
                    "FROM allocation_owner"
                )
            )
            if len(issued) != len(allocations) or recorded != issued:
                raise ContentUnavailable("restore allocation inventory does not match its independent owner evidence")
            receipts = connection.execute(
                "SELECT scope,operation,key_id,evidence_id FROM scoped_erasure ORDER BY scope"
            ).fetchall()
            scopes = {_scope_digest(tenant_id, session_id): (session_id, operation) for session_id, operation in erasures.items()}
            if {(scope, operation) for scope, operation, _, _ in receipts} != {
                (scope, operation) for scope, (_, operation) in scopes.items()
            }:
                raise ContentUnavailable("restore issuer erasure receipts do not match the complete tombstones")
            children = self._child_erasure_rows(connection)
            if not children.keys() <= scopes.keys():
                raise ContentUnavailable("restore issuer has orphaned child erasure receipts")
            subtrees = self._subtree_erasures(connection)
            if any(_scope_digest(tenant_id, scope_roots[scopes[scope][0]]) not in subtrees for scope in children):
                raise ContentUnavailable("restore issuer lacks a child erasure scope receipt")
            inherited = self._inherited_erasure_members(connection)
            if not inherited.keys() <= subtrees.keys():
                raise ContentUnavailable("restore issuer has orphaned inherited erasure members")
            members: dict[bytes, set[str]] = {scope: set() for scope in subtrees}
            member_evidence = {}
            for scope, operation, key_id, _ in receipts:
                sid = scopes[scope][0]
                root_scope = _scope_digest(tenant_id, scope_roots[sid])
                parent, admission = children.get(scope, (sid, "session/create"))
                member_evidence[sid] = (sid, key_id, parent, admission, operation.hex())
                if root_scope in members:
                    members[root_scope].add(sid)
            for scope, (operation, digest) in subtrees.items():
                prior = inherited.get(scope, ())
                if scope not in scopes or not set(prior) <= member_evidence.keys() or set(prior) & members[scope]:
                    raise ContentUnavailable("restore issuer has inconsistent inherited erasure members")
                root, root_operation = scopes[scope]
                all_members = members[scope] | set(prior)
                for sid in prior:
                    current = sid
                    seen = set()
                    while current != root:
                        if current not in all_members or current in seen:
                            raise ContentUnavailable("restore inherited erasure member is outside its signed subtree")
                        seen.add(current)
                        current = member_evidence[current][2]
                if root_operation != operation or digest != _subtree_erasure_digest(
                    [member_evidence[sid] for sid in all_members]
                ):
                    raise ContentUnavailable("restore issuer subtree receipt does not match its signed scope")
            evidence: list[object] = [
                "vv-agent/S1/s3-restore-issuer/v1",
                self.identity,
                str(address),
                [
                    [allocation_id.hex(), session.hex(), admission.hex(), owner.hex()]
                    for allocation_id, session, admission, owner, _, _ in sorted(recorded)
                ],
                [(scope.hex(), operation.hex(), key_id, evidence_id) for scope, operation, key_id, evidence_id in receipts],
            ]
            if children:
                evidence.append([[scope.hex(), *owner] for scope, owner in sorted(children.items())])
            if subtrees:
                evidence.append(
                    [[scope.hex(), operation.hex(), digest] for scope, (operation, digest) in sorted(subtrees.items())]
                )
            rollback_keys = {}
            if connection.execute("SELECT 1 FROM sqlite_schema WHERE name='postgres_rollback_erasure'").fetchone():
                rows = connection.execute("SELECT * FROM postgres_rollback_erasure ORDER BY key_id").fetchall()
                for *owner, retirement_id, attempt_id in rows:
                    try:
                        intent = _ExactKeyIntent(*owner)
                        validate_sha256(attempt_id, "PostgreSQL rollback attempt")
                    except (ContentBindingMismatch, ValueError) as exc:
                        raise ContentUnavailable("restore rollback key retirement is invalid") from exc
                    if intent.tenant_id != tenant_id:
                        raise ContentUnavailable("restore rollback key retirement belongs to another tenant")
                    rollback_keys[intent.key_id] = (intent, retirement_id)
                if rows:
                    evidence.append(["postgres_rollback_erasure", rows])
            digest = canonical_json_sha256(evidence)
            policy.require(None, deadline_ns=deadline_ns)
        return (
            digest,
            {scopes[scope][0]: (key_id, evidence_id, children.get(scope)) for scope, _, key_id, evidence_id in receipts},
            rollback_keys,
        )

    def record_postgres_rollback_key(self, intent: _ExactKeyIntent, evidence_id: str, attempt_id: str) -> None:
        """Retain the exact terminal provider evidence independently of the rolled-back primary."""
        if self._policy is None or _PRIMARY_SCHEMA in self._schema:
            raise ContentUnavailable("PostgreSQL rollback requires its independent allocation issuer")
        validate_sha256(attempt_id, "PostgreSQL rollback attempt")
        with self._transaction() as connection:
            connection.execute(_POSTGRES_ROLLBACK_ERASURE_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
            connection.execute(
                "INSERT INTO postgres_rollback_erasure VALUES (?,?,?,?,?,?,?,?)", (*astuple(intent), evidence_id, attempt_id)
            )

    def require_retired_allocation(self, allocation: Allocation, *, deadline_ns: int) -> bool:
        """Verify one independently confirmed owner and return its terminal absence receipt."""
        policy, owner = self._policy, allocation.owner
        if policy is None or owner is None or not allocation.put_confirmed:
            raise ContentUnavailable("orphan collection requires an independently confirmed PUT")
        with self._transaction() as connection:
            state = self._stable_policy_state(connection)
            (address,) = connection.execute("SELECT high_water FROM issuer").fetchone()
            high_water = self._allocation_id(address)
            if not self._allocation_id(1) <= allocation.allocation_id <= high_water or (
                state == "open" and allocation.allocation_id == high_water
            ):
                raise ContentUnavailable("orphan collection requires a retired PUT grant")
            row = connection.execute(
                "SELECT session_scope,admission_scope,owner_digest,put_confirmed,absence_confirmed "
                "FROM allocation_owner WHERE allocation_id=?",
                (allocation.allocation_id,),
            ).fetchone()
            if row is None or row[:-1] != (*_owner_digests(owner), 1):
                raise ContentUnavailable("orphan collection allocation owner evidence does not match")
            policy.require(self._object_key(address) if state == "open" else None, deadline_ns=deadline_ns)
            return bool(row[-1])

    def close_confirmed_grant(self, allocation_id: bytes, *, deadline_ns: int) -> None:
        if self._policy is None:
            return
        with self._transaction() as connection:
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if self._stable_policy_state(connection) != "open" or stage != 2 or allocation_id != self._allocation_id(address):
                raise ContentUnavailable("external allocation policy grant changed")
            if (
                connection.execute(
                    "UPDATE allocation_owner SET put_confirmed=1 WHERE allocation_id=? AND put_confirmed=0", (allocation_id,)
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("external allocation confirmation changed")
            connection.execute("UPDATE policy SET state='closing'")
        self._settle_policy(address, "closing", "closed", None, deadline_ns)

    def recover_open_confirmation(self, journal: SQLiteAllocationJournal, *, deadline_ns: int) -> None:
        """Consume the same journal acknowledgment before changing the current grant."""
        with self._transaction() as connection:
            if self._stable_policy_state(connection) != "open":
                return
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if stage != 2:
                return
            allocation_id = self._allocation_id(address)
            allocation = journal.get(allocation_id)
            if allocation is None or not allocation.put_confirmed:
                return
            owner = allocation.owner
            recorded = connection.execute(
                "SELECT session_scope,admission_scope,owner_digest,put_confirmed FROM allocation_owner WHERE allocation_id=?",
                (allocation_id,),
            ).fetchone()
            if allocation.state != "bound" or owner is None or recorded != (*_owner_digests(owner), 0):
                raise ContentUnavailable("external allocation recovery owner evidence changed")
        self.close_confirmed_grant(allocation_id, deadline_ns=deadline_ns)

    def _scope_erasure(self, connection: sqlite3.Connection, scope: bytes, operation: bytes) -> tuple[str, str] | None:
        row = connection.execute("SELECT operation,key_id,evidence_id FROM scoped_erasure WHERE scope=?", (scope,)).fetchone()
        if row is not None and row[0] != operation:
            raise ContentUnavailable("external allocation retirement belongs to another signed operation")
        return None if row is None else (row[1], row[2])

    def erasure_evidence(self, tenant_id: str, session_id: str, operation: bytes) -> tuple[str, str] | None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            return self._scope_erasure(connection, scope, operation)

    def erasure_owner_evidence(
        self, tenant_id: str, session_id: str, operation: bytes
    ) -> tuple[str, str, tuple[str, str] | None] | None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            evidence = self._scope_erasure(connection, scope, operation)
            child = self._child_erasure_rows(connection, scope).get(scope)
            if evidence is None and child is not None:
                raise ContentUnavailable("external allocation has orphaned child erasure evidence")
            return None if evidence is None else (*evidence, child)

    @staticmethod
    def _child_erasure_rows(connection: sqlite3.Connection, scope: bytes | None = None) -> dict[bytes, tuple[str, str]]:
        if connection.execute("SELECT 1 FROM sqlite_schema WHERE name='scoped_child_erasure'").fetchone() is None:
            return {}
        query = "SELECT scope,parent_session_id,admission_id FROM scoped_child_erasure"
        rows = connection.execute(query) if scope is None else connection.execute(query + " WHERE scope=?", (scope,))
        return {saved_scope: (parent, admission_id) for saved_scope, parent, admission_id in rows}

    @staticmethod
    def _subtree_erasures(connection: sqlite3.Connection, scope: bytes | None = None) -> dict[bytes, tuple[bytes, str]]:
        if connection.execute("SELECT 1 FROM sqlite_schema WHERE name='subtree_erasure'").fetchone() is None:
            return {}
        query = "SELECT scope,operation,digest FROM subtree_erasure"
        rows = connection.execute(query) if scope is None else connection.execute(query + " WHERE scope=?", (scope,))
        return {saved_scope: (operation, digest) for saved_scope, operation, digest in rows}

    @staticmethod
    def _inherited_erasure_members(connection: sqlite3.Connection, scope: bytes | None = None) -> dict[bytes, list[str]]:
        if connection.execute("SELECT 1 FROM sqlite_schema WHERE name='subtree_inherited_erasure'").fetchone() is None:
            return {}
        query = "SELECT scope,member_session_id FROM subtree_inherited_erasure"
        rows = (
            connection.execute(query + " ORDER BY member_session_id")
            if scope is None
            else connection.execute(query + " WHERE scope=? ORDER BY member_session_id", (scope,))
        )
        members: dict[bytes, list[str]] = {}
        for saved_scope, member in rows:
            members.setdefault(saved_scope, []).append(member)
        return members

    def inherited_erasure_members(self, tenant_id: str, session_id: str) -> tuple[str, ...]:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            members = self._inherited_erasure_members(connection, scope).get(scope, [])
            if members and scope not in self._subtree_erasures(connection, scope):
                raise ContentUnavailable("external subtree has orphaned inherited erasure members")
            return tuple(members)

    def require_subtree_erasure(
        self, tenant_id: str, session_id: str, operation: bytes, digest: str, *, terminal: bool, inherited: tuple[str, ...] = ()
    ) -> None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            observed = self._subtree_erasures(connection, scope).get(scope)
            saved = self._inherited_erasure_members(connection, scope).get(scope, [])
            if observed == (operation, digest) and saved == sorted(inherited):
                return
            if observed is not None or saved or terminal:
                raise ContentUnavailable("external subtree erasure does not match its signed scope receipt")
            connection.execute(_SUBTREE_ERASURE_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
            connection.execute("INSERT INTO subtree_erasure VALUES (?,?,?)", (scope, operation, digest))
            if inherited:
                connection.execute(_INHERITED_ERASURE_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
                connection.executemany("INSERT INTO subtree_inherited_erasure VALUES (?,?)", ((scope, sid) for sid in inherited))

    def has_subtree_erasure(self, tenant_id: str, session_id: str) -> bool:
        with self._transaction() as connection:
            return bool(self._subtree_erasures(connection, _scope_digest(tenant_id, session_id)))

    def record_erasure(
        self,
        tenant_id: str,
        session_id: str,
        operation: bytes,
        *,
        key_id: str,
        evidence_id: str,
        owned_only: bool = False,
        child_admission: tuple[str, str] | None = None,
    ) -> None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            observed = self._scope_erasure(connection, scope, operation)
            children = self._child_erasure_rows(connection, scope)
            if observed is None:
                if children:
                    raise ContentUnavailable("external allocation has orphaned child erasure evidence")
                if (
                    connection.execute(
                        "SELECT 1 FROM allocation_owner WHERE (session_scope=? OR (NOT ? AND admission_scope=?)) "
                        "AND absence_confirmed=0 LIMIT 1",
                        (scope, owned_only, scope),
                    ).fetchone()
                    is not None
                ):
                    raise ContentUnavailable("external allocation inventory has unconfirmed physical deletion")
                connection.execute("INSERT INTO scoped_erasure VALUES (?,?,?,?)", (scope, operation, key_id, evidence_id))
                if child_admission is not None:
                    if child_admission[0] == session_id:
                        raise ContentUnavailable("external child erasure requires its direct parent")
                    connection.execute(_CHILD_ERASURE_SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS", 1))
                    connection.execute("INSERT INTO scoped_child_erasure VALUES (?,?,?)", (scope, *child_admission))
            elif observed != (key_id, evidence_id) or children.get(scope) != child_admission:
                raise ContentUnavailable("external allocation retirement key evidence changed")

    def release_erased_owners(self, tenant_id: str, session_id: str, operation: bytes, *, owned_only: bool = False) -> None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            if self._scope_erasure(connection, scope, operation) is None:
                raise ContentUnavailable("external allocation retirement has no terminal storage proof")
            connection.execute(
                "DELETE FROM allocation_owner WHERE session_scope=? OR (NOT ? AND admission_scope=?)",
                (scope, owned_only, scope),
            )

    def release_erased_allocation(self, allocation_id: bytes) -> None:
        """Release one address after confirmed journal removal under its generation reservation."""
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT put_confirmed,absence_confirmed FROM allocation_owner WHERE allocation_id=?", (allocation_id,)
            ).fetchone()
            if row is not None and row != (1, 1):
                raise ContentUnavailable("orphan allocation has no terminal storage proof")
            connection.execute("DELETE FROM allocation_owner WHERE allocation_id=?", (allocation_id,))

    def require_erased_locators(self, tenant_id: str, session_id: str, locators: set[tuple[bytes, AllocationOwner]]) -> None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            confirmed = set(
                connection.execute(
                    "SELECT allocation_id,session_scope,admission_scope,owner_digest FROM allocation_owner "
                    "WHERE (session_scope=? OR admission_scope=?) AND absence_confirmed=1",
                    (scope, scope),
                )
            )
            if not {(allocation_id, *_owner_digests(owner)) for allocation_id, owner in locators}.issubset(confirmed):
                raise ContentUnavailable("primary locators do not match the issuer's proven erasure scope")

    def release_erased_scope(self, tenant_id: str, session_id: str, operation: bytes) -> None:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            if self._scope_erasure(connection, scope, operation) is None:
                raise ContentUnavailable("external allocation retirement has no terminal storage proof")
            if self._child_erasure_rows(connection, scope):
                raise ContentUnavailable("external child retirement requires retained ownership evidence")
            connection.execute("DELETE FROM allocation_owner WHERE session_scope=?", (scope,))
            connection.execute("DELETE FROM scoped_erasure WHERE scope=?", (scope,))

    def has_scope(self, tenant_id: str, session_id: str, *, owned_only: bool = False) -> bool:
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM allocation_owner WHERE session_scope=? OR (NOT ? AND admission_scope=?) LIMIT 1",
                    (scope, owned_only, scope),
                ).fetchone()
                is not None
            )

    def erase_retired_object(self, allocation_id: bytes, *, deadline_ns: int) -> None:
        assert self._policy is not None
        self._policy.erase_and_verify_absent(self.storage_prefix + allocation_id.hex(), deadline_ns=deadline_ns)
        with self._transaction() as connection:
            if (
                connection.execute(
                    "UPDATE allocation_owner SET absence_confirmed=1 WHERE allocation_id=? AND put_confirmed=1",
                    (allocation_id,),
                ).rowcount
                != 1
            ):
                raise ContentUnavailable("retired ciphertext terminal owner evidence changed")
