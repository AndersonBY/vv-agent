"""One-shot S3 publication grants for a current local SQLite installation."""

from __future__ import annotations

import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import astuple
from hashlib import sha256
from pathlib import Path

from vv_agent.kernel._allocation_journal import Allocation, AllocationOwner, JournalIdentity
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ContentUnavailable

from ._s3_allocation_policy import _S3AllocationPolicy
from ._sqlite_allocation_journal import _check_owner_only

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
        owner_digest BLOB NOT NULL CHECK (length(owner_digest)=32)
    ) STRICT""",
    "CREATE INDEX allocation_owner_session ON allocation_owner(session_scope)",
    "CREATE INDEX allocation_owner_admission ON allocation_owner(admission_scope)",
)


def _scope_digest(tenant_id: str, session_id: str) -> bytes:
    return sha256(canonical_json_bytes([tenant_id, session_id])).digest()


def _owner_digests(owner: AllocationOwner) -> tuple[bytes, bytes, bytes]:
    return (
        _scope_digest(owner.tenant_id, owner.session_id),
        _scope_digest(owner.tenant_id, owner.admission_session_id),
        sha256(canonical_json_bytes(astuple(owner))).digest(),
    )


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
    ) -> None:
        self._path = path.absolute()
        self._binding = canonical_json_bytes([journal.journal_id, journal.database_id, journal.namespace, *storage])
        self._identity = secrets.token_bytes(24) if provision else b""
        self._storage_root = storage[2]
        self._policy = policy
        self._schema = {_SCHEMA} if policy is None else {_SCHEMA, _POLICY_SCHEMA, *_OWNERSHIP_SCHEMA}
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

    def _allocation_id(self, address: int) -> bytes:
        return self._identity + address.to_bytes(8, "big")

    def _object_key(self, address: int) -> str:
        return self.storage_prefix + self._allocation_id(address).hex()

    @contextmanager
    def _transaction(self, *, provision: bool = False) -> Iterator[sqlite3.Connection]:
        try:
            _check_owner_only(self._path.parent, directory=True)
            _check_owner_only(self._path)
            with closing(sqlite3.connect(self._path.as_uri() + "?mode=rw", uri=True, timeout=0.25)) as connection:
                if connection.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                    raise ContentUnavailable("allocation issuer requires durable rollback journaling")
                connection.execute("PRAGMA synchronous=EXTRA")
                with connection:
                    connection.execute("BEGIN IMMEDIATE")
                    if not provision:
                        schema = connection.execute("SELECT sql FROM sqlite_schema WHERE sql IS NOT NULL").fetchall()
                        if {row[0] for row in schema} != self._schema:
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

    def issue(self, *, deadline_ns: int | None = None) -> bytes:
        policy = self._policy
        if policy is not None and deadline_ns is None:
            raise ValueError("external allocation policy requires a request deadline")
        with self._transaction() as connection:
            if policy is not None:
                self._stable_policy_state(connection)
            row = connection.execute(
                "UPDATE issuer SET high_water=high_water+1,send_stage=0 WHERE high_water<? RETURNING high_water", (_MAX_ADDRESS,)
            ).fetchone()
            if row is None:
                raise ContentUnavailable("allocation issuer address space is exhausted")
            address = row[0]
            if policy is not None:
                connection.execute("UPDATE policy SET state='opening'")
        if policy is not None:
            assert deadline_ns is not None
            self._settle_policy(address, "opening", "open", self._object_key(address), deadline_ns)
        return self._allocation_id(address)

    def bind_owner(self, allocation_id: bytes, owner: AllocationOwner) -> None:
        if self._policy is None:
            return
        with self._transaction() as connection:
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if self._stable_policy_state(connection) != "open" or stage != 1 or allocation_id != self._allocation_id(address):
                raise ContentUnavailable("external allocation policy owner binding changed")
            connection.execute("INSERT INTO allocation_owner VALUES (?,?,?,?)", (allocation_id, *_owner_digests(owner)))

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
        self, tenant_id: str, session_id: str, allocations: tuple[Allocation, ...], *, deadline_ns: int
    ) -> None:
        policy = self._policy
        if policy is None:
            raise ContentUnavailable("external content requires an independent allocation inventory")
        scope = _scope_digest(tenant_id, session_id)
        with self._transaction() as connection:
            state = self._stable_policy_state(connection)
            (address,) = connection.execute("SELECT high_water FROM issuer").fetchone()
            recorded = set(
                connection.execute(
                    "SELECT allocation_id,session_scope,admission_scope,owner_digest FROM allocation_owner "
                    "WHERE session_scope=? OR admission_scope=?",
                    (scope, scope),
                )
            )
            supplied = {(entry.allocation_id, *_owner_digests(entry.owner)) for entry in allocations if entry.owner is not None}
            if len(supplied) != len(allocations) or supplied != recorded:
                raise ContentUnavailable("external allocation inventory does not match its independent owner evidence")
            limit = self._allocation_id(address)
            if any(
                not entry.put_confirmed or entry.allocation_id > limit or (state == "open" and entry.allocation_id == limit)
                for entry in allocations
            ):
                raise ContentUnavailable("external allocation inventory has unconfirmed write retirement")
            policy.require(self._object_key(address) if state == "open" else None, deadline_ns=deadline_ns)

    def close_confirmed_grant(self, allocation_id: bytes, *, deadline_ns: int) -> None:
        if self._policy is None:
            return
        with self._transaction() as connection:
            address, stage = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if self._stable_policy_state(connection) != "open" or stage != 2 or allocation_id != self._allocation_id(address):
                raise ContentUnavailable("external allocation policy grant changed")
            connection.execute("UPDATE policy SET state='closing'")
        self._settle_policy(address, "closing", "closed", None, deadline_ns)
