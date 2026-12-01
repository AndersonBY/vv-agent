"""One-shot S3 publication grants for a current local SQLite installation."""

from __future__ import annotations

import os
import secrets
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from vv_agent.kernel._allocation_journal import JournalIdentity
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ContentUnavailable

from ._sqlite_allocation_journal import _check_owner_only

_MAX_ADDRESS = (1 << 63) - 1
_SCHEMA = """CREATE TABLE issuer (
    singleton INTEGER PRIMARY KEY CHECK (singleton=1),
    identity BLOB NOT NULL CHECK (length(identity)=24),
    binding BLOB NOT NULL,
    high_water INTEGER NOT NULL CHECK (high_water>=0),
    send_stage INTEGER NOT NULL CHECK (send_stage IN (0,1,2))
) STRICT"""


class _SQLiteAllocationIssuer:
    """Store only the address high-water mark and its consumed send stages."""

    def __init__(self, path: Path, journal: JournalIdentity, storage: tuple[str, str, str], *, provision: bool = False) -> None:
        self._path = path.absolute()
        self._binding = canonical_json_bytes([journal.journal_id, journal.database_id, journal.namespace, *storage])
        self._identity = secrets.token_bytes(24) if provision else b""
        if provision:
            try:
                _check_owner_only(self._path.parent, directory=True)
                os.close(os.open(self._path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except OSError as exc:
                raise ContentUnavailable("allocation issuer could not be provisioned") from exc
            with self._transaction(provision=True) as connection:
                connection.execute(_SCHEMA)
                connection.execute("INSERT INTO issuer VALUES (1,?, ?,0,2)", (self._identity, self._binding))
        else:
            with self._transaction() as connection:
                (self._identity,) = connection.execute("SELECT identity FROM issuer").fetchone()

    @property
    def identity(self) -> str:
        return self._identity.hex()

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
                        if schema != [(_SCHEMA,)]:
                            raise ContentUnavailable("allocation issuer schema does not match")
                        rows = connection.execute("SELECT identity,binding FROM issuer").fetchall()
                        if len(rows) != 1 or rows[0][1] != self._binding or (self._identity and rows[0][0] != self._identity):
                            raise ContentUnavailable("allocation issuer binding does not match")
                    yield connection
        except (OSError, sqlite3.Error) as exc:
            raise ContentUnavailable("allocation issuer is unavailable") from exc

    def issue(self) -> bytes:
        with self._transaction() as connection:
            row = connection.execute(
                "UPDATE issuer SET high_water=high_water+1,send_stage=0 WHERE high_water<? RETURNING high_water", (_MAX_ADDRESS,)
            ).fetchone()
            if row is None:
                raise ContentUnavailable("allocation issuer address space is exhausted")
        return self._identity + row[0].to_bytes(8, "big")

    def consume_send(self, allocation_id: bytes, *, ciphertext: bool) -> None:
        with self._transaction() as connection:
            (address, stage) = connection.execute("SELECT high_water,send_stage FROM issuer").fetchone()
            if not address or allocation_id != self._identity + address.to_bytes(8, "big") or stage != int(ciphertext):
                raise ContentUnavailable("allocation issuer has no send grant for this request")
            connection.execute("UPDATE issuer SET send_stage=send_stage+1")
