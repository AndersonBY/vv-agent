"""Coordinate a fork's read and preparation with automatic retention."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from pathlib import Path

from vv_agent.kernel._canonical_json import canonical_json_sha256
from vv_agent.kernel._content_runtime import _uses_postgres_objects
from vv_agent.kernel._postgres import PostgresStore
from vv_agent.kernel._sql import SQLStore
from vv_agent.kernel._sqlite import SQLiteStore
from vv_agent.kernel._store import Conflict, SessionStore

_POSTGRES_INSTANCE = "SELECT pg_catalog.current_database(), pg_catalog.pg_postmaster_start_time()"


def _source_digest(database_id: str, tenant_id: str, session_id: str) -> str:
    return canonical_json_sha256(["vv-agent/S1/fork-retention", database_id, tenant_id, session_id])


def _pg_key(digest: str) -> int:
    return int.from_bytes(bytes.fromhex(digest[:16]), "big", signed=True)


@contextmanager
def _sqlite_fence(store: SQLiteStore, digest: str, *, shared: bool) -> Iterator[bool]:
    ((_, _, filename),) = store._rows("PRAGMA database_list")[:1]
    if not filename:
        raise Conflict("fork retention requires a file-backed SQLite main database")
    path = Path(filename).resolve(strict=True)
    # The rollback-mode sidecar remains empty. Its locks use SQLite's platform
    # VFS and do not touch the main database's WAL or block unrelated SQL writes.
    filename_digest = sha256(path.name.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
    path = path.with_name(f".vv-agent-fork-retention-{filename_digest}.{digest[:2]}")
    with closing(sqlite3.connect(path, isolation_level=None, timeout=store.busy_timeout_ms / 1000 if shared else 0)) as fence:
        try:
            fence.execute("BEGIN" if shared else "BEGIN EXCLUSIVE")
            if fence.execute("PRAGMA journal_mode").fetchone() != ("delete",):
                raise Conflict("fork retention requires rollback locking on the SQLite fence file")
            fence.execute("PRAGMA user_version").fetchone()
        except sqlite3.OperationalError as exc:
            if not shared and exc.sqlite_errorcode == sqlite3.SQLITE_BUSY:
                yield False
                return
            raise
        yield True


@contextmanager
def fork_source_fence(store: SessionStore, session_id: str) -> Iterator[Callable[[], None] | None]:
    """Hold the shared fence before any source read until the destination commits."""
    from .surfaces import _tenant_bound_sql_store

    scoped = _tenant_bound_sql_store(store)
    if not isinstance(scoped, (PostgresStore, SQLiteStore)):
        yield None
        return
    install = scoped._object_installation()
    if install is None or (
        install[1] is not None and not _uses_postgres_objects(store) and getattr(scoped, "_current_issuer", None) is None
    ):
        yield None
        return
    with scoped._connection_lock:
        if scoped._transaction_in_progress():
            raise Conflict("fork preparation requires a store-owned destination transaction")
    digest = _source_digest(install[0], scoped.tenant_id, session_id)

    def require_source() -> None:
        # Keep the source live to the actual commit if the independent fence
        # connection disappears after its final validation.
        scoped._require_live(session_id, for_update=True)

    if isinstance(scoped, SQLiteStore):
        with _sqlite_fence(scoped, digest, shared=True):
            yield require_source
        return

    instance = scoped._one(_POSTGRES_INSTANCE)
    with scoped.drive_store_factory()() as opened:
        import psycopg

        guard = _tenant_bound_sql_store(opened.for_tenant(scoped.tenant_id))
        if (
            not isinstance(guard, PostgresStore)
            or guard.runtime_binding != scoped.runtime_binding
            or guard.tenant_id != scoped.tenant_id
            or guard._object_installation() != install
        ):
            raise Conflict("fork fence connection must match the installed tenant store")
        key = _pg_key(digest)

        def require_postgres_fence() -> None:
            if scoped._one(_POSTGRES_INSTANCE) != instance:
                raise Conflict("fork destination transaction changed PostgreSQL instance")
            require_source()
            try:
                held = guard._one(
                    "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_locks WHERE locktype='advisory' AND granted "
                    "AND pid=pg_catalog.pg_backend_pid() AND mode='ShareLock' AND objsubid=1 "
                    "AND classid=(%s::bigint >> 32)::int::oid AND objid=(%s::bigint & 4294967295)::oid)",
                    (key, key),
                )
            except (psycopg.OperationalError, psycopg.InterfaceError) as exc:
                raise Conflict("fork source fence is no longer held") from exc
            if held != (True,):
                raise Conflict("fork source fence is no longer held")

        with guard._transaction():
            if guard._one(_POSTGRES_INSTANCE) != instance:
                raise Conflict("fork fence connection is on another PostgreSQL instance")
            guard._one("SELECT pg_catalog.pg_advisory_xact_lock_shared(%s::bigint)", (key,))
            yield require_postgres_fence


@contextmanager
def retention_fence_transaction(scoped: SQLStore, session_id: str, database_id: str) -> Iterator[bool]:
    """Try the exclusive fence and keep it until the signed tombstone commits."""
    if isinstance(scoped, SQLiteStore):
        digest = _source_digest(database_id, scoped.tenant_id, session_id)
        with _sqlite_fence(scoped, digest, shared=False) as acquired:
            if not acquired:
                yield False
                return
            with scoped._transaction() as owns_commit:
                if not owns_commit:
                    raise RuntimeError("retention requires a store-owned deletion fence transaction")
                yield True
    elif isinstance(scoped, PostgresStore):
        with scoped._transaction() as owns_commit:
            if not owns_commit:
                raise RuntimeError("retention requires a store-owned deletion fence transaction")
            yield try_postgres_retention_fence(scoped, session_id, database_id)
    else:
        raise TypeError("retention requires a supported SQL store")


def try_postgres_retention_fence(scoped: SQLStore, session_id: str, database_id: str) -> bool:
    """Join the exclusive half of the fork fence to an existing deletion transaction."""
    if not isinstance(scoped, PostgresStore) or not scoped._transaction_in_progress():
        raise RuntimeError("PostgreSQL retention requires an active deletion transaction")
    digest = _source_digest(database_id, scoped.tenant_id, session_id)
    return scoped._one("SELECT pg_catalog.pg_try_advisory_xact_lock(%s::bigint)", (_pg_key(digest),)) == (True,)
