import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from threading import Event
from time import monotonic
from typing import overload
from uuid import uuid4

import pytest

from vv_agent.session.postgres import PostgresStore
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.timing import Clock

Database = str | Path


@overload
def open_store(
    database: Path, *, allow_unsigned: bool = True, clock: Clock | None = None
) -> AbstractContextManager[SQLiteStore]: ...


@overload
def open_store(database: str, *, allow_unsigned: bool = True, clock: None = None) -> AbstractContextManager[PostgresStore]: ...


def open_store(
    database: Database,
    *,
    allow_unsigned: bool = True,
    clock: Clock | None = None,
) -> AbstractContextManager[SQLiteStore | PostgresStore]:
    return _open_store(database, allow_unsigned=allow_unsigned, clock=clock)


@contextmanager
def _open_store(
    database: Database,
    *,
    allow_unsigned: bool,
    clock: Clock | None,
) -> Iterator[SQLiteStore | PostgresStore]:
    if isinstance(database, Path):
        manager = SQLiteStore.standalone(str(database), clock=clock)
    else:
        if clock is not None:
            raise ValueError("clock is only supported for SQLite test stores")
        manager = PostgresStore.standalone(database)
    with manager as store:
        if allow_unsigned:
            store.configure_input_admission(allow_unsigned=True)
        yield store


def pytest_generate_tests(metafunc):
    if "store_backend" not in metafunc.fixturenames:
        return
    if metafunc.definition.get_closest_marker("postgres"):
        backends = ["postgres"]
    elif metafunc.definition.get_closest_marker("sqlite_file"):
        backends = ["sqlite"]
    elif metafunc.definition.get_closest_marker("persistent_store"):
        backends = ["postgres", "sqlite"]
    else:
        backends = ["postgres", "sqlite"]
    metafunc.parametrize("store_backend", backends)


@pytest.fixture(scope="session")
def postgres_admin_dsn():
    psycopg = pytest.importorskip("psycopg", reason="PostgreSQL tests need the postgres extra; central CI runs them")
    configured = os.environ.get("VV_AGENT_TEST_POSTGRES_DSN")
    for dsn in ([configured] if configured else []) + ["dbname=postgres"]:
        try:
            with psycopg.connect(dsn, autocommit=True, connect_timeout=3):
                return dsn
        except psycopg.OperationalError:
            continue
    pytest.skip("No PostgreSQL via VV_AGENT_TEST_POSTGRES_DSN or local unix socket; central CI runs these tests")


@pytest.fixture
def database(store_backend, tmp_path: Path, request) -> Iterator[Database]:
    """Only store tests allocate databases; each PostgreSQL test owns a disposable database."""
    if store_backend == "sqlite":
        yield tmp_path / "session.sqlite"
        return
    dsn = request.getfixturevalue("postgres_admin_dsn")
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import make_conninfo

    name = f"vvsk_test_{uuid4().hex}"
    with psycopg.connect(dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            yield make_conninfo(dsn, dbname=name)
        finally:
            deadline = monotonic() + 10
            while True:
                try:
                    admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))
                    break
                except psycopg.errors.ObjectInUse:
                    if monotonic() >= deadline:
                        raise
                    Event().wait(0.05)


@pytest.fixture
def store(database: Database):
    with open_store(database) as store:
        store.install_schema()
        yield store
