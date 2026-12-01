import os

import pytest


def discover_postgres_admin_dsn() -> str:
    configured = os.environ.get("VV_AGENT_TEST_POSTGRES_DSN")
    if configured is not None and not configured.strip():
        pytest.fail("VV_AGENT_TEST_POSTGRES_DSN is empty", pytrace=False)

    try:
        import psycopg
    except ImportError:
        if configured is not None:
            raise pytest.fail.Exception("VV_AGENT_TEST_POSTGRES_DSN requires the postgres extra", pytrace=False) from None
        pytest.skip("PostgreSQL tests need the postgres extra")

    dsn = configured if configured is not None else "dbname=postgres"
    try:
        with psycopg.connect(dsn, autocommit=True, connect_timeout=3):
            return dsn
    except psycopg.Error:
        pass
    # Report outside the handler so pytest cannot render the libpq error chain.
    if configured is not None:
        pytest.fail("Cannot connect using VV_AGENT_TEST_POSTGRES_DSN", pytrace=False)
    pytest.skip("No PostgreSQL via local discovery")
