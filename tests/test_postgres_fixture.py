from contextlib import nullcontext

import psycopg
import pytest
from support.postgres import discover_postgres_admin_dsn


@pytest.mark.parametrize("error_type", [psycopg.OperationalError, psycopg.ProgrammingError])
def test_bad_configured_dsn_fails_even_when_discovery_would_work(monkeypatch, error_type):
    configured = "dbname=missing password=test-placeholder"
    monkeypatch.setenv("VV_AGENT_TEST_POSTGRES_DSN", configured)
    attempts = []

    def connect(dsn, **_kwargs):
        attempts.append(dsn)
        if dsn == configured:
            raise error_type(configured)
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", connect)

    with pytest.raises(pytest.fail.Exception, match="Cannot connect using VV_AGENT_TEST_POSTGRES_DSN") as failure:
        discover_postgres_admin_dsn()

    assert attempts == [configured]
    assert configured not in str(failure.value)
    assert failure.value.pytrace is False
    assert failure.value.__context__ is None


def test_blank_configured_dsn_cannot_select_discovery(monkeypatch):
    monkeypatch.setenv("VV_AGENT_TEST_POSTGRES_DSN", " ")

    with pytest.raises(pytest.fail.Exception, match="VV_AGENT_TEST_POSTGRES_DSN is empty"):
        discover_postgres_admin_dsn()


def test_working_configured_dsn_is_returned_unchanged(monkeypatch):
    configured = "dbname=explicit"
    monkeypatch.setenv("VV_AGENT_TEST_POSTGRES_DSN", configured)

    def connect(dsn, *, autocommit, connect_timeout):
        assert dsn == configured
        assert autocommit is True
        assert connect_timeout == 3
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", connect)

    assert discover_postgres_admin_dsn() == configured


@pytest.mark.parametrize("available", [True, False])
def test_unconfigured_dsn_retains_optional_discovery(monkeypatch, available):
    monkeypatch.delenv("VV_AGENT_TEST_POSTGRES_DSN", raising=False)

    def connect(dsn, **_kwargs):
        assert dsn == "dbname=postgres"
        if not available:
            raise psycopg.OperationalError
        return nullcontext()

    monkeypatch.setattr(psycopg, "connect", connect)

    if available:
        assert discover_postgres_admin_dsn() == "dbname=postgres"
    else:
        with pytest.raises(pytest.skip.Exception, match="No PostgreSQL via local discovery"):
            discover_postgres_admin_dsn()
