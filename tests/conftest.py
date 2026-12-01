from __future__ import annotations

import pytest
from support.postgres import discover_postgres_admin_dsn

from vv_agent import Runner
from vv_agent.app_server.thread_store import ThreadStore
from vv_agent.session.surfaces import SessionDriver

_B8_UNCONFIGURED_STORAGE_MARKER = "b8_unconfigured_storage"


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        f"{_B8_UNCONFIGURED_STORAGE_MARKER}: keep disposable SQLite stores unconfigured for fail-closed integrity tests",
    )


@pytest.fixture(scope="session")
def postgres_admin_dsn() -> str:
    return discover_postgres_admin_dsn()


@pytest.fixture(scope="module")
def postgres_admin(postgres_admin_dsn):
    import psycopg

    with psycopg.connect(postgres_admin_dsn, autocommit=True, connect_timeout=3) as connection:
        yield connection


@pytest.fixture
def thread_store(request):
    def create(store=None):
        threads = ThreadStore(store)
        request.addfinalizer(threads.kernel.close)
        return threads

    return create


@pytest.fixture
def start_run(request):
    def start(*args, **kwargs):
        handle = Runner.start(*args, **kwargs)
        request.addfinalizer(handle.close)
        return handle

    return start


@pytest.fixture
def surface(request, monkeypatch):
    driver = SessionDriver()
    module = request.module
    servers = []
    clients = []
    if hasattr(module, "AppServer"):
        original_server = module.AppServer

        def server_factory(**kwargs):
            kwargs.setdefault("store", driver.store)
            server = original_server(**kwargs)
            servers.append(server)
            return server

        monkeypatch.setattr(module, "AppServer", server_factory)
    if hasattr(module, "InteractiveAgentClient"):
        original_client = module.InteractiveAgentClient

        def client_factory(**kwargs):
            kwargs["options"].session_store = driver.store
            client = original_client(**kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(module, "InteractiveAgentClient", client_factory)
    yield driver
    for server in servers:
        for handle in server.kernel.handles:
            handle.cancel("test teardown")
        server.router.cancel_matching_server_requests()
        server.run_adapter.join()
        server.kernel.close()
    for client in clients:
        for handle in client.driver.handles:
            handle.cancel("test teardown")
        client.driver.close()
    driver.close()


@pytest.fixture(autouse=True)
def isolated_working_directory(tmp_path, monkeypatch):
    """Default workspace projections belong to each disposable test directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session", autouse=True)
def repository_artifact_guard():
    """Fail the full run if any test or generator creates files in the checkout."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    excluded = {".git", ".venv", ".pytest_cache", ".ruff_cache", ".aws", ".codex", ".agents", "__pycache__"}

    def files():
        import os

        found = set()
        for directory, children, names in os.walk(root):
            children[:] = [name for name in children if name not in excluded]
            found.update((Path(directory) / name).relative_to(root).as_posix() for name in names)
        return found

    before = files()
    yield
    assert not (created := files() - before), f"tests created repository artifacts: {sorted(created)}"
