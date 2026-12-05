from contextlib import closing
from inspect import signature
from pathlib import Path

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.runtime.background_sessions import BackgroundSessionManager
from vv_agent.session.kernel import drive
from vv_agent.session.providers import FunctionProvider
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.worker import WorkerSupport


def test_ordinary_local_function_provider_keeps_its_protocol() -> None:
    assert "binding" not in signature(BackgroundSessionManager.start).parameters
    assert not hasattr(BackgroundSessionManager, "lookup")
    assert not hasattr(FunctionProvider, "lookup")


def test_level_three_reader_and_worker_are_separate_declarations(tmp_path: Path) -> None:
    with SQLiteStore.standalone(str(tmp_path / "release-boundary.sqlite3")) as store:
        store.configure_reader(level=3)
        store.configure_worker(level=2)
        assert store.reader_level == 3
        assert store.worker_level == 2
        store.configure_worker(level=3, capabilities=("env:remote",))
        assert store.worker_level == 3
        assert store.worker_supports.capabilities == ("env:remote",)
        assert WorkerSupport(open_store=store.heartbeat_store, level=3).level == 3

    with closing(SessionDriver(worker_level=3, capabilities=("env:remote",))) as driver:
        store = driver._root_store
        assert isinstance(store, SQLiteStore)
        assert store.worker_level == 3


@pytest.mark.parametrize("worker_level", [1, 2, 4])
def test_static_bootstrap_does_not_promote_a_worker_to_w3(worker_level: int) -> None:
    with closing(SessionDriver(worker_level=worker_level)) as driver:
        requirements = SessionRequirements(3, "1", ("env:remote",))
        with pytest.raises(UnsupportedFeatureLevel, match="explicitly configured level-3 worker"):
            driver._configure_static_worker(level=3, requirements=requirements, capabilities=requirements.capabilities)
        store = driver._root_store
        assert isinstance(store, SQLiteStore)
        assert store.worker_level == worker_level


@pytest.mark.parametrize("worker_level", [1, 2, 4])
def test_direct_drive_with_w3_binding_requires_w3_worker(monkeypatch: pytest.MonkeyPatch, worker_level: int) -> None:
    driver = SessionDriver(worker_level=worker_level)
    try:
        driver.create("explicit-binding", ".")
        runtime = driver.runtime(
            Agent("release-test", "Answer.", model="scripted"),
            RunConfig(model_provider=ScriptedModelProvider.new("scripted", "scripted", [])),
            session_id="explicit-binding",
        )
        monkeypatch.setattr(runtime, "trusted_environment_binding", object(), raising=False)
        with pytest.raises(UnsupportedFeatureLevel, match="trusted execution environment"):
            drive(driver.store, "explicit-binding", runtime=runtime)
        assert driver.store.lease_status("explicit-binding")[1:] == (0, 0)
    finally:
        driver.close()
