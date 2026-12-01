from importlib.util import find_spec
from inspect import signature
from pathlib import Path

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.runtime.background_sessions import BackgroundSessionManager
from vv_agent.session.kernel import drive
from vv_agent.session.providers import FunctionProvider
from vv_agent.session.runtime import Runtime
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.worker import WorkerSupport


@pytest.mark.parametrize(
    "module",
    ["container_environment", "execution_environment", "local_environment", "remote_environment", "secrets"],
)
def test_preparation_adapter_is_absent_from_installation(module: str) -> None:
    assert find_spec(f"vv_agent.runtime.{module}") is None


def test_release_does_not_export_preparation_methods() -> None:
    assert "trusted_environment_binding" not in signature(Runtime).parameters
    assert "binding" not in signature(BackgroundSessionManager.start).parameters
    assert not hasattr(BackgroundSessionManager, "lookup")
    assert not hasattr(FunctionProvider, "lookup")


def test_level_three_reader_cannot_configure_a_level_three_worker(tmp_path: Path) -> None:
    with SQLiteStore.standalone(str(tmp_path / "release-boundary.sqlite3")) as store:
        store.configure_reader(level=3)
        with pytest.raises(UnsupportedFeatureLevel, match="level 3"):
            store.configure_worker(level=3)
        with pytest.raises(UnsupportedFeatureLevel, match="level 3"):
            WorkerSupport(open_store=store.heartbeat_store, level=3)
        with pytest.raises(UnsupportedFeatureLevel, match="level 3"):
            SessionDriver(worker_level=3)
        store.configure_worker(level=2)
        assert store.reader_level == 3
        assert store.worker_level == 2


def test_direct_drive_rejects_explicit_unreleased_environment_binding(monkeypatch: pytest.MonkeyPatch) -> None:
    driver = SessionDriver()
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
