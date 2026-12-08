from vv_agent.kernel._sql import _supports_worker_level
from vv_agent.kernel._store import WorkerSupports, _supports_required_level


def test_level_six_requires_a_level_six_worker() -> None:
    assert not _supports_required_level(5, 6)
    assert _supports_required_level(6, 6)
    assert not WorkerSupports(max_level=5).accepts(level=6, handler_version="1", capabilities=())
    assert WorkerSupports(max_level=6).accepts(level=6, handler_version="1", capabilities=())


def test_sql_worker_support_boundary_includes_level_six() -> None:
    assert _supports_worker_level(6)
    assert not _supports_worker_level(7)
