"""Environment checks shared by the vv-agent 0.41.0 Colab timing policies."""

import os
from pathlib import Path
from tomllib import load as load_toml

COLAB_041_TIMING = "colab-0.41.0"


def require_colab_041_runtime(test_file: str, workload: str) -> None:
    label = f"Colab 0.41.0 {workload} timing"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise AssertionError(f"{label} cannot run in GitHub Actions")
    if not os.environ.get("COLAB_RELEASE_TAG", "").strip():
        raise AssertionError(f"{label} requires a Colab runtime")
    affinity = getattr(os, "sched_getaffinity", None)
    if os.cpu_count() != 2 or affinity is None or len(affinity(0)) != 2:
        raise AssertionError(f"{label} requires two logical CPUs and two allowed CPUs")
    with (Path(test_file).resolve().parents[2] / "pyproject.toml").open("rb") as project_file:
        project = load_toml(project_file)["project"]
    if (project["name"], project["version"]) != ("vv-agent", "0.41.0"):
        raise AssertionError(f"Colab {workload} timing requires the vv-agent 0.41.0 source")
