"""Environment checks shared by the vv-agent Colab timing profiles."""

import os
from pathlib import Path
from tomllib import load as load_toml

COLAB_041_TIMING = "colab-0.41.0"
COLAB_042_TIMING = "colab-0.42.0"
COLAB_043_TIMING = "colab-0.43.0"
COLAB_110_TIMING = "colab-1.1.0"
COLAB_120_TIMING = "colab-1.2.0"
COLAB_TIMING_PROFILES = (COLAB_041_TIMING, COLAB_042_TIMING, COLAB_043_TIMING, COLAB_110_TIMING, COLAB_120_TIMING)


def require_colab_runtime(test_file: str, workload: str, profile: str) -> None:
    version = profile.removeprefix("colab-")
    label = f"Colab {version} {workload} timing"
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise AssertionError(f"{label} cannot run in GitHub Actions")
    if not os.environ.get("COLAB_RELEASE_TAG", "").strip():
        raise AssertionError(f"{label} requires a Colab runtime")
    affinity = getattr(os, "sched_getaffinity", None)
    if os.cpu_count() != 2 or affinity is None or len(affinity(0)) != 2:
        raise AssertionError(f"{label} requires two logical CPUs and two allowed CPUs")
    with (Path(test_file).resolve().parents[2] / "pyproject.toml").open("rb") as project_file:
        project = load_toml(project_file)["project"]
    if (project["name"], project["version"]) != ("vv-agent", version):
        raise AssertionError(f"Colab {workload} timing requires the vv-agent {version} source")
