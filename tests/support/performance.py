"""Report benchmark measurements independently of test correctness."""

import json
import math
import os
import platform
from collections.abc import Callable
from pathlib import Path
from tomllib import load as load_toml
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def host_resources() -> dict[str, Any]:
    affinity = getattr(os, "sched_getaffinity", None)
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": sorted(affinity(0)) if affinity is not None else None,
        "visible_memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else None,
    }


def performance_report(
    benchmark: str,
    *,
    backend: str,
    profile: str,
    actual_seconds: float,
    target_seconds: float,
    inclusive: bool,
    identity: dict[str, Any],
    resources: dict[str, Any],
    workload: dict[str, Any],
) -> dict[str, Any]:
    assert math.isfinite(actual_seconds) and actual_seconds >= 0, "invalid benchmark elapsed time"
    with (ROOT / "pyproject.toml").open("rb") as project_file:
        version = load_toml(project_file)["project"]["version"]
    runner = "github-actions" if os.environ.get("GITHUB_ACTIONS") == "true" else "local"
    if os.environ.get("COLAB_RELEASE_TAG", "").strip() and runner == "local":
        runner = "colab"
    return {
        "schema_version": 1,
        "benchmark": benchmark,
        "policy": "report-only",
        "profile": profile,
        "version": version,
        "backend": backend,
        "target_seconds": target_seconds,
        "actual_seconds": actual_seconds,
        "gap_seconds": actual_seconds - target_seconds,
        "target_met": actual_seconds <= target_seconds if inclusive else actual_seconds < target_seconds,
        "source": {
            "python_revision": identity.get("code_revision"),
            "python_dirty": identity.get("dirty"),
            "code_digest": identity.get("code_digest"),
            "contract_version": identity.get("contract_version"),
            "contract_revision": identity.get("contract_revision"),
            "contract_selection": identity.get("contract_selection"),
            "contract_manifest_sha256": identity.get("contract_manifest_sha256"),
        },
        "resources": resources | {"runner": runner},
        "workload": workload,
    }


def record_performance(report: dict[str, Any], record_property: Callable[[str, object], None]) -> None:
    encoded = json.dumps(report, sort_keys=True, allow_nan=False)
    record_property("performance_report", encoded)
    print(f"VV_AGENT_PERFORMANCE_REPORT {encoded}")
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if os.environ.get("GITHUB_ACTIONS") == "true" and summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as summary:
            summary.write(f"\n### Benchmark {report['benchmark']} ({report['backend']})\n\n```json\n{encoded}\n```\n")
