"""Seeded schedules for public App Server entry points outside the core campaign."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from sim.world import Choices

ROOT = Path(__file__).resolve().parents[2]
PROBES = (
    "tests/support/app_server_replay.py",
    "tests/test_app_server_approval_summary_takeover.py",
    "tests/test_app_server_distributed.py",
    "tests/test_app_server_observer_lifecycle.py",
)


class AppServerReplay:
    def __init__(self, seed: int, decisions: list[dict[str, str]] | None):
        self.choices = Choices(seed, replay=decisions)
        self.events: list[str] = []

    def choose(self, checkpoint: str, ready: list[str]) -> str:
        return self.choices.choose(checkpoint, ready)

    def record(self, event: str) -> None:
        self.events.append(event)


@contextmanager
def app_server_replay(scenario: str, *, probe_files: tuple[str, ...] = ()) -> Iterator[AppServerReplay]:
    replay_file = os.environ.get("VV_AGENT_APP_SERVER_REPLAY")
    report_file = os.environ.get("VV_AGENT_APP_SERVER_REPLAY_REPORT")
    prior = json.loads(Path(replay_file).read_bytes()) if replay_file else None
    seed = prior["seed"] if prior else int(os.environ.get("VV_AGENT_APP_SERVER_SEED", "0"))
    decisions = prior["decisions"] if prior else None
    identity = {}
    if report_file or prior:
        digest = sha256()
        for name in (*PROBES, *probe_files):
            digest.update(name.encode() + b"\0" + sha256((ROOT / name).read_bytes()).digest())
        identity = {
            "scenario": scenario,
            "backend": "sqlite",
            "probe_sha256": digest.hexdigest(),
            "contract_revision": json.loads((ROOT / "contract.lock.json").read_bytes())["contract_revision"],
        }
        if prior and any(prior.get(key) != value for key, value in identity.items()):
            raise ValueError("App Server replay uses a different scenario, probe, backend or Contract")

    run = AppServerReplay(seed, decisions)
    failure = None
    try:
        yield run
        if decisions is not None:
            assert run.choices.trace == decisions, "App Server replay did not consume the same decisions"
    except Exception as error:
        failure = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        if report_file:
            revision = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, timeout=5).strip()
            report = identity | {
                "python_revision": revision,
                "seed": seed,
                "decisions": run.choices.trace,
                "events": run.events,
                "failure": failure,
            }
            path = Path(report_file)
            pending = path.with_suffix(".pending")
            pending.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
            pending.replace(path)
