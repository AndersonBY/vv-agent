"""The S1 kernel preserves the rejection behavior captured under Contract 39."""

import json
import subprocess
import sys
from pathlib import Path

from support.contract import fixture_root


def test_real_rejection_producer_matches_contract(tmp_path):
    output = tmp_path / "model_rejection.json"
    subprocess.run(
        [sys.executable, "-m", "scripts.model_rejection_fixtures", "--out", str(output)],
        cwd=Path(__file__).resolve().parents[2],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    historical = json.loads((fixture_root() / "model_rejection.json").read_text())
    current = json.loads(output.read_text())
    assert historical["historical_contract_version"] == "39.0.0"
    assert len(historical["vectors"]) >= 81
    for historical_vector, current_vector in zip(historical["vectors"], current["vectors"], strict=True):
        expected = historical_vector["wire"]
        actual = current_vector["wire"]
        # S1 changed the record layout. The producer checks the current terminal's sequence.
        for wire in (expected, actual):
            for event in wire["events"]:
                if event["type"] == "run_failed":
                    event["metadata"].pop("session_seq")
        for receipt in actual["receipts"]:
            raw = receipt["result"].get("raw", {})
            if "used_model_id" in raw:
                assert raw.pop("requested_model_id") == "scripted", actual["id"]
        assert actual == expected, expected["id"]
