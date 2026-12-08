"""Private counting prototype exercised with real compaction receipts."""

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from scripts import session_compaction_counting_evidence as capture
from vv_agent import _token_counting as counting
from vv_agent.kernel._boundary_hydration import hydrate_and_fold_records
from vv_agent.kernel._compaction_text import build_compacted_tool_content
from vv_agent.kernel._microcompaction import estimate_tool_artifact_path
from vv_agent.kernel._records import digest
from vv_agent.kernel._reducer import TransitionError
from vv_agent.kernel._requirements import model_capability_tag
from vv_agent.llm.scripted import ScriptStep
from vv_agent.microcompaction import MicrocompactionPolicy
from vv_agent.session import _compaction_counting as draft
from vv_agent.session.context import project_context
from vv_agent.session.kernel import drive
from vv_agent.session.projection import hydration_for_session_store
from vv_agent.session.reducer import Fold
from vv_agent.types import LLMResponse, Message
from vv_agent.workspace import MemoryWorkspaceBackend

from .conftest import open_store
from .helpers import fixture_content_reader, wrap_fixture_store
from .test_compaction import SUMMARY, configured, history, start, tool_history


def _too_long(_request):
    raise RuntimeError("maximum context length exceeded")


@pytest.fixture(params=["summary", "emergency", "micro"])
def compaction(request, tmp_path):
    mode = request.param
    database = tmp_path / "receipt.sqlite"
    with open_store(database) as raw_store:
        raw_store.install_schema()
        store = wrap_fixture_store(raw_store)
        steps: list[ScriptStep] = [LLMResponse(SUMMARY), LLMResponse("done")]
        messages = history()
        if mode == "emergency":
            steps[1:1] = [_too_long, _too_long, LLMResponse(SUMMARY)]
            messages += [Message("assistant", "tail one " * 1000), Message("assistant", "tail two " * 1000)]
        elif mode == "micro":
            steps.pop(0)
            messages = tool_history()
            messages[4:4] = messages[2:4]
        runtime = configured(database, steps)
        runtime.config = replace(runtime.config, initial_messages=messages, workspace_backend=MemoryWorkspaceBackend())
        runtime.resolved = replace(
            runtime.resolved,
            backend="deepseek",
            requested_model="deepseek-chat",
            selected_model="deepseek-chat",
            model_id="deepseek-chat",
        )
        runtime.content_reader = fixture_content_reader(store, "s")
        if mode == "emergency":
            runtime.memory_manager.keep_recent_messages = 3
        elif mode == "micro":
            runtime.memory_manager.microcompaction_policy = MicrocompactionPolicy(keep_recent_cycles=1)

        start(store, messages=messages)
        assert drive(store, "s", runtime=runtime)
        rows = store.read("s").records
        index = next(
            i for i, row in enumerate(rows) if row.record.kind == "context_compacted" and row.record.payload["mode"] == mode
        )
        hydration = hydration_for_session_store(store, "s")
        before = hydrate_and_fold_records(rows[:index], Fold, hydration)
        after = hydrate_and_fold_records(rows[: index + 1], Fold, hydration)
        record = after.fold.history[-1].record
        assert record.kind == "context_compacted" and record.feature_level == 1
        assert "counting_evidence" not in rows[index].record.payload

    fold = before.fold
    tid = fold.state.active_turn_id
    assert tid is not None
    turn = fold.state.turns[tid]
    assert turn.start.payload["tokenizer_binding"] is None
    model_binding = turn.start.payload["definition"]["model_binding"]
    tokenizer = counting._replayable_deepseek_tokenizer()
    assert tokenizer is not None
    binding = tokenizer.binding(model_capability_tag(model_binding))
    # The released writer is used above. Only the disposable prefix below receives a synthetic binding.
    synthetic_start = replace(turn.start, payload=turn.start.payload | {"tokenizer_binding": binding})
    object.__setattr__(synthetic_start, "_task_value", turn.start._task())
    fold.state.turns[tid] = replace(turn, start=synthetic_start)
    return mode, fold, record, binding, model_binding, project_context(after.fold.history, after.state)


def test_capture_and_replay_authoritative_counts(compaction, monkeypatch):
    mode, fold, record, binding, model_binding, projected_after = compaction
    source = project_context(fold.history, fold.state)
    expected_replacement = [Message.from_dict(value) for value in record.payload["replacement"]]
    if mode == "micro":
        old, repeated = [message for message in source if message.role == "tool"]
        assert old == repeated and record.payload["micro_usage"]["archived_count"] == 2
        tid = fold.state.active_turn_id
        assert tid is not None
        settings = fold._normalize_memory_settings(fold.state.turns[tid].start.payload["definition"]["memory_settings"], None)
        marker = replace(
            old,
            content=build_compacted_tool_content(
                old.content,
                artifact_path=estimate_tool_artifact_path("old"),
                tool_name="read_file",
                excerpt_head_chars=settings["tool_result_excerpt_head"],
                excerpt_tail_chars=settings["tool_result_excerpt_tail"],
            ),
        )
        expected_requests = [source, [old], [marker]]
    else:
        expected_requests = [expected_replacement, source]

    calls = []
    bound_counter = counting._bound_message_counter(binding, model_binding)

    def observed_counter(actual_binding, actual_model):
        assert actual_binding == binding and actual_model == model_binding

        def count(messages):
            calls.append(messages)
            return bound_counter(messages)

        return count

    monkeypatch.setattr(draft, "_bound_message_counter", observed_counter)
    replacement, body = draft._capture_counts(fold, record)
    assert replacement == expected_replacement == projected_after
    projected = [[message.to_openai_message() for message in messages] for messages in expected_requests]
    assert calls == projected
    expected = [
        {
            "input_digest": digest(
                {
                    "domain": "vv-agent/S1/compaction-count-input",
                    "framing_version": 1,
                    "messages": [m.to_dict() for m in messages],
                }
            ),
            "tokens": bound_counter(projected_messages),
        }
        for messages, projected_messages in zip(expected_requests, projected, strict=True)
    ]
    assert body == {
        "tokenizer_binding_digest": digest(binding),
        "observations": sorted(expected, key=lambda row: row["input_digest"]),
    }

    monkeypatch.setattr(draft, "_bound_message_counter", counting._bound_message_counter)
    monkeypatch.setattr(counting, "_replayable_deepseek_tokenizer", lambda: None)
    with pytest.raises(ValueError, match="cannot reproduce the frozen tokenizer binding"):
        draft._capture_counts(fold, record)
    assert draft._replay_counts(fold, record, body) == expected_replacement

    observations = body["observations"]
    failures = [
        (body | {"observations": observations[1:]}, "missing"),
        (body | {"observations": [{"input_digest": "0" * 64, "tokens": 1}, *observations]}, "unused"),
        (body | {"observations": observations[::-1]}, "unique ascending"),
        (body | {"observations": [observations[0], *observations]}, "unique ascending"),
        (
            body | {"observations": [observations[0] | {"tokens": observations[0]["tokens"] + 1}, *observations]},
            "unique ascending",
        ),
        (body | {"observations": [observations[0] | {"extra": 0}, *observations[1:]]}, "invalid"),
        (body | {"observations": [observations[0] | {"tokens": True}, *observations[1:]]}, "invalid"),
        (body | {"observations": [observations[0] | {"tokens": -1}, *observations[1:]]}, "invalid"),
        (body | {"observations": [observations[0] | {"tokens": 1 << 53}, *observations[1:]]}, "invalid"),
        (body | {"tokenizer_binding_digest": "0" * 64}, "binding mismatch"),
        (body | {"extra": 0}, "invalid"),
    ]
    for altered, error in failures:
        with pytest.raises(TransitionError, match=error):
            draft._replay_counts(fold, record, altered)
    invalid_counts = body | {"observations": [row | {"tokens": 0} for row in observations]}
    with pytest.raises(TransitionError, match=r"ineligible|differs from accepted receipt"):
        draft._replay_counts(fold, record, invalid_counts)
    assert project_context(fold.history, fold.state) == source
    assert all(compacted.record_id != record.record_id for compacted in fold.state.compactions)


def test_canonical_counting_vectors():
    python_root = Path(__file__).resolve().parents[2]
    contract_source = os.environ.get("VV_AGENT_CONTRACT_SOURCE")
    source = Path(contract_source) if contract_source else None
    lock = capture.check_lock(python_root, "contract.lock.json", source=source)
    contract_version = lock["contract_version"]
    if contract_version not in capture.CAPTURE_CONTRACT_VERSIONS:
        pytest.fail(f"canonical counting vectors require a reviewed Contract lock for A17, got {contract_version}")
    fixtures = source / "fixtures" if source is not None else python_root / lock["snapshot_path"]
    vectors = json.loads((fixtures / "session_compaction_counting.json").read_text())
    assert vectors["contract_version"] == "42.0.0" and vectors["status"] == "contract-allocation-only"
    assert vectors["provenance"]["producer_capture"] is False and vectors["provenance"]["adoption_evidence"] is False
    binding = vectors["tokenizer_binding"]
    for mode in vectors["modes"].values():
        counts = draft._read_observations(binding, mode["body"])
        assert list(counts) == sorted(counts) == sorted(counts, key=bytes.fromhex)
        seen = set()
        for request in mode["count_requests"]:
            key = draft._count_input_digest([Message.from_dict(value).to_dict() for value in request["messages"]])
            assert key == request["input_digest"] and counts[key] == request["tokens"]
            seen.add(key)
        assert counts.keys() == seen
    for case in vectors["digest_preimage_cases"]:
        messages = [Message.from_dict(value) for value in case["logical"]]
        logical = [message.to_dict() for message in messages]
        projected = [message.to_openai_message() for message in messages]
        assert logical == case["logical"] and projected == case["projected"]
        assert draft._count_input_digest(logical) == case["logical_digest"]
        assert draft._count_input_digest(projected) == case["projected_digest"]


@pytest.mark.parametrize(
    ("version", "delta", "error"),
    [
        ("42.0.0", None, None),
        ("43.0.0", None, None),
        ("43.0.0", "support-matrix.json", None),
        ("43.0.0", "scripts/session_validation.py\nsupport-matrix.json", "outside adoption metadata"),
        ("43.0.1", None, None),
        ("43.0.2", None, None),
        ("44.0.0", None, None),
        ("44.1.0", None, None),
        ("44.2.0", None, None),
        ("43.0.3", None, "reviewed Contract lock for A17"),
        ("41.1.0", None, "reviewed Contract lock for A17"),
    ],
    ids=(
        "v42-release",
        "v43-release",
        "v43-adoption",
        "v43-validator-change",
        "v43-w3-evidence-patch-1",
        "v43-w3-evidence-patch-2",
        "v44-level-4-counting",
        "v44-host-api-additions",
        "v44-w5-gateway",
        "unreviewed-patch",
        "historical-draft",
    ),
)
def test_a17_capture_binds_to_the_locked_release_and_execution_tree(monkeypatch, tmp_path, version, delta, error):
    release, python_head, source_tree, manifest = "a" * 40, "b" * 40, "c" * 40, "d" * 64
    execution = release if delta is None else "e" * 40
    facts = {
        (capture.ROOT, "rev-parse", "HEAD"): python_head,
        (capture.ROOT, "status", "--porcelain", "--untracked-files=all"): "",
        (capture.ROOT, "rev-parse", f"{python_head}^{{tree}}"): source_tree,
        (tmp_path, "rev-parse", "HEAD"): execution,
        (tmp_path, "status", "--porcelain", "--untracked-files=all"): "",
        (tmp_path, "diff", "--no-renames", "--name-only", release, execution, "--"): delta,
    }

    def check_lock(repo, lock, *, source):
        assert (repo, lock, source) == (capture.ROOT, "contract.lock.json", tmp_path)
        return {"contract_version": version, "contract_revision": release, "manifest_sha256": manifest}

    monkeypatch.setattr(capture, "git", lambda root, *args: facts[(root, *args)])
    monkeypatch.setattr(capture, "check_lock", check_lock)
    with pytest.raises(ValueError, match="exact Python HEAD"):
        capture.capture_identity(tmp_path, "f" * 40)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            capture.capture_identity(tmp_path, python_head)
    else:
        assert capture.capture_identity(tmp_path, python_head) == {
            "contract_version": version,
            "contract_revision": execution,
            "contract_release_revision": release,
            "contract_manifest_sha256": manifest,
            "source_revision": python_head,
            "source_tree": source_tree,
            "generator_revision": python_head,
        }
