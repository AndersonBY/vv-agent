"""Draft counting producer assembly over the core logical counting checks."""

from __future__ import annotations

from vv_agent._token_counting import _bound_message_counter
from vv_agent.kernel import _compaction_counting as core
from vv_agent.kernel._compaction_counting import _count_input_digest as _count_input_digest
from vv_agent.kernel._compaction_counting import _read_observations as _read_observations
from vv_agent.kernel._compaction_counting import _replay_counts as _replay_counts
from vv_agent.kernel._compaction_counting import _tokenizer_capability as _tokenizer_capability
from vv_agent.kernel._records import Record
from vv_agent.kernel._reducer import Fold, TransitionError
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import SQLStore


def _verify_turn_counting_authority(store: SQLStore, proposed_start: Record) -> SessionRequirements | None:
    """Check draft authority at the locked head. The append must repeat this check under its fence."""
    start = Record.parse(proposed_start.encode())
    if start.kind != "turn_started" or start.feature_level != 1:
        raise TransitionError("compaction counting requires a P2 turn start")
    sid = start.session_id
    with store._transaction():
        store._require_input_integrity_gate()
        row = store._lock(sid)
        store._require_live_row(row)
        store._require_reader_row(row)
        prefix = store._prefix(sid, row, require_worker=False)
        return store._verify_locked_counting_authority(prefix, start, now=store._now())


def _capture_counts(fold: Fold, record: Record):
    return core._capture_counts(fold, record, _bound_message_counter)
