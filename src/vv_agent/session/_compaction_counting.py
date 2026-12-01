"""Draft retained counts for the logical compaction checks, before store publication."""

from __future__ import annotations

from collections.abc import Generator
from typing import Any, TypedDict, cast

from vv_agent._token_counting import _bound_message_counter, _drain_counts
from vv_agent.kernel._canonical_json import MAX_WIRE_INTEGER
from vv_agent.kernel._message_values import Message
from vv_agent.kernel._record_schema import HASH, array, closed
from vv_agent.kernel._records import Record, digest
from vv_agent.kernel._reducer import Fold, TransitionError, _compacted
from vv_agent.kernel._requirements import SessionRequirements, model_capability_tag, normalize_requirements
from vv_agent.kernel._schema import _compile_check
from vv_agent.kernel._sql import SQLStore, stored_input_proof
from vv_agent.kernel._state import queued_turn_inputs
from vv_agent.kernel._token_count import TokenCount

_check_evidence_body = _compile_check(
    closed(
        tokenizer_binding_digest=HASH,
        observations=array(closed(input_digest=HASH, tokens={"type": "integer", "minimum": 0, "maximum": MAX_WIRE_INTEGER})),
    )
)


class _Observation(TypedDict):
    input_digest: str
    tokens: int


class _CountingEvidence(TypedDict):
    tokenizer_binding_digest: str
    observations: list[_Observation]


def _tokenizer_capability(binding: dict[str, str]) -> str:
    # The draft treats capability IDs as opaque. Bind this prototype's ID to every frozen field.
    return "tokenizer:" + digest(binding)


def _verify_turn_counting_authority(store: SQLStore, proposed_start: Record) -> SessionRequirements | None:
    """Check draft authority at the locked head. The append must repeat this check under its fence."""
    start = Record.parse(proposed_start.encode())
    if start.kind != "turn_started" or start.feature_level != 1:
        raise TransitionError("compaction counting requires a P2 turn start")
    payload = start._payload
    actual = normalize_requirements(payload["requirements"])
    sid = start.session_id
    with store._transaction():
        store._require_input_integrity_gate()
        row = store._lock(sid)
        store._require_live_row(row)
        store._require_reader_row(row)
        prefix = store._prefix(sid, row, require_worker=False)
        state = prefix.reducer.state
        if state.active_turn_id is not None or state.closed or start.turn_id in state.turns:
            raise TransitionError("compaction counting admission requires an idle open session and a new turn")
        queued = queued_turn_inputs(state)
        if not queued or payload["input_ids"] != [queued[0][0]]:
            raise TransitionError("proposed turn does not use the next queued input")
        now = store._now()
        if any(
            stored.item.kind in {"user", "follow_up"} and stored.item.target_turn_id is None
            for stored in store._ready_pending_inputs(prefix.stored_inputs, now)
        ):
            raise TransitionError("ready new-turn inputs must be applied before verifying turn admission")

        input_id, applied = queued[0]
        stored = next((entry for entry in prefix.stored_inputs if entry.item.input_id == input_id), None)
        if (
            stored is None
            or stored.consumed_seq is None
            or not 0 < stored.consumed_seq <= prefix.head_seq
            or prefix.records[stored.consumed_seq - 1].record.digest != applied.digest
            or stored.item.to_dict() != applied._payload["input"]
            or stored_input_proof(stored) != applied._payload["input_proof"]
        ):
            raise TransitionError("selected input does not match its authenticated application")
        item = stored.item
        if start.turn_id != (item.target_turn_id or f"{sid}/turn/{input_id}") or payload["generation"] != (item.generation or 0):
            raise TransitionError("proposed turn does not match the selected input target")
        bound = store._inbox_requirements(item, inherited=store._bootstrap_requirements(prefix))

        if bound.level < 4 and actual.level < 4:
            return None
        if bound.level != 4 or actual.level != 4:
            raise TransitionError("compaction counting requires level 4 in both the selected bound and actual requirements")
        binding = payload["tokenizer_binding"]
        if binding is None or binding["counting_method"] != "tokenizer":
            raise TransitionError("compaction counting requires a frozen tokenizer binding")
        capability = _tokenizer_capability(binding)
        if capability not in bound.capabilities or capability not in actual.capabilities:
            raise TransitionError("compaction counting requires the bound and actual tokenizer capability")
        if (
            actual.handler_version is None
            or actual.handler_version != payload["handler_version"]
            or bound.handler_version not in {None, actual.handler_version}
            or not set(actual.capabilities).issubset(bound.capabilities)
        ):
            raise TransitionError("compaction counting actual requirements exceed the selected bound")
        return bound


def _count_input_digest(messages: list[dict[str, Any]]) -> str:
    return digest({"domain": "vv-agent/S1/compaction-count-input", "framing_version": 1, "messages": messages})


def _messages(request: TokenCount) -> list[Message]:
    return [request.messages] if isinstance(request.messages, Message) else request.messages


def _counting_checks(
    fold: Fold, record: Record
) -> tuple[dict[str, str], dict[str, Any], Generator[TokenCount, int, list[Message] | None]]:
    tid = record.turn_id
    if record.kind != "context_compacted" or tid is None or tid != fold.state.active_turn_id or tid not in fold.state.turns:
        raise TransitionError("compaction counting requires the active turn")
    start = fold.state.turns[tid].start._payload
    binding = start["tokenizer_binding"]
    model_binding = start["definition"].get("model_binding")
    if not isinstance(model_binding, dict):
        raise TransitionError("compaction counting requires a hydrated turn definition")
    if (
        binding is None
        or binding["counting_method"] != "tokenizer"
        or binding["model_identity"] != model_capability_tag(model_binding)
    ):
        raise TransitionError("compaction counting requires the owning turn's frozen tokenizer binding")
    return (
        binding,
        model_binding,
        _compacted(
            fold.state,
            record,
            fold.history,
            normalize_memory_settings=fold._normalize_memory_settings,
            _tokenizer_binding=binding,
        ),
    )


def _capture_counts(fold: Fold, record: Record) -> tuple[list[Message], _CountingEvidence]:
    binding, model_binding, checks = _counting_checks(fold, record)
    counter = _bound_message_counter(binding, model_binding)
    counts: dict[str, int] = {}

    def count(request: TokenCount) -> int:
        messages = _messages(request)
        key = _count_input_digest([message.to_dict() for message in messages])
        if key not in counts:
            tokens = counter([message.to_openai_message() for message in messages])
            if type(tokens) is not int or not 0 <= tokens <= MAX_WIRE_INTEGER:
                raise TransitionError("invalid frozen tokenizer count")
            counts[key] = tokens
        return counts[key]

    replacement = _drain_counts(checks, count)
    if replacement is None:
        raise TransitionError("compaction counting requires hydrated replacement")
    return replacement, {
        "tokenizer_binding_digest": digest(binding),
        "observations": [{"input_digest": key, "tokens": counts[key]} for key in sorted(counts)],
    }


def _read_observations(binding: dict[str, str], body: object) -> dict[str, int]:
    if not _check_evidence_body(body):
        raise TransitionError("invalid compaction counting evidence body")
    evidence = cast(_CountingEvidence, body)
    if evidence["tokenizer_binding_digest"] != digest(binding):
        raise TransitionError("compaction counting evidence binding mismatch")
    counts: dict[str, int] = {}
    previous_digest = ""
    for observation in evidence["observations"]:
        key, tokens = observation["input_digest"], observation["tokens"]
        if key <= previous_digest:
            raise TransitionError("compaction counting observations must have unique ascending digests")
        counts[key] = tokens
        previous_digest = key
    return counts


def _replay_counts(fold: Fold, record: Record, body: object) -> list[Message]:
    """Validate using a receipt whose content and owner the caller authenticated."""
    binding, _, checks = _counting_checks(fold, record)
    counts = _read_observations(binding, body)
    used: set[str] = set()

    def count(request: TokenCount) -> int:
        key = _count_input_digest([message.to_dict() for message in _messages(request)])
        try:
            tokens = counts[key]
        except KeyError:
            raise TransitionError("missing compaction counting observation") from None
        used.add(key)
        return tokens

    replacement = _drain_counts(checks, count)
    if replacement is None:
        raise TransitionError("compaction counting requires hydrated replacement")
    if used != counts.keys():
        raise TransitionError("unused compaction counting observation")
    return replacement
