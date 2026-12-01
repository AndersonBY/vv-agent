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
from vv_agent.kernel._requirements import model_capability_tag
from vv_agent.kernel._schema import _compile_check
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
