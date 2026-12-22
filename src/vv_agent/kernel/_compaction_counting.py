"""Draft S1 counting receipt invariants and logical fold integration."""

from __future__ import annotations

from collections.abc import Callable, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, TypedDict, cast

from vv_agent.kernel._canonical_json import MAX_WIRE_INTEGER
from vv_agent.kernel._content_publication import declared_content_ref
from vv_agent.kernel._message_values import Message
from vv_agent.kernel._record_schema import HASH, array, closed
from vv_agent.kernel._records import Record, digest
from vv_agent.kernel._reducer import Fold, TransitionError, _compacted
from vv_agent.kernel._requirements import SessionRequirements, model_capability_tag, normalize_requirements
from vv_agent.kernel._schema import _compile_check
from vv_agent.kernel._state import ExecutionState, queued_turn_inputs
from vv_agent.kernel._token_count import TokenCount, _drain_counts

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


def _verify_counting_bound(start: Record, bound: SessionRequirements) -> SessionRequirements | None:
    payload = start._payload
    actual = normalize_requirements(payload["requirements"])
    if bound.level < 4 and actual.level < 4:
        return None
    if start.feature_level != 1 or bound.level != 4 or actual.level != 4:
        raise TransitionError("compaction counting requires level 4 in both the selected bound and actual requirements")
    binding = payload["tokenizer_binding"]
    if binding is None or binding["counting_method"] not in {"tokenizer", "utf8_estimate"}:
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


def _verify_fold_counting_authority(state: ExecutionState, created: Record, start: Record) -> None:
    queued = queued_turn_inputs(state)
    bootstrap = (
        normalize_requirements(created._payload["bootstrap"]) if created.feature_level == 2 else SessionRequirements(1, None, ())
    )
    if not queued:
        if start._payload["requirements"]["level"] >= 4:
            raise TransitionError("compaction counting requires the next queued input")
        return
    input_id, application = queued[0]
    item = application._payload["input"]
    bound = normalize_requirements(item["requirements"]) if item.get("requirements") is not None else bootstrap
    if _verify_counting_bound(start, bound) is None:
        return
    if (
        start._payload["input_ids"] != [input_id]
        or start.turn_id != (item["target_turn_id"] or f"{start.session_id}/turn/{input_id}")
        or start._payload["generation"] != (item["generation"] or 0)
    ):
        raise TransitionError("proposed turn does not use the next queued input")


@dataclass(slots=True)
class _CaptureTarget:
    encoded: bytes
    body: _CountingEvidence | None = None


_CAPTURE_TARGETS: ContextVar[tuple[str, dict[tuple[str, str], _CaptureTarget]]] = ContextVar("draft_counting_targets")
_REPLAY_RECEIPTS: ContextVar[dict[str, object]] = ContextVar("retained_counting_receipts")


_BoundCounterFactory = Callable[[dict[str, str], Mapping[str, Any]], Callable[[list[dict[str, Any]]], int]]
_BOUND_COUNTER: ContextVar[_BoundCounterFactory] = ContextVar("draft_bound_counter")


@contextmanager
def _draft_counting_counter(factory: _BoundCounterFactory) -> Iterator[None]:
    token = _BOUND_COUNTER.set(factory)
    try:
        yield
    finally:
        _BOUND_COUNTER.reset(token)


@contextmanager
def _capture_draft_counting(tenant_id: str, records: Iterable[Record]) -> Iterator[None]:
    targets = {(record.session_id, record.record_id): _CaptureTarget(record.encode()) for record in records}
    token = _CAPTURE_TARGETS.set((tenant_id, targets))
    try:
        yield
    finally:
        _CAPTURE_TARGETS.reset(token)


def _take_captured_counting_evidence(tenant_id: str, record: Record) -> _CountingEvidence:
    active = _CAPTURE_TARGETS.get(None)
    key = (record.session_id, record.record_id)
    target = active[1].get(key) if active is not None and active[0] == tenant_id else None
    if target is None or target.body is None or record.encode() != target.encoded:
        raise TransitionError("compaction counting requires evidence captured for this publication")
    assert active is not None
    del active[1][key]
    return target.body


@contextmanager
def _with_counting_receipts(receipts: dict[str, object]) -> Iterator[None]:
    token = _REPLAY_RECEIPTS.set(receipts)
    try:
        yield
    finally:
        _REPLAY_RECEIPTS.reset(token)


def _counting_replacement(fold: Fold, record: Record) -> list[Message] | None:
    if record.feature_level == 4:
        # The SQL fold validates the envelope. Only the logical fold opens C.
        assert record.turn_id is not None
        source = fold.state.turns[record.turn_id].start._payload["definition"]
        if declared_content_ref(source) is not None:
            return None
        receipts = _REPLAY_RECEIPTS.get({})
        if record.record_id not in receipts:
            raise TransitionError("compaction counting requires authenticated evidence")
        return _replay_counts(fold, record, receipts[record.record_id])
    captured = _CAPTURE_TARGETS.get(None)
    target = captured[1].get((record.session_id, record.record_id)) if captured is not None else None
    if target is None or record.encode() != target.encoded:
        raise TransitionError("compaction counting requires a level-4 replacement")
    factory = _BOUND_COUNTER.get(None)
    if factory is None:
        raise TransitionError("compaction counting requires a frozen counter capability")
    replacement, target.body = _capture_counts(fold, record, factory)

    return replacement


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
        or binding["counting_method"] not in {"tokenizer", "utf8_estimate"}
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


def _capture_counts(fold: Fold, record: Record, factory: _BoundCounterFactory) -> tuple[list[Message], _CountingEvidence]:
    binding, model_binding, checks = _counting_checks(fold, record)
    counter = factory(binding, model_binding)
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
