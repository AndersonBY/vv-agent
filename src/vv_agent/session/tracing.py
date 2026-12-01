"""Stable run/agent/tool spans projected from records, with durable delivery cursors."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace

from vv_agent.kernel._sql import SQLStore
from vv_agent.tracing import Span, TraceProcessor

from .records import digest
from .store import SessionStore, StoredRecord


def project_spans(records: tuple[StoredRecord, ...]) -> list[tuple[int, str, Span]]:
    """Project telemetry only from the structural record prefix."""
    spans, deliveries, operation_kinds = {}, [], {}
    for stored in records:
        r = stored.record
        tid = r.turn_id
        if tid is None:
            continue
        if r.kind == "turn_started":
            run = Span(
                "run",
                tid,
                span_id=f"sk/span/{digest([r.session_id, tid, 'run'])}",
                started_at=stored.created_ms / 1000,
            )
            agent_span = Span(
                "agent",
                tid,
                span_id=f"sk/span/{digest([r.session_id, tid, 'agent'])}",
                parent_id=run.span_id,
                started_at=stored.created_ms / 1000,
            )
            spans[(tid, "run")], spans[(tid, "agent")] = run, agent_span
            deliveries.extend([(stored.seq, "on_span_start", run), (stored.seq, "on_span_start", agent_span)])
        elif r.kind == "op_planned":
            operation_kinds[(r.operation_id, r.attempt)] = r._payload["op_kind"]
        elif r.kind == "op_started" and operation_kinds[(r.operation_id, r.attempt)] != "model":
            parent = spans[(tid, "agent")]
            span = Span(
                "tool",
                tid,
                span_id=f"sk/span/{digest([r.session_id, r.operation_id, r.attempt])}",
                parent_id=parent.span_id,
                started_at=stored.created_ms / 1000,
            )
            spans[(tid, r.operation_id, r.attempt)] = span
            deliveries.append((stored.seq, "on_span_start", span))
        elif r.kind == "op_completed":
            span = spans.pop((tid, r.operation_id, r.attempt), None)
            if span:
                deliveries.append(
                    (
                        stored.seq,
                        "on_span_end",
                        replace(
                            span,
                            ended_at=stored.created_ms / 1000,
                            metadata={"status": "completed"},
                        ),
                    )
                )
        elif r.kind == "turn_ended":
            for key in list(spans):
                if key[0] == tid and len(key) == 3:
                    span = spans.pop(key)
                    deliveries.append(
                        (
                            stored.seq,
                            "on_span_end",
                            replace(span, ended_at=stored.created_ms / 1000, metadata={"status": "abandoned"}),
                        )
                    )
            for name in ("agent", "run"):
                span = spans.pop((tid, name))
                deliveries.append(
                    (
                        stored.seq,
                        "on_span_end",
                        replace(
                            span,
                            ended_at=stored.created_ms / 1000,
                            metadata={"status": r._payload["status"]},
                        ),
                    )
                )
    return deliveries


def deliver_spans(store: SessionStore, session_id: str, processors: list[TraceProcessor], *, consumer: str = "traces") -> int:
    # Telemetry is at-most-once: the cursor must commit before nontransactional processors.
    transaction_store = store
    seen: set[int] = set()
    while id(transaction_store) not in seen:
        seen.add(id(transaction_store))
        parent = getattr(transaction_store, "_root_store", None) or getattr(transaction_store, "_root", None)
        if parent is None or parent is transaction_store:
            break
        transaction_store = parent
    if isinstance(transaction_store, SQLStore):
        with transaction_store._connection_lock:
            if transaction_store._transaction_in_progress():
                raise ValueError("span delivery requires its own top-level transaction")
    head_seq = store.lease_status(session_id)[0]
    through_seq = delivered = 0
    while through_seq < head_seq:
        with store.atomic() as tx:
            batch = tx.consumer_batch(session_id, consumer)
            if batch is None:
                break
            _, records, _ = store.read_state(session_id)
            deliveries = [
                row
                for row in project_spans(tuple(r for r in records if r.seq <= batch.through_seq))
                if batch.from_seq <= row[0] <= batch.through_seq
            ]
            tx.ack(batch)
        for _, method, span in deliveries:
            for processor in processors:
                try:
                    getattr(processor, method)(replace(span, metadata=dict(span.metadata)))
                except Exception:
                    continue
        for processor in processors:
            flush = getattr(processor, "flush", None)
            if flush:
                with suppress(Exception):
                    flush()
        through_seq = batch.through_seq
        delivered += len(deliveries)
    return delivered
