from __future__ import annotations

import json
from contextlib import closing
from threading import Event
from time import monotonic
from types import SimpleNamespace
from typing import Any, cast

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.session.audit import (
    HttpAuditSink,
    JsonlAuditSink,
    deliver_audit,
    encode_audit_envelope,
    envelopes_for_batch,
    make_audit_envelope,
    verify_audit_chain,
)
from vv_agent.session.store import ConsumerBatch, StoredRecord
from vv_agent.types import LLMResponse

from .conftest import Database, open_store


def _stored(seq: int, digest: str) -> StoredRecord:
    record = SimpleNamespace(
        session_id="session",
        kind="usage_observed",
        turn_id=None,
        operation_id=None,
        attempt=None,
        _payload={"policy_digest": "b" * 64},
        digest=digest,
    )
    return StoredRecord(cast(Any, record), seq, f"commit-{seq}", 1, 1)


class _Store:
    tenant_id = "tenant"

    def read_state(self, _session_id: str):
        return None, tuple(_stored(seq, chr(96 + seq) * 64) for seq in range(1, 4)), None


class _RejectOnceAuditSink:
    def __init__(self, sink: JsonlAuditSink) -> None:
        self.sink = sink
        self.rejected = False

    def send(self, envelope) -> bool:
        accepted = self.sink.send(envelope)
        if not self.rejected:
            self.rejected = True
            return False
        return accepted


def _policy_variant(stored: StoredRecord, payload: dict[str, object]) -> StoredRecord:
    source = stored.record
    record = SimpleNamespace(
        session_id=source.session_id,
        kind=source.kind,
        turn_id=source.turn_id,
        operation_id=source.operation_id,
        attempt=source.attempt,
        _payload=payload,
        digest=source.digest,
    )
    return StoredRecord(cast(Any, record), stored.seq, stored.commit_id, stored.writer_epoch, stored.created_ms)


@pytest.mark.persistent_store
def test_real_sql_store_produces_auditable_skeleton(database: Database, tmp_path, monkeypatch) -> None:
    from vv_agent.session.content_store import LocalKeyProvider
    from vv_agent.session.surfaces import SessionDriver

    fsync_calls: list[int] = []
    monkeypatch.setattr("vv_agent.session.audit.os.fsync", lambda fd: fsync_calls.append(fd))

    with open_store(database) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        tenant_id = store.tenant_id
        path = tmp_path / "audit-real.jsonl"
        with JsonlAuditSink(path) as jsonl:
            sink = _RejectOnceAuditSink(jsonl)
            with closing(
                SessionDriver(
                    store=store,
                    audit_sink=sink,
                    content_key_provider=LocalKeyProvider(
                        b"a" * 32,
                        state_path=tmp_path / "audit-keys.sqlite3",
                    ),
                )
            ) as driver:
                driver.create("audit-real", "/workspace")
                provider = ScriptedModelProvider.from_steps("scripted", "m", [LLMResponse("audit result")])
                handle = driver.start(
                    "audit-real",
                    Agent("audit-agent", "Return a response.", model="m"),
                    RunConfig(model_provider=provider),
                    "private prompt",
                )
                assert handle.result(timeout=30).final_output == "audit result"
                _, records, _ = store.read_state("audit-real")
                assert any(row.record.kind == "turn_ended" and row.record._payload["status"] == "completed" for row in records)

                deadline = monotonic() + 10
                while True:
                    with store.atomic() as tx:
                        pending = tx.consumer_batch("audit-real", "audit", limit=1)
                    if pending is None:
                        break
                    assert monotonic() < deadline, "local worker did not drain the audit consumer"
                    Event().wait(0.02)
                assert path.read_text().count("\n") == len(records)
                assert driver.deliver_audit("audit-real", limit=1) == 0

            envelopes = [json.loads(line) for line in path.read_text().splitlines()]

    assert len(envelopes) == len(records)
    assert len(fsync_calls) == len(envelopes)
    assert verify_audit_chain(envelopes)
    assert all("body" not in envelope for envelope in envelopes)
    encoded = path.read_bytes()
    assert b"private prompt" not in encoded
    assert b"audit result" not in encoded
    assert any(envelope["policy"] is None for envelope in envelopes)
    for envelope in envelopes:
        encode_audit_envelope(envelope)

    turn_started = next(row for row in records if row.record.kind == "turn_started")
    digest_only = make_audit_envelope(
        tenant_id,
        _policy_variant(turn_started, {"policy_digest": "b" * 64}),
        next(row["chain_digest"] for row in envelopes if row["seq"] == turn_started.seq),
    )
    assert digest_only["policy"] == {"policy_digest": "b" * 64}
    encode_audit_envelope(digest_only)


def test_audit_envelopes_have_stable_chain_and_independent_verification() -> None:
    store = _Store()
    records = tuple(_stored(seq, chr(96 + seq) * 64) for seq in range(1, 4))
    batch = ConsumerBatch("session", "audit", 1, 3, records)
    envelopes = envelopes_for_batch(cast(Any, store), batch)

    assert [row["seq"] for row in envelopes] == [1, 2, 3]
    assert {"tenant_id", "session_id", "record_digest", "chain_digest", "policy", "identity"} <= envelopes[0].keys()
    assert verify_audit_chain(envelopes)
    tampered = list(envelopes)
    tampered[1] = tampered[1] | {"record_digest": "f" * 64}
    with pytest.raises(ValueError, match="chain digest mismatch"):
        verify_audit_chain(tampered)


def test_audit_omits_nullable_policy_digest_from_plain_records() -> None:
    stored = _stored(1, "a" * 64)
    stored.record._payload["policy_digest"] = None
    envelope = make_audit_envelope("tenant", stored, "c" * 64)
    assert envelope["policy"] is None
    encode_audit_envelope(envelope)


def test_jsonl_sink_fsyncs_and_deduplicates(tmp_path, monkeypatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr("vv_agent.session.audit.os.fsync", lambda fd: calls.append(fd))
    row = make_audit_envelope("tenant", _stored(1, "a" * 64), "c" * 64)
    path = tmp_path / "audit.jsonl"
    with JsonlAuditSink(path) as sink:
        assert sink.send(row)
        assert sink.send(row)
    assert path.read_text().count("\n") == 1
    assert len(calls) == 1
    with JsonlAuditSink(path) as sink:
        assert sink.send(row)
    assert path.read_text().count("\n") == 1

    conflicting = row | {"record_digest": "d" * 64}
    with JsonlAuditSink(path) as sink, pytest.raises(ValueError, match="conflicting duplicate"):
        sink.send(conflicting)

    partial = tmp_path / "partial.jsonl"
    partial.write_bytes(b'{"session_id":"session"')
    with pytest.raises(ValueError, match="partial final line"):
        JsonlAuditSink(partial)


class _RejectingAuditSink:
    def __init__(self) -> None:
        self.envelopes: list[dict[str, object]] = []

    def send(self, envelope):
        self.envelopes.append(dict(envelope))
        return False


def test_configured_driver_registers_audit_cursor_and_rejection_keeps_cursor() -> None:
    from vv_agent.session.surfaces import SessionDriver

    sink = _RejectingAuditSink()
    driver = SessionDriver(audit_sink=sink)
    try:
        driver.create("audit-session", "/workspace")
        with driver.store.atomic() as tx:
            batch = tx.consumer_batch("audit-session", "audit")
            assert batch is not None
            assert batch.from_seq == 1

        assert driver.deliver_audit("audit-session") == 0
        assert len(sink.envelopes) == 1

        with driver.store.atomic() as tx:
            retry = tx.consumer_batch("audit-session", "audit")
            assert retry is not None
            assert retry.from_seq == 1
    finally:
        driver.close()


def test_local_worker_retries_audit_sink_after_transient_http_failure(tmp_path, monkeypatch) -> None:
    from vv_agent.session.surfaces import SessionDriver

    class Response:
        def __init__(self, status: int) -> None:
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    statuses = iter((503, 204))
    requests = []

    def open_request(request, timeout):
        del timeout
        requests.append(request)
        return Response(next(statuses))

    monkeypatch.setattr("vv_agent.session.audit.urlopen", open_request)
    from vv_agent.session.audit import HttpAuditSink

    sink = HttpAuditSink("https://audit.example.test/records")
    driver = SessionDriver(audit_sink=sink)
    try:
        driver.create("audit-worker", "/workspace")
        driver._worker.start()
        deadline = monotonic() + 10
        while monotonic() < deadline:
            with driver.store.atomic() as tx:
                pending = tx.consumer_batch("audit-worker", "audit")
            if pending is None:
                break
            Event().wait(0.02)
        assert len(requests) >= 2
        with driver.store.atomic() as tx:
            assert tx.consumer_batch("audit-worker", "audit") is None
    finally:
        driver.close()


def test_http_sink_overrides_caller_idempotency_key_and_accepts_only_2xx(monkeypatch) -> None:
    row = make_audit_envelope("tenant", _stored(1, "a" * 64), "c" * 64)
    captured = []

    class Response:
        def __init__(self, status):
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    statuses = iter((201, 500))

    def open_request(request, timeout):
        del timeout
        captured.append(request)
        return Response(next(statuses))

    monkeypatch.setattr("vv_agent.session.audit.urlopen", open_request)
    sink = HttpAuditSink("https://audit.example.test/records", headers={"Idempotency-Key": "caller-value"})
    assert sink.send(row)
    assert captured[0].headers["Idempotency-key"] == "audit/session/1"
    assert not sink.send(row)


def test_legacy_deliver_sink_remains_supported() -> None:
    from vv_agent.session.audit import _deliver_to_sink

    class LegacySink:
        def __init__(self) -> None:
            self.envelopes = []

        def deliver(self, envelope):
            self.envelopes.append(envelope)
            return True

    sink = LegacySink()
    row = make_audit_envelope("tenant", _stored(1, "a" * 64), "c" * 64)
    assert _deliver_to_sink(cast(Any, sink), row)
    assert sink.envelopes == [row]


class _ConcurrentAuditStore:
    tenant_id = "tenant"

    def __init__(self) -> None:
        self.records = tuple(_stored(seq, chr(96 + seq) * 64) for seq in range(1, 5))
        self.cursor = 0

    def read_state(self, _session_id: str):
        return None, self.records, None

    def atomic(self):
        store = self

        class Scope:
            def __enter__(self):
                return _ConcurrentAuditTx(store)

            def __exit__(self, *_):
                return None

        return Scope()


class _ConcurrentAuditTx:
    def __init__(self, store: _ConcurrentAuditStore) -> None:
        self.store = store

    def consumer_batch(self, _session_id: str, consumer: str, *, limit: int = 256):
        assert consumer == "audit"
        remaining = self.store.records[self.store.cursor :]
        if not remaining:
            return None
        # C1 is seq 1-2 and C2 is seq 3-4.  A limit of one returns one whole
        # commit, matching SQL consumer_batch's whole-commit boundary.
        through = 4 if limit > 2 else 2
        if remaining[0].seq > 2:
            through = 4
        rows = tuple(row for row in remaining if row.seq <= through)
        return ConsumerBatch("session", consumer, self.store.cursor + 1, rows[-1].seq, rows)

    def ack(self, batch: ConsumerBatch) -> None:
        self.store.cursor = batch.through_seq


def test_delivery_ack_race_accepts_prefix_or_full_batch_without_overack() -> None:
    store = _ConcurrentAuditStore()

    class PrefixSink:
        def __init__(self, store):
            self.store = store
            self.sent = []

        def deliver(self, envelope):
            self.sent.append(envelope["seq"])
            if len(self.sent) == 1:
                # Another worker acknowledged C1 after this worker read C1+C2.
                self.store.cursor = 2
            return True

    sink = PrefixSink(store)
    assert deliver_audit(cast(Any, store), "session", cast(Any, sink)) == 4
    assert store.cursor == 4

    store = _ConcurrentAuditStore()

    class FullSink:
        def deliver(self, envelope):
            if envelope["seq"] == 1:
                # Another worker acknowledged the complete original batch.
                store.cursor = 4
            return True

    assert deliver_audit(cast(Any, store), "session", cast(Any, FullSink()), limit=256) == 4
    assert store.cursor == 4

    store = _ConcurrentAuditStore()

    class StopBeforeSecondCommit:
        def deliver(self, envelope):
            return envelope["seq"] < 3

    assert deliver_audit(cast(Any, store), "session", cast(Any, StopBeforeSecondCommit()), limit=2) == 2
    assert store.cursor == 2
