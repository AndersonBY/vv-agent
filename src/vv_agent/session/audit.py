"""At-least-once export of the authenticated session-record skeleton.

Audit delivery deliberately lives outside :mod:`vv_agent.kernel`.  The kernel
only owns the consumer cursor and its acknowledgement transaction.  Sinks may
perform file or network I/O, and an acknowledgement is committed only after
every envelope in the batch has been accepted by the sink.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from vv_agent.kernel._canonical_json import canonical_json_bytes, validate_sha256
from vv_agent.kernel._sql import _extend_chain_digest, _initial_chain_digest

from .store import ConsumerBatch, SessionStore, StoredRecord

AUDIT_SCHEMA_VERSION = "audit.v1"
_AUDIT_FIELDS = frozenset(
    {
        "schema_version",
        "tenant_id",
        "session_id",
        "seq",
        "record_digest",
        "chain_digest",
        "record_kind",
        "turn_id",
        "operation_id",
        "attempt",
        "policy",
        "identity",
    }
)


class AuditSink(Protocol):
    """A sink confirms one envelope by returning true from ``send``.

    Returning false or raising leaves the consumer cursor unchanged, so the
    next delivery retries the complete batch. Implementations may retain the
    legacy ``deliver`` spelling.
    """

    def send(self, envelope: Mapping[str, Any]) -> bool: ...


def _deliver_to_sink(sink: AuditSink, envelope: Mapping[str, Any]) -> bool:
    send = getattr(sink, "send", None) or getattr(sink, "deliver", None)
    if not callable(send):
        raise TypeError("audit sink must provide send(envelope) or deliver(envelope)")
    return bool(send(envelope))


def _skeleton_value(record: StoredRecord) -> dict[str, Any]:
    value = record.record._payload
    policy = value.get("policy_decision")
    if policy is None:
        policy_digest = value.get("policy_digest")
        policy_fields = {key: value[key] for key in ("policy_digest", "rule_id", "effect") if key in value}
        if isinstance(policy_digest, str) and policy_digest:
            policy = policy_fields
    identity = value.get("execution_identity")
    if identity is None:
        identity = value.get("principal")
    if identity is None:
        incoming = value.get("input")
        if isinstance(incoming, Mapping):
            identity = incoming.get("actor")
    return {
        "record_kind": record.record.kind,
        "turn_id": record.record.turn_id,
        "operation_id": record.record.operation_id,
        "attempt": record.record.attempt,
        "policy": policy,
        "identity": identity,
    }


def make_audit_envelope(
    tenant_id: str,
    stored: StoredRecord,
    chain_digest: str,
) -> dict[str, Any]:
    """Build the stable, content-free envelope for one stored record."""

    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("tenant_id must be non-empty text")
    if type(stored.seq) is not int or stored.seq <= 0:
        raise ValueError("record sequence must be positive")
    validate_sha256(stored.record.digest, "record_digest")
    validate_sha256(chain_digest, "chain_digest")
    return {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "tenant_id": tenant_id,
        "session_id": stored.record.session_id,
        "seq": stored.seq,
        "record_digest": stored.record.digest,
        "chain_digest": chain_digest,
        **_skeleton_value(stored),
    }


def encode_audit_envelope(envelope: Mapping[str, Any]) -> bytes:
    """Encode an envelope in the canonical JSON form used by all sinks."""

    if not isinstance(envelope, Mapping):
        raise TypeError("audit envelope must be a mapping")
    value = dict(envelope)
    if set(value) != _AUDIT_FIELDS:
        raise ValueError("audit envelope fields do not match audit.v1")
    if value.get("schema_version") != AUDIT_SCHEMA_VERSION:
        raise ValueError("unsupported audit envelope schema")
    for key in ("tenant_id", "session_id", "record_kind"):
        if not isinstance(value.get(key), str) or not value[key]:
            raise ValueError(f"audit envelope {key} must be non-empty text")
    if type(value.get("seq")) is not int or value["seq"] < 1:
        raise ValueError("audit envelope seq must be positive")
    record_digest = value.get("record_digest")
    chain_digest = value.get("chain_digest")
    if not isinstance(record_digest, str) or not isinstance(chain_digest, str):
        raise ValueError("audit envelope digests must be strings")
    validate_sha256(record_digest, "record_digest")
    validate_sha256(chain_digest, "chain_digest")
    policy = value.get("policy")
    if policy is not None:
        if not isinstance(policy, Mapping) or set(policy) not in (
            {"policy_digest"},
            {"policy_digest", "rule_id", "effect"},
        ):
            raise ValueError("audit envelope policy is not a closed decision")
        validate_sha256(policy.get("policy_digest"), "policy_digest")
        if set(policy) == {"policy_digest", "rule_id", "effect"} and (
            type(policy.get("rule_id")) is not str
            or not policy["rule_id"]
            or policy.get("effect") not in {"allow", "deny", "require_approval"}
        ):
            raise ValueError("audit envelope policy decision is invalid")
    return canonical_json_bytes(value, "audit envelope")


def _chain_before(store: SessionStore, session_id: str, seq: int) -> str:
    tenant_id = getattr(store, "tenant_id", None)
    if not isinstance(tenant_id, str) or not tenant_id:
        raise ValueError("audit store must expose a non-empty tenant_id")
    if seq <= 0:
        return _initial_chain_digest(tenant_id, session_id)
    anchor = getattr(store, "_chain_anchor", None)
    if callable(anchor):
        return anchor(session_id, seq)
    _, records, _ = store.read_state(session_id)
    previous = _initial_chain_digest(tenant_id, session_id)
    for stored in records:
        if stored.seq > seq:
            break
        previous = _extend_chain_digest(previous, stored.seq, stored.record.digest)
    return previous


def envelopes_for_batch(store: SessionStore, batch: ConsumerBatch) -> tuple[dict[str, Any], ...]:
    """Create envelopes and derive their chain from the verified prefix."""

    previous = _chain_before(store, batch.session_id, batch.from_seq - 1)
    envelopes: list[dict[str, Any]] = []
    for stored in batch.records:
        if stored.seq <= 0 or stored.seq != (batch.from_seq if not envelopes else envelopes[-1]["seq"] + 1):
            raise ValueError("audit batch sequence is not contiguous")
        chain = _extend_chain_digest(previous, stored.seq, stored.record.digest)
        tenant_id = getattr(store, "tenant_id", None)
        if not isinstance(tenant_id, str) or not tenant_id:
            raise ValueError("audit store must expose a non-empty tenant_id")
        envelope = make_audit_envelope(tenant_id, stored, chain)
        envelopes.append(envelope)
        previous = chain
    return tuple(envelopes)


def verify_audit_chain(
    envelopes: Iterable[Mapping[str, Any]],
    *,
    previous_chain_digest: str | None = None,
) -> bool:
    """Independently verify envelope ordering and the S1 chain.

    A complete export starts at sequence one.  A page beginning later must
    provide the trusted chain digest immediately preceding that page.
    """

    rows = tuple(envelopes)
    if not rows:
        return True
    first = rows[0]
    tenant_id = first.get("tenant_id")
    session_id = first.get("session_id")
    first_seq = first.get("seq")
    if not isinstance(tenant_id, str) or not isinstance(session_id, str) or type(first_seq) is not int or first_seq <= 0:
        raise ValueError("invalid audit envelope identity")
    if previous_chain_digest is None:
        if first_seq != 1:
            raise ValueError("a partial audit chain requires previous_chain_digest")
        previous = _initial_chain_digest(tenant_id, session_id)
    else:
        validate_sha256(previous_chain_digest, "previous_chain_digest")
        previous = previous_chain_digest
    expected_seq = first_seq
    for envelope in rows:
        if set(envelope) != _AUDIT_FIELDS:
            raise ValueError("audit envelope fields do not match audit.v1")
        if envelope.get("schema_version") != AUDIT_SCHEMA_VERSION:
            raise ValueError("unsupported audit envelope schema")
        if envelope.get("tenant_id") != tenant_id or envelope.get("session_id") != session_id:
            raise ValueError("audit chain identity changed")
        if envelope.get("seq") != expected_seq:
            raise ValueError("audit chain sequence gap")
        record_digest = envelope.get("record_digest")
        chain_digest = envelope.get("chain_digest")
        if not isinstance(record_digest, str) or not isinstance(chain_digest, str):
            raise ValueError("audit envelope digests must be strings")
        validate_sha256(record_digest, "record_digest")
        validate_sha256(chain_digest, "chain_digest")
        expected = _extend_chain_digest(previous, expected_seq, record_digest)
        if chain_digest != expected:
            raise ValueError(f"audit chain digest mismatch at seq {expected_seq}")
        previous = chain_digest
        expected_seq += 1
    return True


class JsonlAuditSink:
    """Durable JSONL sink with fsync and ``(session_id, seq)`` deduplication."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: dict[tuple[str, int], bytes] = {}
        if self.path.exists():
            with self.path.open("rb") as stream:
                for line in stream:
                    if not line.strip():
                        raise ValueError("audit JSONL contains a blank line")
                    if not line.endswith(b"\n"):
                        raise ValueError("audit JSONL contains a partial final line")
                    raw = line[:-1]
                    try:
                        value = json.loads(raw)
                    except (TypeError, ValueError) as exc:
                        raise ValueError("audit JSONL contains malformed JSON") from exc
                    if (
                        not isinstance(value, dict)
                        or not isinstance(value.get("session_id"), str)
                        or type(value.get("seq")) is not int
                    ):
                        raise ValueError("audit JSONL contains an invalid envelope")
                    key = (value["session_id"], value["seq"])
                    encoded = encode_audit_envelope(value)
                    if encoded != raw:
                        raise ValueError("audit JSONL contains non-canonical JSON")
                    previous = self._seen.get(key)
                    if previous is not None and previous != encoded:
                        raise ValueError("audit JSONL contains conflicting duplicate")
                    self._seen[key] = encoded
        self._file = self.path.open("ab")

    def deliver(self, envelope: Mapping[str, Any]) -> bool:
        key = (envelope["session_id"], envelope["seq"])
        body = encode_audit_envelope(envelope)
        previous = self._seen.get(key)
        if previous is not None:
            if previous != body:
                raise ValueError("audit sink received conflicting duplicate")
            return True
        self._file.write(body + b"\n")
        self._file.flush()
        os.fsync(self._file.fileno())
        self._seen[key] = body
        return True

    send = deliver

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> JsonlAuditSink:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class HttpAuditSink:
    """POST canonical envelopes and confirm delivery only for HTTP 2xx."""

    def __init__(self, url: str, *, timeout: float = 10.0, headers: Mapping[str, str] | None = None) -> None:
        self.url = url
        self.timeout = timeout
        supplied = {
            key: value for key, value in (headers or {}).items() if key.lower() not in {"content-type", "idempotency-key"}
        }
        self.headers = {**supplied, "Content-Type": "application/json"}

    def deliver(self, envelope: Mapping[str, Any]) -> bool:
        headers = dict(self.headers)
        headers["Idempotency-Key"] = f"audit/{envelope['session_id']}/{envelope['seq']}"
        request = Request(self.url, data=encode_audit_envelope(envelope), headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return 200 <= response.status < 300
        except (HTTPError, URLError, TimeoutError, OSError):
            return False

    send = deliver


def deliver_audit(
    store: SessionStore,
    session_id: str,
    sink: AuditSink,
    *,
    consumer: str = "audit",
    limit: int = 256,
) -> int:
    """Deliver and acknowledge audit batches with at-least-once semantics."""

    delivered = 0
    while True:
        with store.atomic() as tx:
            batch = tx.consumer_batch(session_id, consumer, limit=limit)
            if batch is None:
                return delivered
            envelopes = envelopes_for_batch(store, batch)
        for envelope in envelopes:
            if not _deliver_to_sink(sink, envelope):
                return delivered
        with store.atomic() as tx:
            while True:
                # Ask for one commit at a time.  The original batch may span
                # several commits, while another worker may already have
                # acknowledged its first commit.  Never ack a commit beyond
                # the records this invocation sent to the sink.
                current = tx.consumer_batch(session_id, consumer, limit=1)
                if current is None or current.from_seq > batch.through_seq:
                    break
                if current.from_seq < batch.from_seq or current.through_seq > batch.through_seq:
                    raise RuntimeError("audit cursor moved outside the delivered range")
                tx.ack(current)
                if current.through_seq == batch.through_seq:
                    break
        delivered += len(batch.records)
