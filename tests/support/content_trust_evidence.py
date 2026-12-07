"""Serialize scoped observations from the synthetic content-trust producer tests."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256
from vv_agent.kernel._content import ContentRef
from vv_agent.session.store import StoredRecord

PROPERTY = "vv_agent_content_trust"
SCHEMA = "vv-agent.content-trust-producer.v1"


def labelled_slot(row: StoredRecord, slot: str) -> dict[str, object]:
    value = row.record.payload[slot]
    ref = ContentRef.from_dict(value)
    return {"slot": slot, "labels": ref.labels.to_dict(), "ref_sha256": canonical_json_sha256(value)}


def record_evidence(
    record_property: Callable[[str, object], None],
    database: Path | str,
    scenario: str,
    *,
    records: Mapping[str, StoredRecord],
    observations: Mapping[str, object],
) -> None:
    created = records["session_created"].record
    assert created.kind == "session_created" and created.schema_version == "S1" and created.feature_level == 5
    evidence = {
        "schema_version": SCHEMA,
        "backend": "sqlite" if isinstance(database, Path) else "postgres",
        "scenario": scenario,
        "session_id": created.session_id,
        "ledger": {
            name: {
                "seq": row.seq,
                "kind": row.record.kind,
                "feature_level": row.record.feature_level,
                "record_sha256": row.record.digest,
                "operation_id": row.record.operation_id,
                "attempt": row.record.attempt,
                "created_ms": row.created_ms,
            }
            for name, row in records.items()
        },
        "observed": dict(observations),
    }
    record_property(PROPERTY, canonical_json_bytes(evidence).decode("utf-8"))
