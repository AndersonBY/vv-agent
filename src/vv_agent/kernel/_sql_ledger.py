"""SQL store ledger verification, commit/checkpoint proofs, and prefix folding."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from typing import Any

from vv_agent.kernel._canonical_json import _stdlib_compatible, canonical_json_bytes
from vv_agent.kernel._content import SessionHead, TombstoneState
from vv_agent.kernel._record_codec import RecordError, validate
from vv_agent.kernel._record_schema import ADMISSION_PROOF
from vv_agent.kernel._records import InboxItem, Record, _MessageCache, _validate_admission_proof
from vv_agent.kernel._state import ExecutionState
from vv_agent.kernel._store import Conflict, Lease, StoredInput, StoredRecord

from . import _sql_codecs
from ._sql_base import _SQLStoreBase
from ._sql_codecs import (
    _CACHEABLE_CHECKPOINT_PROOF,
    _CACHEABLE_PROOF_BYTES,
    _COMMIT_PARSE_CACHE_LIMIT,
    _CONFIGURED_VERIFIER,
    _INPUT_ITEM_PARSE_CACHE_LIMIT,
    InputAdmissionProofError,
    LedgerIntegrityError,
    _CommitPayload,
    _copy_input_item,
    _digest_bytes,
    _extend_chain_digest,
    _identity,
    _initial_chain_digest,
    _input_admission_message,
    _natural,
    _Prefix,
    _require_expected_head,
    _verify_inbox_identity,
)


class _SQLStoreLedger(_SQLStoreBase):
    """Ledger integrity verification, commit/checkpoint proofs, and prefix folding."""

    def _bind_checkpoint_signer(self) -> Any | None:
        configured, allow_unsigned, signer = self._input_admission_policy()
        if not configured or allow_unsigned:
            return None
        if signer is None:
            raise LedgerIntegrityError("ledger signer is unavailable")
        bound = signer.bind_key()
        key_id = getattr(bound, "key_id", None)
        if not isinstance(key_id, str) or not key_id or not callable(getattr(bound, "sign", None)):
            raise LedgerIntegrityError("ledger signer returned an invalid key binding")
        return bound

    def _verify_checkpoints(
        self,
        session_id: str,
        chains: tuple[str, ...],
        rows: list[tuple[Any, ...]],
        *,
        verifier: Any = _CONFIGURED_VERIFIER,
        signed: bool | None = None,
    ) -> None:
        signed, verifier = self._resolve_ledger_verifier(verifier, signed)
        if signed and verifier is None:
            raise LedgerIntegrityError("ledger verifier is unavailable for checkpoint verification")
        if not signed:
            if rows:
                raise LedgerIntegrityError(f"ledger verifier is required to verify stored checkpoint at seq {rows[0][0]}")
            return
        assert verifier is not None
        # Tenant views share the connection's root cache, including views created before the first signed read.
        root = self._root_store or self
        preimages = root._checkpoint_preimages
        tenant_id = self.tenant_id
        cacheable_scope = type(tenant_id) is str and type(session_id) is str
        for expected_seq in range(1, len(chains) + 1):
            if expected_seq > len(rows):
                raise LedgerIntegrityError(f"ledger checkpoint is missing at seq {expected_seq}")
            row = rows[expected_seq - 1]
            seq, stored_chain, key_id, signature, signed_ms = row
            if seq != expected_seq:
                raise LedgerIntegrityError(f"ledger checkpoint sequence gap or reorder at seq {expected_seq}")
            if stored_chain != chains[seq - 1]:
                raise LedgerIntegrityError(f"ledger checkpoint does not match the record chain at seq {seq}")
            if not isinstance(key_id, str) or not key_id or not isinstance(signature, bytes):
                raise LedgerIntegrityError(f"ledger checkpoint has invalid signing material at seq {seq}")
            try:
                _natural(signed_ms, "checkpoint signed_ms")
            except ValueError as exc:
                raise LedgerIntegrityError(f"ledger checkpoint has invalid signed_ms at seq {seq}") from exc
            fields = (tenant_id, session_id, seq, stored_chain, key_id, signed_ms)
            cacheable = (
                cacheable_scope
                and type(seq) is int
                and seq <= _sql_codecs._CHECKPOINT_PREIMAGE_CACHE_LIMIT
                and type(stored_chain) is str
                and type(key_id) is str
            )
            cached_message = preimages.get(fields) if cacheable and preimages is not None else None
            message = cached_message if cached_message is not None else _sql_codecs._checkpoint_message(*fields)
            if not verifier.verify(key_id, message, bytes(signature)):
                raise LedgerIntegrityError(f"ledger checkpoint signature is invalid at seq {seq}")
            # Only memoize canonical metadata. The current verifier decides trust on every read.
            if (
                cached_message is None
                and cacheable
                and len(message) <= _CACHEABLE_PROOF_BYTES
                and _CACHEABLE_CHECKPOINT_PROOF.fullmatch(message)
            ):
                with self._connection_lock:
                    preimages = root._checkpoint_preimages
                    if preimages is None:
                        preimages = root._checkpoint_preimages = {}
                    if len(preimages) >= _sql_codecs._CHECKPOINT_PREIMAGE_CACHE_LIMIT and fields not in preimages:
                        preimages.clear()
                    preimages[fields] = message
        if len(rows) > len(chains):
            raise LedgerIntegrityError(f"ledger checkpoint outlives the record chain at seq {len(chains) + 1}")

    def _commit_payload(self, session_id: str, body: bytes, sequence_body: bytes) -> _CommitPayload:
        """Validate immutable commit bytes once while SQL metadata is checked on every pass."""

        if not isinstance(sequence_body, bytes):
            raise LedgerIntegrityError("commit metadata is not canonical JCS")
        key = (self.tenant_id, session_id, body, sequence_body)
        cache = getattr(self, "_commit_parse_cache", None)
        if cache is None:
            cache = {}
            self._commit_parse_cache = cache
        cached = cache.get(key)
        if cached is not None:
            return cached
        try:
            manifest = json.loads(body)
            sequences = json.loads(sequence_body)
            canonical = canonical_json_bytes(manifest, "commit body")
            canonical_sequences = canonical_json_bytes(sequences, "commit record_sequences")
        except (TypeError, ValueError) as exc:
            raise LedgerIntegrityError("commit metadata is not canonical JCS") from exc
        if canonical != body or canonical_sequences != sequence_body:
            raise LedgerIntegrityError("commit metadata is not canonical JCS")
        expected_fields = {"head_seq", "head_chain_digest", "records", "consume_input_ids", "consumers"}
        if not isinstance(manifest, dict) or set(manifest) != expected_fields:
            raise LedgerIntegrityError("commit body has an invalid shape")
        head_seq = manifest["head_seq"]
        if type(head_seq) is not int or head_seq < 0:
            raise LedgerIntegrityError("commit head_seq is invalid")

        records = manifest["records"]
        if not isinstance(records, list):
            raise LedgerIntegrityError("commit records are invalid")
        manifest_records: list[tuple[str, str]] = []
        for item in records:
            if not isinstance(item, dict) or set(item) != {"record_id", "digest"}:
                raise LedgerIntegrityError("commit record reference is invalid")
            record_id, record_digest = item["record_id"], item["digest"]
            _identity(record_id)
            _digest_bytes(record_digest, "commit record digest")
            manifest_records.append((record_id, record_digest))
        if len({record_id for record_id, _ in manifest_records}) != len(manifest_records):
            raise LedgerIntegrityError("commit repeats a record identity")

        if not isinstance(sequences, list) or len(sequences) != len(manifest_records):
            raise LedgerIntegrityError("commit record sequences do not match its body")
        ordered_sequences: list[tuple[str, int]] = []
        for item in sequences:
            if not isinstance(item, list) or len(item) != 2 or not isinstance(item[0], str):
                raise LedgerIntegrityError("commit record sequence is invalid")
            if type(item[1]) is not int or item[1] <= 0:
                raise LedgerIntegrityError("commit record sequence is invalid")
            ordered_sequences.append((item[0], item[1]))
        if tuple(record_id for record_id, _ in ordered_sequences) != tuple(record_id for record_id, _ in manifest_records):
            raise LedgerIntegrityError("commit record order does not match its body")

        consume_ids = manifest["consume_input_ids"]
        consumers = manifest["consumers"]
        if not isinstance(consume_ids, list) or not all(isinstance(input_id, str) and input_id for input_id in consume_ids):
            raise LedgerIntegrityError("commit identities are invalid")
        if len(set(consume_ids)) != len(consume_ids):
            raise LedgerIntegrityError("commit repeats a consumed input identity")
        if not isinstance(consumers, list) or not all(isinstance(consumer, str) and consumer for consumer in consumers):
            raise LedgerIntegrityError("commit identities are invalid")
        if consumers != sorted(set(consumers)):
            raise LedgerIntegrityError("commit consumers are not sorted and unique")

        parsed = _CommitPayload(
            head_seq=head_seq,
            head_chain_digest=manifest["head_chain_digest"],
            records=tuple(manifest_records),
            sequences=tuple(ordered_sequences),
            consume_input_ids=tuple(consume_ids),
            consumers=tuple(consumers),
        )
        if len(cache) >= _COMMIT_PARSE_CACHE_LIMIT:
            cache.clear()
        cache[key] = parsed
        return parsed

    def _verify_commits(
        self,
        session_id: str,
        chains: tuple[str, ...],
        inventory: list[tuple[Any, ...]],
        *,
        record_rows: list[tuple[Any, ...]],
    ) -> None:
        if len(record_rows) != len(chains):
            raise LedgerIntegrityError("ledger record count does not match the session head")
        records_by_seq = {row[0]: row for row in record_rows}
        records_by_id = {row[1]: row for row in record_rows}
        if len(records_by_seq) != len(record_rows) or len(records_by_id) != len(record_rows):
            raise LedgerIntegrityError("duplicate ledger record identity")

        consumed_by_id: dict[str, Any] = {}
        committed_consumers: set[str] = set()
        claimed: dict[int, tuple[str, str, int]] = {}
        for row_kind, identity, body, checksum, sequence_body, sequence, created_ms in inventory:
            if row_kind == 0:
                if identity in consumed_by_id:
                    raise LedgerIntegrityError("commit consumed input identity is duplicated")
                consumed_by_id[identity] = sequence
                continue
            if row_kind == 1:
                committed_consumers.add(identity)
                continue
            commit_id, stored_head = identity, sequence
            _identity(commit_id)
            _natural(stored_head, "commit head_seq")
            _natural(created_ms, "commit created_ms")
            if not isinstance(body, bytes) or sha256(body).hexdigest() != checksum:
                raise LedgerIntegrityError("commit body digest mismatch")
            payload = self._commit_payload(session_id, body, sequence_body)
            head_seq = payload.head_seq
            if head_seq > len(chains):
                raise LedgerIntegrityError("commit head_seq is invalid")
            expected_head_chain = _initial_chain_digest(self.tenant_id, session_id) if head_seq == 0 else chains[head_seq - 1]
            if payload.head_chain_digest != expected_head_chain:
                raise LedgerIntegrityError("commit head_chain_digest does not match the original head")

            for position, ((record_id, record_digest), (sequence_id, seq)) in enumerate(
                zip(payload.records, payload.sequences, strict=True)
            ):
                if record_id != sequence_id:
                    raise LedgerIntegrityError("commit record identity does not match its sequence")
                record = records_by_id.get(record_id)
                if record is None or record[0] != seq or record[2] != record_digest:
                    raise LedgerIntegrityError("commit record does not match the ledger")
                if seq > head_seq:
                    if (record[3], record[4], record[5]) != (commit_id, checksum, position):
                        raise LedgerIntegrityError("commit record metadata does not match the ledger")
                    if seq in claimed:
                        raise LedgerIntegrityError("ledger record belongs to multiple commits")
                    claimed[seq] = (commit_id, checksum, position)
                elif (record[3], record[4]) == (commit_id, checksum):
                    raise LedgerIntegrityError("overlapping commit extends the ledger chain")

            resulting_head = max([head_seq, *(seq for _, seq in payload.sequences)])
            if stored_head != resulting_head:
                raise LedgerIntegrityError("commit head_seq column does not match its body")

            for input_id in payload.consume_input_ids:
                consumed_seq = consumed_by_id.get(input_id)
                if type(consumed_seq) is not int:
                    raise LedgerIntegrityError("commit consumed input is missing or unconsumed")
                applied = records_by_seq.get(consumed_seq)
                if applied is None or applied[3] != commit_id:
                    raise LedgerIntegrityError("commit consumed input does not match an applied record")
            for consumer in payload.consumers:
                if consumer not in committed_consumers:
                    raise LedgerIntegrityError("commit creation consumer is missing")

        if set(claimed) != set(range(1, len(chains) + 1)):
            raise LedgerIntegrityError("ledger sequence is not fully claimed by commits")

    def _read_ledger_proofs(
        self, session_id: str, through: int
    ) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]], tuple[Any, ...] | None]:
        """Read proof metadata and current head bounds in one statement."""

        scope = (self.tenant_id, session_id)
        # Commit verification needs consumption and consumer rows before their commit references.
        rows = self._rows(
            "SELECT 2 AS row_kind,commit_id AS identity,body,digest,record_sequences,head_seq AS seq,"
            "created_ms AS proof_order,created_ms,CAST(NULL AS BIGINT),CAST(NULL AS BIGINT),CAST(NULL AS BIGINT) "
            "FROM sk_commit WHERE tenant_id=%s AND session_id=%s AND head_seq<=%s "
            "UNION ALL SELECT 0,input_id,NULL,NULL,NULL,consumed_seq,NULL,NULL,NULL,NULL,NULL FROM sk_inbox "
            "WHERE tenant_id=%s AND session_id=%s AND consumed_seq IS NOT NULL AND consumed_seq<=%s "
            "UNION ALL SELECT 1,consumer,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL,NULL FROM sk_consumer "
            "WHERE tenant_id=%s AND session_id=%s "
            "UNION ALL SELECT 3,key_id,signature,chain_digest,NULL,seq,seq,signed_ms,NULL,NULL,NULL FROM sk_checkpoint "
            "WHERE tenant_id=%s AND session_id=%s AND seq<=%s "
            "UNION ALL SELECT 4,NULL,NULL,NULL,NULL,s.head_seq,NULL,NULL,"
            "(SELECT COALESCE(MAX(c.seq),0) FROM sk_checkpoint c "
            "WHERE c.tenant_id=s.tenant_id AND c.session_id=s.session_id),"
            "(SELECT COALESCE(MAX(r.seq),0) FROM sk_record r "
            "WHERE r.tenant_id=s.tenant_id AND r.session_id=s.session_id),"
            "(SELECT COALESCE(MAX(k.head_seq),0) FROM sk_commit k "
            "WHERE k.tenant_id=s.tenant_id AND k.session_id=s.session_id) "
            "FROM sk_session s WHERE s.tenant_id=%s AND s.session_id=%s ORDER BY row_kind,proof_order,identity",
            (*scope, through, *scope, through, *scope, *scope, through, *scope),
        )
        checkpoints, inventory, bounds = [], [], None
        for kind, identity, body, digest, record_sequences, seq, _, created_ms, checkpoint, record, commit in rows:
            if kind == 3:
                checkpoints.append((seq, digest, identity, body, created_ms))
            elif kind == 4:
                bounds = (seq, checkpoint, record, commit)
            else:
                inventory.append((kind, identity, body, digest, record_sequences, seq, created_ms))
        return checkpoints, inventory, bounds

    @staticmethod
    def _verify_head_bounds(bounds: tuple[Any, ...] | None) -> None:
        """Reject append-only rows that are not covered by the current session head."""

        if bounds is None:
            raise Conflict("session or cursor not found")
        head, checkpoint, record, commit = bounds
        if checkpoint > head:
            raise LedgerIntegrityError(f"ledger checkpoint outlives the session head at seq {checkpoint}")
        if record > head:
            raise LedgerIntegrityError(f"ledger record outlives the session head at seq {record}")
        if commit > head:
            raise LedgerIntegrityError(f"ledger commit outlives the session head at seq {commit}")

    def _stored_input(
        self,
        session_id: str,
        row: tuple[Any, ...],
        *,
        verifier: Any = _CONFIGURED_VERIFIER,
        signed: bool | None = None,
        enforce_reader: bool = True,
    ) -> StoredInput:
        """Validate and reconstruct one inbox row before any content hydration."""

        body, seq, received, consumed, checksum, key_id, signature, signed_ms = row
        if sha256(body).hexdigest() != checksum:
            raise InputAdmissionProofError(f"stored input digest mismatch at input_seq {seq}")
        root = self._root_store or self
        cache = getattr(root, "_input_item_parse_cache", None)
        if cache is None:
            with root._connection_lock:
                cache = getattr(root, "_input_item_parse_cache", None)
                if cache is None:
                    cache = root._input_item_parse_cache = {}
        cache_key = (self.tenant_id, session_id, checksum)
        cached = cache.get(cache_key)
        base = InboxItem.parse(body) if cached is None else cached
        if enforce_reader:
            self._require_reader_level(base.feature_level)
        if cached is None:
            if base.admission_proof is not None:
                raise InputAdmissionProofError(f"stored input body duplicates admission proof at input_seq {seq}")
            if len(cache) >= _INPUT_ITEM_PARSE_CACHE_LIMIT:
                cache.clear()
            cache[cache_key] = base
        columns = (key_id, signature, signed_ms)
        if any(value is None for value in columns) and not all(value is None for value in columns):
            raise InputAdmissionProofError(f"stored input admission proof is incomplete at input_seq {seq}")
        proof = None
        if all(value is not None for value in columns):
            proof = {
                "admission_key_id": key_id,
                "admission_signature": base64.b64encode(bytes(signature)).decode("ascii"),
                "admission_signed_ms": signed_ms,
            }
        # The clear body was already validated. Keep its cached nested values private.
        item = _copy_input_item(base)
        if proof is not None:
            validate(proof, ADMISSION_PROOF, canonical=False)
            _validate_admission_proof(proof)
            if not _stdlib_compatible(proof):
                try:
                    canonical_json_bytes(proof)
                except (TypeError, ValueError) as exc:
                    raise RecordError(str(exc)) from exc
            item = replace(item, admission_proof=proof)
        if item.actor is None or item.actor["tenant_id"] != self.tenant_id:
            raise InputAdmissionProofError(f"input actor belongs to another tenant at input_seq {seq}")

        signed, verifier = self._resolve_ledger_verifier(verifier, signed)
        if proof is not None and not signed:
            raise InputAdmissionProofError(f"ledger verifier is required for input admission proof at input_seq {seq}")
        if signed:
            if verifier is None or proof is None:
                raise InputAdmissionProofError(f"signed input admission proof is missing at input_seq {seq}")
            admission_signed_ms = proof["admission_signed_ms"]
            if type(admission_signed_ms) is not int:
                raise InputAdmissionProofError(f"admission signed_ms is invalid at input_seq {seq}")
            message = _input_admission_message(
                self.tenant_id,
                session_id,
                item.input_id,
                seq,
                received,
                checksum,
                proof["admission_key_id"],
                admission_signed_ms,
            )
            if not verifier.verify(proof["admission_key_id"], message, bytes(signature)):
                raise InputAdmissionProofError(f"signed input admission signature is invalid at input_seq {seq}")
        return StoredInput(item, seq, received, consumed)

    def _snapshot_inbox(
        self, session_id: str, *, verifier: Any = _CONFIGURED_VERIFIER, signed: bool | None = None
    ) -> tuple[StoredInput, ...]:
        """Read every inbox row under the session lock, including rows beyond a corrupt watermark."""
        rows = self._rows(
            "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,"
            "admission_signature,admission_signed_ms,input_id,kind FROM sk_inbox "
            "WHERE tenant_id=%s AND session_id=%s ORDER BY input_seq",
            (self.tenant_id, session_id),
        )
        return tuple(
            _verify_inbox_identity(row, self._stored_input(session_id, row[:8], verifier=verifier, signed=signed)) for row in rows
        )

    def _stored_inputs(self, session_id: str, inbox_seq: int) -> tuple[StoredInput, ...]:
        """Validate the complete contiguous inbox snapshot used by a ledger boundary."""

        if not hasattr(self, "_stored_input_body_cache"):
            self._stored_input_body_cache = {}
            self._stored_input_digest_cache = {}

        # The session row and inbox are updated in one transaction. Cap this
        # second statement at the watermark captured with the worker level so a
        # concurrent level-raising push cannot enter this snapshot.
        rows = self._rows(
            "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,"
            "admission_signature,admission_signed_ms,input_id,kind "
            "FROM sk_inbox WHERE tenant_id=%s AND session_id=%s AND input_seq<=%s ORDER BY input_seq",
            (self.tenant_id, session_id, inbox_seq),
        )
        for expected_seq in range(1, inbox_seq + 1):
            if expected_seq > len(rows):
                raise InputAdmissionProofError(f"stored input is missing at input_seq {expected_seq}")
            if rows[expected_seq - 1][1] != expected_seq:
                raise InputAdmissionProofError(f"stored input sequence gap or reorder at input_seq {expected_seq}")
        if len(rows) != inbox_seq:
            raise InputAdmissionProofError(f"stored input count exceeds session inbox_seq at input_seq {inbox_seq + 1}")

        cached = self._cached_prefix(session_id)
        if (
            cached is not None
            and self._ledger_integrity_mode() == "hash-only"
            and bool(self.lock_clause)
            and cached.inbox_seq <= inbox_seq
            and len(cached.stored_inputs) == cached.inbox_seq
        ):
            # Recheck immutable body/proof columns for the cached prefix, then only
            # decode rows admitted since that prefix. This keeps repeated reads and
            # pushes linear in the inbox size while retaining tamper detection.
            for row, stored in zip(rows[: cached.inbox_seq], cached.stored_inputs, strict=True):
                body, seq, received, _consumed, checksum, key_id, signature, signed_ms = row[:8]
                _verify_inbox_identity(row, stored)
                expected_body = self._stored_input_body_cache.get((self.tenant_id, session_id, seq))
                expected_digest = self._stored_input_digest_cache.get((self.tenant_id, session_id, seq))
                if (
                    seq != stored.input_seq
                    or received != stored.received_ms
                    or expected_body is None
                    or body != expected_body
                    or expected_digest is None
                    or checksum != expected_digest
                ):
                    raise InputAdmissionProofError(f"stored input changed at input_seq {seq}")
                self._require_reader_level(stored.item.feature_level)
                proof = stored.item.admission_proof
                expected = (
                    None,
                    None,
                    None,
                )
                if proof is not None:
                    expected = (
                        proof["admission_key_id"],
                        base64.b64decode(proof["admission_signature"]),
                        proof["admission_signed_ms"],
                    )
                if (key_id, signature, signed_ms) != expected:
                    raise InputAdmissionProofError(f"stored input admission proof changed at input_seq {seq}")
            retained = tuple(
                StoredInput(stored.item, stored.input_seq, stored.received_ms, row[3])
                for row, stored in zip(rows[: cached.inbox_seq], cached.stored_inputs, strict=True)
            )
            appended = tuple(
                _verify_inbox_identity(row, self._stored_input(session_id, row[:8])) for row in rows[cached.inbox_seq :]
            )
            for row in rows[cached.inbox_seq :]:
                cache_key = (self.tenant_id, session_id, row[1])
                self._stored_input_body_cache[cache_key] = row[0]
                self._stored_input_digest_cache[cache_key] = row[4]
            return retained + appended
        stored = tuple(_verify_inbox_identity(row, self._stored_input(session_id, row[:8])) for row in rows)
        for row in rows:
            cache_key = (self.tenant_id, session_id, row[1])
            self._stored_input_body_cache[cache_key] = row[0]
            self._stored_input_digest_cache[cache_key] = row[4]
        return stored

    @contextmanager
    def _bound_append(self, lease: Lease) -> Iterator[None]:
        """Keep final-write limits inside the append transaction."""
        with self._transaction():
            yield

    def _stored(self, session_id: str, row: tuple[Any, ...], messages: _MessageCache | None = None) -> StoredRecord:
        body, seq, commit, epoch, created, checksum = row
        if sha256(body).hexdigest() != checksum:
            raise Conflict("stored record digest mismatch")
        cached = self._cached_prefix(session_id)
        prior = self._cached_record_for_body(cached, seq, body)
        if prior is not None:
            # Fresh SQL metadata wraps the same validated session/sequence/body.
            return StoredRecord(prior, seq, commit, epoch, created)
        record = Record.parse(body) if messages is None else Record._parse(body, messages)
        if record.encode() != body:
            raise LedgerIntegrityError("stored record body is not canonical JCS")
        return StoredRecord(record, seq, commit, epoch, created)

    @staticmethod
    def _cached_record_for_body(cached: _Prefix | None, seq: int, body: bytes) -> Record | None:
        """Return a validated record only for its exact immutable canonical bytes."""

        if cached is None or not 0 < seq <= len(cached.records):
            return None
        record = cached.records[seq - 1].record
        return record if record.encode() == body else None

    def _verified_records(
        self,
        session_id: str,
        through: int,
        *,
        verifier: Any = _CONFIGURED_VERIFIER,
        signed: bool | None = None,
        parse_for_fold: tuple[dict[int, Record], _MessageCache] | None = None,
    ) -> tuple[list[tuple[Any, ...]], tuple[str, ...]]:
        explicitly_unsigned = signed is False
        signed, verifier = self._resolve_ledger_verifier(verifier, signed)
        if explicitly_unsigned and self._ledger_integrity_mode() == "unconfigured":
            raise LedgerIntegrityError("ledger integrity requires an explicit signed signer or allow_unsigned hash-only mode")
        previous = _initial_chain_digest(self.tenant_id, session_id)
        chains: list[str] = []
        stored_rows: list[tuple[Any, ...]] = []
        commit_record_rows: list[tuple[Any, ...]] = []
        cached = self._cached_prefix(session_id)
        cached_chain_count = len(cached.chains) if cached is not None else 0
        cursor = 0
        while cursor < through:
            rows = self._rows(
                "SELECT body,seq,commit_id,writer_epoch,created_ms,digest,chain_digest,record_id,"
                "schema_version,kind,turn_id,operation_id,attempt,commit_position,commit_digest "
                "FROM sk_record WHERE tenant_id=%s AND session_id=%s AND seq>%s AND seq<=%s "
                "ORDER BY seq LIMIT %s",
                (self.tenant_id, session_id, cursor, through, _sql_codecs._RECORD_READ_PAGE_SIZE),
            )
            if not rows:
                raise LedgerIntegrityError(f"log sequence gap at seq {cursor + 1}")
            for expected_seq, row in enumerate(rows, cursor + 1):
                (
                    body,
                    seq,
                    commit_id,
                    epoch,
                    created_ms,
                    checksum,
                    stored_chain,
                    record_id,
                    schema_version,
                    kind,
                    turn_id,
                    operation_id,
                    attempt,
                    commit_position,
                    commit_digest,
                ) = row
                if seq != expected_seq:
                    raise LedgerIntegrityError(f"log sequence gap or reorder at seq {expected_seq}; found {seq}")
                record = self._cached_record_for_body(cached, seq, body)
                if record is None:
                    actual_digest = sha256(body).hexdigest()
                    cached_chain_count = 0
                else:
                    actual_digest = record.digest
                if actual_digest != checksum:
                    raise LedgerIntegrityError(f"stored record digest mismatch at seq {seq}")
                if record is None and parse_for_fold is not None:
                    parsed_records, messages = parse_for_fold
                    try:
                        parsed = Record._parse(body, messages)
                    except RecordError:
                        # Report invalid records after checking the ledger and input proofs.
                        pass
                    else:
                        if parsed.encode() == body:
                            record = parsed
                            parsed_records[seq] = parsed
                if record is None:
                    try:
                        value = json.loads(body)
                        if canonical_json_bytes(value, "stored record body") != body:
                            raise LedgerIntegrityError(f"stored record body is not canonical JCS at seq {seq}")
                    except (TypeError, ValueError) as exc:
                        raise LedgerIntegrityError(f"stored record body is not canonical JCS at seq {seq}") from exc
                    if not isinstance(value, dict):
                        raise LedgerIntegrityError(f"stored record SQL identity does not match its body at seq {seq}")
                    body_identity = (
                        value.get("record_id"),
                        value.get("session_id"),
                        value.get("schema_version"),
                        value.get("kind"),
                        value.get("turn_id"),
                        value.get("operation_id"),
                        value.get("attempt"),
                    )
                else:
                    body_identity = (
                        record.record_id,
                        record.session_id,
                        record.schema_version,
                        record.kind,
                        record.turn_id,
                        record.operation_id,
                        record.attempt,
                    )
                if body_identity != (
                    record_id,
                    session_id,
                    schema_version,
                    kind,
                    turn_id,
                    operation_id,
                    attempt,
                ):
                    raise LedgerIntegrityError(f"stored record SQL identity does not match its body at seq {seq}")
                try:
                    _natural(epoch, "record writer_epoch")
                    _natural(created_ms, "record created_ms")
                    _natural(commit_position, "record commit_position")
                except ValueError as exc:
                    raise LedgerIntegrityError(f"stored record metadata is invalid at seq {seq}") from exc
                if cached is not None and seq <= cached_chain_count:
                    actual_chain = cached.chains[seq - 1]
                else:
                    actual_chain = _extend_chain_digest(previous, expected_seq, actual_digest)
                if stored_chain != actual_chain:
                    raise LedgerIntegrityError(f"stored record chain digest mismatch at seq {seq}")
                previous = actual_chain
                chains.append(actual_chain)
                stored_rows.append((body, seq, commit_id, epoch, created_ms, checksum))
                commit_record_rows.append((seq, record_id, checksum, commit_id, commit_digest, commit_position))
            cursor = expected_seq
        if cursor != through:
            raise LedgerIntegrityError(f"log sequence gap at seq {cursor + 1}")
        # ``through`` is the caller's logical snapshot boundary. These tables are
        # append-only and committed with the session head, so bounded queries
        # validate that exact prefix without holding a transaction across hydration.
        chain_digests = tuple(chains)
        checkpoints, inventory, bounds = self._read_ledger_proofs(session_id, through)
        self._verify_checkpoints(session_id, chain_digests, checkpoints, verifier=verifier, signed=signed)
        self._verify_commits(session_id, chain_digests, inventory, record_rows=commit_record_rows)
        self._verify_head_bounds(bounds)
        return stored_rows, chain_digests

    def _prefix(self, session_id: str, row: tuple[Any, ...], *, require_worker: bool = True) -> _Prefix:
        head, epoch = row[0], row[2]
        cached_level = row[6] if len(row) >= 10 else row[3]
        self._require_strict_reader_floor(cached_level)
        if require_worker:
            self._require_worker_accepts_row(row)
        if head == 0:
            raise LedgerIntegrityError("log sequence gap")
        read_policy_token = (self._root_store or self)._read_policy_token
        transaction_state = getattr(self, "_transaction_state", None)
        if transaction_state is not None and transaction_state.depth:
            self._read_snapshot_prefix = None
        snapshot_prefix = getattr(self, "_read_snapshot_prefix", None)
        if (
            getattr(self, "_read_snapshot_active", False)
            and snapshot_prefix is not None
            and snapshot_prefix.read_policy_token is read_policy_token
            and snapshot_prefix.tenant_id == self.tenant_id
            and snapshot_prefix.session_id == session_id
            and snapshot_prefix.head_seq == head
            and snapshot_prefix.epoch == epoch
            and snapshot_prefix.inbox_seq == row[1]
        ):
            for stored in snapshot_prefix.stored_inputs:
                self._require_reader_level(stored.item.feature_level)
            self._verify_level_cache(snapshot_prefix.records, snapshot_prefix.stored_inputs, cached_level)
            self._require_prefix_policy(snapshot_prefix)
            return snapshot_prefix
        cold_reducer = self.fold_factory() if self._cached_prefix(session_id) is None else None
        parsed_records: dict[int, Record] = {}
        stored_rows, chains = self._verified_records(
            session_id,
            head,
            parse_for_fold=(parsed_records, cold_reducer._messages) if cold_reducer is not None else None,
        )
        stored_inputs = self._stored_inputs(session_id, row[1])
        cached = self._cached_prefix(session_id)
        if cached is not None:
            valid = (
                (cached.tenant_id, cached.session_id) == (self.tenant_id, session_id)
                and len(cached.records) <= head
                and bool(cached.records)
            )
            if valid:
                valid = cached.head_digest == chains[len(cached.records) - 1]
            if not valid:
                self._fold_cache = cached = None
                self._previous_prefix = None
        cached_records = cached.records if cached is not None else ()
        refreshed_records = None
        for index, stored in enumerate(cached_records):
            _, seq, commit_id, writer_epoch, created_ms, _ = stored_rows[index]
            # The chain covers the canonical record bytes. Use current SQL metadata for its wrapper.
            if (stored.commit_id, stored.writer_epoch, stored.created_ms) != (commit_id, writer_epoch, created_ms):
                if refreshed_records is None:
                    refreshed_records = list(cached_records)
                refreshed_records[index] = StoredRecord(stored.record, seq, commit_id, writer_epoch, created_ms)
        if refreshed_records is not None:
            cached_records = tuple(refreshed_records)
        through = len(cached_records)
        if cached is not None and through == head:
            cached = _Prefix(
                self.tenant_id,
                session_id,
                epoch,
                cached.head_digest,
                cached.reducer,
                cached_records,
                stored_inputs,
                row[1],
                chains,
                read_policy_token=read_policy_token,
            )
            return self._retain_verified_prefix(cached, cached_level)
        records, bodies = [], []
        reducer = cached.reducer.fork() if cached else cold_reducer or self.fold_factory()
        head_digest = chains[-1]
        cursor = through
        while cursor < head:
            rows = stored_rows[cursor : min(head, cursor + 256)]
            for row_data in rows:
                if row_data[1] != cursor + 1:
                    raise LedgerIntegrityError("log sequence gap or reorder")
                parsed = parsed_records.get(cursor + 1) if reducer is cold_reducer else None
                stored = (
                    self._stored(session_id, row_data, reducer._messages)
                    if parsed is None
                    else StoredRecord(parsed, row_data[1], row_data[2], row_data[3], row_data[4])
                )
                stored.record._share_messages(reducer._messages)
                records.append(stored)
                bodies.append(row_data[0])
                cursor = stored.seq
        consumed = [
            stored.item for stored in stored_inputs if stored.consumed_seq is not None and through < stored.consumed_seq <= head
        ]
        reducer.extend((r.record for r in records), consumed_inputs=consumed, bodies=bodies)
        prefix = _Prefix(
            self.tenant_id,
            session_id,
            epoch,
            head_digest,
            reducer,
            cached_records + tuple(records),
            stored_inputs,
            row[1],
            chains,
            read_policy_token=read_policy_token,
        )
        return self._retain_verified_prefix(prefix, cached_level)

    def _require_prefix_policy(self, prefix: _Prefix) -> None:
        if prefix.read_policy_token is not (self._root_store or self)._read_policy_token:
            raise LedgerIntegrityError("ledger read policy changed since prefix capture")

    def _retain_verified_prefix(self, prefix: _Prefix, cached_level: int) -> _Prefix:
        self._verify_level_cache(prefix.records, prefix.stored_inputs, cached_level)
        self._require_prefix_policy(prefix)
        self._retain_prefix(prefix)
        if getattr(self, "_read_snapshot_active", False):
            self._read_snapshot_prefix = prefix
        return prefix

    def read_state(
        self,
        session_id: str,
        *,
        expected_head: SessionHead | tuple[int, str] | None = None,
    ) -> tuple[ExecutionState, tuple[StoredRecord, ...], int]:
        row = self._require_live(session_id)
        self._require_reader_row(row)
        if expected_head is not None:
            _require_expected_head(
                expected_head,
                tenant_id=self.tenant_id,
                session_id=session_id,
                head_seq=row[0],
                chain_digest=self._chain_anchor(session_id, row[0]),
            )
        prefix = self._prefix(session_id, row, require_worker=False)
        return prefix.reducer.snapshot(), prefix.records, row[1]

    def _verify_parent_operation_excludes_w3(self, session_id: str, operation_id: str | None) -> bool:
        """Check signed record identities without raising the child worker's reader level."""

        row = self._require_live(session_id)
        records, _ = self._verified_records(session_id, row[0])
        w3_turns = set()
        operation_turns = set()
        for body, *_ in records:
            record = json.loads(body)
            if record["kind"] == "turn_started" and record["feature_level"] == 3:
                w3_turns.add(record["turn_id"])
            if record["kind"] == "op_planned" and record["operation_id"] == operation_id:
                operation_turns.add(record["turn_id"])
        return not w3_turns or (len(operation_turns) == 1 and w3_turns.isdisjoint(operation_turns))

    def verify_ledger(
        self,
        session_id: str,
        *,
        expected_head: SessionHead | tuple[int, str] | None = None,
    ) -> tuple[int, str]:
        """Verify the complete stored ledger and the optional external head anchor."""

        row = self._session_row(session_id)
        forgotten = row[7] == "forgotten"
        if not forgotten:
            self._require_live_row(row)
        self._require_reader_row(row)
        head, inbox = row[:2]
        chain_digest = self._chain_anchor(session_id, head)
        self._require_input_integrity_gate()
        if forgotten:
            tombstone = self._tombstone(session_id)
            if tombstone is None or tombstone.state is not TombstoneState.COMPLETE:
                raise LedgerIntegrityError("forgotten session requires a complete tombstone")
            _, allow_unsigned, verifier = self._input_admission_policy()
            self._verify_tombstone_object(tombstone, verifier, allow_unsigned=allow_unsigned)
            if (tombstone.final_seq, tombstone.chain_digest) != (head, chain_digest):
                raise LedgerIntegrityError("completed tombstone does not match the forgotten session head")
        _require_expected_head(
            expected_head,
            tenant_id=self.tenant_id,
            session_id=session_id,
            head_seq=head,
            chain_digest=chain_digest,
        )
        _stored_rows, chains = self._verified_records(session_id, head)
        self._stored_inputs(session_id, inbox)
        if not chains or chains[-1] != chain_digest:
            raise LedgerIntegrityError(f"ledger head chain mismatch at seq {head}")
        return head, chains[-1]
