"""SQL session transaction implementation (create, push, append, consumer_batch, ack)."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from typing import TYPE_CHECKING, Any

from vv_agent.kernel._baseline_policy import requires_approval
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import (
    ContentRef,
    KeyUnavailable,
    SessionHead,
)
from vv_agent.kernel._content_publication import COUNTING_EVIDENCE
from vv_agent.kernel._records import InboxItem, Record, SessionSpec
from vv_agent.kernel._requirements import SessionRequirements, normalize_requirements
from vv_agent.kernel._store import (
    CommitReceipt,
    Conflict,
    ConsumerBatch,
    CreateReceipt,
    InputReceipt,
    Lease,
    SequenceConflict,
    StoredRecord,
    _supports_required_level,
)

from . import _sql_codecs
from ._sql_codecs import (
    ConsumerNotRegistered,
    InputAdmissionProofError,
    LedgerIntegrityError,
    SessionNotLive,
    UnsupportedFeatureLevel,
    _commit_manifest,
    _extend_chain_digest,
    _identity,
    _initial_chain_digest,
    _input_admission_message,
    _input_body,
    _natural,
    _positive,
    _Prefix,
    _require_expected_head,
    _RoutingCache,
    _tenant,
    _w3_record,
    stored_input_proof,
)
from ._sql_queries import _SQLStoreQueries

if TYPE_CHECKING:
    from ._content_runtime import SessionContentWriter


class SQLSessionTx:
    def __init__(self, store: _SQLStoreQueries, *, owns_commit: bool = False):
        self.store = store
        self.transaction_id = store._transaction_id()
        self.batches: dict[tuple[str, str], ConsumerBatch] = {}
        self._lease_guard: Callable[[], Lease] | None = None
        self._pending_lease_fence: tuple[str, Lease] | None = None
        self._draft_counting_links: dict[str, tuple[bytes, SessionContentWriter, ContentRef]] = {}
        self._owns_commit = owns_commit
        self._persistence_deadline: tuple[int, Callable[[], int]] | None = None
        self._before_external_call: Callable[[], None] | None = None
        self._external_budget_used = False
        self._external_budget_expired = False

    def bind_lease_guard(self, guard: Callable[[], Lease]) -> None:
        self._lease_guard = guard

    def _stage_counting_evidence(self, record: Record, writer: SessionContentWriter) -> Record:
        from ._compaction_counting import _take_captured_counting_evidence
        from ._content_runtime import INTERNAL_LABELS, ContentRuntimeUnavailable, SessionContentWriter

        self._active()
        if (
            type(writer) is not SessionContentWriter
            or writer.tx is not self
            or writer.tenant_id != self.store.tenant_id
            or writer.session_id != record.session_id
            or writer._binding._object_content is not None
        ):
            raise ContentRuntimeUnavailable("draft compaction counting requires its own SQL content transaction")
        evidence = _take_captured_counting_evidence(writer.tenant_id, record)
        ref = writer.put_json(evidence, labels=INTERNAL_LABELS)
        retained = replace(record, payload=record._payload | {COUNTING_EVIDENCE: ref.to_dict()}, feature_level=4)
        self._draft_counting_links[record.record_id] = (retained.encode(), writer, ref)
        return retained

    def _bind_persistence_deadline(
        self, deadline_ns: int, clock_ns: Callable[[], int], *, before_external_call: Callable[[], None] | None = None
    ) -> None:
        self._active()
        if self._persistence_deadline is not None:
            raise RuntimeError("session transaction persistence deadline is already bound")
        self._persistence_deadline = (deadline_ns, clock_ns)
        self._before_external_call = before_external_call

    @contextmanager
    def _external_call_budget(self, *, reserve_ns: int) -> Iterator[tuple[int, Callable[[], int]]]:
        """Supply a monotonic cutoff to a bounded transport and keep SQL commit time in reserve."""
        self._active()
        if not self._owns_commit or self._persistence_deadline is None:
            raise KeyUnavailable("external persistence requires a deadline-bound outer transaction")
        if reserve_ns <= 0:
            raise ValueError("external persistence requires a positive commit reserve")
        deadline_ns, clock_ns = self._persistence_deadline
        cutoff_ns = deadline_ns - reserve_ns
        self._external_budget_used = True
        self._check_external_budget(cutoff_ns, clock_ns)
        if self._before_external_call is not None:
            self._before_external_call()
            self._before_external_call = None
            self._check_external_budget(cutoff_ns, clock_ns)
        try:
            yield cutoff_ns, clock_ns
        except BaseException:
            if clock_ns() >= cutoff_ns:
                self._external_budget_expired = True
            raise
        self._check_external_budget(cutoff_ns, clock_ns)

    def _check_external_budget(self, deadline_ns: int, clock_ns: Callable[[], int]) -> None:
        if self._external_budget_expired or clock_ns() >= deadline_ns:
            self._external_budget_expired = True
            raise KeyUnavailable("external persistence deadline expired")

    def _sign(self, bound: Any, message: bytes) -> bytes:
        bounded_sign = getattr(bound, "_sign_with_budget", None)
        if callable(bounded_sign):
            if self._persistence_deadline is None:
                fallback = bound._fallback_persistence_deadline()
                if fallback is not None:
                    self._bind_persistence_deadline(*fallback)
            return bounded_sign(message, self._external_call_budget)
        return bound.sign(message)

    def _active(self) -> None:
        if self.store._transaction_id() != self.transaction_id:
            raise RuntimeError("SessionTx must be used within its original caller transaction")

    def _finalize_lease_fence(self) -> None:
        deadline = self._persistence_deadline if self._external_budget_used else None
        if deadline is not None:
            self._check_external_budget(*deadline)
        pending = self._pending_lease_fence
        if pending is None:
            return
        self._active()
        session_id, lease = pending
        row = self.store._lock(session_id)
        self.store._check_lease(session_id, lease, row, self.store._now())
        if deadline is not None:
            self._check_external_budget(*deadline)

    def _commit(
        self,
        session_id: str,
        commit_id: str,
        manifest_body: bytes,
        sequences: tuple[tuple[str, int], ...],
        head: int,
        now: int,
    ) -> None:
        if not isinstance(manifest_body, bytes) or not isinstance(sequences, tuple):
            raise LedgerIntegrityError("commit metadata is invalid")
        try:
            manifest = json.loads(manifest_body)
            head_seq = manifest["head_seq"]
            head_chain_digest = manifest["head_chain_digest"]
            consume_input_ids = tuple(manifest["consume_input_ids"])
            consumers = tuple(manifest["consumers"])
        except (KeyError, TypeError, ValueError) as exc:
            raise LedgerIntegrityError("commit manifest is invalid") from exc
        _natural(head, "commit resulting head")
        _natural(now, "commit created_ms")
        if head != max([head_seq, *(seq for _, seq in sequences)]):
            raise LedgerIntegrityError("commit resulting head does not match its record sequences")
        store = self.store
        scope = (store.tenant_id, session_id)
        requested_seqs = tuple(dict.fromkeys(seq for seq in (head_seq, *(seq for _, seq in sequences)) if seq != 0))
        persisted: dict[int, tuple[str, str, str, str, str]] = {}
        for start in range(0, len(requested_seqs), _sql_codecs._RECORD_READ_PAGE_SIZE):
            page = requested_seqs[start : start + _sql_codecs._RECORD_READ_PAGE_SIZE]
            placeholders = ",".join("%s" for _ in page)
            for seq, record_id, digest, chain, owner, owner_digest in store._rows(
                "SELECT seq,record_id,digest,chain_digest,commit_id,commit_digest FROM sk_record "
                f"WHERE tenant_id=%s AND session_id=%s AND seq IN ({placeholders})",
                (*scope, *page),
            ):
                persisted[seq] = (record_id, digest, chain, owner, owner_digest)
        if head_seq == 0:
            anchor = _initial_chain_digest(*scope)
        elif head_seq in persisted:
            anchor = persisted[head_seq][2]
        else:
            raise Conflict("session or cursor not found")
        if head_chain_digest != anchor:
            raise LedgerIntegrityError("commit head_chain_digest does not match the persisted head")
        record_refs: list[tuple[str, str]] = []
        for record_id, seq in sequences:
            _identity(record_id)
            _positive(seq, "commit record seq")
            stored = persisted.get(seq)
            if stored is None or stored[0] != record_id:
                raise Conflict("session or cursor not found")
            record_refs.append((record_id, stored[1]))
        stored_body = _commit_manifest(
            head_seq=head_seq,
            head_chain_digest=head_chain_digest,
            records=tuple(record_refs),
            consume_input_ids=consume_input_ids,
            consumers=consumers,
        )
        if stored_body != manifest_body:
            raise LedgerIntegrityError("commit manifest does not match persisted record digests")
        stored_digest = sha256(stored_body).hexdigest()
        for _, seq in sequences:
            if seq > head_seq and persisted[seq][3:] != (commit_id, stored_digest):
                raise LedgerIntegrityError("commit references a record outside its transaction")
        store._rows(
            "INSERT INTO sk_commit(tenant_id,session_id,commit_id,body,digest,record_sequences,head_seq,created_ms) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                self.store.tenant_id,
                session_id,
                commit_id,
                stored_body,
                stored_digest,
                canonical_json_bytes(sequences),
                head,
                now,
            ),
        )

    def _write(
        self,
        record: Record,
        *,
        seq: int,
        commit_id: str,
        commit_digest: str,
        chain_digest: str | None = None,
        position: int,
        epoch: int,
        now: int,
        body: bytes | None = None,
    ) -> None:
        body = record.encode() if body is None else body
        digest = sha256(body).hexdigest()
        expected_chain = _extend_chain_digest(self.store._chain_anchor(record.session_id, seq - 1), seq, digest)
        if chain_digest is not None and chain_digest != expected_chain:
            raise LedgerIntegrityError("record chain digest does not extend the persisted head")
        chain_digest = expected_chain
        self.store._rows(
            "INSERT INTO sk_record(tenant_id,session_id,seq,record_id,schema_version,kind,turn_id,operation_id,"
            "attempt,body,digest,chain_digest,commit_id,commit_digest,commit_position,writer_epoch,created_ms) "
            "VALUES (%s,%s,%s,%s,'S1',%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
            (
                self.store.tenant_id,
                record.session_id,
                seq,
                record.record_id,
                record.kind,
                record.turn_id,
                record.operation_id,
                record.attempt,
                body,
                digest,
                chain_digest,
                commit_id,
                commit_digest,
                position,
                epoch,
                now,
            ),
        )
        bound = self.store._bind_checkpoint_signer()
        if bound is not None:
            self._checkpoint(bound, session_id=record.session_id, seq=seq, chain_digest=chain_digest, now=now)

    def _checkpoint(self, bound: Any, *, session_id: str, seq: int, chain_digest: str, now: int) -> None:
        key_id = bound.key_id
        message = _sql_codecs._checkpoint_message(self.store.tenant_id, session_id, seq, chain_digest, key_id, now)
        signature = self._sign(bound, message)
        if not isinstance(signature, bytes) or not signature:
            raise LedgerIntegrityError("ledger signer returned an invalid signature")
        verifier = self.store._input_admission_policy()[2]
        if verifier is None or not verifier.verify(key_id, message, signature):
            raise LedgerIntegrityError(f"ledger signer key binding does not verify checkpoint at seq {seq}")
        self.store._rows(
            "INSERT INTO sk_checkpoint(tenant_id,session_id,seq,chain_digest,key_id,signature,signed_ms) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (self.store.tenant_id, session_id, seq, chain_digest, key_id, signature, now),
        )

    def lock_session(self, session_id: str) -> None:
        self._active()
        self.store._require_live_row(self.store._lock(session_id))

    def create(self, spec: SessionSpec, *, consumers: tuple[str, ...]) -> CreateReceipt:
        self._active()
        self.store._require_configured_ledger("session creation")
        for consumer in consumers:
            _identity(consumer)
        if len(consumers) != len(set(consumers)):
            raise Conflict("duplicate consumer")
        commit_id = "session/create"
        s = self.store
        principal = spec.principal
        tenant_id = principal.get("tenant_id") if isinstance(principal, dict) else None
        if not isinstance(tenant_id, str):
            raise Conflict("session principal requires a tenant_id")
        _tenant(tenant_id)
        if tenant_id != s.tenant_id:
            raise Conflict("session principal belongs to another tenant")
        with s._transaction():
            ceiling = s._write_ceiling()
            if spec.parent_session_id is not None:
                parent = s._rows(
                    f"SELECT deletion_state FROM sk_session WHERE tenant_id=%s AND session_id=%s{s.lock_clause}",
                    (tenant_id, spec.parent_session_id),
                )
                if len(parent) != 1:
                    raise Conflict("parent session not found in tenant")
                if parent[0][0] != "live":
                    raise SessionNotLive("parent session is fenced for deletion")
            now = s._now()
            inserted = s._rows(
                "INSERT INTO sk_session(tenant_id,session_id,schema_version,parent_session_id,parent_operation_id,"
                "phase,level,deletion_state,created_ms) "
                "VALUES (%s,%s,'S1',%s,%s,'idle',1,'live',%s) "
                "ON CONFLICT(tenant_id,session_id) DO NOTHING RETURNING session_id",
                (tenant_id, spec.session_id, spec.parent_session_id, spec.parent_operation_id, now),
            )
            row = s._lock(spec.session_id)
            # Serialize admission against the deletion fence before inspecting the identity.
            if row[7] != "live" or s._rows(
                "SELECT 1 FROM sk_tombstone WHERE tenant_id=%s AND session_id=%s",
                (tenant_id, spec.session_id),
            ):
                raise SessionNotLive("a deleted session identity cannot be reused")
            s._require_strict_reader_floor(row[6])
            existing = (
                s._one(
                    "SELECT body FROM sk_record WHERE tenant_id=%s AND session_id=%s AND seq=1",
                    (tenant_id, spec.session_id),
                )[0]
                if not inserted
                else None
            )
            record = spec.record(_existing=Record.parse(existing)) if existing is not None else spec.record()
            ordered_consumers = tuple(sorted(consumers))
            manifest = _commit_manifest(
                head_seq=0,
                head_chain_digest=_initial_chain_digest(tenant_id, spec.session_id),
                records=((record.record_id, record.digest),),
                consume_input_ids=(),
                consumers=ordered_consumers,
            )
            if not inserted:
                # Create replay compares the already committed bytes and needs no
                # worker execution capability for the existing history.
                s._prefix(spec.session_id, row, require_worker=False)
                old = s._one(
                    "SELECT body,created_ms FROM sk_commit WHERE tenant_id=%s AND session_id=%s AND commit_id=%s",
                    (tenant_id, spec.session_id, commit_id),
                )
                if old[0] != manifest or existing != record.encode():
                    raise Conflict("create identity has different bytes")
                return CreateReceipt(spec.session_id, 1, old[1], True)
            bootstrap = (
                normalize_requirements(record._payload["bootstrap"])
                if record.feature_level in {2, 5, 6}
                else SessionRequirements(1, None, ())
            )
            if record.feature_level in {5, 6}:
                if self.store.worker_level < record.feature_level:
                    raise UnsupportedFeatureLevel(f"strict session creation requires a level-{record.feature_level} worker")
                if bootstrap.level not in {1, 2, 3, 6}:
                    raise UnsupportedFeatureLevel("strict policy and retained counting require separate profiles")
            if s.worker_level == 4 and bootstrap.level == 3:
                raise UnsupportedFeatureLevel("draft compaction counting worker cannot create a W3 session")
            routing = _RoutingCache(
                SessionRequirements.normalized(
                    level=bootstrap.level,
                    handler_version=bootstrap.handler_version,
                    capabilities=bootstrap.capabilities,
                ),
                None,
            )
            s._admit_level(ceiling=ceiling, required=max(routing.requirements.level, record.feature_level))
            s._write_routing_cache(
                spec.session_id,
                routing,
                minimum_level=record.feature_level,
            )
            chain_digest = _extend_chain_digest(_initial_chain_digest(tenant_id, spec.session_id), 1, record.digest)
            commit_digest = sha256(manifest).hexdigest()
            state = s.fold_factory().extend((record,))
            self._write(
                record,
                seq=1,
                commit_id=commit_id,
                commit_digest=commit_digest,
                chain_digest=chain_digest,
                position=0,
                epoch=0,
                now=now,
            )
            self._commit(spec.session_id, commit_id, manifest, ((record.record_id, 1),), 1, now)
            for consumer in consumers:
                s._rows(
                    "INSERT INTO sk_consumer(tenant_id,session_id,consumer) VALUES (%s,%s,%s)",
                    (tenant_id, spec.session_id, consumer),
                )
            s._rows(
                "UPDATE sk_session SET head_seq=1 WHERE tenant_id=%s AND session_id=%s",
                (tenant_id, spec.session_id),
            )
            s._schedule(spec.session_id, state)
            return CreateReceipt(spec.session_id, 1, now)

    def push(self, session_id: str, item: InboxItem) -> InputReceipt:
        self._active()
        self.store._require_configured_ledger("input push")
        body = _input_body(item)
        s = self.store
        assert item.actor is not None
        if item.actor["tenant_id"] != s.tenant_id:
            raise Conflict("input actor belongs to another tenant")
        configured, allow_unsigned, signer = s._input_admission_policy()
        if configured and not allow_unsigned and signer is None:
            raise InputAdmissionProofError("signed input admission signer is unavailable")
        with s._transaction():
            ceiling = s._write_ceiling()
            row = s._lock(session_id)
            s._require_live_row(row)
            s._require_strict_reader_floor(row[6])
            old = s._rows(
                "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,admission_signature,admission_signed_ms "
                "FROM sk_inbox "
                "WHERE tenant_id=%s AND session_id=%s AND input_id=%s",
                (s.tenant_id, session_id, item.input_id),
            )
            if old:
                stored = s._stored_input(session_id, old[0])
                if old[0][0] != body:
                    raise Conflict("input identity has different bytes")
                if item.admission_proof is not None and item.admission_proof != stored.item.admission_proof:
                    raise InputAdmissionProofError("replayed input admission proof does not match the original")
                return InputReceipt(item.input_id, stored.input_seq, stored.received_ms, True)
            prefix_before = s._prefix(session_id, row, require_worker=False)
            input_level = s._input_level(item, parent_session_id=session_id)
            s._require_input_execution_profile(prefix_before, item, input_level)
            if s._draft_worker_rejects_w3(prefix_before):
                raise UnsupportedFeatureLevel("draft compaction counting worker cannot publish inputs to a W3 session")
            routing_before = s._require_routing_cache(session_id, row, prefix=prefix_before)
            if item.kind == "model_selection":
                s._require_model_selection_route(item, routing_before)
            if item.admission_proof is not None:
                raise InputAdmissionProofError("input admission proof is created inside the SQL transaction")
            required = s._admit_level(
                ceiling=ceiling,
                required=max(
                    input_level,
                    s._level_floor(prefix_before.records, prefix_before.stored_inputs),
                ),
                current=1,
            )
            now, seq = s._now(), row[1] + 1
            key_id = signature = signed_ms = None
            if configured and not allow_unsigned:
                assert signer is not None
                bound = signer.bind_key()
                key_id = getattr(bound, "key_id", None)
                if not isinstance(key_id, str) or not key_id:
                    raise InputAdmissionProofError("ledger signer returned an invalid key identity")
                message = _input_admission_message(
                    s.tenant_id,
                    session_id,
                    item.input_id,
                    seq,
                    now,
                    sha256(body).hexdigest(),
                    key_id,
                    now,
                )
                signature = self._sign(bound, message)
                if not isinstance(signature, bytes) or not signature:
                    raise InputAdmissionProofError("ledger signer returned an invalid signature")
                if not signer.verify(key_id, message, signature):
                    raise InputAdmissionProofError(
                        f"ledger signer key binding does not verify input admission at input_seq {seq}"
                    )
                signed_ms = now
            projected = s._inbox_requirements(item, inherited=routing_before.requirements)
            s._rows(
                "INSERT INTO sk_inbox(tenant_id,session_id,input_id,input_seq,kind,body,digest,"
                "admission_key_id,admission_signature,admission_signed_ms,available_ms,received_ms,"
                "routing_level,routing_handler_version,routing_required_capabilities) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (
                    s.tenant_id,
                    session_id,
                    item.input_id,
                    seq,
                    item.kind,
                    body,
                    sha256(body).hexdigest(),
                    key_id,
                    signature,
                    signed_ms,
                    item.available_ms,
                    now,
                    projected.level,
                    projected.handler_version,
                    canonical_json_bytes(list(projected.capabilities), "input routing required_capabilities"),
                ),
            )
            s._rows(
                "UPDATE sk_session SET inbox_seq=%s,level=%s WHERE tenant_id=%s AND session_id=%s",
                (seq, required, s.tenant_id, session_id),
            )
            routing_row = (row[0], seq, *row[2:6], required, *row[7:])
            prefix = s._prefix(session_id, routing_row, require_worker=False)
            routing = s._derive_routing_cache(prefix, now=now, minimum_level=required)
            s._write_routing_cache(session_id, routing, minimum_level=required)
            return InputReceipt(item.input_id, seq, now)

    def push_many(self, session_id: str, items: Iterable[InboxItem]) -> tuple[InputReceipt, ...]:
        """Admit a batch of inputs while holding one session-row lock.

        Batch admission is used by high-volume ingress and deterministic fixtures
        so each input does not re-parse the complete inbox under the same lock.
        The final prefix is still fully validated before the transaction commits.
        """

        self._active()
        self.store._require_configured_ledger("input push")
        values = tuple(items)
        if not values:
            return ()
        if len({item.input_id for item in values}) != len(values):
            raise Conflict("duplicate input identity in batch")
        s = self.store
        configured, allow_unsigned, signer = s._input_admission_policy()
        if configured and not allow_unsigned and signer is None:
            raise InputAdmissionProofError("signed input admission signer is unavailable")
        for item in values:
            if item.actor is None or item.actor["tenant_id"] != s.tenant_id:
                raise Conflict("input actor belongs to another tenant")
            if item.admission_proof is not None:
                raise InputAdmissionProofError("input admission proof is created inside the SQL transaction")

        with s._transaction():
            ceiling = s._write_ceiling()
            row = s._lock(session_id)
            s._require_live_row(row)
            s._require_strict_reader_floor(row[6])
            existing_rows = s._rows(
                "SELECT body,input_id,input_seq,received_ms,consumed_seq,digest,admission_key_id,"
                "admission_signature,admission_signed_ms FROM sk_inbox "
                "WHERE tenant_id=%s AND session_id=%s",
                (s.tenant_id, session_id),
            )
            existing = {stored[1]: stored for stored in existing_rows}
            prefix_before = s._prefix(session_id, row, require_worker=False)
            routing_before = None
            receipts: dict[str, InputReceipt] = {}
            new_items: list[tuple[InboxItem, bytes, int]] = []
            next_seq = row[1] + 1
            required = s._level_floor(prefix_before.records, prefix_before.stored_inputs)
            for item in values:
                body = _input_body(item)
                old = existing.get(item.input_id)
                if old is not None:
                    stored = s._stored_input(session_id, (old[0], old[2], old[3], old[4], old[5], old[6], old[7], old[8]))
                    if old[0] != body:
                        raise Conflict("input identity has different bytes")
                    receipts[item.input_id] = InputReceipt(item.input_id, stored.input_seq, stored.received_ms, True)
                    continue
                input_level = s._input_level(item, parent_session_id=session_id)
                s._require_input_execution_profile(prefix_before, item, input_level)
                if routing_before is None:
                    if s._draft_worker_rejects_w3(prefix_before):
                        raise UnsupportedFeatureLevel("draft compaction counting worker cannot publish inputs to a W3 session")
                    routing_before = s._require_routing_cache(session_id, row, prefix=prefix_before)
                if item.kind == "model_selection":
                    s._require_model_selection_route(item, routing_before)
                required = max(required, input_level)
                new_items.append((item, body, next_seq))
                next_seq += 1
            if new_items:
                assert routing_before is not None
                required = s._admit_level(ceiling=ceiling, required=required, current=1)
                now = s._now()
                for item, body, seq in new_items:
                    key_id = signature = signed_ms = None
                    if configured and not allow_unsigned:
                        assert signer is not None
                        bound = signer.bind_key()
                        key_id = getattr(bound, "key_id", None)
                        if not isinstance(key_id, str) or not key_id:
                            raise InputAdmissionProofError("ledger signer returned an invalid key identity")
                        message = _input_admission_message(
                            s.tenant_id,
                            session_id,
                            item.input_id,
                            seq,
                            now,
                            sha256(body).hexdigest(),
                            key_id,
                            now,
                        )
                        signature = self._sign(bound, message)
                        if not isinstance(signature, bytes) or not signature or not signer.verify(key_id, message, signature):
                            raise InputAdmissionProofError("ledger signer returned an invalid input signature")
                        signed_ms = now
                    projected = s._inbox_requirements(item, inherited=routing_before.requirements)
                    s._rows(
                        "INSERT INTO sk_inbox(tenant_id,session_id,input_id,input_seq,kind,body,digest,"
                        "admission_key_id,admission_signature,admission_signed_ms,available_ms,received_ms,"
                        "routing_level,routing_handler_version,routing_required_capabilities) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        (
                            s.tenant_id,
                            session_id,
                            item.input_id,
                            seq,
                            item.kind,
                            body,
                            sha256(body).hexdigest(),
                            key_id,
                            signature,
                            signed_ms,
                            item.available_ms,
                            now,
                            projected.level,
                            projected.handler_version,
                            canonical_json_bytes(list(projected.capabilities), "input routing required_capabilities"),
                        ),
                    )
                    receipts[item.input_id] = InputReceipt(item.input_id, seq, now)
                s._rows(
                    "UPDATE sk_session SET inbox_seq=%s,level=%s WHERE tenant_id=%s AND session_id=%s",
                    (next_seq - 1, required, s.tenant_id, session_id),
                )
                routing_row = (row[0], next_seq - 1, *row[2:6], required, *row[7:])
                prefix = s._prefix(session_id, routing_row, require_worker=False)
                routing = s._derive_routing_cache(prefix, now=now, minimum_level=required)
                s._write_routing_cache(session_id, routing, minimum_level=required)
            return tuple(receipts[item.input_id] for item in values)

    def append(
        self,
        session_id: str,
        *,
        lease: Lease,
        expected_seq: int,
        commit_id: str,
        records: tuple[Record, ...],
        consume_input_ids: tuple[str, ...] = (),
        expected_inbox_seq: int | None = None,
        expected_head: SessionHead | tuple[int, str] | None = None,
    ) -> CommitReceipt:
        self._active()
        self.store._require_configured_ledger("ledger append")
        _identity(commit_id)
        _natural(expected_seq, "expected_seq")
        if expected_inbox_seq is not None:
            _natural(expected_inbox_seq, "expected_inbox_seq")
        if len(set(consume_input_ids)) != len(consume_input_ids):
            raise Conflict("duplicate consume_input_ids")
        for record in records:
            if (
                record.kind == "op_completed"
                and (input_id := record._payload.get("yielded_by")) is not None
                and (
                    input_id not in consume_input_ids
                    or not any(
                        r.kind == "input_applied"
                        and r.turn_id == record.turn_id
                        and r._payload["input"]["input_id"] == input_id
                        and r._payload["input"]["kind"] == "steer"
                        and r._payload["disposition"] == "applied"
                        for r in records
                    )
                )
            ):
                raise Conflict("yield completion and steering must commit together")
        encoded = []
        for record in records:
            encoded.append(record.encode())
            if record.session_id != session_id:
                raise Conflict("record belongs to another session")
        if len({r.record_id for r in records}) != len(records):
            raise Conflict("duplicate record_id in batch")
        s = self.store
        preparation_row = s._require_live(session_id)
        s._require_strict_reader_floor(preparation_row[6])
        captured = s._head(session_id) if expected_head is not None else None
        turn_starts = tuple(record for record in records if record.kind == "turn_started")
        latest_turn = turn_starts[-1] if turn_starts else None
        counting_start = next((record for record in turn_starts if record._payload["requirements"]["level"] == 4), None)
        if expected_head is not None:
            assert captured is not None
            if s._ledger_integrity_mode() == "unconfigured":
                raise LedgerIntegrityError(
                    "expected_head appends require an explicit signed signer or allow_unsigned hash-only mode"
                )
            _require_expected_head(
                expected_head,
                tenant_id=s.tenant_id,
                session_id=session_id,
                head_seq=captured[0],
                chain_digest=s._chain_anchor(session_id, captured[0]),
            )
        prepared_prefix: _Prefix | None = None
        prepared_version: tuple[int, int] | None = None
        cached_prefix = s._cached_prefix(session_id)
        # A retained fold only needs the locked verification pass.
        if expected_seq == preparation_row[0] and (cached_prefix is None or cached_prefix.head_seq != expected_seq):
            existing_commit = s._rows(
                "SELECT 1 FROM sk_commit WHERE tenant_id=%s AND session_id=%s AND commit_id=%s",
                (s.tenant_id, session_id, commit_id),
            )
            if not existing_commit:
                prepared_prefix = s._prefix(session_id, preparation_row, require_worker=False)
                prepared_version = (preparation_row[0], preparation_row[2])
        if self._lease_guard is not None:
            lease = self._lease_guard()
        with s._bound_append(lease) if self._lease_guard is not None else s._transaction():
            ceiling = s._write_ceiling()
            row = s._lock(session_id)
            s._require_live_row(row)
            head_chain_digest = s._chain_anchor(session_id, expected_seq)
            if expected_head is not None:
                _require_expected_head(
                    expected_head,
                    tenant_id=s.tenant_id,
                    session_id=session_id,
                    head_seq=row[0],
                    chain_digest=s._chain_anchor(session_id, row[0]),
                )
            body = _commit_manifest(
                head_seq=expected_seq,
                head_chain_digest=head_chain_digest,
                records=tuple((record.record_id, record.digest) for record in records),
                consume_input_ids=tuple(consume_input_ids),
                consumers=(),
            )
            old = s._rows(
                "SELECT body,record_sequences,head_seq FROM sk_commit WHERE tenant_id=%s AND session_id=%s AND commit_id=%s",
                (s.tenant_id, session_id, commit_id),
            )
            if old:
                # Commit replay verifies the existing ledger without acquiring
                # execution capability.
                s._prefix(session_id, row, require_worker=False)
                stored = {
                    r.record_id: s._one(
                        "SELECT body,digest,seq FROM sk_record WHERE tenant_id=%s AND session_id=%s AND record_id=%s",
                        (s.tenant_id, session_id, r.record_id),
                    )
                    for r in records
                }
                stored_manifest = json.loads(old[0][0])
                stored_sequences = tuple((record_id, seq) for record_id, seq in json.loads(old[0][1]))
                body = _commit_manifest(
                    head_seq=stored_manifest["head_seq"],
                    head_chain_digest=stored_manifest["head_chain_digest"],
                    records=tuple((r.record_id, stored[r.record_id][1]) for r in records),
                    consume_input_ids=tuple(consume_input_ids),
                    consumers=tuple(stored_manifest["consumers"]),
                )
                if (
                    old[0][0] != body
                    or any(stored[r.record_id][0] != encoded[i] for i, r in enumerate(records))
                    or tuple(record_id for record_id, _ in stored_sequences) != tuple(r.record_id for r in records)
                    or old[0][2] != max([stored_manifest["head_seq"], *(seq for _, seq in stored_sequences)])
                ):
                    raise Conflict("commit identity has different bytes")
                if self._lease_guard is not None:
                    self._pending_lease_fence = (session_id, lease)
                return CommitReceipt(commit_id, stored_sequences, old[0][2], True)
            if counting_start is None:
                s._require_worker_accepts_row(row)
            if prepared_prefix is not None:
                assert prepared_version is not None
                if row[0] != prepared_version[0]:
                    raise SequenceConflict("session head changed during append preparation")
                # Revalidate the immutable ledger and admission proofs after
                # taking the session lock. Reuse the prepared reducer after
                # these bounded checks instead of repeating cold folding.
                _, chains = s._verified_records(session_id, row[0])
                stored_inputs = s._stored_inputs(session_id, row[1])
                s._verify_level_cache(prepared_prefix.records, stored_inputs, row[6])
                prefix = _Prefix(
                    tenant_id=s.tenant_id,
                    session_id=session_id,
                    epoch=row[2],
                    head_digest=chains[-1],
                    reducer=prepared_prefix.reducer,
                    records=prepared_prefix.records,
                    stored_inputs=stored_inputs,
                    inbox_seq=row[1],
                    chains=chains,
                )
            else:
                prefix = s._prefix(session_id, row, require_worker=False)
            if s._draft_worker_rejects_w3(prefix):
                raise UnsupportedFeatureLevel("draft compaction counting worker cannot execute W3 work")
            if not _supports_required_level(s.worker_level, 3) and any(_w3_record(record) for record in records):
                raise UnsupportedFeatureLevel("W3 record publication requires worker feature level 3")
            admission_now = None
            if counting_start is not None:
                if len(turn_starts) != 1:
                    raise Conflict("draft counting turn start requires its own admission boundary")
                admission_now = s._now()
                s._check_lease(session_id, lease, row, admission_now)
                if expected_seq != row[0] or (expected_inbox_seq is not None and expected_inbox_seq != row[1]):
                    raise SequenceConflict("head or inbox watermark changed")
                s._verify_locked_counting_authority(prefix, counting_start, now=admission_now)
                s._require_worker_accepts_row(row)
            reducer = prefix.reducer.fork()
            routing_before = s._require_routing_cache(session_id, row, prefix=prefix, now=admission_now)
            s._require_worker_supports(
                level=routing_before.requirements.level,
                handler_version=routing_before.requirements.handler_version,
                capabilities=routing_before.requirements.capabilities,
            )
            required = s._admit_level(
                ceiling=ceiling,
                required=max((s._record_level(record) for record in records), default=1),
                current=routing_before.requirements.level,
            )
            if latest_turn is not None:
                actual = normalize_requirements(latest_turn._payload["requirements"])
                bound = routing_before.requirements
                if actual.handler_version is None:
                    raise Conflict("turn_started handler must be explicit")
                if bound.handler_version is not None and actual.handler_version != bound.handler_version:
                    raise Conflict("turn_started handler does not match the pre-admission bound")
                route_level = routing_before.route_level or bound.level
                if actual.level < route_level:
                    raise Conflict("turn_started lowers the pre-admission requirement level")
                if not set(actual.capabilities).issubset(bound.capabilities):
                    raise Conflict("turn_started requirements exceed the pre-admission bound")
                s._require_worker_accepts_row(
                    (0, 0, 0, actual.level, actual.handler_version, canonical_json_bytes(list(actual.capabilities)))
                )
            s._check_lease(session_id, lease, row, s._now())
            if expected_seq != row[0] or (expected_inbox_seq is not None and expected_inbox_seq != row[1]):
                raise SequenceConflict("head or inbox watermark changed")
            if prefix.head_digest != head_chain_digest:
                raise LedgerIntegrityError("commit head_chain_digest does not match the original head")
            sequences: list[tuple[str, int]] = []
            new: list[tuple[int, Record, int]] = []
            head = row[0]
            for position, record in enumerate(records):
                prior = s._rows(
                    "SELECT body,seq FROM sk_record WHERE tenant_id=%s AND session_id=%s AND record_id=%s",
                    (s.tenant_id, session_id, record.record_id),
                )
                if prior:
                    if prior[0][0] != encoded[position]:
                        raise Conflict("record identity has different bytes")
                    sequences.append((record.record_id, prior[0][1]))
                else:
                    head += 1
                    sequences.append((record.record_id, head))
                    new.append((position, record, head))
            applications = {r._payload["input"]["input_id"]: (r, seq) for _, r, seq in new if r.kind == "input_applied"}
            if set(applications) != set(consume_input_ids):
                raise Conflict("new input_applied and consume_input_ids must match exactly")
            consumed = []
            now = s._now()
            for input_id in consume_input_ids:
                incoming = s._one(
                    "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,"
                    "admission_signature,admission_signed_ms,available_ms FROM sk_inbox "
                    "WHERE tenant_id=%s AND session_id=%s AND input_id=%s",
                    (s.tenant_id, session_id, input_id),
                )
                stored = s._stored_input(session_id, incoming[:8])
                applied = applications[input_id][0]
                applied_input = applied._payload["input"]
                if (
                    stored.consumed_seq is not None
                    or incoming[8] > now
                    or stored.item.to_dict() != applied_input
                    or stored_input_proof(stored) != applied._payload["input_proof"]
                ):
                    raise Conflict("input already consumed, unavailable, or different bytes")
                consumed.append(stored.item)
            counting_links: dict[int, tuple[SessionContentWriter, ContentRef]] = {}
            for position, record, seq in new:
                if record.feature_level != 4:
                    continue
                prepared = self._draft_counting_links.pop(record.record_id, None)
                if self._lease_guard is None or prepared is None or encoded[position] != prepared[0]:
                    raise Conflict("level-4 compaction requires fresh fenced counting evidence")
                counting_links[seq] = (prepared[1], prepared[2])
            state = reducer.extend((r for _, r, _ in new), consumed_inputs=consumed, bodies=(encoded[p] for p, _, _ in new))
            now = s._now()
            s._check_lease(session_id, lease, row, now)  # Validation may outlive the lease.
            if counting_start is not None:
                s._require_counting_ready_set(prefix, now=now)
            commit_digest = sha256(body).hexdigest()
            previous_chain = prefix.head_digest
            new_chains: list[str] = []
            for position, record, seq in new:
                if record.kind == "op_started":
                    if record._payload["epoch"] != lease.epoch:
                        raise Conflict("dispatch epoch does not match writer")
                    assert record.operation_id is not None and record.attempt is not None
                    op = state.operations[record.operation_id]
                    attempt = op.attempts[record.attempt]
                    if (attempt.plan._payload["not_before_ms"] or 0) > now:
                        raise Conflict("dispatch before not-before")
                    if (
                        state.strict_policy
                        and op.kind != "model"
                        and requires_approval(attempt.execution_plan._payload.get("policy_decision"))
                    ):
                        # The fold bound this answer's expiry to the wait. Recheck under the append lock.
                        assert attempt.approval_answer is not None
                        deadline = attempt.approval_answer._payload["input"]["payload"]["expires_ms"]
                        if now >= deadline:
                            raise SequenceConflict("strict tool approval expired before dispatch append")
                elif state.strict_policy and record.kind == "input_applied" and record._payload["disposition"] == "applied":
                    incoming = record._payload["input"]
                    if incoming["kind"] in {"approval_answer", "approval_vote"} and incoming["payload"]["decision"] != "timeout":
                        answer = incoming["payload"]
                        attempt = state.operations[answer["operation_id"]].attempts[answer["attempt"]]
                        if requires_approval(attempt.execution_plan._payload.get("policy_decision")):
                            proof = record._payload["input_proof"]
                            received_ms = proof["received_ms"] if proof is not None else now
                            if max(now, received_ms) >= answer["expires_ms"]:
                                raise SequenceConflict("strict tool approval expired before input application append")
                chain_digest = _extend_chain_digest(previous_chain, seq, record.digest)
                self._write(
                    record,
                    seq=seq,
                    commit_id=commit_id,
                    commit_digest=commit_digest,
                    chain_digest=chain_digest,
                    position=position,
                    epoch=lease.epoch,
                    now=now,
                    body=encoded[position],
                )
                if seq in counting_links:
                    writer, ref = counting_links[seq]
                    writer.link_record(seq, ref, COUNTING_EVIDENCE)
                previous_chain = chain_digest
                new_chains.append(chain_digest)
            for input_id, (_, seq) in applications.items():
                s._rows(
                    "UPDATE sk_inbox SET consumed_seq=%s WHERE tenant_id=%s AND session_id=%s AND input_id=%s",
                    (seq, s.tenant_id, session_id, input_id),
                )
            added = tuple(StoredRecord(record, seq, commit_id, lease.epoch, now) for _, record, seq in new)
            if new:
                added_for_routing = added
                stored_inputs = s._stored_inputs(session_id, row[1])
                routing_prefix = _Prefix(
                    s.tenant_id,
                    session_id,
                    lease.epoch,
                    previous_chain,
                    reducer,
                    prefix.records + added_for_routing,
                    stored_inputs,
                    row[1],
                    prefix.chains + tuple(new_chains),
                )
                routing = s._derive_routing_cache(routing_prefix, now=now, minimum_level=required)
                floor = s._level_floor(routing_prefix.records, stored_inputs, minimum_level=required)
                s._write_routing_cache(session_id, routing, minimum_level=max(required, floor))
            else:
                level = max(routing_before.requirements.level, s._level_floor(prefix.records, prefix.stored_inputs))
                s._rows(
                    "UPDATE sk_session SET level=%s WHERE tenant_id=%s AND session_id=%s",
                    (level, s.tenant_id, session_id),
                )
            s._rows(
                "UPDATE sk_session SET head_seq=%s WHERE tenant_id=%s AND session_id=%s",
                (head, s.tenant_id, session_id),
            )
            # Consuming unrelated input must not erase an idle provider's SQL deferral.
            s._schedule(
                session_id,
                state,
                preserve_due=state.active_turn_id == prefix.reducer.state.active_turn_id
                and state.due_ms == prefix.reducer.state.due_ms
                and all(r.kind in {"input_applied", "usage_observed"} for _, r, _ in new),
            )
            receipt = CommitReceipt(commit_id, tuple(sequences), head, records=added, inbox_seq=row[1])
            self._commit(session_id, commit_id, body, receipt.record_sequences, head, now)
            checksum = previous_chain
            retained_inputs = stored_inputs if new else s._stored_inputs(session_id, row[1])
            s._retain_prefix(
                _Prefix(
                    s.tenant_id,
                    session_id,
                    lease.epoch,
                    checksum,
                    reducer,
                    prefix.records + added,
                    retained_inputs,
                    row[1],
                    prefix.chains + tuple(new_chains),
                )
            )
            s._check_lease(session_id, lease, row, s._now())
            if self._lease_guard is not None:
                self._pending_lease_fence = (session_id, lease)
            return receipt

    def consumer_batch(self, session_id: str, consumer: str, *, limit: int = 256) -> ConsumerBatch | None:
        self._active()
        _positive(limit, "limit")
        s = self.store
        rows = s._rows(
            "SELECT c.last_seq,s.head_seq,s.inbox_seq,s.level,s.deletion_state,s.handler_version,"
            "s.required_capabilities FROM sk_consumer c "
            "JOIN sk_session s ON s.tenant_id=c.tenant_id AND s.session_id=c.session_id "
            f"WHERE c.tenant_id=%s AND c.session_id=%s AND c.consumer=%s{s.lock_clause}",
            (s.tenant_id, session_id, consumer),
        )
        if not rows:
            s._require_live(session_id, for_update=True)
            raise ConsumerNotRegistered("session or cursor not found")
        last, head, inbox, level, deletion_state, handler_version, required_capabilities = rows[0]
        if deletion_state != "live":
            raise SessionNotLive("session is fenced for deletion")
        s._require_reader_level(level)
        if handler_version is not None and (not isinstance(handler_version, str) or not handler_version):
            raise LedgerIntegrityError("session handler_version is invalid")
        s._session_capabilities(required_capabilities)
        if last > head:
            raise LedgerIntegrityError("consumer cursor is beyond the verified ledger head")
        verified, _chains = s._verified_records(session_id, head)
        s._require_input_integrity_gate()
        s._stored_inputs(session_id, inbox)
        verified_by_seq = {stored_row[1]: stored_row for stored_row in verified}
        # One statement snapshot. Include all remaining rows of the commit touching the soft limit.
        rows = s._rows(
            """
            WITH page AS MATERIALIZED (
                SELECT seq,commit_id FROM sk_record
                WHERE tenant_id=%s AND session_id=%s AND seq>%s AND seq<=%s ORDER BY seq LIMIT %s
            ), boundary AS (
                SELECT max(r.seq) AS seq FROM sk_record r
                WHERE r.tenant_id=%s AND r.session_id=%s
                AND r.seq<=%s AND r.commit_id=(SELECT commit_id FROM page ORDER BY seq DESC LIMIT 1)
            )
            SELECT body,seq,commit_id,writer_epoch,created_ms,digest FROM sk_record
            WHERE tenant_id=%s AND session_id=%s AND seq>%s
              AND seq<=(SELECT seq FROM boundary) ORDER BY seq
            """,
            (s.tenant_id, session_id, last, head, limit, s.tenant_id, session_id, head, s.tenant_id, session_id, last),
        )
        key = (session_id, consumer)
        if not rows:
            self.batches.pop(key, None)
            return None
        records = tuple(s._stored(session_id, verified_by_seq[row[1]]) for row in rows)
        batch = ConsumerBatch(session_id, consumer, last + 1, records[-1].seq, records)
        self.batches[key] = batch
        return batch

    def ack(self, batch: ConsumerBatch) -> None:
        self._active()
        self.store._require_configured_ledger("consumer acknowledgement")
        row = self.store._lock(batch.session_id)
        self.store._require_live_row(row)
        self.store._require_reader_level(row[6])
        if row[8] is not None and (not isinstance(row[8], str) or not row[8]):
            raise LedgerIntegrityError("session handler_version is invalid")
        self.store._session_capabilities(row[9])
        key = (batch.session_id, batch.consumer)
        if self.batches.get(key) is not batch:
            raise Conflict("ack requires the batch issued by this transaction")
        updated = self.store._rows(
            "UPDATE sk_consumer SET last_seq=%s "
            "WHERE tenant_id=%s AND session_id=%s AND consumer=%s "
            "AND last_seq=%s RETURNING last_seq",
            (batch.through_seq, self.store.tenant_id, *key, batch.from_seq - 1),
        )
        if not updated:
            raise Conflict("consumer cursor changed")
        del self.batches[key]
