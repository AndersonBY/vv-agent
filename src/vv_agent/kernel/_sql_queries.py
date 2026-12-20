"""SQL store reads, projections, leases, deferrals, and runnable work claiming."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, cast

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ContentUnavailable, SessionHead
from vv_agent.kernel._records import Record
from vv_agent.kernel._state import ExecutionState, _child_admission_plan_id
from vv_agent.kernel._store import (
    ClaimedWork,
    Conflict,
    Lease,
    LeaseLost,
    LeasePoll,
    ProjectionConsumers,
    ReadPage,
    SequenceConflict,
    StoredInput,
    StoredRecord,
    WorkCursor,
    WorkerSupports,
    WorkItem,
    WorkKinds,
)

from ._sql_codecs import (
    _DRIVE_DUE_SQL,
    _DRIVE_RUNNABLE_SQL,
    _STRICT_WRITES_ENABLED_SQL,
    _W6B_WRITES_ENABLED_SQL,
    LedgerIntegrityError,
    SessionNotLive,
    _copy_input_item,
    _identity,
    _natural,
    _positive,
    _Prefix,
    _require_expected_head,
    _WorkerObservationProfiles,
)
from ._sql_routing import _SQLStoreRouting


class _SQLStoreQueries(_SQLStoreRouting):
    """Session read APIs, projections, lease management, and runnable work claims."""

    def list_sessions(self, *, limit: int = 100, after: str | None = None) -> tuple[str, ...]:
        """Read-only catalog, including idle sessions absent from list_runnable."""
        _positive(limit, "limit")
        if after is not None:
            _identity(after)
        return tuple(
            row[0]
            for row in self._rows(
                "SELECT session_id FROM sk_session WHERE tenant_id=%s AND deletion_state='live' "
                "AND (%s OR session_id > %s) ORDER BY session_id LIMIT %s",
                (self.tenant_id, after is None, after or "", limit),
            )
        )

    def _schedule(self, session_id: str, state: ExecutionState, *, preserve_due: bool = False) -> None:
        self._rows(
            "UPDATE sk_session SET phase=%s,next_drive_ms=CASE WHEN %s THEN next_drive_ms ELSE %s END,"
            "active_turn_id=%s,terminal_seq=%s WHERE tenant_id=%s AND session_id=%s",
            (
                state.phase,
                preserve_due,
                state.next_drive_ms,
                state.active_turn_id,
                state.terminal_seq,
                self.tenant_id,
                session_id,
            ),
        )

    def rebuild_schedule(self, session_id: str) -> ExecutionState:
        self._require_configured_ledger("schedule rebuild")
        self._require_live(session_id)
        while True:
            captured = self._head(session_id)
            self._require_worker_accepts_row(captured)
            self._fold_cache = None
            reducer = self._prefix(session_id, captured).reducer
            snapshot = reducer.snapshot()
            with self._transaction():
                row = self._lock(session_id)
                self._require_live_row(row)
                self._require_worker_accepts_row(row)
                if row[:3] != captured[:3]:
                    continue
                self._schedule(session_id, reducer.state)
                return snapshot

    def read(
        self,
        session_id: str,
        *,
        after_seq: int = 0,
        through_seq: int | None = None,
        limit: int = 1024,
        expected_head: SessionHead | tuple[int, str] | None = None,
    ) -> ReadPage:
        _positive(limit, "limit")
        _natural(after_seq, "after_seq")
        if through_seq is not None:
            _natural(through_seq, "through_seq")
        row = self._require_live(session_id)
        self._require_reader_row(row)
        # Records are immutable: cap by the captured head without locking writers.
        head, inbox = row[:2]
        if expected_head is not None:
            _require_expected_head(
                expected_head,
                tenant_id=self.tenant_id,
                session_id=session_id,
                head_seq=head,
                chain_digest=self._chain_anchor(session_id, head),
            )
        self._require_input_integrity_gate()
        boundary = min(head, through_seq) if through_seq is not None else head
        if head == 0:
            self._stored_inputs(session_id, inbox)
            return ReadPage(head, inbox, ())
        prefix = self._prefix(session_id, row, require_worker=False)
        return ReadPage(head, inbox, prefix.records[after_seq:boundary][:limit])

    def lease_status(self, session_id: str) -> tuple[int, int, int]:
        self._require_live(session_id)
        head, epoch, until, now = self._one(
            f"SELECT head_seq,lease_epoch,lease_until_ms,{self.clock_sql} FROM sk_session WHERE tenant_id=%s AND session_id=%s",
            (self.tenant_id, session_id),
        )
        return head, epoch, max(0, (until or now) - now)

    def read_input(self, session_id: str, input_id: str) -> StoredInput | None:
        row = self._require_live(session_id)
        self._require_reader_row(row)
        self._require_input_integrity_gate()
        self._stored_inputs(session_id, row[1])
        rows = self._rows(
            "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,admission_signature,admission_signed_ms "
            "FROM sk_inbox "
            "WHERE tenant_id=%s AND session_id=%s AND input_id=%s AND input_seq<=%s",
            (self.tenant_id, session_id, input_id, row[1]),
        )
        if not rows:
            return None
        return self._stored_input(session_id, rows[0])

    def control_records(self, session_id: str, *, through_seq: int) -> tuple[StoredRecord, ...]:
        """Read consumed control facts for catalog filtering without folding turns."""
        _natural(through_seq, "through_seq")
        row = self._require_live(session_id)
        self._require_reader_row(row)
        head, inbox = row[:2]
        if through_seq > head:
            raise SequenceConflict("control records cannot read beyond the captured head")
        if through_seq == 0:
            return ()
        # ``through_seq`` may cut through a multi-record commit. Verify the
        # complete captured-head prefix, then select only indexed rows at or
        # before the caller's logical boundary.
        verified, _chains = self._verified_records(session_id, head)
        self._require_input_integrity_gate()
        self._stored_inputs(session_id, inbox)
        verified_by_seq = {stored_row[1]: stored_row for stored_row in verified}
        rows = self._rows(
            "SELECT r.body,r.seq,r.commit_id,r.writer_epoch,r.created_ms,r.digest "
            "FROM sk_inbox i JOIN sk_record r ON r.tenant_id=i.tenant_id "
            "AND r.session_id=i.session_id AND r.seq=i.consumed_seq "
            "WHERE i.tenant_id=%s AND i.session_id=%s AND i.kind='control' "
            "AND r.seq<=%s ORDER BY r.seq",
            (self.tenant_id, session_id, through_seq),
        )
        return tuple(self._stored(session_id, verified_by_seq[row[1]]) for row in rows)

    def projection_prefix(self, session_id: str) -> _Prefix:
        """Capture one verified session prefix for caller-owned projection delivery."""

        row = self._require_live(session_id)
        self._require_reader_row(row)
        self._require_input_integrity_gate()
        prefix = self._prefix(session_id, row, require_worker=False)
        reducer = prefix.reducer.fork()
        reducer.state = prefix.reducer.snapshot()
        reducer.consumed = {key: _copy_input_item(item) for key, item in prefix.reducer.consumed.items()}
        stored_inputs = tuple(replace(stored, item=_copy_input_item(stored.item)) for stored in prefix.stored_inputs)
        return replace(prefix, reducer=reducer, stored_inputs=stored_inputs)

    def _validate_projection_prefix(self, prefix: _Prefix, session_id: str, row: tuple[Any, ...]) -> None:
        if (prefix.tenant_id, prefix.session_id) != (self.tenant_id, session_id):
            raise LedgerIntegrityError("projection prefix belongs to another session")
        if prefix.head_seq != len(prefix.records) or prefix.head_seq > row[0]:
            raise LedgerIntegrityError("projection prefix does not match the captured head")
        if prefix.head_digest != self._chain_anchor(session_id, prefix.head_seq):
            raise LedgerIntegrityError("projection prefix chain no longer matches the stored head")
        self._require_prefix_policy(prefix)

    def read_projection_page(
        self,
        prefix: _Prefix,
        session_id: str,
        *,
        after_seq: int = 0,
        through_seq: int | None = None,
        limit: int = 256,
    ) -> ReadPage:
        """Return one page from a prefix verified once by this delivery."""

        _positive(limit, "limit")
        _natural(after_seq, "after_seq")
        if through_seq is not None:
            _natural(through_seq, "through_seq")
        row = self._require_live(session_id)
        self._require_reader_row(row)
        self._validate_projection_prefix(prefix, session_id, row)
        boundary = min(prefix.head_seq, through_seq) if through_seq is not None else prefix.head_seq
        return ReadPage(prefix.head_seq, prefix.inbox_seq, prefix.records[after_seq:boundary][:limit])

    def projection_context(
        self,
        session_id: str,
        records: tuple[StoredRecord, ...],
        *,
        prefix: _Prefix | None = None,
    ) -> tuple[StoredRecord, ...]:
        """Indexed dependencies for a bounded event page from one verified delivery prefix."""

        row = self._require_live(session_id)
        self._require_reader_row(row)
        if prefix is None:
            self._require_input_integrity_gate()
            prefix = self._prefix(session_id, row, require_worker=False)
        self._validate_projection_prefix(prefix, session_id, row)
        through = max((stored.seq for stored in records), default=prefix.head_seq)
        if through > prefix.head_seq:
            raise SequenceConflict("projection records cannot read beyond the captured head")
        for stored in records:
            retained = prefix.records[stored.seq - 1] if 0 < stored.seq <= prefix.head_seq else None
            if retained is None or retained.record.encode() != stored.record.encode():
                raise LedgerIntegrityError("projection input does not match the verified ledger prefix")

        indexes = prefix.projection_indexes()
        found = {stored.seq: stored for stored in records}
        seen: set[tuple[str, int]] = set()

        def operation(operation_id: str, attempt: int) -> None:
            key = (operation_id, attempt)
            if key in seen:
                return
            seen.add(key)
            for stored in indexes.operations.get(key, ()):
                if stored.seq > through:
                    continue
                found[stored.seq] = stored
                if stored.record.kind == "op_planned" and stored.record._payload["op_kind"] != "model":
                    dependencies = stored.record._payload["dependencies"]
                    if dependencies:
                        operation(dependencies[0], 1)

        for stored in records:
            record = stored.record
            if record.operation_id is not None and record.attempt is not None:
                operation(record.operation_id, record.attempt)
            elif record.kind == "input_applied":
                data = record._payload
                item = data["input"]
                operation_id = data["target_operation_id"] or item["payload"].get("operation_id")
                if operation_id:
                    operation(operation_id, item["payload"].get("attempt", 1))

        for turn_id in {record.record.turn_id for record in records if record.record.turn_id}:
            start = indexes.turn_starts.get(turn_id)
            if start is not None and start.seq <= through:
                found[start.seq] = start

        for stored in records:
            record = stored.record
            if record.kind != "turn_ended":
                continue
            turn_id = record.turn_id
            if turn_id is None:
                raise LedgerIntegrityError("turn projection dependency has no turn identity")
            dependencies = indexes.turn_dependencies.get(turn_id, ())
            for dependency in dependencies:
                if dependency.seq <= through:
                    found[dependency.seq] = dependency
            start = indexes.turn_starts.get(turn_id)
            if start is None:
                raise LedgerIntegrityError("turn projection dependency has no verified start")
            for input_id in start.record._payload["input_ids"]:
                if not input_id.startswith("compaction/"):
                    continue
                item = indexes.inputs_by_id.get(input_id)
                if item is None or item.consumed_seq is None or item.consumed_seq > through:
                    continue
                applied = prefix.records[item.consumed_seq - 1] if item.consumed_seq <= prefix.head_seq else None
                if applied is not None:
                    found[applied.seq] = applied
        return tuple(found[seq] for seq in sorted(found))

    def peek_inbox(
        self, session_id: str, *, through_input_seq: int | None = None, limit: int = 256, ready_only: bool = True
    ) -> tuple[StoredInput, ...]:
        _positive(limit, "limit")
        if through_input_seq is not None:
            _natural(through_input_seq, "through_input_seq")
        row = self._require_live(session_id)
        self._require_reader_row(row)
        self._require_input_integrity_gate()
        self._stored_inputs(session_id, row[1])
        through = row[1] if through_input_seq is None else min(through_input_seq, row[1])
        readiness = f"AND available_ms<={self.clock_sql} " if ready_only else ""
        rows = self._rows(
            "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,admission_signature,admission_signed_ms "
            "FROM sk_inbox "
            "WHERE tenant_id=%s AND session_id=%s "
            "AND consumed_seq IS NULL " + readiness + "AND input_seq<=%s ORDER BY input_seq LIMIT %s",
            (self.tenant_id, session_id, through, limit),
        )
        return tuple(self._stored_input(session_id, row) for row in rows)

    def acquire(self, session_id: str, *, owner: str, ttl_ms: int) -> Lease | None:
        self._require_configured_ledger("lease acquisition")
        _identity(owner)
        _positive(ttl_ms, "ttl_ms")
        self._require_claim_capable(direct=True)
        with self._transaction():
            row = self._lock(session_id)
            self._require_live_row(row)
            if row[6] in {5, 6} and (self.worker_level < row[6] or self._write_ceiling() < row[6]):
                return None
            if not self._worker_accepts_row(row) and not self._worker_accepts_ready_inbox(session_id):
                return None
            if not self._locked_worker_accepts_route(session_id, row):
                return None
            # Explicit-session drives may inspect idle state; runnable scans apply due-work readiness.
            now = self._now()  # Must be read after the row lock.
            if (row[4] is not None and row[4] > now) or row[5] > now:
                return None
            lease = Lease(session_id, owner, row[2] + 1, now + ttl_ms, self.tenant_id)
            self._rows(
                "UPDATE sk_session SET lease_epoch=%s,lease_owner=%s,lease_until_ms=%s WHERE tenant_id=%s AND session_id=%s",
                (lease.epoch, owner, lease.expires_at_ms, self.tenant_id, session_id),
            )
            return lease

    def renew(self, lease: Lease, *, ttl_ms: int) -> LeasePoll:
        self._require_configured_ledger("lease renewal")
        _positive(ttl_ms, "ttl_ms")
        with self._transaction():
            row = self._lock(lease.session_id)
            now = self._now()
            self._check_lease(lease.session_id, lease, row, now)
            renewed = Lease(lease.session_id, lease.owner, lease.epoch, now + ttl_ms, lease.tenant_id)
            updated = self._rows(
                "UPDATE sk_session SET lease_until_ms=%s WHERE tenant_id=%s AND session_id=%s "
                "AND lease_epoch=%s AND lease_owner=%s AND lease_until_ms=%s AND lease_until_ms>%s "
                "RETURNING session_id",
                (
                    renewed.expires_at_ms,
                    self.tenant_id,
                    lease.session_id,
                    lease.epoch,
                    lease.owner,
                    lease.expires_at_ms,
                    now,
                ),
            )
            if len(updated) != 1:
                raise LeaseLost("lease expired or fenced")
            controls = tuple(
                self._stored_input(lease.session_id, r).item
                for r in self._rows(
                    "SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,"
                    "admission_signature,admission_signed_ms "
                    "FROM sk_inbox WHERE tenant_id=%s AND session_id=%s "
                    "AND consumed_seq IS NULL AND available_ms<=%s AND kind='control' ORDER BY input_seq",
                    (self.tenant_id, lease.session_id, now),
                )
            )
            return LeasePoll(renewed, now, row[1], controls)

    def release(self, lease: Lease) -> bool:
        self._require_configured_ledger("lease release")
        with self._transaction():
            row = self._lock(lease.session_id)
            try:
                self._check_lease(lease.session_id, lease, row, self._now())
            except LeaseLost:
                return False
            self._rows(
                "UPDATE sk_session SET lease_owner=NULL,lease_until_ms=NULL WHERE tenant_id=%s AND session_id=%s",
                (self.tenant_id, lease.session_id),
            )
            return True

    def next_drive_delay_ms(self, session_id: str, *, lease: Lease | None = None) -> int | None:
        """Read the SQL schedule using database time; provider queries require the held lease."""
        with self._transaction():
            row = self._lock(session_id)
            self._require_live_row(row)
            now = self._now()
            if lease is not None:
                self._check_lease(session_id, lease, row, now)
                self._require_worker_accepts_row(row)
            if row[6] in {5, 6} and self._write_ceiling() < row[6]:
                return None
            next_drive_ms, drive_retry_at_ms = self._one(
                "SELECT next_drive_ms,drive_retry_at_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                (self.tenant_id, session_id),
            )
            future_due = [due for due in (next_drive_ms, drive_retry_at_ms) if due is not None and due > now]
            if future_due:
                return min(future_due) - now
            if next_drive_ms is not None and next_drive_ms <= now:
                return 0
            return None

    def defer_idle_drive(self, lease: Lease, *, poll_ms: int) -> bool:
        """Defer a stale idle schedule without changing execution facts or future due work."""
        return self._defer_idle_drive(lease, poll_ms=poll_ms)

    def _strict_idle_handler_mismatch(self, row: tuple[Any, ...]) -> bool:
        handler = row[8]
        return (
            self.worker_level >= 5
            and row[6] in {5, 6}
            and row[10] is None
            and handler is not None
            and handler not in self.worker_supports.handler_versions
        )

    def _defer_idle_drive(self, lease: Lease, *, poll_ms: int, lease_guard: Callable[[], Lease] | None = None) -> bool:
        self._require_configured_ledger("idle drive deferral")
        _positive(poll_ms, "poll_ms")
        sid = lease.session_id
        captured = self._require_live(sid)
        # Verify the prefix for the idle route without opening content.
        prefix = self._prefix(sid, captured, require_worker=not self._strict_idle_handler_mismatch(captured))
        state = prefix.reducer.state
        with self._transaction():
            if lease_guard is not None:
                lease = lease_guard()
            row = self._lock(sid)
            now = self._now()
            self._check_lease(sid, lease, row, now)
            same_prefix = (row[:3], row[6], row[8:11]) == (captured[:3], captured[6], captured[8:11])
            if self._strict_idle_handler_mismatch(row):
                if not same_prefix:
                    raise SequenceConflict("head or inbox watermark changed")
                routing = self._require_routing_cache(sid, row, prefix=prefix, now=now)
                requirements = routing.requirements
                handler = requirements.handler_version
                if routing.active_turn_id is None and handler and handler not in self.worker_supports.handler_versions:
                    return False
                self._require_worker_supports(
                    level=requirements.level, handler_version=handler, capabilities=requirements.capabilities
                )
            else:
                self._require_worker_accepts_row(row)
            scheduled = self._one(
                "SELECT next_drive_ms FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                (self.tenant_id, sid),
            )[0]
            if scheduled is None or scheduled > now:
                return False
            if not same_prefix:
                raise SequenceConflict("head or inbox watermark changed")
            due = [now + poll_ms, *(t for t in state.due_ms if t > now)]
            available = self._one(
                "SELECT min(available_ms) FROM sk_inbox WHERE tenant_id=%s AND session_id=%s "
                "AND consumed_seq IS NULL AND available_ms>%s",
                (self.tenant_id, sid, now),
            )[0]
            if available is not None:
                due.append(available)
            return bool(
                self._rows(
                    "UPDATE sk_session SET next_drive_ms=%s "
                    "WHERE tenant_id=%s AND session_id=%s AND next_drive_ms<=%s RETURNING session_id",
                    (min(due), self.tenant_id, sid, now),
                )
            )

    def defer_drive(self, lease: Lease, *, retry_after_ms: int) -> None:
        """Fence failure/readiness retry independently of due work and ready inbox."""
        self._defer_drive(lease, retry_after_ms=retry_after_ms)

    def _defer_drive(self, lease: Lease, *, retry_after_ms: int, expected_prefix: tuple[int, int] | None = None) -> None:
        self._require_configured_ledger("drive deferral")
        _positive(retry_after_ms, "retry_after_ms")
        with self._transaction():
            row = self._lock(lease.session_id)
            now = self._now()
            self._check_lease(lease.session_id, lease, row, now)
            self._require_worker_accepts_row(row)
            retry_at = now + retry_after_ms
            if expected_prefix is not None:
                if row[:2] != expected_prefix:
                    return
                next_due, next_input = self._one(
                    "SELECT s.next_drive_ms,(SELECT min(i.available_ms) FROM sk_inbox i "
                    "WHERE i.tenant_id=s.tenant_id AND i.session_id=s.session_id "
                    "AND i.consumed_seq IS NULL AND i.available_ms>%s) "
                    "FROM sk_session s WHERE s.tenant_id=%s AND s.session_id=%s",
                    (now, self.tenant_id, lease.session_id),
                )
                retry_at = min(due for due in (next_due, next_input, retry_at) if due is not None)
                if retry_at <= now:
                    return
            self._rows(
                "UPDATE sk_session SET drive_retry_at_ms=CASE WHEN drive_retry_at_ms>%s "
                "THEN drive_retry_at_ms ELSE %s END WHERE tenant_id=%s AND session_id=%s",
                (retry_at, retry_at, self.tenant_id, lease.session_id),
            )

    def defer_projection(self, session_id: str, consumer: str, *, retry_after_ms: int) -> None:
        """Back off one consumer without claiming or delaying execution."""
        self._require_configured_ledger("projection deferral")
        _positive(retry_after_ms, "retry_after_ms")
        with self._transaction():
            _, level, deletion_state, handler_version, required_capabilities = self._one(
                "SELECT c.last_seq,s.level,s.deletion_state,s.handler_version,s.required_capabilities "
                "FROM sk_consumer c JOIN sk_session s ON s.tenant_id=c.tenant_id AND s.session_id=c.session_id "
                f"WHERE c.tenant_id=%s AND c.session_id=%s AND c.consumer=%s{self.lock_clause}",
                (self.tenant_id, session_id, consumer),
            )
            if deletion_state != "live":
                raise SessionNotLive("session is fenced for deletion")
            self._require_reader_level(level)
            if handler_version is not None and (not isinstance(handler_version, str) or not handler_version):
                raise LedgerIntegrityError("session handler_version is invalid")
            self._session_capabilities(required_capabilities)
            until = self._now() + retry_after_ms
            self._rows(
                "UPDATE sk_consumer SET project_retry_at_ms=CASE WHEN project_retry_at_ms>%s "
                "THEN project_retry_at_ms ELSE %s END "
                "WHERE tenant_id=%s AND session_id=%s AND consumer=%s",
                (until, until, self.tenant_id, session_id, consumer),
            )

    def is_runnable(self, session_id: str) -> bool:
        _identity(session_id)
        return bool(
            self._runnable_work(
                limit=1,
                after=None,
                apply_worker_filter=True,
                work_kinds=("drive",),
                projection_consumers=(),
                session_id=session_id,
            )
        )

    def _ready_inputs_at_released_prefix(self, lease: Lease, *, head_seq: int, inbox_seq: int) -> tuple[int, ...]:
        rows = self._rows(
            f"WITH clock AS MATERIALIZED (SELECT {self.clock_sql} AS ms) "
            "SELECT i.input_seq FROM sk_session s CROSS JOIN clock t JOIN sk_inbox i "
            "ON i.tenant_id=s.tenant_id AND i.session_id=s.session_id "
            "WHERE s.tenant_id=%s AND s.session_id=%s AND s.schema_version='S1' AND s.deletion_state='live' "
            "AND s.lease_epoch=%s AND s.lease_owner IS NULL AND s.lease_until_ms IS NULL "
            "AND s.head_seq=%s AND s.inbox_seq=%s AND (s.next_drive_ms IS NULL OR s.next_drive_ms>t.ms) "
            "AND i.consumed_seq IS NULL AND i.available_ms<=t.ms ORDER BY i.input_seq",
            (self.tenant_id, lease.session_id, lease.epoch, head_seq, inbox_seq),
        )
        return tuple(seq for (seq,) in rows)

    @contextmanager
    def _local_drive_claim_scope(self, roots: tuple[str, ...]) -> Iterator[None]:
        """Scope this coordinator's drive claims to bound roots and their descendants."""
        previous = self._local_drive_roots
        self._local_drive_roots = roots
        try:
            yield
        finally:
            self._local_drive_roots = previous

    def _runnable_work(
        self,
        *,
        limit: int,
        after: WorkCursor | None,
        apply_worker_filter: bool,
        work_kinds: WorkKinds | None,
        projection_consumers: ProjectionConsumers | None,
        session_id: str | None = None,
        local_drive_roots: tuple[str, ...] | None = None,
        unsupported_by: WorkerSupports | None = None,
    ) -> tuple[WorkItem, ...]:
        _positive(limit, "limit")
        if work_kinds is not None:
            if isinstance(work_kinds, str) or any(kind not in {"drive", "project"} for kind in work_kinds):
                raise ValueError("work_kinds must contain only 'drive' and 'project'")
            if len(work_kinds) != len(set(work_kinds)):
                raise ValueError("work_kinds must not contain duplicates")
            selected_kinds = set(work_kinds)
        else:
            selected_kinds = {"drive", "project"}
        if projection_consumers is not None:
            if isinstance(projection_consumers, str):
                raise TypeError("projection_consumers must be an iterable of identifiers")
            for consumer in projection_consumers:
                _identity(consumer)
            if len(projection_consumers) != len(set(projection_consumers)):
                raise ValueError("projection_consumers must not contain duplicates")
            if projection_consumers:
                placeholders = ",".join("%s" for _ in projection_consumers)
                project_filter = f"AND c.consumer IN ({placeholders})"
                project_filter_params: tuple[Any, ...] = tuple(projection_consumers)
            else:
                project_filter = "AND 1=0"
                project_filter_params = ()
        else:
            project_filter = ""
            project_filter_params = ()
        drive_filter = "" if "drive" in selected_kinds else "AND 1=0"
        drive_roots_cte = ""
        drive_roots_params: tuple[str, ...] = ()
        if local_drive_roots and "drive" in selected_kinds:
            drive_roots_cte = f"""RECURSIVE local_drive_scope(tenant_id, session_id) AS (
                    SELECT tenant_id,session_id FROM sk_session
                    WHERE tenant_id=%s AND session_id IN ({self._worker_root_ids_sql})
                    UNION
                    SELECT child.tenant_id,child.session_id FROM sk_session child
                    JOIN local_drive_scope parent ON child.tenant_id=parent.tenant_id
                        AND child.parent_session_id=parent.session_id
                ),
            """
            drive_roots_params = (self.tenant_id, canonical_json_bytes(list(local_drive_roots)).decode("utf-8"))
            drive_filter += " AND (s.tenant_id,s.session_id) IN (SELECT tenant_id,session_id FROM local_drive_scope)"
        elif local_drive_roots == ():
            drive_filter = "AND 1=0"
        if "project" not in selected_kinds:
            project_filter = "AND 1=0"
            project_filter_params = ()
        tenant_id = self._claim_tenant_id()
        if after is not None and tenant_id is not None and after.tenant_id != tenant_id:
            raise ValueError("work cursor belongs to another tenant")
        if session_id is not None:
            _identity(session_id)
        cursor = (
            (
                after.tenant_id,
                after.session_id,
                after.kind,
                after.consumer,
            )
            if after
            else ("", "", "", "")
        )
        drive_schedule = _DRIVE_RUNNABLE_SQL
        if unsupported_by is not None:
            candidate_predicate, worker_params = self._worker_candidate_predicate(unsupported_by)
            worker_predicate = f"AND NOT ({candidate_predicate})"
            # Support can be restored while another worker still holds the lease.
            drive_schedule = _DRIVE_DUE_SQL
        elif apply_worker_filter:
            candidate_predicate, worker_params = self._worker_candidate_predicate()
            worker_predicate = f"AND {candidate_predicate}"
        else:
            worker_predicate = (
                f"AND (s.level NOT IN (5,6) "
                f"OR (s.level=5 AND {_STRICT_WRITES_ENABLED_SQL}) "
                f"OR (s.level=6 AND {_W6B_WRITES_ENABLED_SQL}))"
            )
            worker_params = ()
        reader_predicate = "AND s.level<=%s"
        reader_params = (self.reader_level,)
        drive_scope = "" if tenant_id is None else "s.tenant_id=%s AND "
        drive_session_filter = "" if session_id is None else "AND s.session_id=%s "
        project_scope = "" if tenant_id is None else "c.tenant_id=%s AND "
        scope_params: tuple[Any, ...] = () if tenant_id is None else (tenant_id,)
        select_tenant = "s.tenant_id" if tenant_id is None else "%s"
        project_tenant = "c.tenant_id" if tenant_id is None else "%s"
        drive_select_params: tuple[Any, ...] = () if tenant_id is None else (tenant_id,)
        drive_session_params: tuple[Any, ...] = () if session_id is None else (session_id,)
        project_select_params: tuple[Any, ...] = () if tenant_id is None else (tenant_id,)
        rows = self._rows(
            f"""
            WITH {drive_roots_cte}clock AS MATERIALIZED (SELECT {self.clock_sql} AS ms), driving AS (
                SELECT {select_tenant} AS tenant_id,s.session_id,'drive' AS work_kind,'' AS consumer
                FROM sk_session s CROSS JOIN clock t
                WHERE {drive_scope}(s.tenant_id,s.session_id,'drive','')>(%s,%s,%s,%s)
                  {drive_session_filter}
                  AND s.schema_version='S1' AND s.deletion_state='live'
                  {worker_predicate}
                  {drive_filter}
                  AND {drive_schedule}
                ORDER BY s.tenant_id,s.session_id LIMIT %s
            ), projecting AS (
                SELECT {project_tenant} AS tenant_id,c.session_id,'project' AS work_kind,c.consumer FROM sk_consumer c
                JOIN sk_session s ON s.tenant_id=c.tenant_id AND s.session_id=c.session_id
                CROSS JOIN clock t
                WHERE {project_scope}(c.tenant_id,c.session_id,'project',c.consumer)>(%s,%s,%s,%s)
                  AND s.schema_version='S1' AND s.deletion_state='live'
                  {reader_predicate}
                  {project_filter}
                  AND c.last_seq<s.head_seq AND c.project_retry_at_ms<=t.ms
                ORDER BY c.tenant_id,c.session_id,c.consumer LIMIT %s
            ), work AS (
                SELECT * FROM driving UNION ALL SELECT * FROM projecting
            ) SELECT tenant_id,session_id,work_kind,consumer FROM work
            ORDER BY tenant_id,session_id,work_kind,consumer LIMIT %s
            """,
            (
                *drive_roots_params,
                *drive_select_params,
                *scope_params,
                *cursor,
                *drive_session_params,
                *worker_params,
                limit,
                *project_select_params,
                *scope_params,
                *cursor,
                *reader_params,
                *project_filter_params,
                limit,
                limit,
            ),
        )
        return tuple(WorkItem(row[1], row[2], row[3], row[0]) for row in rows)

    def list_runnable(
        self,
        *,
        limit: int = 100,
        after: WorkCursor | None = None,
        work_kinds: WorkKinds | None = None,
        projection_consumers: ProjectionConsumers | None = None,
    ) -> tuple[WorkItem, ...]:
        """Return runnable work as a read-only hint; no row is claimed or locked."""

        return self._runnable_work(
            limit=limit,
            after=after,
            apply_worker_filter=False,
            work_kinds=work_kinds,
            projection_consumers=projection_consumers,
        )

    def _unmatched_runnable(self, profiles: _WorkerObservationProfiles) -> list[tuple[Any, ...]]:
        """Observe one tenant's due work against shared or session-specific profiles."""

        self._require_configured_ledger("unmatched work observation")
        groups: Iterable[tuple[str | None, tuple[WorkerSupports, ...]]]
        named_sessions: tuple[str, ...] = ()
        named_filter = ""
        if isinstance(profiles, tuple):
            groups = ((None, cast(tuple[WorkerSupports, ...], profiles)),)
        else:
            if not profiles:
                raise ValueError("named worker observation requires covered sessions")
            named_sessions = tuple(profiles)
            for sid in named_sessions:
                _identity(sid)
            groups = profiles.items()
            placeholders = ",".join("%s" for _ in named_sessions)
            named_filter = f"AND s.session_id IN ({placeholders})"

        matches = []
        params: list[Any] = []
        for sid, candidates in groups:
            predicates, parameters = zip(*(self._worker_candidate_predicate(profile) for profile in candidates), strict=True)
            accepts = " OR ".join(f"({predicate})" for predicate in predicates)
            if sid is not None:
                accepts = f"s.session_id=%s AND ({accepts})"
                params.append(sid)
            matches.append(f"({accepts})")
            params.extend(value for clause in parameters for value in clause)

        rows = self._rows(
            f"""
            WITH clock AS MATERIALIZED (SELECT {self.clock_sql} AS ms), observed AS (
                SELECT s.session_id,s.head_seq,s.inbox_seq,s.lease_epoch,s.lease_until_ms,s.next_drive_ms,s.drive_retry_at_ms,
                       s.level,s.handler_version,s.required_capabilities,s.active_turn_id,
                       (SELECT COUNT(*) FROM sk_inbox ready
                        WHERE ready.tenant_id=s.tenant_id AND ready.session_id=s.session_id
                          AND ready.consumed_seq IS NULL AND ready.available_ms<=t.ms),
                       s.parent_session_id,
                       ({_DRIVE_RUNNABLE_SQL} AND NOT ({" OR ".join(matches)})) AS unmatched
                FROM sk_session s CROSS JOIN clock t
                WHERE s.tenant_id=%s AND s.schema_version='S1' AND s.deletion_state='live' {named_filter}
            ) SELECT * FROM observed {"" if named_sessions else "WHERE unmatched"}
            """,
            (*params, self.tenant_id, *named_sessions),
        )
        if named_sessions:
            if len(rows) != len(named_sessions):
                raise Conflict("named worker observation requires live sessions in the observed tenant")
            self._require_named_observation_scope({row[0]: row[-2] for row in rows})
        return [row[:-2] for row in rows if row[-1]]

    def _require_named_observation_scope(self, parents: dict[str, str | None]) -> None:
        for sid, parent_id in parents.items():
            # The creation checkpoint is sufficient to distinguish roots even when the active route exceeds the reader level.
            (row,), _ = self._verified_records(sid, 1)
            created = self._stored(sid, row).record
            if created.kind != "session_created" or created._payload["parent_session_id"] != parent_id:
                raise LedgerIntegrityError("named worker observation does not match retained creation")
            if parent_id is None:
                continue
            root_id = self._verified_execution_root(sid, created)
            if root_id not in parents or parents[root_id] is not None:
                raise ContentUnavailable("named child observation requires its covered root")

    def _verified_execution_root(self, sid: str, created: Record, *, max_child_level: int | None = None) -> str:
        """Resolve a verified creation record through each original signed parent admission."""

        if self._ledger_integrity_mode() != "signed":
            raise ContentUnavailable("child ancestry requires a signed ledger")
        seen: set[str] = set()
        while sid not in seen:
            seen.add(sid)
            parent_id = created._payload["parent_session_id"]
            if parent_id is None:
                return sid
            parent_state, parent_records, _ = self.read_state(parent_id)
            plan_id = _child_admission_plan_id(parent_state, sid, created._payload["parent_operation_id"])
            if plan_id is None or (max_child_level is not None and created.feature_level > max_child_level):
                raise ContentUnavailable("child ancestry requires its exact signed parent admission")
            sid = parent_id
            created = parent_records[0].record
        raise ContentUnavailable("signed child ancestry contains a cycle")

    def _claim_drive(self, session_id: str, *, owner: str, ttl_ms: int) -> Lease | None:
        _identity(owner)
        _positive(ttl_ms, "ttl_ms")
        candidate_predicate, worker_params = self._worker_candidate_predicate()
        if self.worker_level >= 5 and self._write_ceiling() < 5:
            candidate_predicate = f"({candidate_predicate}) AND s.level<5"
        claim_lock_clause = self._runnable_lock_clause()
        rows = self._rows(
            f"""
            WITH clock AS MATERIALIZED (SELECT {self.clock_sql} AS ms)
            SELECT s.head_seq,s.inbox_seq,s.lease_epoch,s.lease_owner,s.lease_until_ms,s.drive_retry_at_ms,
                   s.level,s.deletion_state,s.handler_version,s.required_capabilities,s.active_turn_id,t.ms
            FROM sk_session s CROSS JOIN clock t
            WHERE s.tenant_id=%s AND s.session_id=%s
              AND s.schema_version='S1' AND s.deletion_state='live'
              AND {candidate_predicate}
              AND {_DRIVE_RUNNABLE_SQL}
            {claim_lock_clause}
            """,
            (
                self.tenant_id,
                session_id,
                *worker_params,
            ),
        )
        if len(rows) != 1:
            return None
        row = rows[0]
        if not self._locked_worker_accepts_route(session_id, row):
            return None
        previous_epoch = row[2]
        now = row[11]
        epoch = previous_epoch + 1
        expires_at_ms = now + ttl_ms
        updated = self._rows(
            "UPDATE sk_session SET lease_epoch=%s,lease_owner=%s,lease_until_ms=%s "
            "WHERE tenant_id=%s AND session_id=%s AND lease_epoch=%s RETURNING session_id",
            (epoch, owner, expires_at_ms, self.tenant_id, session_id, previous_epoch),
        )
        if len(updated) != 1:
            return None
        return Lease(session_id, owner, epoch, expires_at_ms, self.tenant_id)

    def claim_runnable(
        self,
        *,
        owner: str,
        ttl_ms: int,
        limit: int = 100,
        after: WorkCursor | None = None,
        work_kinds: WorkKinds | None = None,
        projection_consumers: ProjectionConsumers | None = None,
    ) -> tuple[ClaimedWork, ...]:
        """Atomically claim work, holding at most one drive lease."""

        self._require_configured_ledger("runnable work claim")
        _identity(owner)
        _positive(ttl_ms, "ttl_ms")
        _positive(limit, "limit")
        self._require_claim_capable()
        self._require_claim_outside_transaction()
        with self._transaction():
            claimed: list[ClaimedWork] = []
            cursor = after
            while len(claimed) < limit:
                work = self._runnable_work(
                    limit=limit - len(claimed),
                    after=cursor,
                    apply_worker_filter=True,
                    work_kinds=work_kinds,
                    projection_consumers=projection_consumers,
                    local_drive_roots=self._local_drive_roots,
                )
                if not work:
                    break
                for item in work:
                    cursor = item.cursor
                    if item.kind == "project":
                        claimed.append(ClaimedWork(item))
                        continue
                    claim_store = self._scoped(item.tenant_id) if self.claims_all_tenants else self
                    lease = claim_store._claim_drive(item.session_id, owner=owner, ttl_ms=ttl_ms)
                    if lease is not None:
                        claimed.append(ClaimedWork(item, lease))
                        # Callers may page projection work, but a drive lease
                        # must be consumed before another one is taken.
                        return tuple(claimed)
                    if len(claimed) == limit:
                        break
            return tuple(claimed)
