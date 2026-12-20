"""SQL store routing cache derivation, capability authorization, and model-selection routes."""

from __future__ import annotations

from typing import Any

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._records import InboxItem, Record
from vv_agent.kernel._requirements import SessionRequirements, normalize_requirements
from vv_agent.kernel._state import (
    child_handles,
    queued_input_starts_turn,
    queued_turn_inputs,
)
from vv_agent.kernel._store import (
    Conflict,
    SequenceConflict,
    StoredInput,
    StoredRecord,
    _supports_required_level,
)

from ._sql_codecs import (
    LedgerIntegrityError,
    UnsupportedFeatureLevel,
    _level,
    _positive,
    _Prefix,
    _RoutingCache,
    _w3_declaration,
    _w3_record,
    stored_input_proof,
)
from ._sql_ledger import _SQLStoreLedger


class _SQLStoreRouting(_SQLStoreLedger):
    """Routing cache derivation and worker/draft capability validation."""

    @staticmethod
    def _inbox_requirements(
        item: InboxItem,
        *,
        inherited: SessionRequirements | None = None,
    ) -> SessionRequirements:
        if item.feature_level in {1, 6} or (item.feature_level == 3 and item.requirements is None):
            return inherited or SessionRequirements(item.feature_level, None, ())
        assert item.requirements is not None
        return normalize_requirements(item.requirements)

    def _bootstrap_requirements(self, prefix: _Prefix) -> SessionRequirements:
        created = prefix.records[0].record
        if created.kind != "session_created":
            raise LedgerIntegrityError("session creation record is missing")
        if created.feature_level in {2, 5, 6}:
            return normalize_requirements(created._payload["bootstrap"])
        return SessionRequirements(1, None, ())

    @staticmethod
    def _ready_pending_inputs(stored_inputs: tuple[StoredInput, ...], now: int) -> tuple[StoredInput, ...]:
        return tuple(stored for stored in stored_inputs if stored.consumed_seq is None and stored.item.available_ms <= now)

    @staticmethod
    def _selection_requirements(
        item: InboxItem,
    ) -> SessionRequirements | None:
        return None if item.payload["selection"] is None else _SQLStoreRouting._inbox_requirements(item)

    def _derive_routing_cache(
        self,
        prefix: _Prefix,
        *,
        now: int,
        minimum_level: int = 1,
    ) -> _RoutingCache:
        state = prefix.reducer.state
        pending = self._ready_pending_inputs(prefix.stored_inputs, now)
        has_model_selection = state.model_selection is not None or any(
            stored.consumed_seq is None and stored.item.kind == "model_selection" for stored in prefix.stored_inputs
        )
        format_floor = self._level_floor(
            prefix.records,
            prefix.stored_inputs,
            minimum_level=minimum_level,
        )
        bootstrap = self._bootstrap_requirements(prefix)
        if state.active_turn_id is not None:
            turn = state.turns[state.active_turn_id].start
            base = normalize_requirements(turn._payload["requirements"])
            capabilities = set(base.capabilities)
            level = base.level
            applied_selection = (
                InboxItem(**state.model_selection._payload["input"]) if state.model_selection is not None else None
            )
            applied_requirements = self._selection_requirements(applied_selection) if applied_selection is not None else None
            if applied_requirements is not None:
                level = max(level, applied_requirements.level)
                capabilities.update(applied_requirements.capabilities)
            for stored in pending:
                selection = stored.item
                if selection.kind != "model_selection":
                    continue
                if selection.feature_level == 2 and self._inbox_requirements(selection).handler_version != base.handler_version:
                    continue
                requirements = self._selection_requirements(selection)
                if requirements is not None:
                    level = max(level, requirements.level)
                    capabilities.update(requirements.capabilities)
            return _RoutingCache(
                SessionRequirements.normalized(
                    level=max(level, format_floor),
                    handler_version=base.handler_version,
                    capabilities=capabilities,
                ),
                state.active_turn_id,
                level,
                has_model_selection,
            )

        stored_input_sequences = {stored.item.input_id: stored.input_seq for stored in prefix.stored_inputs}
        queued_candidates: list[tuple[int, str, SessionRequirements, str]] = []
        for input_id, applied in state.applied_inputs.items():
            if input_id in state.admitted_inputs or not queued_input_starts_turn(applied):
                continue
            input_item = InboxItem(**applied._payload["input"])
            if input_id not in stored_input_sequences:
                raise LedgerIntegrityError("queued input is missing from the stored inbox prefix")
            queued_candidates.append(
                (
                    stored_input_sequences[input_id],
                    input_item.kind,
                    self._inbox_requirements(input_item, inherited=bootstrap),
                    input_id,
                )
            )

        pending_candidates: list[tuple[int, int, str, SessionRequirements, str]] = []
        for stored in pending:
            input_item = stored.item
            if input_item.kind in {"user", "follow_up"} and input_item.target_turn_id is None:
                pending_candidates.append(
                    (
                        stored.input_seq,
                        input_item.available_ms,
                        input_item.kind,
                        self._inbox_requirements(input_item, inherited=bootstrap),
                        input_item.input_id,
                    )
                )

        effective_selection = InboxItem(**state.model_selection._payload["input"]) if state.model_selection is not None else None
        for stored in pending:
            selection = stored.item
            if selection.kind != "model_selection":
                continue
            publication_candidates = [
                (kind, requirements) for input_seq, kind, requirements, _ in queued_candidates if input_seq < stored.input_seq
            ]
            publication_candidates.extend(
                (kind, requirements)
                for input_seq, available_ms, kind, requirements, _ in pending_candidates
                if input_seq < stored.input_seq and available_ms <= stored.received_ms
            )
            route = (
                min(enumerate(publication_candidates), key=lambda entry: (entry[1][0] != "user", entry[0]))[1][1]
                if publication_candidates
                else bootstrap
            )
            if selection.feature_level == 2 and self._inbox_requirements(selection).handler_version != route.handler_version:
                continue
            effective_selection = None if selection.payload["selection"] is None else selection

        candidates = [(kind, requirements, input_id) for _, kind, requirements, input_id in queued_candidates]
        candidates.extend((kind, requirements, input_id) for _, _, kind, requirements, input_id in pending_candidates)
        _, route, next_input_id = min(candidates, key=lambda entry: entry[0] != "user", default=("", bootstrap, None))
        selected = self._selection_requirements(effective_selection) if effective_selection is not None else None
        capabilities = set(route.capabilities)
        level = route.level
        if selected is not None:
            capabilities.update(selected.capabilities)
            level = max(level, selected.level)
        return _RoutingCache(
            SessionRequirements.normalized(
                level=max(level, format_floor),
                handler_version=route.handler_version,
                capabilities=capabilities,
            ),
            None,
            level,
            has_model_selection,
            next_input_id,
        )

    def _routing_cache_from_row(self, row: tuple[Any, ...]) -> _RoutingCache:
        if len(row) >= 11:
            level, handler, capabilities, active_turn_id = row[6], row[8], row[9], row[10]
        else:
            level, handler, capabilities, active_turn_id = row[3], row[4], row[5], row[6]
        if handler is not None and (not isinstance(handler, str) or not handler):
            raise LedgerIntegrityError("session handler_version is invalid")
        if active_turn_id is not None and (not isinstance(active_turn_id, str) or not active_turn_id):
            raise LedgerIntegrityError("session active_turn_id is invalid")
        return _RoutingCache(
            SessionRequirements(_level(level, "session level"), handler, self._session_capabilities(capabilities)),
            active_turn_id,
        )

    def _routing_cache_is_understated(
        self,
        actual: _RoutingCache,
        expected: _RoutingCache,
        *,
        minimum_level: int,
    ) -> bool:
        return (
            actual.requirements.level < minimum_level
            or (
                expected.requirements.handler_version is not None
                and actual.requirements.handler_version != expected.requirements.handler_version
            )
            or not set(expected.requirements.capabilities).issubset(actual.requirements.capabilities)
        )

    def _routing_projection_times(
        self,
        session_id: str,
        *,
        head: int,
        records: tuple[StoredRecord, ...],
        stored_inputs: tuple[StoredInput, ...],
        now: int,
    ) -> tuple[int, ...]:
        """Return every evidence cut at which this captured prefix can legitimately project."""

        times = {now}
        mode = self._ledger_integrity_mode()
        if mode == "signed":
            checkpoint_rows = self._rows(
                "SELECT signed_ms FROM sk_checkpoint WHERE tenant_id=%s AND session_id=%s AND seq<=%s",
                (self.tenant_id, session_id, head),
            )
            if not checkpoint_rows:
                raise LedgerIntegrityError("signed session has no authenticated checkpoint")
            lower_bound = max(row[0] for row in checkpoint_rows)
            for stored in stored_inputs:
                proof = stored.item.admission_proof
                if proof is None:
                    raise LedgerIntegrityError("signed input has no admission proof")
                lower_bound = max(lower_bound, proof["admission_signed_ms"], stored.received_ms)
            times.add(lower_bound)
        else:
            # Explicit weak modes trust their SQL metadata boundary. Records and
            # inputs are still hash-checked by the same captured-prefix reader.
            lower_bound = max(
                max((stored.created_ms for stored in records), default=0),
                max((stored.received_ms for stored in stored_inputs), default=0),
            )
            times.add(lower_bound)

        for stored in stored_inputs:
            available = stored.item.available_ms
            times.add(available)
        return tuple(sorted(moment for moment in times if lower_bound <= moment <= now))

    def _deleted_child_changes_projection(self, prefix: _Prefix, actual: _RoutingCache, expected: _RoutingCache) -> bool:
        """Allow a verified live-child routing cut to be refreshed after deletion."""

        if (
            actual.requirements.level <= expected.requirements.level
            or actual.requirements.handler_version != expected.requirements.handler_version
            or actual.requirements.capabilities != expected.requirements.capabilities
        ):
            return False
        child_ids = {stored.item.payload["session_id"] for stored in prefix.stored_inputs if stored.item.kind == "child_result"}
        child_ids.update(
            stored.record._payload["input"]["payload"]["session_id"]
            for stored in prefix.records
            if stored.record.kind == "input_applied" and stored.record._payload["input"]["kind"] == "child_result"
        )
        return any(self.child_is_deleted(session_id) for session_id in child_ids)

    def _verify_locked_counting_authority(self, prefix: _Prefix, start: Record, *, now: int) -> SessionRequirements | None:
        from ._compaction_counting import _verify_counting_bound
        from ._reducer import TransitionError

        payload = start._payload
        sid = start.session_id
        state = prefix.reducer.state
        if state.active_turn_id is not None or state.closed or start.turn_id in state.turns:
            raise TransitionError("compaction counting admission requires an idle open session and a new turn")
        queued = queued_turn_inputs(state)
        if not queued or payload["input_ids"] != [queued[0][0]]:
            raise TransitionError("proposed turn does not use the next queued input")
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
        bound = self._inbox_requirements(item, inherited=self._bootstrap_requirements(prefix))

        authorized = _verify_counting_bound(start, bound)
        self._require_counting_ready_set(prefix, now=now)
        return authorized

    def _require_counting_ready_set(self, prefix: _Prefix, *, now: int) -> None:
        if any(
            stored.item.kind in {"user", "follow_up"} and stored.item.target_turn_id is None
            for stored in self._ready_pending_inputs(prefix.stored_inputs, now)
        ):
            raise SequenceConflict("ready new-turn inputs must be applied before verifying turn admission")

    def _prefix_has_w3(self, prefix: _Prefix) -> bool:
        return (
            self._bootstrap_requirements(prefix).level == 3
            or any(_w3_record(stored.record) for stored in prefix.records)
            or any(_w3_declaration(stored.item.feature_level, stored.item.requirements) for stored in prefix.stored_inputs)
        )

    def _draft_worker_rejects_w3(self, prefix: _Prefix, *, lock_dependencies: bool = False) -> bool:
        if self.worker_level != 4:
            return False
        if self._prefix_has_w3(prefix):
            return True
        child_ids = {stored.item.payload["session_id"] for stored in prefix.stored_inputs if stored.item.kind == "child_result"}
        state = prefix.reducer.state
        child_ids.update(
            child["session_id"]
            for (operation_id, _), wait in state.waits.items()
            if state.operations[operation_id].turn_id == state.active_turn_id and wait["handle"]["kind"] == "child"
            for child in child_handles(wait["handle"])
        )
        return self._draft_rejects_child_dependencies(prefix.session_id, child_ids, lock=lock_dependencies)

    def _draft_rejects_child_dependencies(self, parent_id: str, child_ids: set[str], *, lock: bool = False) -> bool:
        if not child_ids:
            return False
        placeholders = ",".join("%s" for _ in child_ids)
        scope = (
            "FROM sk_session WHERE tenant_id=%s AND parent_session_id=%s AND deletion_state='live' "
            f"AND session_id IN ({placeholders})"
        )
        args = (self.tenant_id, parent_id, *sorted(child_ids))
        lock_clause = " FOR SHARE SKIP LOCKED" if lock and self.lock_clause else ""
        rows = self._rows(
            "SELECT session_id,head_seq,inbox_seq,lease_epoch,lease_owner,lease_until_ms,drive_retry_at_ms,"
            f"level,deletion_state,handler_version,required_capabilities,active_turn_id {scope} "
            f"ORDER BY session_id{lock_clause}",
            args,
        )
        # Child delivery can already hold the child lock and need the parent lock.
        if lock_clause and len(rows) != self._one(f"SELECT COUNT(*) {scope}", args)[0]:
            return True
        return any(
            row[6] == 3 or self._prefix_has_w3(self._prefix(child_id, tuple(row), require_worker=False))
            for child_id, *row in rows
        )

    def _locked_worker_accepts_route(self, session_id: str, row: tuple[Any, ...]) -> bool:
        if row[6] in {5, 6} and self.worker_level < row[6]:
            return False
        try:
            prefix = self._prefix(session_id, row, require_worker=False) if self.worker_level == 4 else None
            if prefix is not None and self._draft_worker_rejects_w3(prefix, lock_dependencies=True):
                return False
            routing = self._require_routing_cache(session_id, row, prefix=prefix)
        except UnsupportedFeatureLevel:
            if self.worker_level == 2 and row[6] == 4:
                return False
            raise
        requirements = routing.requirements
        return _supports_required_level(
            self.worker_level, routing.route_level or requirements.level
        ) and self.worker_supports.accepts(
            level=requirements.level, handler_version=requirements.handler_version, capabilities=requirements.capabilities
        )

    def _draft_bootstrap_handoff(self, session_id: str) -> bool:
        return self.worker_level == 2 and bool(
            self._rows(
                "SELECT 1 FROM sk_session WHERE tenant_id=%s AND session_id=%s AND deletion_state='live' "
                "AND active_turn_id IS NULL AND level=4",
                (self.tenant_id, session_id),
            )
        )

    def _require_input_execution_profile(self, prefix: _Prefix, item: InboxItem, input_level: int) -> None:
        session_id = prefix.session_id
        if (
            prefix.reducer.state.strict_policy
            and item.requirements is not None
            and item._requirements().level >= 4
            and item._requirements().level != 6
        ):
            raise UnsupportedFeatureLevel("strict policy and retained counting require separate profiles")
        if self.worker_level == 4 and (
            input_level == 3
            or _w3_declaration(item.feature_level, item.requirements)
            or (item.kind == "child_result" and self._draft_rejects_child_dependencies(session_id, {item.payload["session_id"]}))
        ):
            raise UnsupportedFeatureLevel("draft compaction counting worker cannot publish W3 inputs")

    def _require_model_selection_route(self, item: InboxItem, routing: _RoutingCache) -> None:
        if routing.route_level == 4:
            raise Conflict("model selection requires the retained counting turn to finish")
        if item.feature_level == 2 and self._inbox_requirements(item).handler_version != routing.requirements.handler_version:
            raise Conflict("model selection handler does not match the current route")

    def _require_routing_cache(
        self,
        session_id: str,
        row: tuple[Any, ...],
        *,
        prefix: _Prefix | None = None,
        now: int | None = None,
    ) -> _RoutingCache:
        routing_prefix = prefix or self._prefix(session_id, row, require_worker=False)
        expected_time = self._now() if now is None else now
        actual = self._routing_cache_from_row(row)
        expected = self._derive_routing_cache(routing_prefix, now=expected_time)
        matches = actual.requirements == expected.requirements and actual.active_turn_id == expected.active_turn_id
        if not matches:
            minimum_level = self._level_floor(routing_prefix.records, routing_prefix.stored_inputs)
            projection_times = self._routing_projection_times(
                session_id,
                head=row[0],
                records=routing_prefix.records,
                stored_inputs=routing_prefix.stored_inputs,
                now=expected_time,
            )
            stale = self._deleted_child_changes_projection(routing_prefix, actual, expected) or any(
                (
                    historical := self._derive_routing_cache(
                        routing_prefix,
                        now=moment,
                    )
                ).requirements
                == actual.requirements
                and historical.active_turn_id == actual.active_turn_id
                for moment in projection_times
            )
            if not stale:
                if self._routing_cache_is_understated(actual, expected, minimum_level=minimum_level):
                    raise LedgerIntegrityError("session routing cache understates the verified requirements")
                raise LedgerIntegrityError("session routing cache does not match the verified requirements")
            # The row lock makes this a compare-and-refresh of one evidence prefix.
            # The cache was a legal projection at a cut after the current source
            # boundary; advance it to database time before worker compatibility.
            self._write_routing_cache(session_id, expected, minimum_level=minimum_level)
        return expected

    def _write_routing_cache(self, session_id: str, cache: _RoutingCache, *, minimum_level: int = 1) -> None:
        _positive(minimum_level, "minimum session level")
        persisted_level = max(cache.requirements.level, minimum_level)
        self._rows(
            "UPDATE sk_session SET level=%s,handler_version=%s,required_capabilities=%s,active_turn_id=%s "
            "WHERE tenant_id=%s AND session_id=%s",
            (
                persisted_level,
                cache.requirements.handler_version,
                canonical_json_bytes(list(cache.requirements.capabilities), "session required_capabilities"),
                cache.active_turn_id,
                self.tenant_id,
                session_id,
            ),
        )
