"""Base SQL store configuration, capability predicates, level checks, and row helpers."""

from __future__ import annotations

import base64
import hmac
import json
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, contextmanager, suppress
from copy import copy
from hashlib import sha256
from typing import TYPE_CHECKING, Any, Self
from weakref import WeakSet

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import ForgetTombstone, TombstoneState, _tombstone_message
from vv_agent.kernel._records import InboxItem, Record
from vv_agent.kernel._reducer import Fold
from vv_agent.kernel._store import (
    DEFAULT_TENANT_ID,
    Conflict,
    Lease,
    LeaseLost,
    SessionStore,
    StoredInput,
    StoredRecord,
    WorkerSupports,
    _supports_required_level,
)

from ._sql_codecs import (
    _CONFIGURED_VERIFIER,
    _STRICT_WRITES_ENABLED_SQL,
    _W6B_WRITES_ENABLED_SQL,
    DeletionScopeEntry,
    InputAdmissionProofError,
    LedgerIntegrityError,
    LedgerSigner,
    SessionNotLive,
    UnsupportedFeatureLevel,
    UnsupportedWorkerCapabilities,
    _CommitPayload,
    _initial_chain_digest,
    _level,
    _Prefix,
    _record_level,
    _supports_worker_level,
    _TransactionState,
)

if TYPE_CHECKING:
    from threading import RLock


class _SQLStoreBase:
    """One connection per thread. atomic() nests as a savepoint in host transactions."""

    lock_clause = ""
    write_ceiling_lock_clause = ""
    _worker_root_ids_sql = "SELECT CAST(value AS TEXT) FROM json_each(%s)"
    _worker_handler_filter_sql = (
        "(s.handler_version IS NULL OR s.handler_version IN (SELECT CAST(value AS TEXT) FROM json_each(%s)))"
    )
    _worker_capability_filter_sql = (
        "NOT EXISTS (SELECT 1 FROM json_each(CAST(s.required_capabilities AS TEXT)) AS required "
        "WHERE CAST(required.value AS TEXT) NOT IN (SELECT CAST(value AS TEXT) FROM json_each(%s)))"
    )
    clock_sql = ""
    _input_admission_configured = False
    _input_admission_allow_unsigned = False
    _input_admission_signer: LedgerSigner | None = None
    _fold_cache: _Prefix | None = None
    _previous_prefix: _Prefix | None = None
    _read_snapshot_active = False
    _read_snapshot_prefix: _Prefix | None = None
    _tenant_id = DEFAULT_TENANT_ID
    _root_store: _SQLStoreBase | None = None
    _worker_supports = WorkerSupports()
    _local_drive_roots: tuple[str, ...] | None = None
    _all_tenants = False
    _reader_level = 2
    _connection_lock: RLock
    _tenant_views: WeakSet[_SQLStoreBase] | None = None
    _checkpoint_preimages: dict[tuple[str, str, int, str, str, int], bytes] | None = None

    def __init__(self, *, fold_factory: Callable[[], Fold]):
        self.fold_factory = fold_factory
        self._read_policy_token = object()
        self._transaction_state = _TransactionState()
        self._commit_parse_cache: dict[tuple[str, str, bytes, bytes], _CommitPayload] = {}
        self._input_item_parse_cache: dict[tuple[str, str, str], InboxItem] = {}
        self._stored_input_body_cache: dict[tuple[str, str, int], bytes] = {}
        self._stored_input_digest_cache: dict[tuple[str, str, int], str] = {}
        self._canonical_json_macs: deque[tuple[str, str, str]] = deque(maxlen=256)

    @property
    def tenant_id(self) -> str:
        return self._tenant_id

    @property
    def worker_level(self) -> int:
        return self.worker_supports.max_level

    @property
    def max_feature_level(self) -> int:
        """Return the durable write ceiling without changing it."""

        return self._write_ceiling()

    @property
    def worker_supports(self) -> WorkerSupports:
        return (self._root_store or self)._worker_supports

    @property
    def reader_level(self) -> int:
        return (self._root_store or self)._reader_level

    @property
    def claims_all_tenants(self) -> bool:
        return self._root_store is None and bool(self._all_tenants)

    def _claim_tenant_id(self) -> str | None:
        return None if self.claims_all_tenants else self.tenant_id

    def configure_reader(self, *, level: int = 2) -> None:
        """Set the local S1 reader format level without declaring execution support."""

        root = self._root_store or self
        with root._connection_lock:
            root._set_reader_level(_level(level, "reader level"))

    def _set_reader_level(self, level: int) -> None:
        if self._reader_level != level:
            self._reader_level = level
            self._read_policy_token = object()

    def configure_worker(
        self,
        *,
        level: int = 1,
        handler_versions: tuple[str, ...] = ("1",),
        capabilities: tuple[str, ...] = (),
        all_tenants: bool = False,
    ) -> None:
        """Set the immutable execution support declared by this worker process."""

        root = self._root_store or self
        if all_tenants and self._root_store is not None:
            raise ValueError("cross-tenant worker policy must be configured on the root store")
        worker_level = _level(level, "worker level")
        if not _supports_worker_level(worker_level):
            raise UnsupportedFeatureLevel(f"unsupported worker feature level {worker_level}")
        supports = WorkerSupports(
            max_level=worker_level,
            handler_versions=handler_versions,
            capabilities=capabilities,
        )
        with root._connection_lock:
            root._worker_supports = supports
            root._set_reader_level(max(root._reader_level, worker_level))
            if self._root_store is None:
                root._all_tenants = bool(all_tenants)

    def _runnable_lock_clause(self) -> str:
        return ""

    def heartbeat_store(self) -> AbstractContextManager[SessionStore]:
        raise NotImplementedError

    def heartbeat_store_factory(self) -> Callable[[], AbstractContextManager[SessionStore]]:
        """Return the store's repeatable renewal connection factory."""

        return self.heartbeat_store

    def _require_claim_capable(self, *, direct: bool = False) -> None:
        """Reject store bindings that must not own worker leases."""

    def _scoped(self, tenant_id: str) -> Self:
        root = self._root_store or self
        scoped = copy(self)
        scoped._root_store = root
        scoped._tenant_id = tenant_id
        scoped._local_drive_roots = None
        scoped._fold_cache = None
        scoped._previous_prefix = None
        # A new tenant view does not own the read snapshot that created it.
        scoped._read_snapshot_active = False
        scoped._read_snapshot_prefix = None
        scoped._commit_parse_cache = {}
        scoped._stored_input_body_cache = {}
        scoped._stored_input_digest_cache = {}
        with root._connection_lock:
            if root._tenant_views is None:
                root._tenant_views = WeakSet()
            root._tenant_views.add(scoped)
        return scoped

    @property
    def fold_factory(self) -> Callable[[], Fold]:
        return self._fold_factory

    @fold_factory.setter
    def fold_factory(self, factory: Callable[[], Fold]) -> None:
        self._fold_factory = factory
        self._fold_cache = self._previous_prefix = None

    def _cached_prefix(self, session_id: str) -> _Prefix | None:
        cached = self._fold_cache
        if cached is None:
            self._previous_prefix = None
            return None
        if cached.tenant_id == self.tenant_id and cached.session_id == session_id:
            return cached
        previous = self._previous_prefix
        return (
            previous
            if previous is not None and previous.tenant_id == self.tenant_id and previous.session_id == session_id
            else None
        )

    def _retain_prefix(self, prefix: _Prefix) -> None:
        # Two slots keep parent/child projection from evicting each other's validated log.
        if self._fold_cache is None:
            self._previous_prefix = None
        elif (self._fold_cache.tenant_id, self._fold_cache.session_id) != (prefix.tenant_id, prefix.session_id):
            self._previous_prefix = self._fold_cache
        self._fold_cache = prefix

    def _evict_deletion_caches(self, session_ids: Iterable[str]) -> None:
        """Drop reference-form caches for a fenced scope on this connection."""
        root = self._root_store or self
        scopes = {(self.tenant_id, session_id) for session_id in session_ids}
        # An outer rollback can require a cache refill, but it never relies on the evicted entries.
        with self._connection_lock:
            for store in (root, *(root._tenant_views or ())):
                previous = store._previous_prefix
                if previous is not None and (previous.tenant_id, previous.session_id) in scopes:
                    store._previous_prefix = None
                current = store._fold_cache
                if current is not None and (current.tenant_id, current.session_id) in scopes:
                    store._fold_cache, store._previous_prefix = store._previous_prefix, None
                snapshot = store._read_snapshot_prefix
                if snapshot is not None and (snapshot.tenant_id, snapshot.session_id) in scopes:
                    store._read_snapshot_prefix = None
                for cache in (
                    getattr(store, "_stored_input_body_cache", {}),
                    getattr(store, "_stored_input_digest_cache", {}),
                    getattr(store, "_commit_parse_cache", {}),
                ):
                    for key in tuple(cache):
                        if key[:2] in scopes:
                            cache.pop(key, None)
            input_cache = getattr(root, "_input_item_parse_cache", {})
            for key in tuple(input_cache):
                if key[:2] in scopes:
                    input_cache.pop(key, None)
            preimages = root._checkpoint_preimages
            if preimages is not None:
                for key in tuple(preimages):
                    if key[:2] in scopes:
                        preimages.pop(key, None)
            macs = getattr(root, "_canonical_json_macs", None)
            if macs is not None:
                for proof in tuple(macs):
                    if proof[:2] in scopes:
                        with suppress(ValueError):
                            macs.remove(proof)

    def _rows(self, query: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        raise NotImplementedError

    def _transaction(self) -> AbstractContextManager[bool]:
        raise NotImplementedError

    def _transaction_in_progress(self) -> bool:
        """Return whether this store already has a caller-owned transaction."""

        depth = getattr(self, "_depth", 0)
        connection = getattr(self, "connection", None)
        return bool(depth or getattr(connection, "in_transaction", False))

    def _require_claim_outside_transaction(self) -> None:
        if self._transaction_in_progress():
            raise RuntimeError("claim_runnable requires an idle connection outside a host transaction")

    def _transaction_id(self) -> object:
        raise NotImplementedError

    def _one(self, query: str, params: tuple[Any, ...] = ()) -> tuple[Any, ...]:
        rows = self._rows(query, params)
        if not rows:
            raise Conflict("session or cursor not found")
        return rows[0]

    def _now(self) -> int:
        return self._one(f"SELECT {self.clock_sql}")[0]

    def configure_input_admission(self, signer: LedgerSigner | None = None, *, allow_unsigned: bool = False) -> None:
        """Select signed inbox admission or the explicit local hash-only mode."""

        if signer is not None and allow_unsigned:
            raise ValueError("input admission cannot be both signed and unsigned")
        if signer is None and not allow_unsigned:
            raise ValueError("input admission requires a signer or explicit allow_unsigned=True")
        if signer is not None and (
            not callable(getattr(signer, "bind_key", None)) or not callable(getattr(signer, "verify", None))
        ):
            raise TypeError("ledger signer must provide bind_key() and verify()")
        root = self._root_store or self
        with root._connection_lock:
            root._input_admission_configured = True
            root._input_admission_allow_unsigned = allow_unsigned
            root._input_admission_signer = signer
            root._read_policy_token = object()

    def _input_admission_policy(self) -> tuple[bool, bool, LedgerSigner | None]:
        root = self._root_store or self
        return (
            bool(root._input_admission_configured),
            bool(root._input_admission_allow_unsigned),
            root._input_admission_signer,
        )

    def _ledger_integrity_mode(self) -> str:
        """Return the configured policy without consulting mutable proof rows."""

        configured, allow_unsigned, _signer = self._input_admission_policy()
        if not configured:
            return "unconfigured"
        return "hash-only" if allow_unsigned else "signed"

    def _require_configured_ledger(self, operation: str) -> None:
        """Reject trust-dependent operations until the host chooses a proof mode."""

        if self._ledger_integrity_mode() == "unconfigured":
            raise LedgerIntegrityError(f"{operation} requires an explicit signed signer or allow_unsigned hash-only mode")

    def _resolve_ledger_verifier(
        self,
        verifier: Any,
        signed: bool | None,
    ) -> tuple[bool, Any | None]:
        """Resolve explicit proof mode once for a verification boundary."""

        configured, allow_unsigned, configured_verifier = self._input_admission_policy()
        if verifier is _CONFIGURED_VERIFIER:
            verifier = configured_verifier
        if not configured and verifier is None:
            self._require_configured_ledger("ledger verification")
        resolved_signed = configured and not allow_unsigned if signed is None else signed
        return resolved_signed, verifier

    def _require_input_integrity_gate(self) -> None:
        """Require an explicit mode before reading any inbox projection."""

        self._require_configured_ledger("ledger input read")

    @contextmanager
    def _inherit_runtime_configuration[StoreT: _SQLStoreBase](self, manager: AbstractContextManager[StoreT]) -> Iterator[StoreT]:
        """Configure an independent connection with this store's process-wide policy."""

        with manager as store:
            supports = self.worker_supports
            store.configure_reader(level=self.reader_level)
            store.configure_worker(
                level=supports.max_level,
                handler_versions=supports.handler_versions,
                capabilities=supports.capabilities,
                all_tenants=self.claims_all_tenants,
            )
            configured, allow_unsigned, signer = self._input_admission_policy()
            if configured:
                store.configure_input_admission(signer, allow_unsigned=allow_unsigned)
            yield store

    def _write_ceiling(self) -> int:
        """Read and lock the database-wide write ceiling inside the caller transaction."""
        rows = self._rows(f"SELECT storage_major,write_level FROM sk_settings WHERE singleton=1{self.write_ceiling_lock_clause}")
        if len(rows) != 1 or rows[0][0] != "S1":
            raise LedgerIntegrityError("settings do not identify an S1 store")
        return _level(rows[0][1], "write_level")

    def _admit_level(self, *, ceiling: int, required: int, current: int = 1) -> int:
        effective = max(_level(required, "required feature level"), _level(current, "session level"))
        if effective > ceiling:
            raise UnsupportedFeatureLevel(f"feature level {effective} exceeds database write level {ceiling}")
        return effective

    @staticmethod
    def _session_capabilities(value: Any) -> tuple[str, ...]:
        body = value.tobytes() if isinstance(value, memoryview) else value
        if not isinstance(body, bytes):
            raise LedgerIntegrityError("session required_capabilities is not bytea")
        try:
            decoded = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerIntegrityError("session required_capabilities is not canonical JSON") from exc
        if (
            not isinstance(decoded, list)
            or any(not isinstance(item, str) or not item or "\x00" in item for item in decoded)
            or decoded != sorted(set(decoded))
            or canonical_json_bytes(decoded, "session required_capabilities") != body
        ):
            raise LedgerIntegrityError("session required_capabilities is not canonical sorted unique text")
        return tuple(decoded)

    def _worker_requirements_from_row(self, row: tuple[Any, ...]) -> tuple[int, str | None, tuple[str, ...]]:
        if len(row) >= 10:
            level, handler_version, capabilities = row[6], row[8], self._session_capabilities(row[9])
        elif len(row) >= 6:
            level, handler_version, capabilities = row[3], row[4], self._session_capabilities(row[5])
        else:
            level, handler_version, capabilities = row[3], None, ()
        if handler_version is not None and (not isinstance(handler_version, str) or not handler_version):
            raise LedgerIntegrityError("session handler_version is invalid")
        return _level(level, "session feature level"), handler_version, capabilities

    def _worker_accepts_row(self, row: tuple[Any, ...]) -> bool:
        level, handler_version, capabilities = self._worker_requirements_from_row(row)
        return self.worker_supports.accepts(
            level=level,
            handler_version=handler_version,
            capabilities=capabilities,
        )

    def _require_worker_accepts_row(self, row: tuple[Any, ...]) -> None:
        level, handler_version, capabilities = self._worker_requirements_from_row(row)
        self._require_worker_supports(
            level=level,
            handler_version=handler_version,
            capabilities=capabilities,
        )

    def _require_worker_supports(
        self,
        *,
        level: int,
        handler_version: str | None,
        capabilities: Iterable[str],
    ) -> None:
        if level > self.worker_supports.max_level:
            raise UnsupportedFeatureLevel(
                f"session feature level {level} exceeds worker feature level {self.worker_supports.max_level}"
            )
        if not _supports_required_level(self.worker_level, level):
            if self.worker_level == 4:
                raise UnsupportedFeatureLevel("draft compaction counting worker cannot execute W3 work")
            raise UnsupportedFeatureLevel("strict policy and retained counting require separate profiles")
        if handler_version is not None and handler_version not in self.worker_supports.handler_versions:
            raise UnsupportedWorkerCapabilities(f"session handler_version {handler_version} is not supported by this worker")
        missing = set(capabilities).difference(self.worker_supports.capabilities)
        if missing:
            raise UnsupportedWorkerCapabilities(
                "session required capabilities " + ",".join(sorted(missing)) + " are not supported by this worker"
            )

    def _require_reader_level(self, level: Any) -> None:
        required = _level(level, "reader requirement level")
        if required > self.reader_level:
            raise UnsupportedFeatureLevel(f"session feature level {required} exceeds reader feature level {self.reader_level}")

    def _require_reader_row(self, row: tuple[Any, ...]) -> None:
        self._require_reader_level(row[6] if len(row) >= 10 else row[3])

    def _require_strict_reader_floor(self, level: int) -> None:
        if level in {5, 6}:
            self._require_reader_level(level)

    @staticmethod
    def _worker_filter_params(supports: WorkerSupports) -> tuple[str, str]:
        handlers = canonical_json_bytes(list(supports.handler_versions), "worker handler_versions")
        capabilities = canonical_json_bytes(list(supports.capabilities), "worker capabilities")
        return handlers.decode("utf-8"), capabilities.decode("utf-8")

    def _worker_inbox_candidate_predicate(
        self,
        supports: WorkerSupports,
        *,
        session_alias: str = "s",
        inbox_alias: str = "candidate",
        clock_alias: str = "t",
        new_turn_only: bool = False,
    ) -> tuple[str, tuple[Any, ...]]:
        """Match a due route-defining inbox row from its body-free projection."""

        handlers, capabilities = self._worker_filter_params(supports)
        handler_sql = self._worker_handler_filter_sql.replace("s.", f"{inbox_alias}.routing_")
        capability_sql = self._worker_capability_filter_sql.replace("s.", f"{inbox_alias}.routing_")
        kinds = "'user','follow_up'" if new_turn_only else "'user','follow_up','model_selection','control'"
        sql = (
            f"EXISTS (SELECT 1 FROM sk_inbox {inbox_alias} "
            f"WHERE {inbox_alias}.tenant_id={session_alias}.tenant_id "
            f"AND {inbox_alias}.session_id={session_alias}.session_id "
            f"AND {inbox_alias}.consumed_seq IS NULL "
            f"AND {inbox_alias}.available_ms<={clock_alias}.ms "
            f"AND {inbox_alias}.kind IN ({kinds}) "
            f"AND {inbox_alias}.routing_level<=%s AND {handler_sql} AND {capability_sql})"
        )
        return sql, (supports.max_level, handlers, capabilities)

    def _worker_candidate_predicate(
        self, supports: WorkerSupports | None = None, *, session_alias: str = "s"
    ) -> tuple[str, tuple[Any, ...]]:
        """Match the session cache or a compatible due inbox without decoding either body."""

        supports = self.worker_supports if supports is None else supports
        handlers, capabilities = self._worker_filter_params(supports)
        handler_sql = self._worker_handler_filter_sql.replace("s.", f"{session_alias}.")
        capability_sql = self._worker_capability_filter_sql.replace("s.", f"{session_alias}.")
        inbox_sql, inbox_params = self._worker_inbox_candidate_predicate(supports, session_alias=session_alias)
        sql = f"{session_alias}.level<=%s AND (({handler_sql} AND {capability_sql}) OR {inbox_sql})"
        params: tuple[Any, ...] = (supports.max_level, handlers, capabilities, *inbox_params)
        if supports.max_level == 2:
            # A ready typed input can replace an idle level-4 bootstrap route. The locked check still owns admission.
            ready, ready_params = self._worker_inbox_candidate_predicate(
                supports, session_alias=session_alias, new_turn_only=True
            )
            sql = f"(({sql}) OR ({session_alias}.level=4 AND {session_alias}.active_turn_id IS NULL AND {ready}))"
            params += ready_params
        elif supports.max_level == 4:
            sql = f"({sql}) AND {session_alias}.level<>3"
        elif supports.max_level >= 5:
            sql = (
                f"({sql}) AND {session_alias}.level<>4 AND "
                f"({session_alias}.level NOT IN (5,6) "
                f"OR ({session_alias}.level=5 AND {_STRICT_WRITES_ENABLED_SQL}) "
                f"OR ({session_alias}.level=6 AND {_W6B_WRITES_ENABLED_SQL}))"
            )
        return sql, params

    def _worker_accepts_ready_inbox(self, session_id: str) -> bool:
        predicate, params = self._worker_candidate_predicate()
        return bool(
            self._rows(
                f"WITH clock AS MATERIALIZED (SELECT {self.clock_sql} AS ms) "
                "SELECT 1 FROM sk_session s CROSS JOIN clock t "
                "WHERE s.tenant_id=%s AND s.session_id=%s AND s.deletion_state='live' "
                f"AND {predicate}",
                (self.tenant_id, session_id, *params),
            )
        )

    def _input_level(self, item: InboxItem, *, parent_session_id: str | None = None) -> int:
        required = _level(item.feature_level, "input feature_level")
        if item.kind == "child_result":
            child_id = item.payload.get("session_id")
            if not isinstance(child_id, str):
                raise Conflict("child_result requires a child session_id")
            child = self._rows(
                "SELECT level,deletion_state,parent_session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s",
                (self.tenant_id, child_id),
            )
            if len(child) != 1:
                if parent_session_id is None:
                    # Persisted admission already raised the parent's level while the
                    # child was current. Rebuild must not make consumption depend on
                    # the child's later deletion lifecycle.
                    return required
                raise Conflict("child_result references a missing child session")
            if child[0][1] != "live":
                if parent_session_id is None:
                    return required
                raise SessionNotLive("child result session is fenced for deletion")
            if parent_session_id is not None and child[0][2] != parent_session_id:
                raise Conflict("child_result does not belong to this parent session")
            required = max(required, _level(child[0][0], "child session level"))
        return required

    def child_is_deleted(self, session_id: str) -> bool:
        """Return true only for a completed deletion bound by a verified tombstone."""

        row = self._rows(
            "SELECT deletion_state,head_seq FROM sk_session WHERE tenant_id=%s AND session_id=%s",
            (self.tenant_id, session_id),
        )
        tombstone = self._tombstone(session_id)
        if tombstone is None or tombstone.state is not TombstoneState.COMPLETE:
            return False
        _configured, allow_unsigned, verifier = self._input_admission_policy()
        self._verify_tombstone_object(tombstone, verifier, allow_unsigned=allow_unsigned)
        if not row:
            # Purge removes the session row only after publishing its complete
            # tombstone. The tenant-scoped tombstone proves the identity was deleted.
            return True
        deletion_state, head = row[0]
        if deletion_state != "forgotten":
            return False
        if tombstone.final_seq != head or tombstone.chain_digest != self._chain_anchor(session_id, head):
            raise LedgerIntegrityError("completed tombstone does not match the forgotten session head")
        return True

    def _record_level(self, record: Record) -> int:
        # Historical input_applied records retain their own validated skeleton. Looking up
        # a child session again would make replay depend on deletion lifecycle.
        return _record_level(record)

    def _pending_input_level(self, stored_inputs: tuple[StoredInput, ...]) -> int:
        required = 1
        for stored in stored_inputs:
            if stored.consumed_seq is None:
                required = max(required, self._input_level(stored.item))
        return required

    def _historical_child_input_level(self, records: tuple[StoredRecord, ...]) -> int:
        child_ids = {
            stored.record._payload["input"]["payload"]["session_id"]
            for stored in records
            if stored.record.kind == "input_applied" and stored.record._payload["input"]["kind"] == "child_result"
        }
        if not child_ids:
            return 1
        placeholders = ",".join("%s" for _ in child_ids)
        rows = self._rows(
            f"SELECT level,deletion_state FROM sk_session WHERE tenant_id=%s AND session_id IN ({placeholders})",
            (self.tenant_id, *sorted(child_ids)),
        )
        return max((_level(level, "child session level") for level, state in rows if state == "live"), default=1)

    def _level_floor(
        self,
        records: tuple[StoredRecord, ...],
        stored_inputs: tuple[StoredInput, ...],
        *,
        minimum_level: int = 1,
    ) -> int:
        required = max(
            max((self._record_level(stored.record) for stored in records), default=1),
            self._historical_child_input_level(records),
        )
        return max(minimum_level, required, self._pending_input_level(stored_inputs))

    def _verify_level_cache(
        self,
        records: tuple[StoredRecord, ...],
        stored_inputs: tuple[StoredInput, ...],
        cached_level: int,
    ) -> None:
        cached = _level(cached_level, "session level")
        required = self._level_floor(records, stored_inputs)
        if required == 4:
            by_input = {stored.item.input_id: stored for stored in stored_inputs}
            for row in records:
                if row.record.kind != "turn_started" or row.record._payload["requirements"]["level"] != 4:
                    continue
                (input_id,) = row.record._payload["input_ids"]
                selected = by_input.get(input_id)
                seq = selected.consumed_seq if selected is not None else None
                if seq is None or not 0 < seq < row.seq:
                    raise InputAdmissionProofError("counting turn input has no committed application")
                applied = records[seq - 1].record
                if applied.kind != "input_applied" or applied._payload["input"]["input_id"] != input_id:
                    raise InputAdmissionProofError("counting turn input does not match its authenticated application")
        if cached < required:
            raise LedgerIntegrityError("session level cache is understated")

    def _lock(self, session_id: str) -> tuple[Any, ...]:
        return self._session_row(session_id, for_update=True)

    @staticmethod
    def _require_live_row(row: tuple[Any, ...]) -> None:
        if len(row) < 8 or row[7] != "live":
            raise SessionNotLive("session is fenced for deletion")

    def _require_live(self, session_id: str, *, for_update: bool = False) -> tuple[Any, ...]:
        row = self._session_row(session_id, for_update=for_update)
        self._require_live_row(row)
        return row

    def _session_row(self, session_id: str, *, for_update: bool = False) -> tuple[Any, ...]:
        return self._one(
            "SELECT head_seq,inbox_seq,lease_epoch,lease_owner,lease_until_ms,drive_retry_at_ms,level,deletion_state,"
            "handler_version,required_capabilities,active_turn_id "
            f"FROM sk_session WHERE tenant_id=%s AND session_id=%s"
            f"{self.lock_clause if for_update else ''}",
            (self.tenant_id, session_id),
        )

    def _check_lease(self, session_id: str, lease: Lease, row: tuple[Any, ...], now: int) -> None:
        self._require_live_row(row)
        if (
            lease.tenant_id != self.tenant_id
            or lease.session_id != session_id
            or row[2] != lease.epoch
            or row[3] != lease.owner
            or row[4] is None
            or row[4] <= now
            or lease.expires_at_ms <= now
        ):
            raise LeaseLost("lease expired or fenced")

    def _deletion_scope(
        self, root_session_id: str, *, lock: bool = True, skip_locked: bool = False
    ) -> tuple[DeletionScopeEntry, ...]:
        """Lock the current root/descendant inventory in deterministic depth order."""
        rows = self._rows(
            """
            WITH RECURSIVE deletion_scope(session_id,depth) AS (
                SELECT session_id,0 FROM sk_session WHERE tenant_id=%s AND session_id=%s
                UNION ALL
                SELECT child.session_id,deletion_scope.depth+1
                FROM sk_session child
                JOIN deletion_scope ON child.tenant_id=%s
                    AND child.parent_session_id=deletion_scope.session_id
            )
            SELECT s.tenant_id,s.session_id,s.parent_session_id,s.head_seq,s.inbox_seq,s.deletion_state,
                   deletion_scope.depth
            FROM sk_session s
            JOIN deletion_scope ON deletion_scope.session_id=s.session_id
            WHERE s.tenant_id=%s
            ORDER BY deletion_scope.depth DESC,s.session_id
            """
            + (self.lock_clause + (" SKIP LOCKED" if self.lock_clause and skip_locked else "") if lock else ""),
            (self.tenant_id, root_session_id, self.tenant_id, self.tenant_id),
        )
        return tuple(DeletionScopeEntry(*row) for row in rows)

    def _head(self, session_id: str) -> tuple[Any, ...]:
        return self._one(
            "SELECT head_seq,inbox_seq,lease_epoch,level,handler_version,required_capabilities,active_turn_id "
            "FROM sk_session WHERE tenant_id=%s AND session_id=%s",
            (self.tenant_id, session_id),
        )

    def _chain_anchor(self, session_id: str, seq: int) -> str:
        if seq == 0:
            return _initial_chain_digest(self.tenant_id, session_id)
        return self._one(
            "SELECT chain_digest FROM sk_record WHERE tenant_id=%s AND session_id=%s AND seq=%s",
            (self.tenant_id, session_id, seq),
        )[0]

    @staticmethod
    def _verify_tombstone_object(tombstone: ForgetTombstone, verifier: Any | None, *, allow_unsigned: bool) -> None:
        message = _tombstone_message(tombstone)
        signature = base64.b64decode(tombstone.signature, validate=True)
        if allow_unsigned:
            expected = sha256(message).digest()
            if tombstone.key_id != "hash-only/sha256" or not hmac.compare_digest(signature, expected):
                raise LedgerIntegrityError("hash-only tombstone does not match its canonical message")
            return
        if verifier is None or not callable(getattr(verifier, "verify", None)):
            raise SessionNotLive("a ledger signer is required to verify the deletion tombstone")
        if not verifier.verify(tombstone.key_id, message, signature):
            raise LedgerIntegrityError("deletion tombstone signature is invalid")

    def _tombstone(self, session_id: str, *, for_update: bool = False) -> ForgetTombstone | None:
        row = self._rows(
            "SELECT final_seq,chain_digest,deleted_ms,actor,key_id,signature,state,scope_root_session_id "
            "FROM sk_tombstone WHERE tenant_id=%s AND session_id=%s" + (self.lock_clause if for_update else ""),
            (self.tenant_id, session_id),
        )
        if not row:
            return None
        final_seq, chain_digest, deleted_ms, actor_body, key_id, signature, state, scope_root = row[0]
        try:
            actor_value = json.loads(actor_body)
            if canonical_json_bytes(actor_value, "tombstone actor") != actor_body:
                raise ValueError("actor is not canonical JCS")
            return ForgetTombstone.from_dict(
                {
                    "tenant_id": self.tenant_id,
                    "session_id": session_id,
                    "final_seq": final_seq,
                    "chain_digest": chain_digest,
                    "deleted_ms": deleted_ms,
                    "actor": actor_value,
                    "key_id": key_id,
                    "signature": base64.b64encode(bytes(signature)).decode("ascii"),
                    "state": state,
                    "scope_root_session_id": scope_root,
                }
            )
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LedgerIntegrityError("stored deletion tombstone is invalid") from exc
