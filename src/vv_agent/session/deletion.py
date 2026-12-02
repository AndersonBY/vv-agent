"""Durable S1 session forget and purge lifecycle.

The service fences the SQL ledger before touching session keys or content. A
failed key revocation therefore leaves a retryable pending tombstone and a
closed execution boundary.
"""

from __future__ import annotations

from base64 import b64decode
from collections.abc import Callable, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Any, Literal

from vv_agent.kernel._allocation_journal import Allocation, AllocationOwner, KeyIntent
from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256
from vv_agent.kernel._child_store import _matched_completion_handle, completion_input
from vv_agent.kernel._content import (
    _EXACT_KEY_ID_PREFIX,
    CHILD_RESULT,
    INPUT_ACTOR_ATTRIBUTES,
    ContentBindingMismatch,
    ContentCleanupUnavailable,
    ContentRef,
    ContentUnavailable,
    ForgetTombstone,
    KeyUnavailable,
    Principal,
    TombstoneState,
    _ExactKeyIntent,
)
from vv_agent.kernel._content_runtime import _root_store, _verify_content_binding, content_runtime_binding_for
from vv_agent.kernel._content_sql import CoreSQLContentStore
from vv_agent.kernel._external_content import (
    _child_admission_id,
    _journal_key_access,
    _PostgresObjectContent,
    _SQLiteObjectContent,
)
from vv_agent.kernel._postgres import PostgresStore, _ObjectPublicationBusy
from vv_agent.kernel._sql import (
    DeletionScopeEntry,
    LedgerIntegrityError,
    LedgerSigner,
    SessionNotLive,
    SQLStore,
    UnsupportedFeatureLevel,
)
from vv_agent.kernel._sqlite import SQLiteStore
from vv_agent.kernel._state import _child_admission_plan_id
from vv_agent.kernel._store import (
    SESSION_DELETION_INVENTORY,
    Conflict,
    StoredInput,
    StoredRecord,
)
from vv_agent.session._authorization import SessionResourceAuthorization, authorize_session_resource_access
from vv_agent.session._fork_retention import try_retention_fork_fences
from vv_agent.session._postgres_allocation_journal import PostgresAllocationJournal
from vv_agent.session._restore_generation import _RestorePublicationBusy
from vv_agent.session._sqlite_allocation_issuer import _erasure_id, _SQLiteAllocationIssuer, _subtree_erasure_digest
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.postgres import PostgresStore as SDKPostgresStore
from vv_agent.session.s3_content import _LOCATOR_VERSION, S3CiphertextStore
from vv_agent.session.sqlite import SQLiteStore as SDKSQLiteStore

SESSION_DELETION_TABLES = SESSION_DELETION_INVENTORY

PURGE_DELETE_TABLES = tuple(table for table in SESSION_DELETION_TABLES if table != "sk_tombstone")
_CONTENT_ERASE_TABLES = ("sk_session_key", "sk_content", "sk_content_link")


class DeletionSignerUnavailable(RuntimeError):
    """Trusted deletion was requested without a usable bound ledger signer."""


class _RetentionSkipped(Exception):
    """Roll back eligibility checks without reserving a deletion generation."""


@dataclass(frozen=True, slots=True)
class _Retention:
    cutoff: int
    session_ids: tuple[str, ...]
    database_id: str


class DeletionAuthenticity(StrEnum):
    SIGNED = "signed"
    HASH_ONLY = "hash-only"


@dataclass(frozen=True, slots=True)
class DeletionReceipt:
    operation: str
    session_id: str
    session_ids: tuple[str, ...]
    authenticity: DeletionAuthenticity
    remote_effect_state: str = "unknown"


@dataclass(frozen=True, slots=True)
class SkeletonSnapshot:
    tenant_id: str
    session_id: str
    head_seq: int
    inbox_seq: int
    chain_digest: str
    records: tuple[StoredRecord, ...]
    inputs: tuple[StoredInput, ...]
    tombstone: ForgetTombstone | None


@dataclass(frozen=True, slots=True)
class _Authority:
    bound: Any | None
    verifier: LedgerSigner | None
    authenticity: DeletionAuthenticity

    @property
    def allow_unsigned(self) -> bool:
        return self.authenticity is DeletionAuthenticity.HASH_ONLY


@dataclass(frozen=True, slots=True)
class _ScopeMember:
    session_id: str
    parent_session_id: str | None
    head_seq: int
    chain_digest: str | None
    deletion_state: str


@dataclass(frozen=True, slots=True)
class _PostgresErasureMember:
    operation: bytes
    owner: _ExactKeyIntent
    key: KeyIntent | None
    allocations: tuple[Allocation, ...]
    evidence_id: str | None


def _postgres_subtree_erasure_digest(members: tuple[_PostgresErasureMember, ...]) -> str:
    return _subtree_erasure_digest(
        [
            (
                item.owner.session_id,
                item.owner.key_id,
                item.owner.admission_root_id,
                item.owner.admission_id,
                item.operation.hex(),
            )
            for item in members
        ]
    )


class SessionDeletionStore:
    """Fence, erase, and converge one tenant's session without hidden retries."""

    def __init__(
        self,
        store: SQLStore,
        content_store: CoreSQLContentStore,
        *,
        signer: LedgerSigner | None = None,
        allow_unsigned: bool | None = None,
    ) -> None:
        self._store = store
        self._content_store = content_store
        self._signer_override = signer
        self._allow_unsigned_override = allow_unsigned

    def _authority(self, scoped: SQLStore) -> _Authority:
        configured, configured_unsigned, configured_signer = scoped._input_admission_policy()
        signer_override = self._signer_override
        allow_unsigned_override = self._allow_unsigned_override

        if configured and configured_unsigned:
            if signer_override is not None:
                raise ValueError("signed deletion cannot override a hash-only admission policy")
            if allow_unsigned_override is False:
                raise ValueError("signed deletion cannot override a hash-only admission policy")
            return _Authority(None, None, DeletionAuthenticity.HASH_ONLY)
        if configured:
            if allow_unsigned_override is True:
                raise ValueError("hash-only deletion cannot override a signed admission policy")
            signer = signer_override if signer_override is not None else configured_signer
        elif allow_unsigned_override is True:
            if signer_override is not None:
                raise ValueError("deletion cannot enable both a signer and hash-only admission")
            return _Authority(None, None, DeletionAuthenticity.HASH_ONLY)
        else:
            signer = signer_override

        if signer is None or not callable(getattr(signer, "verify", None)):
            raise DeletionSignerUnavailable("deletion requires a configured ledger signer")
        bound = signer.bind_key()
        key_id = getattr(bound, "key_id", None)
        if not isinstance(key_id, str) or not key_id or not callable(getattr(bound, "sign", None)):
            raise DeletionSignerUnavailable("ledger signer returned an invalid key binding")
        return _Authority(bound, signer, DeletionAuthenticity.SIGNED)

    def _scoped(self, tenant_id: str) -> SQLStore:
        scoped = self._store.for_tenant(tenant_id)
        if not isinstance(scoped, SQLStore):
            bound = getattr(scoped, "_bound", None)
            if not isinstance(bound, SQLStore):
                raise TypeError("deletion store requires a concrete SQL session store")
            scoped = bound
        return scoped

    @staticmethod
    def _require_sqlite_erasure_authority(scoped: SQLStore, authority: _Authority) -> None:
        binding = content_runtime_binding_for(scoped)
        objects = binding._object_content if binding is not None else None
        if (
            authority.allow_unsigned
            and isinstance(objects, _SQLiteObjectContent)
            and isinstance(objects.objects, S3CiphertextStore)
            and objects.objects._has_retirement_inventory
        ):
            raise DeletionSignerUnavailable("registered SQLite object deletion requires signed tombstones")

    @staticmethod
    def _validate_scope_ids(root_session_id: str, session_ids: tuple[str, ...]) -> None:
        if not session_ids or len(session_ids) != len(set(session_ids)) or root_session_id not in session_ids:
            raise LedgerIntegrityError("session deletion scope is empty, duplicated, or missing its root")
        if any(not isinstance(session_id, str) or not session_id or "\x00" in session_id for session_id in session_ids):
            raise LedgerIntegrityError("session deletion scope contains an invalid session identity")

    def _read_scope(
        self,
        scoped: SQLStore,
        tenant_id: str,
        root_session_id: str,
        session_ids: tuple[str, ...],
        *,
        require_present: bool,
    ) -> tuple[_ScopeMember, ...]:
        """Verify the returned primary-key inventory against this fenced root subtree."""
        self._validate_scope_ids(root_session_id, session_ids)
        rows = scoped._rows(
            """
            WITH RECURSIVE deletion_scope(session_id) AS (
                SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s
                UNION ALL
                SELECT child.session_id
                FROM sk_session child
                JOIN deletion_scope ON child.tenant_id=%s
                    AND child.parent_session_id=deletion_scope.session_id
            )
            SELECT s.session_id,s.parent_session_id,s.head_seq,r.chain_digest,s.deletion_state
            FROM sk_session s
            JOIN deletion_scope ON deletion_scope.session_id=s.session_id
            LEFT JOIN sk_record r ON r.tenant_id=s.tenant_id AND r.session_id=s.session_id
                AND r.seq=s.head_seq
            WHERE s.tenant_id=%s
            ORDER BY s.session_id
            """,
            (tenant_id, root_session_id, tenant_id, tenant_id),
        )
        actual_ids = {row[0] for row in rows}
        if not rows:
            if require_present:
                raise LedgerIntegrityError("deletion scope root is missing while session rows remain")
            return ()
        if actual_ids != set(session_ids):
            raise LedgerIntegrityError("session deletion scope does not match the root descendant inventory")
        members = tuple(_ScopeMember(*row) for row in rows)
        by_id = {member.session_id: member for member in members}
        for member in members:
            if member.session_id == root_session_id:
                continue
            if member.parent_session_id not in by_id:
                raise LedgerIntegrityError("session deletion scope contains a member outside its root parent chain")
        return members

    @staticmethod
    def _scope_root_is_ancestor(
        member_id: str, scope_root: str, members_by_id: Mapping[str, _ScopeMember | DeletionScopeEntry]
    ) -> bool:
        current = member_id
        seen: set[str] = set()
        while current != scope_root:
            if current in seen:
                return False
            seen.add(current)
            member = members_by_id.get(current)
            if member is None:
                return False
            parent_session_id = member.parent_session_id
            if parent_session_id is None or parent_session_id not in members_by_id:
                return False
            current = parent_session_id
        return True

    def _verify_scope_evidence(
        self,
        scoped: SQLStore,
        tenant_id: str,
        root_session_id: str,
        session_ids: tuple[str, ...],
        *,
        require_present: bool,
        expected_states: set[str],
        require_complete: bool,
        authority: _Authority,
    ) -> tuple[ForgetTombstone, ...]:
        members = self._read_scope(
            scoped,
            tenant_id,
            root_session_id,
            session_ids,
            require_present=require_present,
        )
        members_by_id = {member.session_id: member for member in members}
        if members and any(member.deletion_state not in expected_states for member in members):
            raise LedgerIntegrityError("deletion scope did not retain its fenced state")

        scope_ids = set(session_ids)
        root_tombstone: ForgetTombstone | None = None
        tombstones: list[ForgetTombstone] = []
        for session_id in session_ids:
            tombstone = scoped._tombstone(session_id)
            if tombstone is None:
                raise LedgerIntegrityError("deletion scope member is missing its tombstone")
            if require_complete and tombstone.state is not TombstoneState.COMPLETE:
                raise LedgerIntegrityError("deletion scope retained an incomplete tombstone")
            if not require_complete and tombstone.state not in {TombstoneState.PENDING, TombstoneState.COMPLETE}:
                raise LedgerIntegrityError("deletion scope retained an invalid tombstone state")
            if tombstone.tenant_id != tenant_id or tombstone.actor.tenant_id != tenant_id:
                raise LedgerIntegrityError("deletion tombstone crosses the tenant boundary")
            if tombstone.scope_root_session_id not in scope_ids:
                raise LedgerIntegrityError("deletion tombstone scope root is outside the deletion scope")
            scoped._verify_tombstone_object(
                tombstone,
                authority.verifier,
                allow_unsigned=authority.allow_unsigned,
            )
            if members:
                member = members_by_id[session_id]
                if tombstone.final_seq != member.head_seq or tombstone.chain_digest != member.chain_digest:
                    raise LedgerIntegrityError("deletion tombstone does not match the member's retained head")
                if not self._scope_root_is_ancestor(
                    session_id,
                    tombstone.scope_root_session_id,
                    members_by_id,
                ):
                    raise LedgerIntegrityError("deletion tombstone scope root is not a member ancestor")
            if session_id == root_session_id:
                root_tombstone = tombstone
            tombstones.append(tombstone)
        if not members and (root_tombstone is None or root_tombstone.scope_root_session_id != root_session_id):
            raise LedgerIntegrityError("tombstone-only deletion scope is missing its root anchor")
        scoped._evict_deletion_caches(session_ids)
        return tuple(tombstones)

    @staticmethod
    def _count_rows_for_sessions(
        scoped: SQLStore,
        tenant_id: str,
        tables: tuple[str, ...],
        session_ids: tuple[str, ...],
        *,
        batch_size: int = 256,
    ) -> dict[str, int]:
        counts = dict.fromkeys(tables, 0)
        for offset in range(0, len(session_ids), batch_size):
            batch = session_ids[offset : offset + batch_size]
            placeholders = ",".join(["%s"] * len(batch))
            query = " UNION ALL ".join(
                f"SELECT %s,COUNT(*) FROM {table} WHERE tenant_id=%s AND session_id IN ({placeholders})" for table in tables
            )
            params: list[Any] = []
            for table in tables:
                params.extend((table, tenant_id, *batch))
            for table, count in scoped._rows(query, tuple(params)):
                counts[table] += count
        return counts

    def _verify_content_erased(
        self,
        scoped: SQLStore,
        tenant_id: str,
        session_ids: tuple[str, ...],
    ) -> None:
        counts = self._count_rows_for_sessions(scoped, tenant_id, _CONTENT_ERASE_TABLES, session_ids)
        for table, count in counts.items():
            if count:
                raise LedgerIntegrityError(f"content key/data cleanup left {table} rows")

    def _erase_pending_content(
        self,
        scoped: SQLStore,
        tenant_id: str,
        tombstones: tuple[ForgetTombstone, ...],
        *,
        authority: _Authority,
    ) -> None:
        completed = tuple(item.session_id for item in tombstones if item.state is TombstoneState.COMPLETE)
        pending = tuple(item for item in tombstones if item.state is TombstoneState.PENDING)
        if completed:
            counts = self._count_rows_for_sessions(scoped, tenant_id, _CONTENT_ERASE_TABLES, completed)
            for table, count in counts.items():
                if count:
                    raise LedgerIntegrityError(f"complete deletion tombstone outlived {table} content")
        intents = self._preflight_sqlite_erasure(scoped, tenant_id, tombstones, authority) if pending else {}
        for tombstone in pending:
            outcome = self._erase_pending_external_content(
                scoped, tenant_id, tombstone, signed=not authority.allow_unsigned, intent=intents.get(tombstone.session_id)
            )
            if outcome == "pending":
                raise ContentCleanupUnavailable("external ciphertext erasure is pending terminal storage evidence")
            if outcome == "inline":
                with scoped.atomic() as tx:
                    self._content_store._for_deletion(tx).forget_session(tenant_id, tombstone.session_id)

    @staticmethod
    def _sqlite_signed_admission(scoped: SQLStore, session_id: str) -> tuple[str, str]:
        tenant_id = scoped.tenant_id
        parent, operation = scoped._one(
            "SELECT parent_session_id,parent_operation_id FROM sk_session WHERE tenant_id=%s AND session_id=%s",
            (tenant_id, session_id),
        )
        prefix = scoped._prefix(session_id, scoped._lock(session_id), require_worker=False)
        created = prefix.records[0].record
        if created.kind != "session_created" or (
            created._payload["parent_session_id"],
            created._payload["parent_operation_id"],
        ) != (parent, operation):
            raise LedgerIntegrityError("external deletion ownership does not match the signed creation")
        if parent is None:
            return session_id, "session/create"
        parent_prefix = scoped._prefix(parent, scoped._lock(parent), require_worker=False)
        plan_id = _child_admission_plan_id(parent_prefix.reducer.snapshot(), session_id, operation)
        if plan_id is None:
            raise ContentCleanupUnavailable("external child deletion requires one signed parent admission")
        return parent, _child_admission_id(plan_id)

    def _preflight_sqlite_erasure(
        self,
        scoped: SQLStore,
        tenant_id: str,
        tombstones: tuple[ForgetTombstone, ...],
        authority: _Authority,
    ) -> dict[str, _ExactKeyIntent]:
        """Prove every member while the enrolled primary is locked, before retiring any key."""
        binding = content_runtime_binding_for(scoped)
        objects = binding._object_content if binding is not None else None
        if binding is None or not isinstance(objects, _SQLiteObjectContent):
            return {}
        storage = objects.objects
        if not isinstance(storage, S3CiphertextStore) or not storage._has_retirement_inventory:
            return {}
        issuer, journal, provider, root = storage._issuer, objects.journal, binding.key_provider, _root_store(scoped)
        if (
            issuer is None
            or not isinstance(root, SDKSQLiteStore)
            or root._current_issuer is not issuer
            or not isinstance(journal, SQLiteAllocationJournal)
            or not isinstance(provider, LocalKeyProvider)
            or authority.allow_unsigned
        ):
            raise ContentCleanupUnavailable("external erasure requires a signed active SQLite primary")
        ids = tuple(tombstone.session_id for tombstone in tombstones)
        pending = tuple(tombstone for tombstone in tombstones if tombstone.state is TombstoneState.PENDING)
        scope_root = pending[0].scope_root_session_id
        if any(tombstone.scope_root_session_id != scope_root for tombstone in pending):
            raise ContentCleanupUnavailable("external deletion has more than one pending subtree fence")
        intents: dict[str, _ExactKeyIntent] = {}
        with scoped.atomic() as tx:
            root._require_content_write_fence(tx)
            scope = scoped._deletion_scope(scope_root)
            if set(ids) != {row.session_id for row in scope} or any(row.deletion_state == "live" for row in scope):
                raise ContentCleanupUnavailable("external deletion scope changed before erasure")
            if any(scoped._tombstone(t.session_id, for_update=True) != t for t in tombstones):
                raise ContentCleanupUnavailable("external deletion tombstones changed before erasure")
            _verify_content_binding(root, binding)
            deadline = root.clock.monotonic_ns() + 5_000_000_000
            transport_deadline = storage._transport_deadline(deadline, root.clock.monotonic_ns)
            allocations_by_session: dict[str, list[Allocation]] = {sid: [] for sid in ids}
            keys_by_session: dict[str, list[KeyIntent]] = {sid: [] for sid in ids}
            try:
                storage._require_unversioned(transport_deadline)
                issuer.recover_open_confirmation(journal, deadline_ns=transport_deadline)
                allocations = journal.scoped_allocations(tenant_id, ids)
                for allocation in allocations:
                    if allocation.owner is None or allocation.owner.session_id not in allocations_by_session:
                        raise ContentCleanupUnavailable("external deletion scope has an unsettled admission outside the subtree")
                    allocations_by_session[allocation.owner.session_id].append(allocation)
                for key in journal.scoped_key_intents(tenant_id, ids):
                    if key.intent.session_id not in keys_by_session:
                        raise ContentCleanupUnavailable("external deletion scope has an unsettled key outside the subtree")
                    keys_by_session[key.intent.session_id].append(key)
                released = []
                for tombstone in tombstones:
                    session_id = tombstone.session_id
                    args = (tenant_id, session_id)
                    admission_root, admission_id = self._sqlite_signed_admission(scoped, session_id)
                    allocations_for_member = allocations_by_session[session_id]
                    intents_for_member = keys_by_session[session_id]
                    operation = _erasure_id(tombstone.scope_root_session_id, tombstone.signature)
                    evidence = issuer.erasure_evidence(tenant_id, session_id, operation)
                    keys = scoped._rows(
                        "SELECT key_id,provider_id FROM sk_session_key WHERE tenant_id=%s AND session_id=%s", args
                    )
                    sql_content = scoped._rows(
                        "SELECT content_id,key_id,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s", args
                    )
                    if not keys and not evidence:
                        if sql_content or allocations_for_member or intents_for_member:
                            raise ContentCleanupUnavailable("external deletion member is missing its key and retirement evidence")
                        continue
                    if keys and not keys[0][0].startswith(_EXACT_KEY_ID_PREFIX):
                        if (
                            len(ids) != 1
                            or evidence
                            or allocations_for_member
                            or intents_for_member
                            or any(row[2] is not None for row in sql_content)
                        ):
                            raise ContentCleanupUnavailable("external deletion scope has mixed inline and object ownership")
                        continue
                    if tombstone.state is TombstoneState.COMPLETE or (not keys and sql_content):
                        raise ContentCleanupUnavailable("erased external deletion member retained primary content")
                    key_id = keys[0][0] if keys else evidence[0] if evidence else ""
                    intent = _ExactKeyIntent(
                        key_id, objects.provider_instance_id, tenant_id, session_id, admission_root, admission_id
                    )
                    if (
                        not key_id.startswith(objects._key_prefix())
                        or (keys and keys[0][1] != provider.provider_id)
                        or (evidence is not None and evidence[0] != key_id)
                    ):
                        raise ContentCleanupUnavailable("external deletion key binding does not match its primary")
                    retired = provider._verify_exact_retirement(intent, require_owned=True)
                    if evidence is not None and retired != evidence[1]:
                        raise ContentCleanupUnavailable("external deletion key evidence does not match its signed retirement")
                    if intents_for_member:
                        if len(intents_for_member) != 1 or intents_for_member[0].intent != intent:
                            raise ContentCleanupUnavailable("external deletion key inventory does not match its signed admission")
                        key = intents_for_member[0]
                        if (
                            key.state == "reserved"
                            or (key.state == "allocating" and retired is not None)
                            or (key.state == "retired" and (retired is None or key.evidence_id != retired))
                        ):
                            raise ContentCleanupUnavailable("external deletion key and provider retirement are inconsistent")
                    elif keys or not evidence or allocations_for_member:
                        raise ContentCleanupUnavailable("external deletion key is missing its exact journal intent")
                    else:
                        released.append(session_id)
                    locators = set()
                    for allocation in allocations_for_member:
                        if allocation.owner is None or allocation.owner != objects._owner(intent, allocation.owner.content_id):
                            raise ContentCleanupUnavailable("external deletion object is outside its signed key ownership")
                        locators.add((allocation.owner.content_id, key_id, _LOCATOR_VERSION + allocation.allocation_id))
                    if not set(sql_content).issubset(locators):
                        raise ContentCleanupUnavailable(
                            "external deletion content locator does not match its signed key ownership"
                        )
                    intents[session_id] = intent
                issuer.require_retired_inventory(
                    tenant_id,
                    ids,
                    allocations,
                    deadline_ns=storage._transport_deadline(root.clock.monotonic_ns() + 5_000_000_000, root.clock.monotonic_ns),
                    released_journal=tuple(released),
                )
                root._require_content_write_fence(tx)
            except (ContentUnavailable, ContentCleanupUnavailable) as exc:
                raise ContentCleanupUnavailable("external ciphertext erasure is pending terminal storage evidence") from exc
        return intents

    def _erase_pending_external_content(
        self,
        scoped: SQLStore,
        tenant_id: str,
        tombstone: ForgetTombstone,
        *,
        signed: bool,
        intent: _ExactKeyIntent | None,
    ) -> Literal["inline", "pending", "erased"]:
        binding = content_runtime_binding_for(scoped)
        if binding is None or binding._object_content is None:
            return "inline"
        objects = binding._object_content
        if isinstance(objects, _PostgresObjectContent):
            raise ContentCleanupUnavailable("PostgreSQL external erasure is pending currentness and terminal storage evidence")
        root = _root_store(scoped)
        if not isinstance(root, SQLiteStore):
            raise ContentCleanupUnavailable("external erasure requires its bound SQLite primary")
        adapter, journal = objects.objects, objects.journal
        issuer = adapter._issuer if isinstance(adapter, S3CiphertextStore) and adapter._has_retirement_inventory else None
        if issuer is not None and (
            not isinstance(root, SDKSQLiteStore)
            or root._current_issuer is not issuer
            or not isinstance(journal, SQLiteAllocationJournal)
        ):
            raise ContentCleanupUnavailable("external erasure requires the active SQLite primary")
        session_id = tombstone.session_id
        clock = root.clock.monotonic_ns
        args = (tenant_id, session_id)
        operation = _erasure_id(tombstone.scope_root_session_id, tombstone.signature) if signed else None
        evidence = None
        inventory_error = None
        with scoped.atomic() as tx:
            if issuer is not None and scoped._tombstone(session_id, for_update=True) != tombstone:
                raise ContentCleanupUnavailable("external deletion tombstone changed after subtree preflight")
            rows = scoped._rows(
                "SELECT k.key_id,s.parent_session_id,s.deletion_state FROM sk_session_key k "
                "JOIN sk_session s ON s.tenant_id=k.tenant_id AND s.session_id=k.session_id "
                "WHERE k.tenant_id=%s AND k.session_id=%s",
                args,
            )
            row = rows[0] if rows else None
            if row is not None and not row[0].startswith(_EXACT_KEY_ID_PREFIX):
                return "inline"
            if issuer is not None and operation is not None:
                evidence = issuer.erasure_evidence(tenant_id, session_id, operation)
            if row is None:
                if evidence is None:
                    if issuer is not None and (
                        issuer.has_scope(tenant_id, session_id, owned_only=True)
                        or (
                            isinstance(journal, SQLiteAllocationJournal)
                            and (
                                journal.scoped_allocations(tenant_id, (session_id,), owned_only=True)
                                or journal.scoped_key_intents(tenant_id, (session_id,), owned_only=True)
                            )
                        )
                    ):
                        raise ContentCleanupUnavailable("external content is missing its primary key and erasure evidence")
                    return "inline"
            else:
                key_id, parent, state = row
                if (parent is not None and intent is None) or state not in {"forgetting", "purging"}:
                    raise ContentCleanupUnavailable("external key retirement requires a fenced root")
                tx._bind_persistence_deadline(clock() + 5_000_000_000, clock)
                with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, deadline_clock):

                    def check_fence() -> None:
                        root._require_content_write_fence(tx)
                        tx._check_external_budget(deadline, deadline_clock)

                    check_fence()
                    _verify_content_binding(root, binding)
                    if issuer is None:
                        retired = objects.retire_root_key(
                            binding.key_provider, tenant_id, session_id, key_id, check_fence=check_fence
                        )
                    else:
                        assert isinstance(journal, SQLiteAllocationJournal)
                        keys = journal.scoped_key_intents(tenant_id, (session_id,), owned_only=True)
                        if (
                            intent is None
                            or intent.key_id != key_id
                            or len(keys) != 1
                            or keys[0].intent != intent
                            or keys[0].state == "reserved"
                        ):
                            raise ContentCleanupUnavailable("external deletion key inventory changed after subtree preflight")
                        retired = objects._retire(binding.key_provider, keys[0], journal=journal, check_fence=check_fence)
                    scoped._rows(
                        "UPDATE sk_session_key SET state='destroying' WHERE tenant_id=%s AND session_id=%s AND key_id=%s",
                        (*args, key_id),
                    )
                    if issuer is None or operation is None:
                        return "pending"
                    assert isinstance(adapter, S3CiphertextStore) and retired.evidence_id is not None and intent is not None
                    try:
                        objects._verify_retired_key(binding.key_provider, retired)
                        locators = scoped._rows(
                            "SELECT content_id,object_locator FROM sk_content "
                            "WHERE tenant_id=%s AND session_id=%s AND object_locator IS NOT NULL",
                            args,
                        )
                        allocations = adapter._verify_retired_inventory(
                            intent,
                            locators,
                            deadline_ns=deadline,
                            clock_ns=deadline_clock,
                        )
                        adapter._erase_retired_inventory(
                            allocations,
                            check_fence=check_fence,
                            deadline_ns=deadline,
                            clock_ns=deadline_clock,
                        )
                        issuer.record_erasure(
                            tenant_id, session_id, operation, key_id=key_id, evidence_id=retired.evidence_id, owned_only=True
                        )
                        evidence = (key_id, retired.evidence_id)
                    except (ContentUnavailable, ContentCleanupUnavailable) as exc:
                        inventory_error = exc
                    if inventory_error is None:
                        for table in ("sk_content_link", "sk_content", "sk_session_key"):
                            scoped._rows(f"DELETE FROM {table} WHERE tenant_id=%s AND session_id=%s", args)
                    check_fence()
        if inventory_error is not None:
            raise ContentCleanupUnavailable(
                "external ciphertext erasure is pending terminal storage evidence"
            ) from inventory_error
        assert issuer is not None and operation is not None and evidence is not None
        assert isinstance(journal, SQLiteAllocationJournal) and isinstance(adapter, S3CiphertextStore)
        key_id, evidence_id = evidence
        if intent is None or intent.key_id != key_id:
            raise ContentCleanupUnavailable("external deletion evidence does not match the preflight key")
        with scoped.atomic() as tx:
            root._require_content_write_fence(tx)
            if scoped._tombstone(session_id, for_update=True) != tombstone:
                raise ContentCleanupUnavailable("external deletion tombstone changed before settlement")
            self._verify_content_erased(scoped, tenant_id, (session_id,))
            if issuer.erasure_evidence(tenant_id, session_id, operation) != evidence:
                raise ContentCleanupUnavailable("external allocation retirement evidence changed")
            provider = binding.key_provider
            if not isinstance(provider, LocalKeyProvider) or provider._verify_exact_retirement(intent) != evidence_id:
                raise ContentCleanupUnavailable("external allocation key retirement evidence changed")
            confirmed = journal.scoped_allocations(tenant_id, (session_id,), owned_only=True)
            keys = journal.scoped_key_intents(tenant_id, (session_id,), owned_only=True)
            if keys and (len(keys) != 1 or keys[0].intent != intent):
                raise ContentCleanupUnavailable("external allocation retirement key inventory changed")
            if confirmed:
                adapter._verify_retired_inventory(
                    intent,
                    [],
                    deadline_ns=clock() + 5_000_000_000,
                    clock_ns=clock,
                )
            journal.release_confirmed_scope(intent, evidence_id, confirmed)
            issuer.release_erased_scope(tenant_id, session_id, operation)
            root._require_content_write_fence(tx)
        return "erased"

    def _delete_registered_postgres_root(
        self,
        scoped: SQLStore,
        tenant_id: str,
        session_id: str,
        actor: Principal,
        authority: _Authority,
        operation: Literal["forget", "purge"],
        *,
        retention: _Retention | None = None,
    ) -> DeletionReceipt | None:
        binding = content_runtime_binding_for(scoped)
        objects = binding._object_content if binding is not None else None
        if binding is None or not isinstance(objects, _PostgresObjectContent):
            return
        journal = objects.journal._key_retirement_journal
        reserve_deletion_fence = objects.reserve_deletion_fence
        reserve_retirement = objects.reserve_key_retirement
        if journal is None or reserve_deletion_fence is None or reserve_retirement is None:
            return
        adapter = objects.objects
        issuer = adapter._issuer if isinstance(adapter, S3CiphertextStore) and adapter._has_retirement_inventory else None
        root = _root_store(scoped)
        provider = binding.key_provider
        configured, allow_unsigned, _ = scoped._input_admission_policy()
        if (
            not isinstance(root, PostgresStore)
            or not isinstance(provider, LocalKeyProvider)
            or not configured
            or allow_unsigned
            or authority.allow_unsigned
        ):
            raise ContentCleanupUnavailable("PostgreSQL exact key retirement requires a signed tenant root")

        if objects.supports_child_turns:
            if not isinstance(root, SDKPostgresStore) or issuer is None or not isinstance(journal, PostgresAllocationJournal):
                raise ContentCleanupUnavailable("PostgreSQL subtree erasure requires its registered object primary")
            if issuer.has_subtree_erasure(tenant_id, session_id) or scoped._rows(
                "SELECT 1 FROM sk_session WHERE tenant_id=%s AND (parent_session_id=%s OR "
                "(session_id=%s AND parent_session_id IS NOT NULL)) "
                "UNION SELECT 1 FROM sk_tombstone WHERE tenant_id=%s AND scope_root_session_id=%s AND session_id<>%s LIMIT 1",
                (tenant_id, session_id, session_id, tenant_id, session_id, session_id),
            ):
                return self._delete_registered_postgres_subtree(
                    scoped, root, session_id, actor, authority, operation, objects, provider, journal, issuer, retention=retention
                )

        def check_activation() -> None:
            objects.check_activation(root, provider)

        def require_root() -> None:
            scope = scoped._deletion_scope(session_id)
            if len(scope) != 1 or scope[0].parent_session_id is not None:
                if retention is not None and scope:
                    raise _RetentionSkipped
                raise ContentCleanupUnavailable("PostgreSQL exact key retirement requires an isolated root")

        clock = objects.clock_ns
        content_digest = objects._binding_digest()
        expected_state = "forgetting" if operation == "forget" else "purging"
        actor_digest = canonical_json_sha256(actor.to_dict())
        fence_id = canonical_json_bytes(["session/deletion-fence", operation, session_id, actor_digest]).decode("utf-8")
        args = (tenant_id, session_id)
        state = scoped._rows("SELECT deletion_state FROM sk_session WHERE tenant_id=%s AND session_id=%s", args)
        terminal = issuer is not None and state == ([("forgotten",)] if operation == "forget" else [])
        if not terminal and state != [(expected_state,)]:
            fence_deadline = clock() + 5_000_000_000
            with root._object_publication_atomic(
                objects.journal,
                content_digest=content_digest,
                deadline_ns=fence_deadline,
                clock_ns=clock,
                check_activation=check_activation,
                reserve_publication=lambda: reserve_deletion_fence(fence_id),
            ) as (tx, _):
                if retention is not None:
                    with ExitStack() as fences:
                        scope = self._lock_retention_scope(scoped, session_id, retention)
                        self._check_retention_scope(
                            scoped, scope, retention, authority, fences, objects=objects, deadline_ns=fence_deadline
                        )
                require_root()
                if issuer is not None:
                    existing = scoped._tombstone(session_id)
                    if existing is not None and existing.actor != actor:
                        raise ContentCleanupUnavailable("PostgreSQL erasure requires the original signed deletion actor")
                begin = scoped.begin_forget if operation == "forget" else scoped.begin_purge
                begin(
                    session_id,
                    actor,
                    bound_signer=authority.bound,
                    verifier=authority.verifier,
                    allow_unsigned=False,
                    _outer_tx=tx,
                )

        def reserve_exact_retirement() -> Callable[[], None]:
            settle = reserve_retirement(session_id, key_id, tombstone.signature, fence_id)

            def settle_erasure() -> None:
                if issuer is not None and evidence is not None:
                    issuer.release_erased_owners(tenant_id, session_id, erasure_id)
                settle()

            return settle_erasure

        with root._object_publication_atomic(
            objects.journal,
            content_digest=content_digest,
            deadline_ns=clock() + 5_000_000_000,
            clock_ns=clock,
            check_activation=check_activation,
            reserve_publication=reserve_exact_retirement,
        ) as (tx, check_publication):
            if retention is not None:
                scope = self._lock_retention_scope(scoped, session_id, retention)
                self._require_retention_resume(scoped, scope[-1], actor)
                terminal = scope[-1].deletion_state == "forgotten"
            if not terminal or operation == "forget":
                require_root()
            (tombstone,) = self._verify_scope_evidence(
                scoped,
                tenant_id,
                session_id,
                (session_id,),
                require_present=not terminal or operation == "forget",
                expected_states={"forgotten"} if terminal and operation == "forget" else {expected_state},
                require_complete=terminal,
                authority=authority,
            )
            if tombstone.actor != actor or (not terminal and tombstone.state is not TombstoneState.PENDING):
                raise ContentCleanupUnavailable("PostgreSQL exact key retirement requires the original pending deletion")
            erasure_id = _erasure_id(session_id, tombstone.signature)
            evidence = issuer.erasure_evidence(tenant_id, session_id, erasure_id) if issuer is not None else None
            rows = scoped._rows(
                "SELECT key_id,provider_id,state FROM sk_session_key WHERE tenant_id=%s AND session_id=%s FOR UPDATE", args
            )
            if evidence is not None and not rows:
                key_id, _ = evidence
                self._verify_content_erased(scoped, tenant_id, (session_id,))
            elif len(rows) == 1 and rows[0][1] == provider.provider_id and rows[0][2] in {"active", "destroying"}:
                (key_id, _, _) = rows[0]
            else:
                raise ContentCleanupUnavailable("PostgreSQL exact key retirement requires its owned SQL key")
            if (
                not key_id.startswith(objects._key_prefix())
                or (terminal and (rows or evidence is None))
                or (evidence is not None and evidence[0] != key_id)
            ):
                raise ContentCleanupUnavailable("external key retirement requires its matching journal")
            sql_content = scoped._rows(
                "SELECT content_id,key_id,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s", args
            )
            with _journal_key_access():
                allocations = journal.scoped_allocations(tenant_id, (session_id,))
            confirmed_locators = set()
            for allocation in allocations:
                owner = allocation.owner
                if owner is None or (
                    owner.tenant_id,
                    owner.session_id,
                    owner.admission_session_id,
                    owner.admission_id,
                    owner.provider_instance_id,
                    owner.key_id,
                ) != (tenant_id, session_id, session_id, "session/create", objects.provider_instance_id, key_id):
                    raise ContentCleanupUnavailable("PostgreSQL deletion inventory has an inconsistent owner")
                if allocation.put_confirmed:
                    confirmed_locators.add((owner.content_id, owner.key_id, _LOCATOR_VERSION + allocation.allocation_id))
            if evidence is None and not set(sql_content).issubset(confirmed_locators):
                raise ContentCleanupUnavailable("PostgreSQL deletion inventory is missing a confirmed primary locator")
            unknown_put = any(not allocation.put_confirmed for allocation in allocations)
            with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, deadline_clock):

                def check_fence() -> None:
                    check_publication()
                    check_activation()
                    tx._check_external_budget(deadline, deadline_clock)

                check_fence()
                issuer_deadline = None
                proven_absent: frozenset[bytes] = frozenset()
                if issuer is not None and not unknown_put and (evidence is None or allocations):
                    assert isinstance(adapter, S3CiphertextStore)
                    issuer_deadline = adapter._transport_deadline(deadline, deadline_clock)
                    try:
                        proven_absent = issuer.require_retired_inventory(
                            tenant_id, session_id, allocations, deadline_ns=issuer_deadline
                        )
                        adapter._require_unversioned(issuer_deadline)
                    except ContentUnavailable as exc:
                        raise ContentCleanupUnavailable("PostgreSQL ciphertext retirement is unconfirmed") from exc
                    check_fence()
                if evidence is None:
                    with provider._try_exact_key_state(), _journal_key_access():
                        retired = objects._retire_root_key(
                            provider, tenant_id, session_id, key_id, journal=journal, check_fence=check_fence
                        )
                        check_fence()
                        objects._verify_retired_key(provider, retired)
                    if issuer is not None and issuer_deadline is not None:
                        assert isinstance(journal, PostgresAllocationJournal)
                        assert retired.evidence_id is not None
                        try:
                            for allocation in allocations:
                                if allocation.delete_confirmed and allocation.allocation_id in proven_absent:
                                    continue
                                check_fence()
                                claim = journal.claim_bound(allocation)
                                if claim is None:
                                    raise ContentCleanupUnavailable("PostgreSQL deletion lost its exact object claim")
                                issuer.erase_retired_object(claim.allocation_id, deadline_ns=issuer_deadline)
                                check_fence()
                                journal.confirm_bound_delete(claim)
                            issuer.record_erasure(
                                tenant_id, session_id, erasure_id, key_id=key_id, evidence_id=retired.evidence_id
                            )
                        except ContentUnavailable as exc:
                            raise ContentCleanupUnavailable("PostgreSQL ciphertext erasure is unconfirmed") from exc
                        evidence = (key_id, retired.evidence_id)
                    elif scoped._rows(
                        "UPDATE sk_session_key SET state='destroying' WHERE tenant_id=%s AND session_id=%s AND key_id=%s "
                        "RETURNING key_id",
                        (*args, key_id),
                    ) != [(key_id,)]:
                        raise ContentCleanupUnavailable("PostgreSQL exact key retirement lost its owned SQL key")
                if evidence is not None:
                    assert issuer is not None and isinstance(journal, PostgresAllocationJournal)
                    intent = _ExactKeyIntent(
                        key_id, objects.provider_instance_id, tenant_id, session_id, session_id, "session/create"
                    )
                    if provider._verify_exact_retirement(intent) != evidence[1]:
                        raise ContentCleanupUnavailable("PostgreSQL erasure key retirement evidence changed")
                    check_fence()
                    if not terminal:
                        locators = {
                            (locator[1:], objects._owner(intent, content_id))
                            for content_id, content_key, locator in sql_content
                            if content_key == key_id
                            and isinstance(locator, bytes)
                            and len(locator) == 33
                            and locator.startswith(_LOCATOR_VERSION)
                        }
                        if len(locators) != len(sql_content):
                            raise ContentCleanupUnavailable("PostgreSQL primary locators changed after erasure")
                        issuer.require_erased_locators(tenant_id, session_id, locators)
                        confirmed = journal.scoped_allocations(tenant_id, (session_id,))
                        journal.release_confirmed_scope(intent, evidence[1], confirmed)
                        for table in ("sk_content_link", "sk_content", "sk_session_key"):
                            scoped._rows(f"DELETE FROM {table} WHERE tenant_id=%s AND session_id=%s", args)
                        complete = scoped.complete_forget if operation == "forget" else scoped.complete_purge
                        complete(session_id)
                    elif allocations or journal.scoped_key_intents(tenant_id, (session_id,)):
                        raise ContentCleanupUnavailable("PostgreSQL complete deletion retained journal ownership")
                    if operation == "forget":
                        self._verify_forget_outcome(scoped, tenant_id, session_id, (session_id,), authority)
                    else:
                        self._verify_purge_outcome(scoped, tenant_id, session_id, (session_id,), authority)
                check_fence()
        if evidence is not None:
            return DeletionReceipt(operation, session_id, (session_id,), authority.authenticity)
        if unknown_put:
            raise ContentCleanupUnavailable("PostgreSQL deletion inventory has an unconfirmed ciphertext PUT")
        raise ContentCleanupUnavailable("external ciphertext erasure is pending terminal storage evidence")

    def _delete_registered_postgres_subtree(
        self,
        scoped: SQLStore,
        root: SDKPostgresStore,
        session_id: str,
        actor: Principal,
        authority: _Authority,
        operation: Literal["forget", "purge"],
        objects: _PostgresObjectContent,
        provider: LocalKeyProvider,
        journal: PostgresAllocationJournal,
        issuer: _SQLiteAllocationIssuer,
        *,
        retention: _Retention | None = None,
    ) -> DeletionReceipt:
        storage = objects.objects
        reserve_fence, reserve_retirement = objects.reserve_deletion_fence, objects.reserve_subtree_retirement
        if not isinstance(storage, S3CiphertextStore) or reserve_fence is None or reserve_retirement is None:
            raise ContentCleanupUnavailable("PostgreSQL subtree erasure requires generation reservations")
        tenant_id, clock = scoped.tenant_id, objects.clock_ns
        expected = "forgetting" if operation == "forget" else "purging"
        fence_id = canonical_json_bytes(
            ["session/deletion-fence", operation, session_id, canonical_json_sha256(actor.to_dict())]
        ).decode()

        @contextmanager
        def publication(reserve: Callable[[], Callable[[], None]]):
            deadline = clock() + 5_000_000_000
            if not objects._publication_lock.acquire(timeout=0.25):
                raise _ObjectPublicationBusy("object publication is busy for this tenant")
            try:
                with root._object_publication_atomic(
                    objects.journal,
                    content_digest=objects._binding_digest(),
                    deadline_ns=deadline,
                    clock_ns=clock,
                    check_activation=lambda: objects.check_activation(root, provider),
                    reserve_publication=reserve,
                ) as transaction:
                    yield transaction
            finally:
                objects._publication_lock.release()

        args = (tenant_id, session_id)
        state = scoped._rows("SELECT deletion_state FROM sk_session WHERE tenant_id=%s AND session_id=%s", args)
        terminal_state = [("forgotten",)] if operation == "forget" else []
        if state not in ([(expected,)], terminal_state):
            with publication(lambda: reserve_fence(fence_id)) as (tx, _):
                scope = (
                    scoped._deletion_scope(session_id)
                    if retention is None
                    else self._lock_retention_scope(scoped, session_id, retention)
                )
                if retention is not None:
                    with ExitStack() as fences:
                        self._check_retention_scope(
                            scoped, scope, retention, authority, fences, objects=objects, deadline_ns=clock() + 1_000_000_000
                        )
                preservable_states = {"forgotten"} if operation == "forget" else {"forgotten", "purging"}
                preserved = {}
                for row in scope:
                    existing = scoped._tombstone(row.session_id, for_update=True)
                    if existing is not None and (existing.actor, existing.scope_root_session_id) != (actor, session_id):
                        if (
                            row.session_id == session_id
                            or row.deletion_state not in preservable_states
                            or existing.state is not TombstoneState.COMPLETE
                            or existing.scope_root_session_id == session_id
                        ):
                            raise ContentCleanupUnavailable(
                                "PostgreSQL subtree erasure requires its original signed scope and actor"
                            )
                        preserved[row.session_id] = existing
                if preserved:
                    with _journal_key_access():
                        prior = self._prepare_postgres_subtree_erasure(
                            scoped,
                            objects,
                            provider,
                            journal,
                            issuer,
                            tuple(preserved.values()),
                            root._restore_key_admissions(set(preserved)),
                        )
                    self._require_inherited_postgres_erasure(scoped, issuer, prior, preserved)
                begin = scoped.begin_forget if operation == "forget" else scoped.begin_purge
                begin(
                    session_id,
                    actor,
                    bound_signer=authority.bound,
                    verifier=authority.verifier,
                    allow_unsigned=False,
                    _outer_tx=tx,
                    _preserved_tombstones=preserved,
                )

        members: tuple[_PostgresErasureMember, ...]
        scope_digest: str

        def reserve() -> Callable[[], None]:
            settle = reserve_retirement(session_id, scope_digest, fence_id)

            def settle_subtree() -> None:
                for item in members:
                    if item.owner.session_id not in preserved:
                        issuer.release_erased_owners(tenant_id, item.owner.session_id, item.operation, owned_only=True)
                settle()

            return settle_subtree

        with publication(reserve) as (tx, check_publication), _journal_key_access():
            scope = (
                scoped._deletion_scope(session_id)
                if retention is None
                else self._lock_retention_scope(scoped, session_id, retention)
            )
            if retention is not None:
                self._require_retention_resume(scoped, scope[-1], actor)
            state = next((row.deletion_state for row in scope if row.session_id == session_id), None)
            terminal = state == ("forgotten" if operation == "forget" else None)
            ids = tuple(row.session_id for row in scope)
            if terminal and not scope:
                ids = self._postgres_purge_tombstone_ids(scoped, issuer, session_id)
                if not ids:
                    raise Conflict("session not found in tenant")
            expected_states = {"forgotten" if terminal else expected}
            if operation == "forget":
                expected_states.add("forgotten")
            tombstones = self._verify_scope_evidence(
                scoped,
                tenant_id,
                session_id,
                ids,
                require_present=bool(scope) or operation == "forget",
                expected_states=expected_states,
                require_complete=terminal,
                authority=authority,
            )
            required = TombstoneState.COMPLETE if terminal else TombstoneState.PENDING
            preserved = {}
            for item in tombstones:
                if item.scope_root_session_id == session_id and (item.actor, item.state) == (actor, required):
                    continue
                if item.scope_root_session_id == session_id or item.state is not TombstoneState.COMPLETE:
                    raise ContentCleanupUnavailable("PostgreSQL subtree erasure requires its original signed scope and actor")
                preserved[item.session_id] = item
            if operation == "forget" and not terminal:
                forgotten = {row.session_id for row in scope if row.deletion_state == "forgotten"}
                if preserved.keys() != forgotten:
                    raise LedgerIntegrityError("PostgreSQL forget did not retain its independently forgotten descendants")
            admissions = root._restore_key_admissions(set(ids)) if scope else {}
            members = self._prepare_postgres_subtree_erasure(
                scoped,
                objects,
                provider,
                journal,
                issuer,
                tombstones,
                admissions,
            )
            self._require_inherited_postgres_erasure(scoped, issuer, members, preserved)
            if terminal and not scope:
                members = self._order_purged_subtree(scoped, session_id, members)
                ids = tuple(item.owner.session_id for item in members)
            scope_digest = _postgres_subtree_erasure_digest(members)
            root_operation = next(item.operation for item in members if item.owner.session_id == session_id)
            if terminal:
                issuer.require_subtree_erasure(
                    tenant_id, session_id, root_operation, scope_digest, terminal=True, inherited=tuple(preserved)
                )
            with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, deadline_clock):

                def check_fence() -> None:
                    check_publication()
                    objects.check_activation(root, provider)
                    tx._check_external_budget(deadline, deadline_clock)

                transport_deadline = storage._transport_deadline(deadline, deadline_clock)
                check_fence()
                storage._require_unversioned(transport_deadline)
                proven_absent = issuer.require_retired_inventory(
                    tenant_id,
                    ids,
                    tuple(row for item in members for row in item.allocations),
                    released_journal=tuple(item.owner.session_id for item in members if item.key is None),
                    deadline_ns=transport_deadline,
                )
                if not terminal:
                    issuer.require_subtree_erasure(
                        tenant_id, session_id, root_operation, scope_digest, terminal=False, inherited=tuple(preserved)
                    )
                for item in members:
                    check_fence()
                    if not terminal and item.owner.session_id not in preserved:
                        self._erase_postgres_subtree_member(
                            item,
                            scoped,
                            objects,
                            provider,
                            journal,
                            issuer,
                            proven_absent,
                            transport_deadline,
                            check_fence,
                        )
                if not terminal:
                    if journal.scoped_allocations(tenant_id, ids) or journal.scoped_key_intents(tenant_id, ids):
                        raise ContentCleanupUnavailable("PostgreSQL subtree retained external journal ownership")
                    if operation == "forget":
                        scoped.complete_forget(session_id, _preserved_tombstones=preserved)
                    elif scoped.complete_purge(session_id, _preserved_tombstones=preserved) != ids:
                        raise LedgerIntegrityError("purge completion returned a different session scope")
                if operation == "forget":
                    self._verify_forget_outcome(scoped, tenant_id, session_id, ids, authority)
                else:
                    self._verify_purge_outcome(scoped, tenant_id, session_id, ids, authority)
                check_fence()
        receipt_ids = tuple(sorted(ids)) if operation == "purge" else ids
        return DeletionReceipt(operation, session_id, receipt_ids, authority.authenticity)

    @staticmethod
    def _postgres_purge_tombstone_ids(scoped: SQLStore, issuer: _SQLiteAllocationIssuer, root: str) -> tuple[str, ...]:
        own = {
            sid
            for (sid,) in scoped._rows(
                "SELECT session_id FROM sk_tombstone WHERE tenant_id=%s AND scope_root_session_id=%s", (scoped.tenant_id, root)
            )
        }
        inherited = issuer.inherited_erasure_members(scoped.tenant_id, root)
        if own.intersection(inherited):
            raise ContentCleanupUnavailable("PostgreSQL purge repeated an inherited tombstone")
        return tuple(sorted(own.union(inherited)))

    def _require_inherited_postgres_erasure(
        self,
        scoped: SQLStore,
        issuer: _SQLiteAllocationIssuer,
        members: tuple[_PostgresErasureMember, ...],
        preserved: dict[str, ForgetTombstone],
    ) -> None:
        by_id = {member.owner.session_id: member for member in members}
        by_scope: dict[str, list[_PostgresErasureMember]] = {}
        for sid, tombstone in preserved.items():
            by_scope.setdefault(tombstone.scope_root_session_id, []).append(by_id[sid])
        for root, group in by_scope.items():
            anchor = next((member for member in group if member.owner.session_id == root), None)
            if anchor is None:
                raise ContentCleanupUnavailable("PostgreSQL preserved tombstones lack their original scope root")
            inherited = issuer.inherited_erasure_members(scoped.tenant_id, root)
            if any(sid not in preserved or preserved[sid].scope_root_session_id == root for sid in inherited):
                raise ContentCleanupUnavailable("PostgreSQL previously inherited erasure is outside its signed scope")
            original = (*group, *(by_id[sid] for sid in inherited))
            self._order_purged_subtree(scoped, root, original)
            issuer.require_subtree_erasure(
                scoped.tenant_id,
                root,
                anchor.operation,
                _postgres_subtree_erasure_digest(original),
                terminal=True,
                inherited=inherited,
            )

    @staticmethod
    def _order_purged_subtree(
        scoped: SQLStore, root: str, members: tuple[_PostgresErasureMember, ...]
    ) -> tuple[_PostgresErasureMember, ...]:
        parents = {
            item.owner.session_id: (
                None if item.owner.admission_root_id == item.owner.session_id else item.owner.admission_root_id
            )
            for item in members
        }
        depths = {root: 0}
        root_parent = parents[root]
        if root_parent is not None and (
            root_parent in parents
            or not scoped._rows(
                "SELECT session_id FROM sk_session WHERE tenant_id=%s AND session_id=%s "
                "UNION SELECT session_id FROM sk_tombstone WHERE tenant_id=%s AND session_id=%s AND state='complete'",
                (scoped.tenant_id, root_parent, scoped.tenant_id, root_parent),
            )
        ):
            raise ContentCleanupUnavailable("PostgreSQL purged subtree root lacks its exact parent")
        for session_id in parents:
            current = session_id
            chain = []
            seen = set()
            while current not in depths:
                if current in seen or (parent := parents.get(current)) is None:
                    raise ContentCleanupUnavailable("PostgreSQL purged subtree has inconsistent child ancestry")
                seen.add(current)
                chain.append(current)
                current = parent
            for child in reversed(chain):
                depths[child] = depths[current] + 1
                current = child
        return tuple(sorted(members, key=lambda item: (-depths[item.owner.session_id], item.owner.session_id)))

    @staticmethod
    def _prepare_postgres_subtree_erasure(
        scoped: SQLStore,
        objects: _PostgresObjectContent,
        provider: LocalKeyProvider,
        journal: PostgresAllocationJournal,
        issuer: _SQLiteAllocationIssuer,
        tombstones: tuple[ForgetTombstone, ...],
        admissions: dict[str, tuple[str, str]],
    ) -> tuple[_PostgresErasureMember, ...]:
        tenant_id = scoped.tenant_id
        ids = tuple(item.session_id for item in tombstones)
        allocations: dict[str, list[Allocation]] = {sid: [] for sid in ids}
        keys: dict[str, KeyIntent] = {}
        for row in journal.scoped_allocations(tenant_id, ids):
            if row.owner is None or row.owner.session_id not in allocations or not row.put_confirmed:
                raise ContentCleanupUnavailable("PostgreSQL subtree has unconfirmed or out-of-scope ciphertext")
            allocations[row.owner.session_id].append(row)
        for row in journal.scoped_key_intents(tenant_id, ids):
            sid = row.intent.session_id
            if sid not in allocations or sid in keys:
                raise ContentCleanupUnavailable("PostgreSQL subtree has an unexpected journal key")
            keys[sid] = row

        members = []
        with provider._try_exact_key_state():
            for tombstone in tombstones:
                sid = tombstone.session_id
                args = tenant_id, sid
                complete = tombstone.state is TombstoneState.COMPLETE
                operation = _erasure_id(sid, tombstone.signature)
                evidence = issuer.erasure_owner_evidence(tenant_id, sid, operation)
                sql_keys = scoped._rows(
                    "SELECT key_id,provider_id,state FROM sk_session_key WHERE tenant_id=%s AND session_id=%s FOR UPDATE", args
                )
                key_id = sql_keys[0][0] if sql_keys else evidence[0] if evidence else ""
                exact_key = keys.get(sid)
                if (
                    not key_id.startswith(objects._key_prefix())
                    or (sql_keys and sql_keys != [(key_id, provider.provider_id, "active")])
                    or (evidence is not None and evidence[0] != key_id)
                    or (complete and (sql_keys or exact_key is not None or allocations[sid]))
                ):
                    raise ContentCleanupUnavailable("PostgreSQL subtree exact key does not match its primary")
                lineage = admissions.get(sid, evidence[2] if evidence else None) or (sid, "session/create")
                child_admission = lineage if lineage[0] != sid else None
                if evidence is not None and evidence[2] != child_admission:
                    raise ContentCleanupUnavailable("PostgreSQL subtree retirement does not match its signed child admission")
                intent = _ExactKeyIntent(key_id, objects.provider_instance_id, tenant_id, sid, *lineage)
                retired = provider._verify_exact_retirement(intent, require_owned=True)
                evidence_id = evidence[1] if evidence is not None else None
                if evidence is not None and retired != evidence_id:
                    raise ContentCleanupUnavailable("PostgreSQL subtree retirement does not match its key provider")
                if exact_key is None:
                    if evidence is None or allocations[sid]:
                        raise ContentCleanupUnavailable("PostgreSQL subtree lacks its exact journal key or retirement receipt")
                elif (
                    exact_key.intent != intent
                    or exact_key.state == "reserved"
                    or (exact_key.state == "allocating" and retired is not None)
                    or (exact_key.state == "retired" and exact_key.evidence_id != retired)
                    or (evidence is not None and exact_key.state != "retired")
                ):
                    raise ContentCleanupUnavailable("PostgreSQL subtree journal key does not match its signed admission")

                sql_content = scoped._rows(
                    "SELECT content_id,key_id,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s", args
                )
                locators: set[tuple[bytes, AllocationOwner]] = set()
                for content_id, content_key, locator in sql_content:
                    if (
                        content_key != key_id
                        or not isinstance(locator, bytes)
                        or len(locator) != 33
                        or not locator.startswith(_LOCATOR_VERSION)
                    ):
                        raise ContentCleanupUnavailable("PostgreSQL subtree primary has a malformed exact locator")
                    locators.add((locator[1:], objects._owner(intent, content_id)))
                journal_locators = set()
                for row in allocations[sid]:
                    if row.owner is None or row.owner != objects._owner(intent, row.owner.content_id):
                        raise ContentCleanupUnavailable("PostgreSQL subtree ciphertext does not match its signed admission")
                    if evidence is not None and not row.delete_confirmed:
                        raise ContentCleanupUnavailable("PostgreSQL subtree retirement retained unconfirmed ciphertext")
                    journal_locators.add((row.allocation_id, row.owner))
                if evidence is not None:
                    issuer.require_erased_locators(tenant_id, sid, locators)
                elif not locators.issubset(journal_locators):
                    raise ContentCleanupUnavailable("PostgreSQL subtree primary lacks a confirmed ciphertext locator")
                members.append(_PostgresErasureMember(operation, intent, exact_key, tuple(allocations[sid]), evidence_id))
        return tuple(members)

    @staticmethod
    def _erase_postgres_subtree_member(
        item: _PostgresErasureMember,
        scoped: SQLStore,
        objects: _PostgresObjectContent,
        provider: LocalKeyProvider,
        journal: PostgresAllocationJournal,
        issuer: _SQLiteAllocationIssuer,
        proven_absent: frozenset[bytes],
        deadline: int,
        check_fence: Callable[[], None],
    ) -> None:
        owner = item.owner
        evidence_id = item.evidence_id
        confirmed = []
        if evidence_id is None:
            assert item.key is not None
            with provider._try_exact_key_state():
                retired = objects._retire(provider, item.key, journal=journal, check_fence=check_fence)
                objects._verify_retired_key(provider, retired)
            evidence_id = retired.evidence_id
            assert evidence_id is not None
            for row in item.allocations:
                check_fence()
                if row.delete_confirmed and row.allocation_id in proven_absent:
                    confirmed.append(row)
                    continue
                claim = journal.claim_bound(row)
                if claim is None:
                    raise ContentCleanupUnavailable("PostgreSQL subtree lost its exact ciphertext claim")
                issuer.erase_retired_object(row.allocation_id, deadline_ns=deadline)
                check_fence()
                confirmed.append(journal.confirm_bound_delete(claim))
            issuer.record_erasure(
                owner.tenant_id,
                owner.session_id,
                item.operation,
                key_id=owner.key_id,
                evidence_id=evidence_id,
                owned_only=True,
                child_admission=None
                if owner.admission_root_id == owner.session_id
                else (
                    owner.admission_root_id,
                    owner.admission_id,
                ),
            )
        else:
            if any(row.allocation_id not in proven_absent for row in item.allocations):
                raise ContentCleanupUnavailable("PostgreSQL subtree issuer lacks confirmed ciphertext absence")
            confirmed.extend(item.allocations)
        check_fence()
        journal.release_confirmed_scope(owner, evidence_id, tuple(confirmed), owned_only=True)
        for table in ("sk_content_link", "sk_content", "sk_session_key"):
            scoped._rows(f"DELETE FROM {table} WHERE tenant_id=%s AND session_id=%s", (owner.tenant_id, owner.session_id))

    def _verify_forget_outcome(
        self,
        scoped: SQLStore,
        tenant_id: str,
        root_session_id: str,
        session_ids: tuple[str, ...],
        authority: _Authority,
    ) -> None:
        self._verify_scope_evidence(
            scoped,
            tenant_id,
            root_session_id,
            session_ids,
            require_present=True,
            expected_states={"forgotten"},
            require_complete=True,
            authority=authority,
        )
        self._verify_content_erased(scoped, tenant_id, session_ids)

    def _verify_purge_outcome(
        self,
        scoped: SQLStore,
        tenant_id: str,
        root_session_id: str,
        session_ids: tuple[str, ...],
        authority: _Authority,
    ) -> None:
        self._verify_scope_evidence(
            scoped,
            tenant_id,
            root_session_id,
            session_ids,
            require_present=False,
            expected_states={"purging"},
            require_complete=True,
            authority=authority,
        )
        counts = self._count_rows_for_sessions(scoped, tenant_id, PURGE_DELETE_TABLES, session_ids)
        for table, count in counts.items():
            if count:
                raise LedgerIntegrityError(f"purge left {table} rows for a fenced session")

    def forget_session(
        self,
        tenant_id: str,
        session_id: str,
        *,
        actor: Principal,
        authorize: SessionResourceAuthorization | None = None,
    ) -> DeletionReceipt:
        """Destroy one session key/content after fencing its complete subtree.

        A service or agent Principal selects the trusted service API. A user-facing
        caller must also supply the resource hook; denial fails before any
        tenant-scoped store access.
        """
        authorize_session_resource_access(
            tenant_id=tenant_id,
            session_id=session_id,
            actor=actor,
            authorize=authorize,
            action="forget",
        )
        scoped = self._scoped(tenant_id)
        authority = self._authority(scoped)
        self._require_sqlite_erasure_authority(scoped, authority)
        registered = self._delete_registered_postgres_root(scoped, tenant_id, session_id, actor, authority, "forget")
        if registered is not None:
            return registered
        session_ids = scoped.begin_forget(
            session_id,
            actor,
            bound_signer=authority.bound,
            verifier=authority.verifier,
            allow_unsigned=authority.allow_unsigned,
        )
        return self._finish_forget(scoped, tenant_id, session_id, session_ids, authority)

    def forget_expired_sessions(
        self,
        tenant_id: str,
        *,
        retention_days: int,
        actor: Principal,
        authorize: SessionResourceAuthorization,
        limit: int = 100,
        after: str | None = None,
    ) -> tuple[tuple[DeletionReceipt, ...], str | None]:
        """Run one host-scheduled page of signed retention for one tenant."""
        if type(retention_days) is not int or retention_days <= 0:
            raise ValueError("retention days must be a positive number of whole days")
        if type(limit) is not int or not 0 < limit <= 100:
            raise ValueError("retention page size must be between 1 and 100")
        if not isinstance(actor, Principal) or actor.subject_kind != "service" or actor.tenant_id != tenant_id:
            raise PermissionError("retention requires a tenant-bound service principal")
        if not callable(authorize):
            raise PermissionError("retention requires a host authorization policy")
        scoped = self._scoped(tenant_id)
        authority = self._authority(scoped)
        if scoped._ledger_integrity_mode() != "signed" or authority.allow_unsigned:
            raise DeletionSignerUnavailable("retention requires signed ledger admission and deletion")
        root = _root_store(scoped)
        binding = content_runtime_binding_for(scoped)
        installation = root._object_installation() if isinstance(root, (SQLiteStore, PostgresStore)) else None
        if binding is None or installation is None or (binding._object_content is None) != (installation[1] is None):
            raise ContentCleanupUnavailable("retention requires the installed content binding")
        objects = binding._object_content
        if objects is not None:
            _verify_content_binding(root, binding)
            adapter = objects.objects
            if (
                not isinstance(adapter, S3CiphertextStore)
                or not adapter._has_retirement_inventory
                or not isinstance(binding.key_provider, LocalKeyProvider)
                or (
                    isinstance(objects, _PostgresObjectContent)
                    and (
                        objects.journal._key_retirement_journal is None
                        or objects.reserve_deletion_fence is None
                        or objects.reserve_key_retirement is None
                        or objects.pending_key_retirement is None
                    )
                )
                or (
                    isinstance(objects, _SQLiteObjectContent)
                    and (
                        not isinstance(root, SDKSQLiteStore)
                        or root._current_issuer is not adapter._issuer
                        or not isinstance(objects.journal, SQLiteAllocationJournal)
                    )
                )
            ):
                raise ContentCleanupUnavailable("retention requires registered terminal object erasure capability")
        cutoff = max(-1, scoped._now() - retention_days * 86_400_000)
        actor_bytes = canonical_json_bytes(actor.to_dict(), "retention actor")
        pending = (
            objects.pending_key_retirement()
            if isinstance(objects, _PostgresObjectContent) and objects.pending_key_retirement is not None
            else None
        )
        pending_session, pending_signature = (pending[0], b64decode(pending[1], validate=True)) if pending else (None, None)
        pending_subtree = (
            objects.pending_subtree_retirement()
            if isinstance(objects, _PostgresObjectContent) and objects.pending_subtree_retirement is not None
            else None
        )
        candidates = scoped._rows(
            """
            SELECT s.session_id FROM sk_session s
            WHERE s.tenant_id=%s AND (%s OR s.session_id>%s)
              AND ((s.deletion_state='live' AND s.created_ms<=%s AND s.phase IN ('idle','closed'))
                OR EXISTS (
                    SELECT 1 FROM sk_tombstone t WHERE t.tenant_id=s.tenant_id AND t.session_id=s.session_id
                        AND t.scope_root_session_id=s.session_id AND t.actor=%s
                        AND ((s.deletion_state='forgetting' AND t.state='pending')
                            OR (s.deletion_state='forgotten' AND t.state='complete'
                                AND ((s.session_id=%s AND t.signature=%s) OR s.session_id=%s)))
                ))
            ORDER BY s.session_id LIMIT %s
            """,
            (
                tenant_id,
                after is None,
                after or "",
                cutoff,
                actor_bytes,
                pending_session,
                pending_signature,
                pending_subtree,
                limit,
            ),
        )
        receipts = []
        for (session_id,) in candidates:
            if authorize(actor, session_id, "forget") is not True:
                continue
            member_ids = tuple(row.session_id for row in scoped._deletion_scope(session_id, lock=False))
            if not member_ids or any(sid != session_id and authorize(actor, sid, "forget") is not True for sid in member_ids):
                continue
            retention = _Retention(cutoff, member_ids, installation[0])
            if isinstance(objects, _PostgresObjectContent):
                try:
                    receipt = self._delete_registered_postgres_root(
                        scoped, tenant_id, session_id, actor, authority, "forget", retention=retention
                    )
                except (_RetentionSkipped, _ObjectPublicationBusy, _RestorePublicationBusy):
                    continue
                if receipt is None:
                    raise ContentCleanupUnavailable("retention lost its registered PostgreSQL erasure capability")
                receipts.append(receipt)
                continue
            try:
                with ExitStack() as fences, scoped._transaction() as owns_commit:
                    if not owns_commit:
                        raise RuntimeError("retention requires a store-owned deletion fence transaction")
                    scope = self._lock_retention_scope(scoped, session_id, retention)
                    if scope[-1].deletion_state == "live":
                        deadline = root.clock.monotonic_ns() + 1_000_000_000 if isinstance(root, SQLiteStore) else 0
                        preserved = self._check_retention_scope(
                            scoped, scope, retention, authority, fences, objects=objects, deadline_ns=deadline
                        )
                        if (
                            scoped.begin_forget(
                                session_id,
                                actor,
                                bound_signer=authority.bound,
                                verifier=authority.verifier,
                                allow_unsigned=False,
                                _preserved_tombstones=preserved,
                            )
                            != member_ids
                        ):
                            raise Conflict("retention scope changed while writing the deletion fence")
                        if objects is None:
                            for sid in member_ids:
                                if sid in preserved:
                                    continue
                                if scoped._rows(
                                    "UPDATE sk_session_key SET state='destroying' WHERE tenant_id=%s AND session_id=%s "
                                    "AND state='active' RETURNING session_id",
                                    (tenant_id, sid),
                                ) != [(sid,)]:
                                    raise Conflict("retention lost an active session key")
                    elif scope[-1].deletion_state == "forgetting":
                        self._require_retention_resume(scoped, scope[-1], actor)
                    else:
                        continue
            except _RetentionSkipped:
                continue
            receipts.append(self._finish_forget(scoped, tenant_id, session_id, member_ids, authority))
        return tuple(receipts), candidates[-1][0] if len(candidates) == limit else None

    @staticmethod
    def _lock_retention_scope(scoped: SQLStore, session_id: str, retention: _Retention) -> tuple[DeletionScopeEntry, ...]:
        if isinstance(scoped, PostgresStore) and scoped._one("SHOW transaction_isolation") != ("read committed",):
            raise ContentCleanupUnavailable("PostgreSQL retention requires READ COMMITTED")
        scope = scoped._deletion_scope(session_id, skip_locked=True)
        if tuple(row.session_id for row in scope) != retention.session_ids:
            raise _RetentionSkipped
        # A concurrent admission can commit between the recursive read and the row locks.
        if scope != scoped._deletion_scope(session_id, lock=False):
            raise _RetentionSkipped
        return scope

    @staticmethod
    def _require_retention_resume(scoped: SQLStore, root: DeletionScopeEntry, actor: Principal) -> None:
        if root.deletion_state not in {"forgetting", "forgotten"}:
            raise _RetentionSkipped
        tombstone = scoped._tombstone(root.session_id, for_update=True)
        if tombstone is None or (tombstone.scope_root_session_id, tombstone.actor) != (root.session_id, actor):
            # An earlier ancestor candidate can already have completed this descendant.
            raise _RetentionSkipped

    def _check_retention_scope(
        self,
        scoped: SQLStore,
        scope: tuple[DeletionScopeEntry, ...],
        retention: _Retention,
        authority: _Authority,
        fences: ExitStack,
        *,
        objects: _PostgresObjectContent | _SQLiteObjectContent | None,
        deadline_ns: int,
    ) -> dict[str, ForgetTombstone]:
        root = scope[-1]
        if root.deletion_state != "live" or not try_retention_fork_fences(
            scoped, retention.session_ids, retention.database_id, fences
        ):
            raise _RetentionSkipped
        if root.parent_session_id is not None:
            lock = scoped.lock_clause + " SKIP LOCKED" if scoped.lock_clause else ""
            # The parent driver may read the live child twice under its own execution lease.
            if scoped._rows(
                "SELECT 1 FROM sk_session WHERE tenant_id=%s AND session_id=%s AND deletion_state='live' "
                f"AND (lease_owner IS NULL OR lease_until_ms<=({scoped.clock_sql})){lock}",
                (scoped.tenant_id, root.parent_session_id),
            ) != [(1,)]:
                raise _RetentionSkipped
        preserved = {}
        members_by_id = {entry.session_id: entry for entry in scope}
        for entry in scope:
            sid = entry.session_id
            if entry.deletion_state == "forgotten":
                tombstone = scoped._tombstone(sid, for_update=True)
                if (
                    tombstone is None
                    or tombstone.state is not TombstoneState.COMPLETE
                    or (tombstone.final_seq, tombstone.chain_digest)
                    != (entry.head_seq, scoped._chain_anchor(sid, entry.head_seq))
                    or not self._scope_root_is_ancestor(sid, tombstone.scope_root_session_id, members_by_id)
                ):
                    raise _RetentionSkipped
                scoped._verify_tombstone_object(tombstone, authority.verifier, allow_unsigned=False)
                self._verify_content_erased(scoped, scoped.tenant_id, (sid,))
                preserved[sid] = tombstone
            elif entry.deletion_state != "live" or not (
                self._retention_eligible(scoped, sid, retention.cutoff)
                if objects is None
                else self._retention_eligible(scoped, sid, retention.cutoff, objects=objects)
            ):
                raise _RetentionSkipped
        if objects is not None and not self._retention_objects_ready(scoped, scope, objects, deadline_ns):
            raise _RetentionSkipped
        return preserved

    @staticmethod
    def _retention_eligible(
        scoped: SQLStore,
        session_id: str,
        cutoff: int,
        *,
        objects: _PostgresObjectContent | _SQLiteObjectContent | None = None,
    ) -> bool:
        # Inbox admission, child creation, consumer acknowledgement and lease acquisition all lock this session.
        args = (scoped.tenant_id, session_id)
        now = scoped._now()
        rows = scoped._rows(
            """
            SELECT s.session_id FROM sk_session s
            WHERE s.tenant_id=%s AND s.session_id=%s AND s.deletion_state='live'
              AND s.level<=%s
              AND (s.lease_owner IS NULL OR s.lease_until_ms<=%s)
              AND s.active_turn_id IS NULL AND s.next_drive_ms IS NULL
              AND s.phase IN ('idle','closed') AND s.created_ms<=%s
              AND NOT EXISTS (SELECT 1 FROM sk_consumer c WHERE c.tenant_id=s.tenant_id AND c.session_id=s.session_id
                  AND c.last_seq<>s.head_seq)
              AND NOT EXISTS (SELECT 1 FROM sk_commit c WHERE c.tenant_id=s.tenant_id AND c.session_id=s.session_id
                  AND c.created_ms>%s)
              AND NOT EXISTS (SELECT 1 FROM sk_inbox i WHERE i.tenant_id=s.tenant_id AND i.session_id=s.session_id
                  AND (i.consumed_seq IS NULL OR i.received_ms>%s))
            """,
            (*args, scoped.reader_level, now, cutoff, cutoff, cutoff),
        )
        if not rows:
            return False
        # A writer may lock the key before admitting its SQL records. Skip a busy key to avoid reversing lock order.
        key = scoped._rows(
            "SELECT key_id FROM sk_session_key WHERE tenant_id=%s AND session_id=%s AND state='active'"
            + (scoped.lock_clause + " SKIP LOCKED" if scoped.lock_clause else ""),
            args,
        )
        if not key or scoped._rows(
            "SELECT 1 FROM sk_content WHERE tenant_id=%s AND session_id=%s "
            "AND ((%s AND object_locator IS NOT NULL) OR pin_until_ms>%s) LIMIT 1",
            (*args, objects is None, now),
        ):
            return False
        state, records, _ = scoped.read_state(session_id)
        if (
            state.phase not in {"idle", "closed"}
            or state.next_drive_ms is not None
            or any(attempt.state != "completed" for op in state.operations.values() for attempt in op.attempts.values())
        ):
            return False
        parent = records[0].record._payload["parent_session_id"]
        if parent is not None and not SessionDeletionStore._retention_child_delivered(scoped, session_id, parent, records):
            return False
        return key[0][0].startswith(_EXACT_KEY_ID_PREFIX) == (objects is not None)

    @staticmethod
    def _retention_child_delivered(scoped: SQLStore, session_id: str, parent: str, records: tuple[StoredRecord, ...]) -> bool:
        if not scoped._rows(
            "SELECT 1 FROM sk_consumer WHERE tenant_id=%s AND session_id=%s AND consumer='child_delivery' AND last_seq=%s",
            (scoped.tenant_id, session_id, records[-1].seq),
        ):
            return False
        operation = records[0].record._payload["parent_operation_id"]
        try:
            parent_state, _, _ = scoped.read_state(parent)
            op = parent_state.operations.get(operation)
            if op is None:
                return False
            for terminal in reversed(records):
                if terminal.record.kind != "turn_ended":
                    continue
                stored = scoped.read_input(parent, f"child/{session_id}/{terminal.record.record_id}")
                if stored is None or stored.item.kind != "child_result":
                    continue
                item = stored.item
                attempt = op.attempts.get(item.payload["attempt"])
                if attempt is None or attempt.child_handle is None or item.actor is None:
                    continue
                handle = _matched_completion_handle(parent, attempt.child_handle, item)
                if handle is None or (terminal.record._payload["result"] is None) != (item.payload["result"] is None):
                    continue
                expected = completion_input(handle, terminal, actor=item.actor, result_ref=item.payload["result"])
                if replace(expected, available_ms=item.available_ms).encode() != replace(item, admission_proof=None).encode():
                    continue
                refs = [(INPUT_ACTOR_ATTRIBUTES, ContentRef.from_dict(item.actor["attributes"]))]
                if item.payload["result"] is not None:
                    refs.append((CHILD_RESULT, ContentRef.from_dict(item.payload["result"])))
                if all(
                    SessionDeletionStore._retention_parent_link(scoped, parent, item.input_id, slot, ref) for slot, ref in refs
                ):
                    return True
        except (ContentUnavailable, SessionNotLive, UnsupportedFeatureLevel):
            return False
        return False

    @staticmethod
    def _retention_parent_link(scoped: SQLStore, parent: str, input_id: str, slot: str, ref: ContentRef) -> bool:
        # Verify the admitted copy's owner metadata in the publication transaction without opening an object read.
        return scoped._rows(
            """
            SELECT c.key_id,c.mac,c.size,c.labels FROM sk_content_link l
            JOIN sk_content c USING (tenant_id,session_id,content_id)
            JOIN sk_session_key k USING (tenant_id,session_id,key_id)
            WHERE l.tenant_id=%s AND l.session_id=%s AND l.input_id=%s AND l.slot=%s AND l.content_id=%s
                AND c.state='live' AND k.state='active'
            """,
            (scoped.tenant_id, parent, input_id, slot, ref.content_id),
        ) == [(ref.key_id, ref.mac, ref.size, canonical_json_bytes(ref.labels.to_dict()))]

    def _retention_objects_ready(
        self,
        scoped: SQLStore,
        scope: tuple[DeletionScopeEntry, ...],
        objects: _PostgresObjectContent | _SQLiteObjectContent,
        deadline_ns: int,
    ) -> bool:
        root = _root_store(scoped)
        storage = objects.objects
        binding = content_runtime_binding_for(scoped)
        if binding is None or not isinstance(binding.key_provider, LocalKeyProvider):
            return False
        provider = binding.key_provider
        assert isinstance(storage, S3CiphertextStore) and storage._issuer is not None
        tenant_id = scoped.tenant_id
        ids = tuple(entry.session_id for entry in scope)
        live = {entry.session_id for entry in scope if entry.deletion_state == "live"}
        if isinstance(objects, _PostgresObjectContent):
            journal, clock = objects.journal._key_retirement_journal, objects.clock_ns
            assert isinstance(root, SDKPostgresStore)
            admissions = root._restore_key_admissions(live)
        else:
            assert isinstance(root, SQLiteStore)
            journal, clock = objects.journal, root.clock.monotonic_ns
            admissions = {sid: self._sqlite_signed_admission(scoped, sid) for sid in live}
        assert isinstance(journal, (PostgresAllocationJournal, SQLiteAllocationJournal))
        with _journal_key_access():
            keys = journal.scoped_key_intents(tenant_id, ids)
            allocations = journal.scoped_allocations(tenant_id, ids)
        now = objects.journal._pin_until_ms(0)
        keys_by_session: dict[str, KeyIntent] = {}
        for key in keys:
            sid = key.intent.session_id
            if sid not in live or sid in keys_by_session or key.state != "allocating" or key.pin_until_ms > now:
                return False
            keys_by_session[sid] = key
        if keys_by_session.keys() != live:
            return False
        intents = {}
        try:
            with provider._try_exact_key_state():
                for sid in live:
                    key_id, provider_id = scoped._one(
                        "SELECT key_id,provider_id FROM sk_session_key WHERE tenant_id=%s AND session_id=%s AND state='active'",
                        (tenant_id, sid),
                    )
                    intent = _ExactKeyIntent(key_id, objects.provider_instance_id, tenant_id, sid, *admissions[sid])
                    if (
                        not key_id.startswith(objects._key_prefix())
                        or keys_by_session[sid].intent != intent
                        or provider_id != provider.provider_id
                        or provider._verify_exact_retirement(intent, require_owned=True) is not None
                    ):
                        return False
                    intents[sid] = intent
        except (KeyUnavailable, ContentBindingMismatch):
            return False
        locators = set()
        terminal_orphans = set()
        for allocation in allocations:
            owner = allocation.owner
            intent = intents.get(owner.session_id) if owner is not None else None
            if (
                owner is None
                or intent is None
                or owner != objects._owner(intent, owner.content_id)
                or not allocation.put_confirmed
                or allocation.pin_until_ms > now
            ):
                return False
            if isinstance(journal, SQLiteAllocationJournal) and allocation.state == "reaping" and allocation.delete_confirmed:
                terminal_orphans.add(allocation.allocation_id)
                continue
            if allocation.state != "bound" or allocation.delete_confirmed:
                return False
            locators.add((owner.session_id, owner.content_id, intent.key_id, _LOCATOR_VERSION + allocation.allocation_id))
        for sid in live:
            sql_locators = scoped._rows(
                "SELECT session_id,content_id,key_id,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s",
                (tenant_id, sid),
            )
            if not set(sql_locators).issubset(locators):
                return False
        try:
            deadline = storage._transport_deadline(deadline_ns, clock)
            storage._require_unversioned(deadline)
            proven_absent = storage._issuer.require_retired_inventory(tenant_id, ids, allocations, deadline_ns=deadline)
        except ContentUnavailable:
            return False
        return terminal_orphans == proven_absent

    def _finish_forget(
        self,
        scoped: SQLStore,
        tenant_id: str,
        session_id: str,
        session_ids: tuple[str, ...],
        authority: _Authority,
    ) -> DeletionReceipt:
        tombstones = self._verify_scope_evidence(
            scoped,
            tenant_id,
            session_id,
            session_ids,
            require_present=True,
            expected_states={"forgetting", "forgotten"},
            require_complete=False,
            authority=authority,
        )
        self._erase_pending_content(scoped, tenant_id, tombstones, authority=authority)
        preserved = {
            item.session_id: item
            for item in tombstones
            if item.state is TombstoneState.COMPLETE and item.scope_root_session_id != session_id
        }
        if preserved:
            scoped.complete_forget(session_id, _preserved_tombstones=preserved)
        else:
            scoped.complete_forget(session_id)
        self._verify_forget_outcome(scoped, tenant_id, session_id, session_ids, authority)
        return DeletionReceipt(
            "forget",
            session_id,
            session_ids,
            authority.authenticity,
        )

    def purge_session(
        self,
        tenant_id: str,
        session_id: str,
        *,
        actor: Principal,
        authorize: SessionResourceAuthorization | None = None,
    ) -> DeletionReceipt:
        """Cascade descendants, erase their content, then delete owned SQL rows."""
        authorize_session_resource_access(
            tenant_id=tenant_id,
            session_id=session_id,
            actor=actor,
            authorize=authorize,
            action="purge",
        )
        scoped = self._scoped(tenant_id)
        authority = self._authority(scoped)
        self._require_sqlite_erasure_authority(scoped, authority)
        registered = self._delete_registered_postgres_root(scoped, tenant_id, session_id, actor, authority, "purge")
        if registered is not None:
            return registered
        session_ids = scoped.begin_purge(
            session_id,
            actor,
            bound_signer=authority.bound,
            verifier=authority.verifier,
            allow_unsigned=authority.allow_unsigned,
        )
        tombstones = self._verify_scope_evidence(
            scoped,
            tenant_id,
            session_id,
            session_ids,
            require_present=False,
            expected_states={"purging"},
            require_complete=False,
            authority=authority,
        )
        self._erase_pending_content(scoped, tenant_id, tombstones, authority=authority)
        completed = tuple(sorted(scoped.complete_purge(session_id)))
        if completed != tuple(sorted(session_ids)):
            raise LedgerIntegrityError("purge completion returned a different session scope")
        self._verify_purge_outcome(scoped, tenant_id, session_id, completed, authority)
        return DeletionReceipt(
            "purge",
            session_id,
            completed,
            authority.authenticity,
        )

    def read_skeleton(self, tenant_id: str, session_id: str) -> SkeletonSnapshot:
        """Read and verify retained reference-form data without content keys."""
        scoped = self._scoped(tenant_id)
        authority = self._authority(scoped)
        with scoped._transaction():
            row = scoped._lock(session_id)
            if row[7] not in {"forgetting", "forgotten"}:
                raise SessionNotLive("skeleton access requires a fenced forget state")
            try:
                scoped._require_reader_row(row)
                head_seq, inbox_seq = row[:2]
                verified, chains = scoped._verified_records(session_id, head_seq)
                records = tuple(scoped._stored(session_id, item) for item in verified)
                inputs = scoped._snapshot_inbox(session_id)
                if len(inputs) != inbox_seq or any(item.input_seq != seq for seq, item in enumerate(inputs, start=1)):
                    raise LedgerIntegrityError("skeleton inbox snapshot does not match the captured head")
                tombstone = scoped._tombstone(session_id)
                if tombstone is not None:
                    scoped._verify_tombstone_object(
                        tombstone,
                        authority.verifier,
                        allow_unsigned=authority.allow_unsigned,
                    )
                return SkeletonSnapshot(
                    tenant_id,
                    session_id,
                    head_seq,
                    inbox_seq,
                    chains[-1],
                    records,
                    inputs,
                    tombstone,
                )
            finally:
                scoped._evict_deletion_caches((session_id,))

    def verify_tombstones(self, tenant_id: str, root_session_id: str) -> tuple[ForgetTombstone, ...]:
        """Authenticate every complete tombstone retained by a purge scope."""
        scoped = self._scoped(tenant_id)
        authority = self._authority(scoped)
        binding = content_runtime_binding_for(scoped)
        objects = binding._object_content if binding is not None else None
        if binding is not None and isinstance(objects, _PostgresObjectContent) and isinstance(objects.objects, S3CiphertextStore):
            issuer = objects.objects._issuer
            if issuer is not None and (
                issuer.has_subtree_erasure(tenant_id, root_session_id)
                or issuer.inherited_erasure_members(tenant_id, root_session_id)
            ):
                provider, journal = binding.key_provider, objects.journal._key_retirement_journal
                if (
                    not isinstance(provider, LocalKeyProvider)
                    or not isinstance(journal, PostgresAllocationJournal)
                    or authority.allow_unsigned
                ):
                    raise ContentCleanupUnavailable("PostgreSQL tombstone verification requires its signed erasure binding")
                with scoped._transaction(), _journal_key_access():
                    ids = self._postgres_purge_tombstone_ids(scoped, issuer, root_session_id)
                    tombstones = self._verify_scope_evidence(
                        scoped,
                        tenant_id,
                        root_session_id,
                        ids,
                        require_present=False,
                        expected_states={"forgotten"},
                        require_complete=True,
                        authority=authority,
                    )
                    members = self._prepare_postgres_subtree_erasure(scoped, objects, provider, journal, issuer, tombstones, {})
                    preserved = {item.session_id: item for item in tombstones if item.scope_root_session_id != root_session_id}
                    self._require_inherited_postgres_erasure(scoped, issuer, members, preserved)
                    if preserved:
                        self._order_purged_subtree(scoped, root_session_id, members)
                    anchor = next(item for item in members if item.owner.session_id == root_session_id)
                    issuer.require_subtree_erasure(
                        tenant_id,
                        root_session_id,
                        anchor.operation,
                        _postgres_subtree_erasure_digest(members),
                        terminal=True,
                        inherited=tuple(preserved),
                    )
                    return tombstones
        rows = scoped._rows(
            "SELECT session_id FROM sk_tombstone WHERE tenant_id=%s AND scope_root_session_id=%s ORDER BY session_id",
            (tenant_id, root_session_id),
        )
        if not rows:
            raise Conflict("deletion tombstone not found in tenant")
        tombstones: list[ForgetTombstone] = []
        for (session_id,) in rows:
            tombstone = scoped._tombstone(session_id)
            if tombstone is None or tombstone.scope_root_session_id != root_session_id:
                raise Conflict("deletion tombstone scope is inconsistent")
            if tombstone.state is not TombstoneState.COMPLETE:
                raise Conflict("deletion tombstone is still pending")
            scoped._verify_tombstone_object(
                tombstone,
                authority.verifier,
                allow_unsigned=authority.allow_unsigned,
            )
            tombstones.append(tombstone)
        return tuple(tombstones)


__all__ = [
    "PURGE_DELETE_TABLES",
    "SESSION_DELETION_TABLES",
    "DeletionAuthenticity",
    "DeletionReceipt",
    "DeletionSignerUnavailable",
    "SessionDeletionStore",
    "SessionResourceAuthorization",
    "SkeletonSnapshot",
]
