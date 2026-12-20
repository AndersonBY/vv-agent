"""Concrete SQLStore (transactions, tenant scoping, forget/purge) and _TenantSQLStore."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from hashlib import sha256
from typing import Any, cast

from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import (
    ContentBindingMismatch,
    ForgetTombstone,
    Principal,
    TombstoneState,
    _tombstone_message,
)
from vv_agent.kernel._reducer import Fold
from vv_agent.kernel._store import SESSION_PURGE_DELETE_ORDER, Conflict, SessionStore

from ._sql_codecs import (
    DeletionScopeEntry,
    LedgerIntegrityError,
    SessionNotLive,
    _tenant,
)
from ._sql_queries import _SQLStoreQueries
from ._sql_tx import SQLSessionTx


class SQLStore(_SQLStoreQueries):
    """One connection per thread. atomic() nests as a savepoint in host transactions."""

    _root_store: SQLStore | None = None

    def for_tenant(self, tenant_id: str) -> SessionStore:
        """Return a lightweight facade whose public operations are tenant-scoped."""
        _tenant(tenant_id)
        return cast(SessionStore, _TenantSQLStore(self._root_store or self, tenant_id))

    @contextmanager
    def atomic(self) -> Iterator[SQLSessionTx]:
        with self._transaction() as owns_commit:
            tx = SQLSessionTx(self, owns_commit=owns_commit)
            yield tx
            self._finalize_transaction(tx)

    def _finalize_transaction(self, tx: SQLSessionTx) -> None:
        tx._finalize_lease_fence()

    def _write_pending_tombstone(
        self,
        entry: DeletionScopeEntry,
        actor: Principal,
        *,
        scope_root_session_id: str,
        bound_signer: Any | None,
        transaction: SQLSessionTx,
        verifier: Any | None,
        allow_unsigned: bool,
        now: int,
        state: TombstoneState = TombstoneState.PENDING,
    ) -> ForgetTombstone:
        existing = self._tombstone(entry.session_id, for_update=True)
        chain_digest = self._chain_anchor(entry.session_id, entry.head_seq)
        if entry.head_seq < 1:
            raise LedgerIntegrityError("deletion tombstone requires a retained record head")
        if existing is not None:
            if (existing.final_seq, existing.chain_digest) != (entry.head_seq, chain_digest):
                raise LedgerIntegrityError("existing deletion tombstone does not match the retained final head")
            self._verify_tombstone_object(existing, verifier, allow_unsigned=allow_unsigned)
            if (existing.actor, existing.scope_root_session_id) == (actor, scope_root_session_id):
                if existing.state is state:
                    return existing
                if existing.state is TombstoneState.COMPLETE and state is TombstoneState.PENDING:
                    self._rows(
                        "UPDATE sk_tombstone SET state='pending' WHERE tenant_id=%s AND session_id=%s",
                        (self.tenant_id, entry.session_id),
                    )
                    return replace(existing, state=state)
                raise LedgerIntegrityError("existing deletion tombstone has an incompatible lifecycle state")
            if existing.state is TombstoneState.PENDING:
                raise LedgerIntegrityError("a pending deletion tombstone belongs to a different actor or scope")

        if allow_unsigned:
            key_id = "hash-only/sha256"
        else:
            if bound_signer is None:
                raise SessionNotLive("a bound ledger signer is required before deletion fencing")
            key_id = getattr(bound_signer, "key_id", None)
            if not isinstance(key_id, str) or not key_id or not callable(getattr(bound_signer, "sign", None)):
                raise LedgerIntegrityError("ledger signer returned an invalid tombstone binding")
        unsigned = ForgetTombstone(
            tenant_id=self.tenant_id,
            session_id=entry.session_id,
            final_seq=entry.head_seq,
            chain_digest=chain_digest,
            deleted_ms=now,
            actor=actor,
            key_id=key_id,
            signature="AA==",
            state=state,
            scope_root_session_id=scope_root_session_id,
        )
        message = _tombstone_message(unsigned)
        if allow_unsigned:
            signature = sha256(message).digest()
        else:
            assert bound_signer is not None
            signature = transaction._sign(bound_signer, message)
        if not isinstance(signature, bytes) or not signature:
            raise LedgerIntegrityError("ledger signer returned an invalid tombstone signature")
        tombstone = replace(
            unsigned,
            signature=base64.b64encode(signature).decode("ascii"),
        )
        self._verify_tombstone_object(tombstone, verifier, allow_unsigned=allow_unsigned)
        values = (
            entry.head_seq,
            chain_digest,
            now,
            canonical_json_bytes(actor.to_dict(), "tombstone actor"),
            tombstone.key_id,
            signature,
            state.value,
            scope_root_session_id,
            self.tenant_id,
            entry.session_id,
        )
        if existing is None:
            self._rows(
                "INSERT INTO sk_tombstone(tenant_id,session_id,final_seq,chain_digest,deleted_ms,actor,key_id,signature,"
                "state,scope_root_session_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (self.tenant_id, entry.session_id, *values[:8]),
            )
        else:
            self._rows(
                "UPDATE sk_tombstone SET final_seq=%s,chain_digest=%s,deleted_ms=%s,actor=%s,key_id=%s,"
                "signature=%s,state=%s,scope_root_session_id=%s WHERE tenant_id=%s AND session_id=%s",
                values,
            )
        return tombstone

    def begin_forget(
        self,
        session_id: str,
        actor: Principal,
        *,
        bound_signer: Any | None,
        verifier: Any | None,
        allow_unsigned: bool,
        _outer_tx: SQLSessionTx | None = None,
        _preserved_tombstones: dict[str, ForgetTombstone] | None = None,
    ) -> tuple[str, ...]:
        """Fence a forget scope and durably bind its pending tombstone."""
        self._require_configured_ledger("session forget")
        if actor.tenant_id != self.tenant_id:
            raise ContentBindingMismatch("deletion actor belongs to another tenant")
        with SQLStore.atomic(self) as tx:
            signing_tx = _outer_tx or tx
            scope = self._deletion_scope(session_id)
            if not scope:
                raise Conflict("session not found in tenant")
            preserved = _preserved_tombstones or {}
            if preserved and (allow_unsigned or not preserved.keys() <= ({entry.session_id for entry in scope} - {session_id})):
                raise LedgerIntegrityError("preserved forget tombstone is outside the signed descendant scope")
            if any(entry.deletion_state == "purging" for entry in scope):
                raise SessionNotLive("session purge is already in progress")
            if any(entry.deletion_state not in {"live", "forgetting", "forgotten"} for entry in scope):
                raise SessionNotLive("session deletion state is not forgettable")
            now = self._now()
            for entry in scope:
                if entry.deletion_state != "live":
                    continue
                updated = self._rows(
                    "UPDATE sk_session SET deletion_state='forgetting',lease_epoch=lease_epoch+1,lease_owner=NULL,"
                    "lease_until_ms=NULL,next_drive_ms=NULL,drive_retry_at_ms=0 "
                    "WHERE tenant_id=%s AND session_id=%s AND deletion_state='live' RETURNING session_id",
                    (self.tenant_id, entry.session_id),
                )
                if len(updated) != 1:
                    raise Conflict("session deletion fence changed concurrently")
            for entry in scope:
                tombstone = self._tombstone(entry.session_id, for_update=True)
                original = preserved.get(entry.session_id)
                if original is not None and (tombstone != original or original.state is not TombstoneState.COMPLETE):
                    raise LedgerIntegrityError("preserved forget tombstone does not match the completed descendant")
                if tombstone is not None and tombstone.state is TombstoneState.COMPLETE:
                    chain_digest = self._chain_anchor(entry.session_id, entry.head_seq)
                    if tombstone.final_seq != entry.head_seq or tombstone.chain_digest != chain_digest:
                        raise LedgerIntegrityError("completed tombstone does not match the retained final head")
                    if entry.deletion_state != "forgotten":
                        raise LedgerIntegrityError("completed tombstone belongs to a session that is not forgotten")
                    if original is not None:
                        self._verify_tombstone_object(original, verifier, allow_unsigned=False)
                        continue
                    self._write_pending_tombstone(
                        entry,
                        actor,
                        scope_root_session_id=session_id,
                        bound_signer=bound_signer,
                        transaction=signing_tx,
                        verifier=verifier,
                        allow_unsigned=allow_unsigned,
                        now=now,
                        state=TombstoneState.COMPLETE,
                    )
                    continue
                if entry.deletion_state == "forgotten":
                    raise LedgerIntegrityError("forgotten session is missing its complete tombstone")
                self._write_pending_tombstone(
                    entry,
                    actor,
                    scope_root_session_id=session_id,
                    bound_signer=bound_signer,
                    transaction=signing_tx,
                    verifier=verifier,
                    allow_unsigned=allow_unsigned,
                    now=now,
                )
            session_ids = tuple(entry.session_id for entry in scope)
            self._evict_deletion_caches(session_ids)
            return session_ids

    def complete_forget(self, session_id: str, *, _preserved_tombstones: dict[str, ForgetTombstone] | None = None) -> None:
        """Publish the complete tombstone after content/key erasure succeeds."""
        self._require_configured_ledger("session forget completion")
        with self._transaction():
            scope = self._deletion_scope(session_id)
            if not scope:
                raise Conflict("session not found in tenant")
            preserved = _preserved_tombstones or {}
            if not preserved.keys() <= ({entry.session_id for entry in scope} - {session_id}):
                raise LedgerIntegrityError("preserved forget tombstone is outside the locked descendant scope")
            if any(entry.deletion_state not in {"forgetting", "forgotten"} for entry in scope):
                raise SessionNotLive("forget scope is not fully fenced")
            for entry in scope:
                tombstone = self._tombstone(entry.session_id, for_update=True)
                if tombstone is None:
                    raise LedgerIntegrityError("forget tombstone is missing")
                original = preserved.get(entry.session_id)
                if original is not None:
                    if (
                        entry.deletion_state != "forgotten"
                        or tombstone != original
                        or original.state is not TombstoneState.COMPLETE
                        or original.final_seq != entry.head_seq
                        or original.chain_digest != self._chain_anchor(entry.session_id, entry.head_seq)
                    ):
                        raise LedgerIntegrityError("preserved forget tombstone does not match the locked descendant")
                    continue
                if tombstone.final_seq != entry.head_seq or tombstone.scope_root_session_id != session_id:
                    raise LedgerIntegrityError("forget tombstone does not match the locked scope")
                if entry.deletion_state == "forgotten":
                    if tombstone.state is not TombstoneState.COMPLETE:
                        raise LedgerIntegrityError("forgotten session is missing its complete tombstone")
                    continue
                if tombstone.state is not TombstoneState.PENDING:
                    raise LedgerIntegrityError("pending forget tombstone is missing")
                self._rows(
                    "UPDATE sk_tombstone SET state='complete' WHERE tenant_id=%s AND session_id=%s AND state='pending'",
                    (self.tenant_id, entry.session_id),
                )
                self._rows(
                    "UPDATE sk_session SET deletion_state='forgotten',lease_owner=NULL,lease_until_ms=NULL,"
                    "next_drive_ms=NULL WHERE tenant_id=%s AND session_id=%s AND deletion_state='forgetting'",
                    (self.tenant_id, entry.session_id),
                )
            self._evict_deletion_caches(entry.session_id for entry in scope)

    def begin_purge(
        self,
        session_id: str,
        actor: Principal,
        *,
        bound_signer: Any | None,
        verifier: Any | None,
        allow_unsigned: bool,
        _outer_tx: SQLSessionTx | None = None,
        _preserved_tombstones: dict[str, ForgetTombstone] | None = None,
    ) -> tuple[str, ...]:
        """Freeze root/descendants, persist pending tombstones, and start purge."""
        self._require_configured_ledger("session purge")
        if actor.tenant_id != self.tenant_id:
            raise ContentBindingMismatch("deletion actor belongs to another tenant")
        with SQLStore.atomic(self) as tx:
            signing_tx = _outer_tx or tx
            scope = self._deletion_scope(session_id)
            preserved = _preserved_tombstones or {}
            descendants = {entry.session_id for entry in scope} - {session_id}
            if preserved and (allow_unsigned or not preserved.keys() <= descendants):
                raise LedgerIntegrityError("preserved purge tombstone is outside the signed descendant scope")
            now = self._now()
            if not scope:
                tombstones = self._rows(
                    "SELECT session_id FROM sk_tombstone WHERE tenant_id=%s AND scope_root_session_id=%s ORDER BY session_id",
                    (self.tenant_id, session_id),
                )
                if not tombstones:
                    raise Conflict("session not found in tenant")
                for (member,) in tombstones:
                    tombstone = self._tombstone(member, for_update=True)
                    if tombstone is None or tombstone.state is not TombstoneState.COMPLETE:
                        raise LedgerIntegrityError("incomplete purge tombstone outlives its session")
                    self._verify_tombstone_object(tombstone, verifier, allow_unsigned=allow_unsigned)
                session_ids = tuple(sorted(row[0] for row in tombstones))
                self._evict_deletion_caches(session_ids)
                return session_ids
            for entry in scope:
                original = preserved.get(entry.session_id)
                if original is not None:
                    if (
                        entry.deletion_state not in {"forgotten", "purging"}
                        or original.state is not TombstoneState.COMPLETE
                        or self._tombstone(entry.session_id, for_update=True) != original
                        or original.final_seq != entry.head_seq
                        or original.chain_digest != self._chain_anchor(entry.session_id, entry.head_seq)
                    ):
                        raise LedgerIntegrityError("preserved purge tombstone does not match the completed descendant")
                    self._verify_tombstone_object(original, verifier, allow_unsigned=False)
                self._rows(
                    "UPDATE sk_session SET deletion_state='purging',lease_epoch=lease_epoch+1,lease_owner=NULL,"
                    "lease_until_ms=NULL,next_drive_ms=NULL,drive_retry_at_ms=0 "
                    "WHERE tenant_id=%s AND session_id=%s AND deletion_state!='purging'",
                    (self.tenant_id, entry.session_id),
                )
                if original is None:
                    self._write_pending_tombstone(
                        entry,
                        actor,
                        scope_root_session_id=session_id,
                        bound_signer=bound_signer,
                        transaction=signing_tx,
                        verifier=verifier,
                        allow_unsigned=allow_unsigned,
                        now=now,
                    )
            session_ids = tuple(entry.session_id for entry in scope)
            self._evict_deletion_caches(session_ids)
            return session_ids

    def complete_purge(
        self, session_id: str, *, _preserved_tombstones: dict[str, ForgetTombstone] | None = None
    ) -> tuple[str, ...]:
        """Delete a fenced scope child-first and retain only complete tombstones."""
        self._require_configured_ledger("session purge completion")
        with self._transaction():
            scope = self._deletion_scope(session_id)
            preserved = _preserved_tombstones or {}
            if not preserved.keys() <= ({entry.session_id for entry in scope} - {session_id}):
                raise LedgerIntegrityError("preserved purge tombstone is outside the locked descendant scope")
            if not scope:
                rows = self._rows(
                    "SELECT session_id FROM sk_tombstone WHERE tenant_id=%s AND scope_root_session_id=%s "
                    "AND state='complete' ORDER BY session_id",
                    (self.tenant_id, session_id),
                )
                if not rows:
                    raise Conflict("purge scope has no retained complete tombstones")
                session_ids = tuple(row[0] for row in rows)
                self._evict_deletion_caches(session_ids)
                return session_ids
            if any(entry.deletion_state != "purging" for entry in scope):
                raise SessionNotLive("purge scope is not fully fenced")
            for entry in scope:
                tombstone = self._tombstone(entry.session_id, for_update=True)
                if tombstone is None or tombstone.state not in {TombstoneState.PENDING, TombstoneState.COMPLETE}:
                    raise LedgerIntegrityError("purge tombstone is missing or incomplete")
                if tombstone.final_seq != entry.head_seq or tombstone.chain_digest != self._chain_anchor(
                    entry.session_id, entry.head_seq
                ):
                    raise LedgerIntegrityError("purge tombstone does not match the fenced scope or final head")
                original = preserved.get(entry.session_id)
                if (original is not None and (tombstone != original or tombstone.state is not TombstoneState.COMPLETE)) or (
                    original is None and tombstone.scope_root_session_id != session_id
                ):
                    raise LedgerIntegrityError("purge tombstone does not match its retained scope")
            for entry in scope:
                for table in SESSION_PURGE_DELETE_ORDER:
                    self._rows(
                        f"DELETE FROM {table} WHERE tenant_id=%s AND session_id=%s",
                        (self.tenant_id, entry.session_id),
                    )
            for entry in scope:
                self._rows(
                    "UPDATE sk_tombstone SET state='complete' WHERE tenant_id=%s AND session_id=%s AND state='pending'",
                    (self.tenant_id, entry.session_id),
                )
            session_ids = tuple(entry.session_id for entry in scope)
            self._evict_deletion_caches(session_ids)
            return session_ids


class _TenantSQLStore:
    """Tenant-bound public view over one concrete SQL store."""

    def __init__(self, root: SQLStore, tenant_id: str):
        _tenant(tenant_id)
        self._root = root
        self._bound = root._scoped(tenant_id)
        self.tenant_id = tenant_id

    def for_tenant(self, tenant_id: str) -> SessionStore:
        _tenant(tenant_id)
        if tenant_id == self.tenant_id:
            return cast(SessionStore, self)
        return self._root.for_tenant(tenant_id)

    @property
    def fold_factory(self) -> Callable[[], Fold]:
        return self._root.fold_factory

    @fold_factory.setter
    def fold_factory(self, factory: Callable[[], Fold]) -> None:
        self._root.fold_factory = factory
        self._bound.fold_factory = factory

    def heartbeat_store_factory(self) -> Callable[[], AbstractContextManager[SessionStore]]:
        root_factory = self._root.heartbeat_store_factory()

        @contextmanager
        def scoped() -> Iterator[SessionStore]:
            with root_factory() as store:
                yield store.for_tenant(self.tenant_id)

        return scoped

    def heartbeat_store(self) -> AbstractContextManager[SessionStore]:
        return self.heartbeat_store_factory()()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._bound, name)
