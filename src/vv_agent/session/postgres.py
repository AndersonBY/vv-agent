"""SDK defaults and host transaction assembly for the actual core PostgreSQL adapter."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import UTC
from hashlib import sha256
from os import getpid
from time import monotonic_ns, sleep
from typing import TYPE_CHECKING, Any, Literal, LiteralString

from vv_agent.kernel._allocation_journal import Allocation, AllocationOwner, KeyIntent, _require_id
from vv_agent.kernel._canonical_json import canonical_json_bytes, canonical_json_sha256
from vv_agent.kernel._content import (
    ContentCleanupUnavailable,
    ContentLifecycleError,
    ContentRef,
    ContentUnavailable,
    KeyProvider,
    SessionHead,
    TombstoneState,
    WrappedDataKey,
    _ExactKeyIntent,
)
from vv_agent.kernel._content_sql import (
    _EXTERNAL_COMMIT_RESERVE_NS,
    _content_columns_prefixed,
    _content_from_row,
    _decrypt_verified_content,
    _key_from_row,
)
from vv_agent.kernel._content_store import ContentState, SessionKeyState
from vv_agent.kernel._external_content import _child_admission_id, _PostgresObjectContent, _PostgresRollbackAttempt
from vv_agent.kernel._postgres import CLOCK as CLOCK
from vv_agent.kernel._postgres import DDL as DDL
from vv_agent.kernel._postgres import (
    SCHEMA_FINGERPRINT,
    SESSION_TABLES,
    UNBOUND_INTERNAL_BINDING,
    CorePostgresContentStore,
    RuntimeBinding,
    _read_runtime_binding,
)
from vv_agent.kernel._postgres import PostgresStore as CorePostgresStore
from vv_agent.kernel._postgres import _connection_conninfo as _connection_conninfo
from vv_agent.kernel._sql import LedgerIntegrityError, _level
from vv_agent.kernel._state import _child_admission_plan_id

from ._postgres_allocation_journal import PostgresAllocationJournal, _restore_journal_snapshot
from ._restore_generation import _RestoreEvidence, _RestoreManifest, _RestorePublicationSettlement
from ._s3_allocation_policy import _S3AllocationPolicy
from ._s3_transport import _S3Transport
from ._sqlite_allocation_issuer import _erasure_id, _SQLiteAllocationIssuer
from .content_store import AESGCMCipher, LocalKeyProvider
from .reducer import Fold
from .s3_content import _LOCATOR_VERSION, S3CiphertextStore, _allocation_root
from .sql import SQLSessionTx, SQLStore

if TYPE_CHECKING:
    from pathlib import Path

    from psycopg import Connection

    from vv_agent.kernel._external_content import _PostgresContentJournal
    from vv_agent.kernel._sql import LedgerSigner

    from ._postgres_allocation_journal import PostgresObjectJournal, _RestoreJournalSnapshot
    from ._restore_generation import _RestoreActivation, _RestoreGenerationRegister, _SealTicket


_SETTINGS_LOCK_VIEW = "vv_settings_ceiling"
_RESTORE_PRIMARY_ORDER: dict[str, LiteralString] = {
    "sk_checkpoint": ",seq",
    "sk_commit": ',commit_id COLLATE "C"',
    "sk_consumer": ',consumer COLLATE "C"',
    "sk_content": ',content_id COLLATE "C"',
    "sk_content_link": ',record_seq,input_id COLLATE "C",slot COLLATE "C"',
    "sk_inbox": ",input_seq",
    "sk_record": ",seq",
    "sk_session": "",
    "sk_session_key": "",
    "sk_tombstone": "",
}


class PostgresStore(CorePostgresStore, SQLStore):
    def __init__(
        self,
        connection: Connection[Any],
        *,
        tenant_id: str | None = None,
        runtime_binding: RuntimeBinding | None = None,
        fold_factory: Callable[[], Fold] = Fold,
    ):
        if tenant_id is not None:
            if runtime_binding is not None and runtime_binding != RuntimeBinding("tenant", tenant_id):
                raise ValueError("session tenant conflicts with the PostgreSQL runtime binding")
            runtime_binding = RuntimeBinding("tenant", tenant_id)
        elif runtime_binding is None:
            runtime_binding = _read_runtime_binding(connection, allow_unbound_internal=False)
        super().__init__(connection, fold_factory=fold_factory, runtime_binding=runtime_binding)
        self._conninfo = _connection_conninfo(connection)
        self._publication_target_nonce: str | None = None
        if self.credential_tenant_id is not None:
            self._tenant_id = self.credential_tenant_id

    def for_tenant(self, tenant_id: str):
        """Return an explicit tenant view that binds transaction-local RLS context."""

        credential_tenant = self.credential_tenant_id
        if credential_tenant is not None and tenant_id != credential_tenant:
            raise ValueError("tenant-isolated PostgreSQL stores cannot be routed to another tenant")
        return super().for_tenant(tenant_id)

    def install_schema(self) -> None:
        super().install_schema()
        self._ensure_settings_lock_view()

    def enable_w3_writes(self) -> None:
        """Explicitly raise an installed S1 store's write ceiling as the schema owner."""
        with self._transaction():
            self._require_schema_owner("W3 write activation")
            super().enable_w3_writes()

    def enable_strict_policy_writes(self) -> None:
        """Explicitly enable level-five publication as the PostgreSQL schema owner."""
        with self._transaction():
            self._require_schema_owner("strict policy write activation")
            super().enable_strict_policy_writes()

    def enable_w6b_policy_writes(self) -> None:
        """Explicitly enable level-six W6b policy publication as the schema owner."""
        with self._transaction():
            self._require_schema_owner("W6b policy write activation")
            super().enable_w6b_policy_writes()

    def _install_runtime_role(
        self,
        *,
        role: str,
        password: str,
        mode: Literal["tenant", "worker", "shared-gateway"],
        tenant_id: str | None,
    ):
        self._ensure_settings_lock_view()
        installed = super()._install_runtime_role(
            role=role,
            password=password,
            mode=mode,
            tenant_id=tenant_id,
        )
        self._grant_settings_lock(role)
        return installed

    def _ensure_settings_lock_view(self) -> None:
        from psycopg import sql

        view = sql.Identifier(_SETTINGS_LOCK_VIEW)
        with self._transaction():
            self._execute(
                sql.SQL(
                    "CREATE OR REPLACE VIEW {} AS "
                    "SELECT singleton,storage_major,write_level,1::integer AS lock_token "
                    "FROM sk_settings WHERE singleton=1"
                ).format(view)
            )
            self._execute(sql.SQL("REVOKE ALL PRIVILEGES ON TABLE {} FROM PUBLIC").format(view))

    def _grant_settings_lock(self, role: str) -> None:
        from psycopg import sql

        view = sql.Identifier(_SETTINGS_LOCK_VIEW)
        runtime_role = sql.Identifier(role)
        with self._transaction():
            self._execute(sql.SQL("REVOKE ALL PRIVILEGES ON TABLE {} FROM {}").format(view, runtime_role))
            self._execute(sql.SQL("GRANT SELECT ON TABLE {} TO {}").format(view, runtime_role))
            # FOR SHARE requires an UPDATE privilege even though the lock does not write.
            # This view column is constant, so PostgreSQL rejects attempts to update it.
            self._execute(sql.SQL("GRANT UPDATE (lock_token) ON TABLE {} TO {}").format(view, runtime_role))

    def _write_ceiling(self) -> int:
        if self.runtime_mode != "unbound-internal":
            # FOR SHARE requires UPDATE privilege even though it does not write. Use the
            # base relation where that privilege already exists, otherwise the owner-defined
            # view supplies the lock without granting runtime roles a writable settings column.
            can_lock_base = self._one("SELECT has_table_privilege(current_user,'sk_settings','UPDATE')")[0]
            relation = "sk_settings" if can_lock_base else _SETTINGS_LOCK_VIEW
            rows = self._rows(f"SELECT storage_major,write_level FROM {relation} WHERE singleton=1 FOR SHARE")
            if len(rows) != 1 or rows[0][0] != "S1":
                raise LedgerIntegrityError("settings do not identify an S1 store")
            return _level(rows[0][1], "write_level")
        return super()._write_ceiling()

    @classmethod
    @contextmanager
    def standalone(cls, conninfo: str, *, fold_factory: Callable[[], Fold] = Fold) -> Iterator[PostgresStore]:
        with cls._connect(conninfo) as connection:
            binding = _read_runtime_binding(connection, allow_unbound_internal=False)
            yield cls(connection, runtime_binding=binding, fold_factory=fold_factory)

    @classmethod
    @contextmanager
    def tenant_standalone(
        cls,
        conninfo: str,
        *,
        tenant_id: str,
        fold_factory: Callable[[], Fold] = Fold,
    ) -> Iterator[PostgresStore]:
        with cls._connect(conninfo) as connection:
            yield cls(connection, tenant_id=tenant_id, fold_factory=fold_factory)

    def _s3_publication_target_id(self) -> str:
        """Name this live schema owner independently of the primary's backup."""
        with self._connection_lock:
            if self._publication_target_nonce is None:
                self._publication_target_nonce = secrets.token_hex(32)
            database_oid, schema_oid, started, recovery = self._object_primary_epoch()
            return canonical_json_sha256(
                [
                    "vv-agent/S1/postgres-restore-target/v1",
                    self._publication_target_nonce,
                    getpid(),
                    self.connection.info.backend_pid,
                    database_oid,
                    schema_oid,
                    started.isoformat(),
                    recovery,
                ]
            )

    @classmethod
    @contextmanager
    def _restore_snapshot(cls, connection: Connection[Any], objects: _PostgresObjectContent) -> Iterator[PostgresStore]:
        from psycopg.pq import TransactionStatus

        if connection.info.transaction_status != TransactionStatus.IDLE:
            raise ContentUnavailable("restore evidence requires an idle tenant connection")
        tenant_id = objects.journal.tenant_id
        with connection.transaction():
            connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            connection.execute("SET LOCAL row_security = on")
            store = cls(connection, tenant_id=tenant_id)
            connection.execute("SELECT set_config('vv.tenant_id',%s,true)", (tenant_id,))
            store._verify_object_journal(objects.journal, objects._binding_digest())
            yield store

    @classmethod
    def _restore_primary_digest(
        cls, connection: Connection[Any], *, objects: _PostgresObjectContent, verifier: LedgerSigner
    ) -> str:
        """Verify one authenticated tenant snapshot while the host holds the restore fence."""
        from psycopg import Error, sql
        from psycopg.rows import tuple_row

        tenant_id = objects.journal.tenant_id
        try:
            with cls._restore_snapshot(connection, objects) as store:
                store.configure_input_admission(verifier)

                sessions = dict(store._rows("SELECT session_id,deletion_state FROM sk_session WHERE tenant_id=%s", (tenant_id,)))
                if store._rows(
                    "SELECT 1 FROM sk_inbox i JOIN sk_session s USING(tenant_id,session_id) "
                    "WHERE i.tenant_id=%s AND i.input_seq>s.inbox_seq LIMIT 1",
                    (tenant_id,),
                ):
                    raise ContentUnavailable("restore primary inbox exceeds its signed admission inventory")
                heads = {session_id: store.verify_ledger(session_id) for session_id in sessions}
                for (session_id,) in store._rows("SELECT session_id FROM sk_tombstone WHERE tenant_id=%s", (tenant_id,)):
                    tombstone = store._tombstone(session_id)
                    if (
                        tombstone is None
                        or tombstone.state is not TombstoneState.COMPLETE
                        or sessions.get(session_id) not in {None, "forgotten"}
                    ):
                        raise ContentUnavailable("restore primary deletion evidence is incomplete")
                    final_seq, chain_digest = heads.get(session_id, (tombstone.final_seq, tombstone.chain_digest))
                    head = SessionHead(tenant_id, session_id, final_seq, chain_digest, tombstone.key_id)
                    tombstone.verify(head, verifier)

                settings = store._one("SELECT storage_major,write_level,database_id,object_journal_binding FROM sk_settings")
                table_digests = {}
                for table in sorted(SESSION_TABLES):
                    order = _RESTORE_PRIMARY_ORDER[table]
                    query = sql.SQL('SELECT * FROM {} WHERE tenant_id=%s ORDER BY session_id COLLATE "C"{}').format(
                        sql.Identifier(table), sql.SQL(order)
                    )
                    digest = sha256()
                    with connection.cursor("vv_restore_primary", row_factory=tuple_row) as cursor:
                        cursor.execute(query, (tenant_id,))
                        for row in cursor:
                            # SQL integers can exceed the safe integer range of canonical JSON.
                            values = [
                                value.hex() if isinstance(value, bytes) else str(value) if type(value) is int else value
                                for value in row
                            ]
                            digest.update(canonical_json_bytes(values) + b"\n")
                    table_digests[table] = digest.hexdigest()
                return canonical_json_sha256(
                    ["vv-agent/S1/postgres-restore-primary/v1", SCHEMA_FINGERPRINT, tenant_id, settings, table_digests]
                )
        except (Error, ContentLifecycleError, TypeError, ValueError):
            raise ContentUnavailable("restore primary evidence could not be verified") from None

    @classmethod
    def _restore_object_evidence(
        cls,
        connection: Connection[Any],
        *,
        objects: _PostgresObjectContent,
        provider: LocalKeyProvider,
        snapshot: _RestoreJournalSnapshot,
        verifier: LedgerSigner,
        deadline_ns: int,
        check_fence: Callable[[], None],
    ) -> tuple[str, str]:
        """Authenticate the object and provider evidence under the caller's exclusive restore fence."""
        if not callable(getattr(verifier, "verify", None)):
            raise ContentUnavailable("restore objects require a ledger verifier")
        storage = objects.objects
        if not isinstance(storage, S3CiphertextStore) or storage._issuer is None:
            raise ContentUnavailable("restore objects require a policy-managed S3 allocation issuer")
        journal = objects.journal.identity
        tenant_id = objects.journal.tenant_id
        allocations = snapshot.allocations
        if not storage._uses_journal(objects.journal) or any(
            entry.journal_id != journal.journal_id or entry.owner is None or entry.owner.tenant_id != tenant_id
            for entry in allocations
        ):
            raise ContentUnavailable("restore objects require the complete confirmed tenant journal")
        check_fence()
        with provider._try_exact_key_state():
            if provider._exact_key_provider_instance_id() != objects.provider_instance_id:
                raise ContentUnavailable("restore objects require their exact key provider")
        call_deadline = storage._transport_deadline(deadline_ns, monotonic_ns)
        storage._require_unversioned(call_deadline)
        expected = {_LOCATOR_VERSION + entry.allocation_id: entry.owner for entry in allocations}
        with cls._restore_snapshot(connection, objects) as store:
            erasures = {}
            scope_roots = {}
            for (session_id,) in store._rows("SELECT session_id FROM sk_tombstone WHERE tenant_id=%s", (tenant_id,)):
                tombstone = store._tombstone(session_id)
                if tombstone is None:
                    raise ContentUnavailable("restore key retirement tombstone is unavailable")
                tombstone.verify(
                    SessionHead(tenant_id, session_id, tombstone.final_seq, tombstone.chain_digest, tombstone.key_id),
                    verifier,
                )
                erasures[session_id] = _erasure_id(session_id, tombstone.signature)
                scope_roots[session_id] = tombstone.scope_root_session_id
            retained = dict(store._rows("SELECT session_id,parent_session_id FROM sk_session WHERE tenant_id=%s", (tenant_id,)))
            sql_keys = store._rows(
                "SELECT session_id,key_id,provider_id,state FROM sk_session_key WHERE tenant_id=%s",
                (tenant_id,),
            )
            store.configure_input_admission(verifier)
            admissions = store._restore_key_admissions({session_id for session_id, *_ in sql_keys})
            rows = store._rows(
                f"SELECT c.session_id,{_content_columns_prefixed('c')},"
                "k.key_id,k.provider_id,k.wrapped_key,k.state,s.deletion_state,"
                "EXISTS(SELECT 1 FROM sk_content_link l WHERE (l.tenant_id,l.session_id,l.content_id)="
                "(c.tenant_id,c.session_id,c.content_id)) "
                "FROM sk_content c LEFT JOIN sk_session s USING(tenant_id,session_id) "
                "LEFT JOIN sk_session_key k USING(tenant_id,session_id) WHERE c.tenant_id=%s",
                (tenant_id,),
            )

        issuer_digest, receipts, rollback_receipts = storage._issuer._restore_inventory_digest(
            allocations, tenant_id=tenant_id, erasures=erasures, scope_roots=scope_roots, deadline_ns=call_deadline
        )
        provider_receipts: dict[str, tuple[_ExactKeyIntent, str | None]] = {}
        for intent, receipt in rollback_receipts.values():
            if not intent.key_id.startswith(objects._key_prefix()) or intent.provider_instance_id != objects.provider_instance_id:
                raise ContentUnavailable("restore rollback retirement has an inconsistent exact key")
            provider_receipts[intent.key_id] = (intent, receipt)
        parents = {}
        for session_id, (key_id, receipt, child_admission) in receipts.items():
            if not key_id.startswith(objects._key_prefix()) or key_id in provider_receipts:
                raise ContentUnavailable("restore erasure receipt has an inconsistent exact key")
            parent_id, admission_id = child_admission or (session_id, "session/create")
            parent = parent_id if child_admission is not None else None
            if session_id in retained and retained[session_id] != parent:
                raise ContentUnavailable("restore child erasure receipt does not match the retained parent")
            parents[session_id] = parent
            intent = _ExactKeyIntent(key_id, objects.provider_instance_id, tenant_id, session_id, parent_id, admission_id)
            provider_receipts[key_id] = (intent, receipt)
        cls._verify_restore_erasure_scopes(scope_roots, parents, retained)

        live_keys = set()
        for entry in snapshot.key_intents:
            intent = entry.intent
            if (
                entry.journal_id != journal.journal_id
                or intent.provider_instance_id != objects.provider_instance_id
                or intent.tenant_id != tenant_id
                or not intent.key_id.startswith(objects._key_prefix())
            ):
                raise ContentUnavailable("restore journal exact key has an inconsistent owner")
            if intent.key_id in rollback_receipts:
                raise ContentUnavailable("restore rollback retirement still has a journal reservation")
            if entry.state == "retired" and provider_receipts.get(intent.key_id) == (intent, entry.evidence_id):
                continue
            if entry.state != "allocating" or intent.key_id in provider_receipts or intent.session_id in erasures:
                raise ContentUnavailable("restore journal exact key retirement is unresolved")
            if admissions.get(intent.session_id) != (intent.admission_root_id, intent.admission_id):
                raise ContentUnavailable("restore exact key does not match its signed admission")
            live_keys.add((intent.session_id, intent.key_id, provider.provider_id, SessionKeyState.ACTIVE.value))
            provider_receipts[intent.key_id] = (intent, None)
        if live_keys != set(sql_keys):
            raise ContentUnavailable("restore exact key inventory does not match the live primary")
        check_fence()
        provider_digest = provider._restore_verified_keys(objects.provider_instance_id, provider_receipts)

        cipher = AESGCMCipher()
        bodies = []
        for session_id, *content_and_key, lifecycle, linked in rows:
            ref, state, nonce, inline, locator = _content_from_row(tuple(content_and_key[:-4]))
            owner = expected.pop(locator, None) if locator is not None else None
            intent = provider_receipts.get(ref.key_id)
            if (
                intent is None
                or intent[0].session_id != session_id
                or owner != objects._owner(intent[0], ref.content_id)
                or lifecycle != "live"
                or state is not ContentState.LIVE
                or inline is not None
                or not linked
                or locator is None
            ):
                raise ContentUnavailable("restore object inventory does not match the live primary locators")
            key = _key_from_row(tenant_id, session_id, tuple(content_and_key[-4:]))
            if (key.provider_id, key.state, key.key_id) != (provider.provider_id, SessionKeyState.ACTIVE, ref.key_id):
                raise ContentUnavailable("restore object key envelope does not match its primary locator")
            encrypted = objects.get(
                tenant_id,
                session_id,
                ref.content_id,
                ref.key_id,
                locator,
                size=ref.size,
                budget=(deadline_ns, monotonic_ns, check_fence),
            )
            with provider._try_exact_key_state():
                key_bytes = provider.unwrap(
                    tenant_id, session_id, WrappedDataKey(tenant_id, session_id, key.key_id, key.wrapped_key)
                )
            _decrypt_verified_content(cipher, key_bytes, tenant_id, session_id, ref, nonce, encrypted)
            bodies.append((locator.hex(), sha256(encrypted).hexdigest()))
        if expected:
            raise ContentUnavailable("restore object inventory has unexpected journal placements")
        check_fence()
        if monotonic_ns() >= deadline_ns:
            raise ContentUnavailable("restore object evidence deadline expired")
        objects_digest = canonical_json_sha256(
            [
                "vv-agent/S1/postgres-restore-objects/v1",
                tenant_id,
                journal.database_id,
                journal.journal_id,
                journal.namespace,
                storage._storage_identity,
                issuer_digest,
                sorted(bodies),
            ]
        )
        return objects_digest, provider_digest

    @staticmethod
    def _verify_restore_erasure_scopes(
        scope_roots: dict[str, str], parents: dict[str, str | None], retained: dict[str, str | None]
    ) -> None:
        for session_id, root in scope_roots.items():
            if scope_roots.get(root) != root:
                raise ContentUnavailable("restore erasure scope is missing its signed root tombstone")
            current: str | None = session_id
            seen: set[str] = set()
            while current is not None and current in parents:
                if current in seen:
                    raise ContentUnavailable("restore child erasure ancestry contains a cycle")
                seen.add(current)
                current = parents[current]
            if root not in seen or (current is not None and current not in retained):
                raise ContentUnavailable("restore erasure scope is missing its exact child ancestry")

    def _restore_key_admissions(self, sessions: set[str]) -> dict[str, tuple[str, str]]:
        """Derive each live exact-key owner from authenticated creation and parent membership."""
        parent_links = {
            session_id: (parent_id, operation_id)
            for session_id, parent_id, operation_id in self._rows(
                "SELECT session_id,parent_session_id,parent_operation_id FROM sk_session "
                "WHERE tenant_id=%s AND session_id=ANY(%s)",
                (self.tenant_id, sorted(sessions)),
            )
        }
        if not sessions.issubset(parent_links):
            raise ContentUnavailable("restore exact key has no primary session")
        direct_parents = {parent_links[sid][0] for sid in sessions} - {None}
        prefixes = {
            session_id: self._prefix(session_id, self._head(session_id), require_worker=False)
            for session_id in sorted(sessions | direct_parents)
        }
        admissions = {}
        for session_id in sessions:
            prefix = prefixes[session_id]
            parent_id, operation_id = parent_links[session_id]
            created = prefix.records[0].record
            if created.kind != "session_created" or (
                created._payload["parent_session_id"],
                created._payload["parent_operation_id"],
            ) != (parent_id, operation_id):
                raise ContentUnavailable("restore exact key owner does not match its signed creation")
            if parent_id is None:
                admissions[session_id] = (session_id, "session/create")
                continue
            parent = prefixes.get(parent_id)
            plan = (
                _child_admission_plan_id(parent.reducer.snapshot(), session_id, operation_id)
                if parent is not None and isinstance(operation_id, str)
                else None
            )
            if plan is None:
                raise ContentUnavailable("restore external child has no unique signed parent admission")
            admissions[session_id] = (parent_id, _child_admission_id(plan))
        return admissions

    def provision_s3_content(
        self,
        *,
        journal: PostgresObjectJournal,
        transport: _S3Transport,
        bucket: str,
        key_provider: LocalKeyProvider,
        _restore_generation: tuple[_RestoreGenerationRegister, _RestoreActivation] | None = None,
        _allocation_policy: tuple[Path, _S3Transport] | None = None,
    ) -> _PostgresObjectContent:
        """Pin a fresh development primary and keep its original process as the activation boundary."""
        installation = self._object_installation()
        if installation is None or installation != (journal.identity.database_id, None):
            raise ContentUnavailable("PostgreSQL object provisioning requires its fresh unbound primary")
        epoch = self._object_primary_epoch()
        if epoch[-1] is not False:
            raise ContentUnavailable("PostgreSQL object provisioning requires a writable primary")
        if _restore_generation is not None:
            register, active = _restore_generation
            register._require_active(
                active, scope=(installation[0], journal.tenant_id), target_id=self._s3_publication_target_id()
            )
        if _allocation_policy is not None and (_restore_generation is None or journal._key_retirement_journal is None):
            raise ContentUnavailable("PostgreSQL terminal erasure requires its restore generation and tenant cleanup role")
        storage = self._s3_storage(journal, transport, bucket, _allocation_policy, provision=True)
        provider_id = key_provider._provision_exact_key_lifecycle()
        owner_key = self._s3_owner_key(journal)
        objects = self._s3_content_activation(journal, storage, key_provider, provider_id, owner_key, epoch, _restore_generation)
        digest = objects.verify_installation(installation[0], key_provider)
        self._provision_object_journal(journal, content_digest=digest, owner_key=owner_key)
        return objects

    @staticmethod
    def _s3_storage(
        journal: PostgresObjectJournal,
        transport: _S3Transport,
        bucket: str,
        allocation_policy: tuple[Path, _S3Transport] | None,
        *,
        provision: bool,
    ) -> S3CiphertextStore:
        issuer = None
        if allocation_policy is not None:
            issuer_path, policy_transport = allocation_policy
            if policy_transport is transport or policy_transport.endpoint_url != transport.endpoint_url:
                raise ContentUnavailable("PostgreSQL allocation policy requires a separate transport on the same endpoint")
            issuer = _SQLiteAllocationIssuer(
                issuer_path,
                journal.identity,
                (transport.endpoint_url, bucket, _allocation_root(journal.identity.namespace)),
                provision=provision,
                policy=_S3AllocationPolicy(policy_transport, bucket),
            )
            issuer.pin_live_file()
        return S3CiphertextStore(transport, bucket=bucket, journal=journal, _issuer=issuer)

    @staticmethod
    def _s3_owner_key(journal: _PostgresContentJournal) -> tuple[int, int]:
        digest = sha256(
            canonical_json_bytes(["vv-agent/S1/postgres-object-owner/v1", journal.identity.database_id, journal.tenant_id])
        ).digest()
        return int.from_bytes(digest[:4], "big") >> 1, int.from_bytes(digest[4:8], "big") >> 1

    def _s3_content_activation(
        self,
        journal: PostgresObjectJournal,
        storage: S3CiphertextStore,
        key_provider: LocalKeyProvider,
        provider_id: str,
        owner_key: tuple[int, int],
        epoch: tuple[Any, ...],
        restore_generation: tuple[_RestoreGenerationRegister, _RestoreActivation] | None,
        *,
        check_host_fence: Callable[[], None] | None = None,
    ) -> _PostgresObjectContent:
        owner_process = getpid()
        owner_pid = self.connection.info.backend_pid
        check_generation: Callable[[], None] | None = None
        reserve_publication: Callable[[str], Callable[[], None]] | None = None
        reserve_deletion_fence: Callable[[str], Callable[[], None]] | None = None
        reserve_key_retirement: Callable[[str, str, str, str], Callable[[], None]] | None = None
        reserve_subtree_retirement: Callable[[str, str, str], Callable[[], None]] | None = None
        reserve_orphan_cleanup: Callable[[bytes, bool], Callable[[], None] | None] | None = None
        pending_key_retirement: Callable[[], tuple[str, str] | None] | None = None
        pending_subtree_retirement: Callable[[], str | None] | None = None
        recover_rollback = None
        if restore_generation is not None:
            register, active = restore_generation
            scope = (journal.identity.database_id, journal.tenant_id)
            target_id = self._s3_publication_target_id()

            def check_generation() -> None:
                if getpid() != owner_process:
                    raise ContentUnavailable("restore publication requires its original host process")
                register._require_active(active, scope=scope, target_id=target_id)

            def reserve_publication(operation_id: str) -> Callable[[], None]:
                return register._reserve_publication(active, operation_id)

            if journal._key_retirement_journal is not None:

                def reserve_deletion_fence(operation_id: str) -> Callable[[], None]:
                    return register._reserve_deletion_fence(active, operation_id)

                def reserve_key_retirement(
                    session_id: str, key_id: str, signature: str, committed_fence: str
                ) -> Callable[[], None]:
                    return register._reserve_key_retirement(active, session_id, key_id, signature, committed_fence)

                if storage._has_retirement_inventory:

                    def reserve_subtree_retirement(
                        session_id: str, scope_digest: str, committed_fence: str
                    ) -> Callable[[], None]:
                        return register._reserve_subtree_retirement(active, session_id, scope_digest, committed_fence)

                    def pending_key_retirement() -> tuple[str, str] | None:
                        return register._pending_key_retirement(active)

                    def pending_subtree_retirement() -> str | None:
                        return register._pending_subtree_retirement(active)

                    def reserve_orphan_cleanup(allocation_id: bytes, resume_only: bool) -> Callable[[], None] | None:
                        return register._reserve_orphan_cleanup(active, allocation_id, resume_only=resume_only)

                    def recover_rollback(
                        store: CorePostgresStore, attempt: _PostgresRollbackAttempt, xid: str, settle: Callable[[], None]
                    ) -> None:
                        self._recover_s3_publication_rollback(store, activation, key_provider, attempt, xid, settle)

        def check_activation(store: CorePostgresStore, provider: KeyProvider) -> None:
            # A provider snapshot preserves the instance ID.
            if provider is not key_provider:
                raise ContentUnavailable("PostgreSQL object activation requires the original key provider")
            if (
                self.connection.closed
                or store._object_primary_epoch() != epoch
                or not store._object_owner_active(owner_pid, owner_key)
            ):
                raise ContentUnavailable("PostgreSQL object activation requires the original current primary")
            if check_generation is not None:
                check_generation()
            if check_host_fence is not None:
                check_host_fence()

        activation = _PostgresObjectContent(
            journal,
            storage,
            provider_id,
            check_activation,
            monotonic_ns,
            reserve_publication,
            reserve_deletion_fence,
            reserve_key_retirement,
            root_model_turns=restore_generation is not None and storage._has_retirement_inventory,
            reserve_orphan_cleanup=reserve_orphan_cleanup,
            pending_key_retirement=pending_key_retirement,
            pending_subtree_retirement=pending_subtree_retirement,
            reserve_subtree_retirement=reserve_subtree_retirement,
            recover_rollback=recover_rollback,
        )
        return activation

    @staticmethod
    def _s3_live_root_owns_key(store: CorePostgresStore, owner: AllocationOwner, provider: LocalKeyProvider) -> bool:
        return store._rows(
            "SELECT k.key_id,k.provider_id,k.state,s.deletion_state,s.parent_session_id FROM sk_session_key k "
            "JOIN sk_session s USING(tenant_id,session_id) WHERE k.tenant_id=%s AND k.session_id=%s FOR SHARE OF k,s",
            (owner.tenant_id, owner.session_id),
        ) == [(owner.key_id, provider.provider_id, "active", "live", None)]

    @staticmethod
    def _s3_live_append_owns_key(
        store: CorePostgresStore, objects: _PostgresObjectContent, owner: AllocationOwner, provider: LocalKeyProvider
    ) -> bool:
        if owner.admission_session_id == owner.session_id:
            if owner.admission_id != "session/create" or not PostgresStore._s3_live_root_owns_key(store, owner, provider):
                return False
        else:
            if not isinstance(store, PostgresStore) or not objects.supports_child_turns:
                return False
            if store._rows(
                "SELECT k.key_id,k.provider_id,s.parent_session_id FROM sk_session_key k "
                "JOIN sk_session s USING(tenant_id,session_id) JOIN sk_session p "
                "ON p.tenant_id=s.tenant_id AND p.session_id=s.parent_session_id "
                "WHERE k.tenant_id=%s AND k.session_id=%s AND k.state='active' "
                "AND s.deletion_state='live' AND p.deletion_state='live' FOR SHARE OF k,s,p",
                (owner.tenant_id, owner.session_id),
            ) != [(owner.key_id, provider.provider_id, owner.admission_session_id)]:
                return False
            if store._restore_key_admissions({owner.session_id}) != {
                owner.session_id: (owner.admission_session_id, owner.admission_id)
            }:
                return False
            created = store.read(owner.session_id, limit=1).records[0].record
            if ContentRef.from_dict(created._payload["workspace"]).key_id != owner.key_id:
                return False
        key = objects._key(owner.tenant_id, owner.session_id, owner.key_id).intent
        if objects._owner(key, owner.content_id) != owner:
            return False
        with provider._try_exact_key_state():
            return provider._verify_exact_retirement(key, require_owned=True) is None

    @staticmethod
    def _s3_rollback_delivery_parent(
        store: CorePostgresStore, objects: _PostgresObjectContent, child_id: str, cursor: str
    ) -> str:
        if not isinstance(store, PostgresStore) or not objects.supports_child_turns:
            raise ContentCleanupUnavailable("PostgreSQL rollback child delivery is not registered")
        rows = store._rows(
            "SELECT s.parent_session_id,c.last_seq FROM sk_session s JOIN sk_consumer c USING(tenant_id,session_id) "
            "WHERE s.tenant_id=%s AND s.session_id=%s AND s.deletion_state='live' "
            "AND c.consumer='child_delivery' FOR SHARE OF s,c",
            (store.tenant_id, child_id),
        )
        if len(rows) != 1 or rows[0][0] is None or str(rows[0][1]) != cursor:
            raise ContentCleanupUnavailable("PostgreSQL rollback child delivery cursor or owner changed")
        (parent_id, _) = store._restore_key_admissions({child_id})[child_id]
        if parent_id != rows[0][0]:
            raise ContentCleanupUnavailable("PostgreSQL rollback child delivery lacks its signed parent")
        return parent_id

    @staticmethod
    def _recover_s3_publication_rollback(
        store: CorePostgresStore,
        objects: _PostgresObjectContent,
        provider: LocalKeyProvider,
        attempt: _PostgresRollbackAttempt,
        xid: str,
        settlement: Callable[[], None],
    ) -> None:
        adapter = objects.objects
        journal = objects.journal._key_retirement_journal
        if (
            not isinstance(settlement, _RestorePublicationSettlement)
            or settlement.operation_id != canonical_json_bytes(attempt.operation).decode("utf-8")
            or not isinstance(adapter, S3CiphertextStore)
            or not isinstance(journal, PostgresAllocationJournal)
        ):
            raise ContentCleanupUnavailable("PostgreSQL rollback lacks its exact publication authority")

        reservation = settlement
        tenant_id = objects.journal.tenant_id
        kind, session_id, *identity = attempt.operation
        root_create = kind in {"session/create", "session/fork"}
        clock = objects.clock_ns
        deadline_ns = clock() + 15_000_000_000
        cutoff_ns = deadline_ns - _EXTERNAL_COMMIT_RESERVE_NS

        def check_activation() -> None:
            objects.check_activation(store, provider)
            reservation.require_pending()

        def settle_after_commit() -> None:
            check_activation()
            reservation()

        with (
            journal._rollback_budget(cutoff_ns, clock),
            store._object_publication_atomic(
                objects.journal,
                content_digest=objects._binding_digest(),
                deadline_ns=deadline_ns,
                clock_ns=clock,
                check_activation=check_activation,
                reserve_publication=lambda: settle_after_commit,
            ) as (tx, check_publication),
        ):
            remaining_ms = (cutoff_ns - clock()) // 1_000_000
            if remaining_ms <= 0:
                raise ContentCleanupUnavailable("PostgreSQL publication rollback budget expired")
            if store.connection.info.server_version >= 170000:
                store._rows("SELECT set_config('transaction_timeout',%s,true)", (f"{remaining_ms}ms",))
            if store._one("SELECT pg_catalog.pg_xact_status(%s::xid8)", (xid,)) != ("aborted",):
                raise ContentCleanupUnavailable("PostgreSQL publication rollback was not confirmed")
            if not attempt.keys and not attempt.puts:
                return
            issuer = adapter._issuer
            if issuer is None:
                raise ContentCleanupUnavailable("PostgreSQL rollback lacks its exact allocation issuer")
            attempt_id = reservation.rollback_attempt_id(xid)

            def check_fence() -> None:
                tx._check_external_budget(cutoff_ns, clock)
                check_publication()
                check_activation()
                tx._check_external_budget(cutoff_ns, clock)

            if len({item.key_id for item in attempt.keys}) != len(attempt.keys) or len(
                {locator for _, locator in attempt.puts}
            ) != len(attempt.puts):
                raise ContentCleanupUnavailable("PostgreSQL rollback recorded a duplicate resource")
            if attempt.keys and not (root_create or kind == "session/append"):
                raise ContentCleanupUnavailable("PostgreSQL rollback operation cannot allocate new session keys")
            keys: list[KeyIntent] = []
            allocations: list[tuple[Allocation, bool]] = []
            for intent in attempt.keys:
                check_fence()
                if (
                    intent.tenant_id != tenant_id
                    or intent.provider_instance_id != objects.provider_instance_id
                    or not intent.key_id.startswith(objects._key_prefix())
                    or intent.admission_root_id != session_id
                    or (
                        (intent.session_id, intent.admission_id) != (session_id, "session/create")
                        if root_create
                        else intent.session_id == session_id or not intent.admission_id.startswith("session/child-admission/")
                    )
                    or store._rows(
                        "SELECT 1 FROM sk_session WHERE tenant_id=%s AND session_id=%s "
                        "UNION ALL SELECT 1 FROM sk_session_key WHERE tenant_id=%s AND (session_id=%s OR key_id=%s) "
                        "UNION ALL SELECT 1 FROM sk_content WHERE tenant_id=%s AND (session_id=%s OR key_id=%s)",
                        (
                            tenant_id,
                            intent.session_id,
                            tenant_id,
                            intent.session_id,
                            intent.key_id,
                            tenant_id,
                            intent.session_id,
                            intent.key_id,
                        ),
                    )
                ):
                    raise ContentCleanupUnavailable("PostgreSQL rollback key has a mismatched owner or primary reference")
                key = journal.get_key_intent(intent.provider_instance_id, intent.key_id)
                if key is None or key.intent != intent or key.state != "allocating":
                    raise ContentCleanupUnavailable("PostgreSQL rollback key intent changed")
                keys.append(key)

            by_key = {key.intent.key_id: key for key in keys}
            live_owner = next((owner for owner, _ in attempt.puts if owner.key_id not in by_key), None)
            if live_owner is not None:
                check_fence()
                if kind == "session/child-delivery":
                    (cursor,) = identity
                    live_sid = PostgresStore._s3_rollback_delivery_parent(store, objects, session_id, cursor)
                elif kind in {"session/append", "session/input"}:
                    live_sid = session_id
                else:
                    raise ContentCleanupUnavailable("PostgreSQL rollback operation cannot use an existing session key")
                if (
                    live_owner.tenant_id != tenant_id
                    or live_owner.provider_instance_id != objects.provider_instance_id
                    or live_owner.session_id != live_sid
                    or (kind == "session/input" and live_owner.admission_session_id != live_sid)
                    or not PostgresStore._s3_live_append_owns_key(store, objects, live_owner, provider)
                ):
                    raise ContentCleanupUnavailable("PostgreSQL rollback ciphertext has a mismatched live key owner")
            created_allocations: dict[str, set[Allocation]] = {key_id: set() for key_id in by_key}
            for owner, locator in attempt.puts:
                check_fence()
                key = by_key.get(owner.key_id)
                uses_live_key = key is None
                if (
                    owner.tenant_id != tenant_id
                    or owner.provider_instance_id != objects.provider_instance_id
                    or (key is not None and owner != objects._owner(key.intent, owner.content_id))
                    or (uses_live_key and (live_owner is None or owner != replace(live_owner, content_id=owner.content_id)))
                    or len(locator) != 33
                    or not locator.startswith(_LOCATOR_VERSION)
                    or store._rows(
                        "SELECT 1 FROM sk_content WHERE tenant_id=%s AND object_locator=%s LIMIT 1", (tenant_id, locator)
                    )
                ):
                    raise ContentCleanupUnavailable("PostgreSQL rollback ciphertext has a mismatched owner or primary reference")
                allocation = journal.get(locator[1:])
                if allocation is None or allocation.owner != owner or not allocation.put_confirmed:
                    raise ContentCleanupUnavailable("PostgreSQL rollback lacks a confirmed exact PUT")
                allocations.append((allocation, uses_live_key))
                if key is not None:
                    created_allocations[owner.key_id].add(allocation)
            for key in keys:
                check_fence()
                if set(journal.exact_key_allocations(key)) != created_allocations[key.intent.key_id]:
                    raise ContentCleanupUnavailable("PostgreSQL rollback key has unattributed ciphertext")

            def transport_deadline() -> int:
                return adapter._transport_deadline(cutoff_ns, clock)

            with provider._try_exact_key_state():
                for key in keys:
                    check_fence()
                    if provider._verify_exact_retirement(key.intent, require_owned=True) is not None:
                        raise ContentCleanupUnavailable("PostgreSQL rollback key owner is already retired")
            pin_until_ns = 0
            for allocation, uses_live_key in allocations:
                check_fence()
                absent = issuer.require_retired_allocation(allocation, deadline_ns=transport_deadline())
                if allocation.state != "bound" or allocation.delete_confirmed or absent:
                    raise ContentCleanupUnavailable("PostgreSQL rollback ciphertext retirement has changed")
                if uses_live_key:
                    pin_remaining_ms = journal._live_allocation_ms(allocation, check_deadline=check_fence)
                    if pin_remaining_ms is not None:
                        pin_until_ns = max(pin_until_ns, clock() + pin_remaining_ms * 1_000_000)
            if allocations:
                adapter._require_unversioned(transport_deadline())
            pin_wait_ns = pin_until_ns - clock()
            if pin_wait_ns > 0:
                if pin_until_ns >= cutoff_ns:
                    raise ContentCleanupUnavailable("PostgreSQL rollback upload pin outlasts its cleanup budget")
                sleep(pin_wait_ns / 1_000_000_000)
            for allocation, uses_live_key in allocations:
                check_fence()
                claim = journal.claim_bound(allocation, require_expired_pin=uses_live_key)
                if claim is None:
                    raise ContentCleanupUnavailable("PostgreSQL rollback lost its exact ciphertext claim")
                adapter._require_cleanup_claim(claim, check_fence)
                issuer.erase_retired_object(claim.allocation_id, deadline_ns=transport_deadline())
                check_fence()
                confirmed = journal.confirm_bound_delete(claim)
                if not journal.finish_reap(confirmed, remote_terminal=True):
                    raise ContentCleanupUnavailable("PostgreSQL rollback ciphertext release was unconfirmed")
                check_fence()
                issuer.release_erased_allocation(claim.allocation_id)
            for key in keys:
                with provider._try_exact_key_state():
                    retired = objects._retire(provider, key, journal=journal, check_fence=check_fence)
                    evidence_id = retired.evidence_id
                    if evidence_id is None or provider._verify_exact_retirement(key.intent, require_owned=True) != evidence_id:
                        raise ContentCleanupUnavailable("PostgreSQL rollback key retirement was unconfirmed")
                check_fence()
                issuer.record_postgres_rollback_key(key.intent, evidence_id, attempt_id)
                check_fence()
                if not journal.finish_key_intent(retired):
                    raise ContentCleanupUnavailable("PostgreSQL rollback key release was unconfirmed")

    def _s3_reopen_source_id(self) -> str:
        from psycopg import Error

        database, schema, started, recovery = self._object_primary_epoch()
        if recovery is not False:
            raise ContentUnavailable("planned PostgreSQL reopen requires the same writable server")
        try:
            (system_id,) = self._one("SELECT system_identifier::text FROM pg_catalog.pg_control_system()")
        except Error:
            raise ContentUnavailable("planned PostgreSQL reopen requires the server system identity") from None
        return "planned-postgres:" + canonical_json_sha256([system_id, database, schema, started.astimezone(UTC).isoformat()])

    def _s3_reopen_evidence(
        self,
        tenant_connection: Connection[Any],
        journal_connection: Connection[Any],
        *,
        objects: _PostgresObjectContent,
        key_provider: LocalKeyProvider,
        verifier: LedgerSigner,
        deadline_ns: int,
        check_fence: Callable[[], None],
    ) -> _RestoreEvidence:
        check_fence()
        with self._restore_snapshot(tenant_connection, objects) as tenant:
            if tenant._object_primary_epoch() != self._object_primary_epoch():
                raise ContentUnavailable("planned PostgreSQL reopen tenant connection belongs to a different database")
        journal = _restore_journal_snapshot(
            journal_connection, identity=objects.journal.identity, tenant_id=objects.journal.tenant_id
        )
        primary = self._restore_primary_digest(tenant_connection, objects=objects, verifier=verifier)
        ciphertext, provider = self._restore_object_evidence(
            tenant_connection,
            objects=objects,
            provider=key_provider,
            snapshot=journal,
            verifier=verifier,
            deadline_ns=deadline_ns,
            check_fence=check_fence,
        )
        check_fence()
        return _RestoreEvidence(primary, journal.digest, provider, ciphertext)

    def _drain_s3_for_reopen(
        self,
        *,
        objects: _PostgresObjectContent,
        key_provider: LocalKeyProvider,
        register: _RestoreGenerationRegister,
        active: _RestoreActivation,
        check_host_fence: Callable[[], None],
    ) -> _SealTicket:
        """Stop the original owner and return the exact durable ticket for evidence collection."""
        check_host_fence()
        if (
            objects.reserve_key_retirement is None
            or not isinstance(objects.objects, S3CiphertextStore)
            or not objects.objects._has_retirement_inventory
        ):
            raise ContentUnavailable("planned PostgreSQL reopen requires the policy-managed restore generation")
        objects.check_activation(self, key_provider)
        scope = (objects.journal.identity.database_id, objects.journal.tenant_id)
        register._require_active(active, scope=scope, target_id=self._s3_publication_target_id())
        self._s3_reopen_source_id()
        return register.drain(active)

    def _s3_reopen_baseline(
        self,
        *,
        objects: _PostgresObjectContent,
        key_provider: LocalKeyProvider,
        register: _RestoreGenerationRegister,
        ticket: _SealTicket,
        tenant_connection: Connection[Any],
        journal_connection: Connection[Any],
        verifier: LedgerSigner,
        deadline_ns: int,
        check_host_fence: Callable[[], None],
    ) -> _RestoreManifest:
        """Collect or retry one drained baseline while the original owner connection holds its lock."""

        def check_fence() -> None:
            check_host_fence()
            if register.seal_ticket() != ticket:
                raise ContentUnavailable("planned PostgreSQL reopen lost the drained generation")

        check_fence()
        scope = (objects.journal.identity.database_id, objects.journal.tenant_id)
        if register._scope != scope or not self._object_owner_active(
            self.connection.info.backend_pid, self._s3_owner_key(objects.journal)
        ):
            raise ContentUnavailable("planned PostgreSQL reopen baseline requires the original drained owner")
        source = self._s3_reopen_source_id()
        evidence = self._s3_reopen_evidence(
            tenant_connection,
            journal_connection,
            objects=objects,
            key_provider=key_provider,
            verifier=verifier,
            deadline_ns=deadline_ns,
            check_fence=check_fence,
        )
        if self._s3_reopen_source_id() != source:
            raise ContentUnavailable("planned PostgreSQL reopen lost the original database")
        check_fence()
        return _RestoreManifest(*scope, ticket, source, evidence, b"")

    def _reopen_s3_content(
        self,
        *,
        journal: PostgresObjectJournal,
        transport: _S3Transport,
        bucket: str,
        key_provider: LocalKeyProvider,
        allocation_policy: tuple[Path, _S3Transport],
        register: _RestoreGenerationRegister,
        baseline: _RestoreManifest,
        manifest: _RestoreManifest,
        tenant_connection: Connection[Any],
        journal_connection: Connection[Any],
        verifier: LedgerSigner,
        deadline_ns: int,
        check_host_fence: Callable[[], None],
    ) -> tuple[_PostgresObjectContent, _RestoreActivation]:
        """Admit a new owner only for the same database after an authorized planned drain."""
        check_host_fence()
        ticket = register.seal_ticket()
        if self._transaction_in_progress() or self.runtime_mode != "unbound-internal" or journal._key_retirement_journal is None:
            raise ContentUnavailable("planned PostgreSQL reopen requires an idle schema owner and tenant cleanup role")
        self._require_object_schema_owner()
        register._verify_manifest(baseline)
        register._verify_manifest(manifest)
        scope = (journal.identity.database_id, journal.tenant_id)
        if (
            (baseline.installation_id, baseline.tenant_id) != scope
            or baseline.ticket != ticket
            or baseline.target_id != self._s3_reopen_source_id()
            or manifest != replace(baseline, target_id=self._s3_publication_target_id(), signature=manifest.signature)
        ):
            raise ContentUnavailable("planned PostgreSQL reopen baseline or target does not match")

        owner_key = self._s3_owner_key(journal)
        if self._object_owner_active(self.connection.info.backend_pid, owner_key) or self._one(
            "SELECT pg_catalog.pg_try_advisory_lock(%s::int,%s::int)", owner_key
        ) != (True,):
            raise ContentUnavailable("planned PostgreSQL reopen requires the old owner to exit")

        def check_fence() -> None:
            check_host_fence()
            if register.seal_ticket() != ticket:
                raise ContentUnavailable("planned PostgreSQL reopen lost the drained generation")

        def inactive(_: CorePostgresStore, __: KeyProvider) -> None:
            raise ContentUnavailable("planned PostgreSQL reopen has not activated")

        admitted = False
        try:
            storage = self._s3_storage(journal, transport, bucket, allocation_policy, provision=False)
            provider_id = key_provider._exact_key_provider_instance_id()
            candidate = _PostgresObjectContent(journal, storage, provider_id, inactive, monotonic_ns)
            digest = candidate.verify_installation(scope[0], key_provider)
            if self._object_installation() != (scope[0], self._object_journal_digest(journal.identity, digest)):
                raise ContentUnavailable("planned PostgreSQL reopen does not match the original placement")
            observed = self._s3_reopen_evidence(
                tenant_connection,
                journal_connection,
                objects=candidate,
                key_provider=key_provider,
                verifier=verifier,
                deadline_ns=deadline_ns,
                check_fence=check_fence,
            )
            if observed != baseline.evidence or self._s3_reopen_source_id() != baseline.target_id:
                raise ContentUnavailable("planned PostgreSQL reopen evidence does not match the retained baseline")
            epoch = self._object_primary_epoch()
            check_fence()
            active = register._activate_drained(
                manifest,
                target_id=self._s3_publication_target_id(),
                observed=observed,
                check_host_fence=check_host_fence,
            )
            objects = self._s3_content_activation(
                journal,
                storage,
                key_provider,
                provider_id,
                owner_key,
                epoch,
                (register, active),
                check_host_fence=check_host_fence,
            )
            admitted = True
            return objects, active
        finally:
            if not admitted and not self.connection.closed:
                self._one("SELECT pg_catalog.pg_advisory_unlock(%s::int,%s::int)", owner_key)

    @classmethod
    @contextmanager
    def s3_tenant_standalone(
        cls, conninfo: str, *, objects: _PostgresObjectContent, key_provider: LocalKeyProvider
    ) -> Iterator[PostgresStore]:
        """Attach a tenant connection using the provider held by a live development activation."""
        from vv_agent.kernel._content_runtime import bind_content_runtime

        with cls.tenant_standalone(conninfo, tenant_id=objects.journal.tenant_id) as store:
            bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
            yield store

    def collect_s3_orphan(self, tenant_id: str, allocation_id: bytes) -> bool:
        """Reclaim one expired, confirmed upload for a live root on the active object primary."""
        from vv_agent.kernel._content_runtime import content_runtime_binding_for

        _require_id(allocation_id)
        if tenant_id != self.credential_tenant_id or tenant_id != self.tenant_id:
            return False
        binding = content_runtime_binding_for(self)
        objects = binding._object_content if binding is not None else None
        if binding is None or not isinstance(objects, _PostgresObjectContent):
            raise ContentCleanupUnavailable("orphan collection requires the active PostgreSQL object binding")
        adapter = objects.objects
        journal = objects.journal._key_retirement_journal
        reserve_cleanup = objects.reserve_orphan_cleanup
        provider = binding.key_provider
        issuer = adapter._issuer if isinstance(adapter, S3CiphertextStore) else None
        if (
            not isinstance(adapter, S3CiphertextStore)
            or not isinstance(journal, PostgresAllocationJournal)
            or not isinstance(provider, LocalKeyProvider)
            or issuer is None
            or reserve_cleanup is None
        ):
            raise ContentCleanupUnavailable("orphan collection requires the policy-managed PostgreSQL generation")

        def check_activation() -> None:
            objects.check_activation(self, provider)

        resume_only: bool | None = None
        settlement: Callable[[], None] | None = None

        def reserve_publication() -> Callable[[], None]:
            nonlocal settlement
            if resume_only is not None:
                settlement = reserve_cleanup(allocation_id, resume_only)
            return settlement or (lambda: None)

        clock = objects.clock_ns
        deadline = clock() + 5_000_000_000
        commit_reserve_ns = 250_000_000
        cutoff = deadline - commit_reserve_ns
        with self._object_publication_atomic(
            objects.journal,
            content_digest=objects._binding_digest(),
            deadline_ns=deadline,
            clock_ns=clock,
            check_activation=check_activation,
            reserve_publication=reserve_publication,
        ) as (tx, check_publication):

            def check_fence() -> None:
                check_publication()
                check_activation()
                tx._check_external_budget(cutoff, clock)

            def primary_references_allocation() -> bool:
                return bool(
                    self._rows(
                        "SELECT 1 FROM sk_content WHERE tenant_id=%s AND object_locator=%s LIMIT 1",
                        (tenant_id, _LOCATOR_VERSION + allocation_id),
                    )
                )

            candidate = journal.get(allocation_id)
            if candidate is None:
                # Journal removal precedes issuer release. Only an already-reserved cleanup can resume here.
                resume_only = True
                with tx._external_call_budget(reserve_ns=commit_reserve_ns):
                    if settlement is None:
                        return False
                    check_fence()
                    if primary_references_allocation():
                        raise ContentCleanupUnavailable("primary still references the orphan allocation")
                    issuer.release_erased_allocation(allocation_id)
                return True
            owner = candidate.owner
            if (
                owner is None
                or not candidate.put_confirmed
                or (owner.tenant_id, owner.admission_session_id, owner.admission_id, owner.provider_instance_id)
                != (tenant_id, owner.session_id, "session/create", objects.provider_instance_id)
                or journal._live_allocation_ms(candidate, check_deadline=check_fence) is not None
            ):
                return False
            if not self._s3_live_root_owns_key(self, owner, provider):
                return False
            if primary_references_allocation():
                return False
            check_fence()
            transport_deadline = adapter._transport_deadline(cutoff, clock)
            absent = issuer.require_retired_allocation(candidate, deadline_ns=transport_deadline)
            adapter._require_unversioned(transport_deadline)
            if candidate.delete_confirmed and not absent:
                raise ContentCleanupUnavailable("orphan deletion lacks its independent absence receipt")
            resume_only = False
            with tx._external_call_budget(reserve_ns=commit_reserve_ns):
                check_fence()
                claim = journal.claim_bound(candidate, require_expired_pin=True)
                if claim is None:
                    raise ContentCleanupUnavailable("PostgreSQL orphan cleanup lost its exact object claim")
                if not absent:
                    adapter._require_cleanup_claim(claim, check_fence)
                    try:
                        issuer.erase_retired_object(allocation_id, deadline_ns=transport_deadline)
                    except ContentUnavailable as exc:
                        raise ContentCleanupUnavailable("PostgreSQL orphan deletion is unconfirmed") from exc
                check_fence()
                confirmed = journal.confirm_bound_delete(claim)
                if not journal.finish_reap(confirmed, remote_terminal=True):
                    raise ContentCleanupUnavailable("PostgreSQL orphan allocation release is unconfirmed")
                check_fence()
                issuer.release_erased_allocation(allocation_id)
            return True

    @classmethod
    @contextmanager
    def worker_standalone(cls, conninfo: str, *, fold_factory: Callable[[], Fold] = Fold) -> Iterator[PostgresStore]:
        with cls._connect(conninfo) as connection:
            yield cls(connection, runtime_binding=RuntimeBinding("worker"), fold_factory=fold_factory)

    @classmethod
    @contextmanager
    def shared_gateway_standalone(
        cls,
        conninfo: str,
        *,
        fold_factory: Callable[[], Fold] = Fold,
    ) -> Iterator[PostgresStore]:
        with cls._connect(conninfo) as connection:
            yield cls(connection, runtime_binding=RuntimeBinding("shared-gateway"), fold_factory=fold_factory)

    @classmethod
    @contextmanager
    def schema_admin_standalone(
        cls,
        conninfo: str,
        *,
        fold_factory: Callable[[], Fold] = Fold,
    ) -> Iterator[PostgresStore]:
        with cls._connect(conninfo) as connection:
            yield cls(connection, runtime_binding=UNBOUND_INTERNAL_BINDING, fold_factory=fold_factory)


def join_transaction(connection: Connection[Any]) -> SQLSessionTx:
    """Join the host's open transaction; never open a connection or commit it."""

    from psycopg.pq import TransactionStatus

    if connection.info.transaction_status != TransactionStatus.INTRANS:
        raise RuntimeError("join_transaction requires an open INTRANS PostgreSQL transaction")
    binding = _read_runtime_binding(connection, allow_unbound_internal=False)
    store = PostgresStore(connection, runtime_binding=binding)
    if store._object_content_pinned:
        raise ContentUnavailable("PostgreSQL object publication cannot join a host-owned transaction")
    return SQLSessionTx(store)


class PostgresContentStore(CorePostgresContentStore):
    """SDK PostgreSQL adapter with the production cipher bound by default."""

    def __init__(
        self,
        source: PostgresStore | SQLSessionTx | Connection[Any],
        key_provider: KeyProvider,
        *,
        provider_id: str | None = None,
    ) -> None:
        super().__init__(
            source,
            key_provider,
            AESGCMCipher(),
            provider_id=provider_id,
        )
