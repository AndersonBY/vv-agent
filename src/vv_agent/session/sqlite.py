"""SDK defaults for the actual core SQLite adapter."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from vv_agent.kernel._content import ContentCleanupUnavailable, ContentUnavailable, KeyProvider
from vv_agent.kernel._external_content import _SQLiteObjectContent
from vv_agent.kernel._sql import SQLSessionTx, _TenantSQLStore
from vv_agent.kernel._sqlite import DDL as DDL
from vv_agent.kernel._sqlite import DEFAULT_BUSY_TIMEOUT_MS, DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS, CoreSQLiteContentStore
from vv_agent.kernel._sqlite import SQLiteStore as CoreSQLiteStore

from ._s3_allocation_policy import _S3AllocationPolicy
from ._s3_transport import _S3Transport
from ._sqlite_allocation_issuer import _SQLiteAllocationIssuer
from ._sqlite_allocation_journal import SQLiteAllocationJournal
from .content_store import AESGCMCipher, LocalKeyProvider
from .reducer import Fold
from .s3_content import S3CiphertextStore, _allocation_root
from .sql import SQLStore
from .timing import Clock, SystemClock


@dataclass(slots=True)
class _PrimaryImageCache:
    snapshot: tuple[tuple[int, int], bytes] | None = None


class SQLiteStore(CoreSQLiteStore, SQLStore):
    def __init__(
        self,
        path: str,
        *,
        clock: Clock | None = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        heartbeat_busy_timeout_ms: int = DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS,
    ):
        self._current_issuer: _SQLiteAllocationIssuer | None = None
        self._primary_image = _PrimaryImageCache()
        super().__init__(
            path,
            fold_factory=Fold,
            clock=clock if clock is not None else SystemClock(),
            busy_timeout_ms=busy_timeout_ms,
            heartbeat_busy_timeout_ms=heartbeat_busy_timeout_ms,
        )

    def _primary_digest(self) -> bytes:
        return sha256(self.connection.serialize()).digest()

    def _primary_image_stamp(self) -> tuple[int, int]:
        (version,) = self.connection.execute("PRAGMA data_version").fetchone()
        return version, self.connection.total_changes

    def _current_primary_digest(self, stamp: tuple[int, int]) -> bytes:
        cached = self._primary_image.snapshot
        if cached is not None and cached[0] == stamp:
            return cached[1]
        digest = self._primary_digest()
        self._primary_image.snapshot = (stamp, digest)
        return digest

    def _finalize_transaction(self, tx: SQLSessionTx) -> None:
        if self._current_issuer is not None and tx._owns_commit:
            self._transaction_state.commit_fence = tx._finalize_lease_fence
        else:
            super()._finalize_transaction(tx)

    @contextmanager
    def _transaction(self) -> Iterator[bool]:
        issuer = self._current_issuer
        if issuer is None:
            with super()._transaction() as outer:
                yield outer
            return
        path = Path(self.path)
        previous = prepared = None
        with self._connection_lock, issuer._primary_transactions:
            if self._transaction_state.depth == 0 and self.connection.in_transaction:
                raise ContentUnavailable("enrolled SQLite writes require a store-owned primary transaction")

            def record_commit_dispatch() -> None:
                if previous is not None and prepared is not None:
                    issuer.mark_primary_commit(previous, prepared)

            def settle_rollback() -> None:
                if previous is not None and prepared is not None:
                    if self._primary_digest() != previous:
                        raise ContentUnavailable("rolled-back SQLite image did not match its prior checkpoint")
                    issuer.discard_primary(previous, prepared)
                    self._primary_image.snapshot = ((stamp[0], self.connection.total_changes), previous)

            with super()._transaction(before_commit=record_commit_dispatch, after_rollback=settle_rollback) as outer:
                if outer:
                    stamp = self._primary_image_stamp()
                    previous = self._current_primary_digest(stamp)
                    issuer.verify_primary(path, previous)
                yield outer
                if outer and self.connection.total_changes != stamp[1]:
                    assert previous is not None
                    candidate = self._primary_digest()
                    if candidate != previous:
                        prepared = candidate
                        issuer.prepare_primary(previous, candidate)
            if previous is not None:
                if prepared is not None:
                    issuer.settle_primary(previous, prepared)
                self._primary_image.snapshot = ((stamp[0], self.connection.total_changes), prepared or previous)

    @classmethod
    @contextmanager
    def standalone(
        cls,
        path: str,
        *,
        clock: Clock | None = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        heartbeat_busy_timeout_ms: int = DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS,
    ) -> Iterator[SQLiteStore]:
        with cls._owned(
            cls(
                path,
                clock=clock,
                busy_timeout_ms=busy_timeout_ms,
                heartbeat_busy_timeout_ms=heartbeat_busy_timeout_ms,
            )
        ) as store:
            yield store

    @contextmanager
    def _configured_connection(self, *, busy_timeout_ms: int) -> Iterator[SQLiteStore]:
        with self._inherit_runtime_configuration(
            SQLiteStore.standalone(
                self.path,
                clock=self.clock,
                busy_timeout_ms=busy_timeout_ms,
                heartbeat_busy_timeout_ms=self.heartbeat_busy_timeout_ms,
            )
        ) as store:
            assert isinstance(store, SQLiteStore)
            store._current_issuer = self._current_issuer
            yield store

    def _heartbeat_connection(self):
        return self._configured_connection(busy_timeout_ms=self.heartbeat_busy_timeout_ms)

    def drive_store_factory(self):
        if self._current_issuer is None:
            return super().drive_store_factory()

        @contextmanager
        def open_store():
            with self._configured_connection(busy_timeout_ms=self.busy_timeout_ms) as store:
                yield store if self.claims_all_tenants else store.for_tenant(self.tenant_id)

        return open_store

    @classmethod
    @contextmanager
    def s3_standalone(
        cls,
        path: str,
        *,
        journal_path: Path,
        namespace: str,
        bucket: str,
        transport: _S3Transport,
        key_provider: LocalKeyProvider,
        provision: bool = False,
        clock: Clock | None = None,
        allocation_issuer_path: Path | None = None,
        allocation_policy_transport: _S3Transport | None = None,
    ) -> Iterator[SQLiteStore]:
        """Open a local development S1 store with an explicit ciphertext backend."""
        from vv_agent.kernel._content_runtime import bind_content_runtime

        if allocation_policy_transport is not None and (
            allocation_issuer_path is None
            or transport is allocation_policy_transport
            or transport.endpoint_url != allocation_policy_transport.endpoint_url
        ):
            raise ContentUnavailable("allocation policy requires its own transport to the issuer's storage endpoint")
        if allocation_issuer_path is not None:
            issuer_directory = allocation_issuer_path.resolve().parent
            data_paths = (Path(path), journal_path, key_provider._state_path)
            if any(data_path.resolve().is_relative_to(issuer_directory) for data_path in data_paths):
                raise ContentUnavailable("allocation issuer requires a separate state directory")

        with cls.standalone(path, clock=clock) as store:
            store.install_schema()
            placement = store._object_installation()
            if placement is None or (placement[1] is None) != provision:
                raise ContentUnavailable("SQLite external content provisioning does not match the primary")
            if provision:
                identity = SQLiteAllocationJournal.provision(journal_path, database_id=placement[0], namespace=namespace)
                journal = SQLiteAllocationJournal(journal_path, identity)
                provider_id = key_provider._provision_exact_key_lifecycle()
            else:
                journal = SQLiteAllocationJournal.open(journal_path)
                provider_id = key_provider._exact_key_provider_instance_id()
            if journal.identity.namespace != namespace or journal.identity.database_id != placement[0]:
                raise ContentUnavailable("external content journal belongs to a different SQLite installation")
            issuer = None
            if allocation_issuer_path is not None:
                issuer = _SQLiteAllocationIssuer(
                    allocation_issuer_path,
                    journal.identity,
                    (transport.endpoint_url, bucket, _allocation_root(namespace)),
                    provision=provision,
                    policy=(
                        None if allocation_policy_transport is None else _S3AllocationPolicy(allocation_policy_transport, bucket)
                    ),
                    sqlite_primary=allocation_policy_transport is not None,
                )
            objects = _SQLiteObjectContent(
                journal,
                S3CiphertextStore(transport, bucket=bucket, journal=journal, _issuer=issuer),
                provider_id,
                rollback_key_provider=key_provider if type(key_provider) is LocalKeyProvider else None,
            )
            if provision:
                store._provision_object_content(lambda database_id: objects.verify_installation(database_id, key_provider))
            if issuer is not None and issuer.policy_managed:
                initial = store._current_primary_digest(store._primary_image_stamp())
                with issuer.activate_primary(Path(path), initial, provision=provision):
                    store._current_issuer = issuer
                    bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
                    yield store
            else:
                bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
                yield store

    def collect_unbound_s3_reservations(self, *, limit: int = 8, after: tuple[int, bytes] = (0, b"")) -> tuple[int, bytes] | None:
        """Reject cleanup until current ownership can be verified independently."""
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("S3 reservation cleanup limit must be between 1 and 64")
        raise ContentCleanupUnavailable("S3 reservation cleanup requires independent current ownership evidence")


class SQLiteContentStore(CoreSQLiteContentStore):
    """SDK SQLite adapter with the production cipher bound by default."""

    def __init__(
        self,
        source: SQLiteStore | _TenantSQLStore | SQLSessionTx | sqlite3.Connection,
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
