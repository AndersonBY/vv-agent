"""SDK defaults for the actual core SQLite adapter."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

from vv_agent.kernel._content import ContentCleanupUnavailable, ContentUnavailable, KeyProvider
from vv_agent.kernel._external_content import _SQLiteObjectContent
from vv_agent.kernel._sql import SQLSessionTx, _TenantSQLStore
from vv_agent.kernel._sqlite import DDL as DDL
from vv_agent.kernel._sqlite import DEFAULT_BUSY_TIMEOUT_MS, DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS, CoreSQLiteContentStore
from vv_agent.kernel._sqlite import SQLiteStore as CoreSQLiteStore

from ._s3_transport import _S3Transport
from ._sqlite_allocation_journal import SQLiteAllocationJournal
from .content_store import AESGCMCipher, LocalKeyProvider
from .reducer import Fold
from .s3_content import S3CiphertextStore
from .sql import SQLStore
from .timing import Clock, SystemClock


class SQLiteStore(CoreSQLiteStore, SQLStore):
    def __init__(
        self,
        path: str,
        *,
        clock: Clock | None = None,
        busy_timeout_ms: int = DEFAULT_BUSY_TIMEOUT_MS,
        heartbeat_busy_timeout_ms: int = DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS,
    ):
        super().__init__(
            path,
            fold_factory=Fold,
            clock=clock if clock is not None else SystemClock(),
            busy_timeout_ms=busy_timeout_ms,
            heartbeat_busy_timeout_ms=heartbeat_busy_timeout_ms,
        )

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

    def _heartbeat_connection(self):
        return self._inherit_runtime_configuration(
            SQLiteStore.standalone(
                self.path,
                clock=self.clock,
                busy_timeout_ms=self.heartbeat_busy_timeout_ms,
                heartbeat_busy_timeout_ms=self.heartbeat_busy_timeout_ms,
            )
        )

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
    ) -> Iterator[SQLiteStore]:
        """Open a local development S1 store with an explicit ciphertext backend."""
        from vv_agent.kernel._content_runtime import bind_content_runtime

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
            objects = _SQLiteObjectContent(
                journal,
                S3CiphertextStore(transport, bucket=bucket, journal=journal),
                provider_id,
                rollback_key_provider=key_provider if type(key_provider) is LocalKeyProvider else None,
            )
            if provision:
                store._provision_object_content(lambda database_id: objects.verify_installation(database_id, key_provider))
            bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
            yield store

    def collect_unbound_s3_reservations(self, *, limit: int = 8, after: tuple[int, bytes] = (0, b"")) -> tuple[int, bytes] | None:
        """Retry deletion of expired unowned reservations and keep claims for reconciliation."""
        from vv_agent.kernel._content_runtime import _verify_content_binding, content_runtime_binding_for

        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("S3 reservation cleanup limit must be between 1 and 64")
        binding = content_runtime_binding_for(self)
        if binding is None or binding._object_content is None:
            raise ContentCleanupUnavailable("SQLite S3 content is unavailable")
        objects = binding._object_content
        clock = self.clock.monotonic_ns
        with self.atomic() as tx:
            self._require_content_write_fence(tx)
            tx._bind_persistence_deadline(clock() + 5_000_000_000, clock)
            with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, deadline_clock):

                def check_fence() -> None:
                    self._require_content_write_fence(tx)
                    tx._check_external_budget(deadline, deadline_clock)

                _verify_content_binding(self, binding)
                journal = cast(SQLiteAllocationJournal, objects.journal)
                candidates = journal.anonymous_candidates(limit=limit, after=after)
                for candidate in candidates:
                    check_fence()
                    claim = journal.claim_anonymous(candidate.allocation_id)
                    if claim is not None:
                        objects.objects.delete_claimed(
                            claim, check_fence=check_fence, deadline_ns=deadline, clock_ns=deadline_clock
                        )
        return (candidates[-1].pin_until_ms, candidates[-1].allocation_id) if candidates else None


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
