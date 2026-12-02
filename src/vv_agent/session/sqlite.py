"""SDK defaults for the actual core SQLite adapter."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from vv_agent.kernel._allocation_journal import _require_id
from vv_agent.kernel._content import ContentBindingMismatch, ContentCleanupUnavailable, ContentUnavailable, KeyProvider
from vv_agent.kernel._external_content import _SQLiteObjectContent
from vv_agent.kernel._sql import SQLSessionTx, _TenantSQLStore
from vv_agent.kernel._sqlite import DDL as DDL
from vv_agent.kernel._sqlite import DEFAULT_BUSY_TIMEOUT_MS, DEFAULT_HEARTBEAT_BUSY_TIMEOUT_MS, CoreSQLiteContentStore
from vv_agent.kernel._sqlite import SQLiteStore as CoreSQLiteStore

from ._s3_allocation_policy import _S3AllocationPolicy
from ._s3_transport import _S3Transport
from ._sqlite_allocation_issuer import _RollbackAttempt, _SQLiteAllocationIssuer
from ._sqlite_allocation_journal import SQLiteAllocationJournal
from .content_store import AESGCMCipher, LocalKeyProvider
from .reducer import Fold
from .s3_content import _LOCATOR_VERSION, S3CiphertextStore, _allocation_root
from .sql import SQLStore
from .timing import Clock, SystemClock


@dataclass(slots=True)
class _PrimaryImageCache:
    snapshot: tuple[tuple[int, int], bytes] | None = None


def _primary_image_digest(image: bytes) -> bytes:
    data = memoryview(image)
    page_size = int.from_bytes(data[16:18], "big")
    if page_size == 1:
        page_size = 65536
    if (
        data[:16] != b"SQLite format 3\x00"
        or page_size < 512
        or page_size > 65536
        or page_size & (page_size - 1)
        or len(data) < page_size
        or int.from_bytes(data[28:32], "big") * page_size != len(data)
        or data[24:28] != data[92:96]
        or not 3_007_000 <= int.from_bytes(data[96:100], "big") < 4_000_000
    ):
        raise ContentUnavailable("external content current SQLite image header is invalid")
    # A WAL commit that updates page 1 can write both counters and the library version.
    digest = sha256(data[:24])
    digest.update(b"\x00" * 4)
    digest.update(data[28:92])
    digest.update(b"\x00" * 8)
    digest.update(data[100:])
    return digest.digest()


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
        return _primary_image_digest(self.connection.serialize())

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
        attempt = None
        with self._connection_lock, issuer._primary_transactions:
            if self._transaction_state.depth == 0 and self.connection.in_transaction:
                raise ContentUnavailable("enrolled SQLite writes require a store-owned primary transaction")

            def record_commit_dispatch() -> None:
                if previous is not None and prepared is not None:
                    issuer.mark_primary_commit(previous, prepared)

            def settle_rollback() -> None:
                if previous is not None and (prepared is not None or (attempt is not None and attempt.keys)):
                    if self._primary_digest() != previous:
                        raise ContentUnavailable("rolled-back SQLite image did not match its prior checkpoint")
                    if prepared is not None:
                        issuer.discard_primary(previous, prepared)
                    if attempt is not None:
                        issuer.record_rolled_back_admissions(attempt, previous)
                    self._primary_image.snapshot = ((stamp[0], self.connection.total_changes), previous)

            try:
                with super()._transaction(before_commit=record_commit_dispatch, after_rollback=settle_rollback) as outer:
                    if outer:
                        stamp = self._primary_image_stamp()
                        previous = self._current_primary_digest(stamp)
                        issuer.verify_primary(path, previous)
                        attempt = issuer._rollback_attempt.current = _RollbackAttempt(previous)
                    yield outer
                    if outer and self.connection.total_changes != stamp[1]:
                        assert previous is not None
                        candidate = self._primary_digest()
                        if candidate != previous:
                            prepared = candidate
                            issuer.prepare_primary(previous, candidate)
            finally:
                if attempt is not None:
                    del issuer._rollback_attempt.current
            if previous is not None:
                if prepared is not None:
                    issuer.settle_primary(previous, prepared)
                self._primary_image.snapshot = ((stamp[0], self.connection.total_changes), prepared or previous)

    @contextmanager
    def _object_create_savepoint(self, tx: SQLSessionTx, on_rollback: Callable[[], None]) -> Iterator[None]:
        issuer = self._current_issuer
        attempt: _RollbackAttempt | None = getattr(issuer._rollback_attempt, "current", None) if issuer is not None else None
        if issuer is None or attempt is None:
            with super()._object_create_savepoint(tx, on_rollback):
                yield
            return
        first_key = len(attempt.keys)

        def settle_rollback() -> None:
            try:
                on_rollback()
            finally:
                # This savepoint can roll back even when its caller commits the outer transaction.
                keys = [
                    key
                    for key in attempt.keys[first_key:]
                    if key.intent.admission_root_id == key.intent.session_id
                    and not self._has_object_session_rows(key.intent.tenant_id, key.intent.session_id)
                ]
                if keys:
                    issuer.record_rolled_back_admissions(attempt, attempt.checkpoint, keys=keys)
                    attempt.keys = [key for key in attempt.keys if key not in keys]

        with super()._object_create_savepoint(tx, settle_rollback):
            yield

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
                registered_issuer=issuer if issuer is not None and issuer.policy_managed else None,
            )
            if provision:
                store._provision_object_content(lambda database_id: objects.verify_installation(database_id, key_provider))
            if issuer is not None and issuer.policy_managed:
                stamp = store._primary_image_stamp()
                image = store.connection.serialize()
                initial = _primary_image_digest(image)
                historical = None if provision else sha256(image).digest()
                del image
                store._primary_image.snapshot = (stamp, initial)
                with issuer.activate_primary(Path(path), initial, provision=provision, historical_digest=historical):
                    issuer.pin_live_file()
                    store._current_issuer = issuer
                    journal.bind_rollback_issuer(issuer)
                    bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
                    yield store
            else:
                bind_content_runtime(store, key_provider=key_provider, cipher=AESGCMCipher(), _object_content=objects)
                yield store

    def collect_unbound_s3_reservations(self, *, limit: int = 8, after: tuple[int, bytes] = (0, b"")) -> tuple[int, bytes] | None:
        """Visit one bounded page of independently witnessed admission reservations."""
        if type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("S3 reservation cleanup limit must be between 1 and 64")
        issuer = self._current_issuer
        if issuer is None:
            raise ContentCleanupUnavailable("S3 reservation cleanup requires independent current ownership evidence")
        if (
            not isinstance(after, tuple)
            or len(after) != 2
            or type(after[0]) is not int
            or not 0 <= after[0] < 2**63
            or not isinstance(after[1], bytes)
            or (after != (0, b"") and len(after[1]) != 32)
        ):
            raise ValueError("invalid S3 reservation cleanup cursor")
        candidates = issuer.rolled_back_candidates(limit, after)
        for _, _, tenant_id, session_id in candidates:
            self._collect_rolled_back_s3_admission(tenant_id, session_id)
        return (candidates[-1][0], candidates[-1][1]) if len(candidates) == limit else None

    def _collect_rolled_back_s3_admission(self, tenant_id: str, session_id: str) -> bool:
        """Reclaim one witnessed unpublished admission on this registered local primary."""
        from vv_agent.kernel._content_runtime import _verify_content_binding, content_runtime_binding_for

        issuer = self._current_issuer
        binding = content_runtime_binding_for(self)
        objects = binding._object_content if binding is not None else None
        if issuer is None or binding is None or not isinstance(objects, _SQLiteObjectContent):
            raise ContentCleanupUnavailable("rolled-back admission cleanup requires the enrolled SQLite primary")
        journal, adapter, provider = objects.journal, objects.objects, objects.rollback_key_provider
        if (
            not isinstance(journal, SQLiteAllocationJournal)
            or not isinstance(adapter, S3CiphertextStore)
            or adapter._issuer is not issuer
            or not isinstance(provider, LocalKeyProvider)
            or provider is not binding.key_provider
        ):
            raise ContentCleanupUnavailable("rolled-back admission cleanup requires its original object binding")
        with self.atomic() as tx:
            self._require_content_write_fence(tx)
            _verify_content_binding(self, binding)
            journal_file = journal._file_identity()
            proof = issuer.rolled_back_admission(tenant_id, session_id, journal_file)
            if proof is None:
                return False
            intent = proof.intent
            if (
                self._has_object_session_rows(tenant_id, session_id)
                or intent.provider_instance_id != objects.provider_instance_id
                or not intent.key_id.startswith(objects._key_prefix())
            ):
                raise ContentCleanupUnavailable("rolled-back admission conflicts with the current key owner")
            if proof.before_put and self._rows(
                "SELECT 1 FROM sk_session_key WHERE key_id=%s UNION ALL SELECT 1 FROM sk_content WHERE key_id=%s LIMIT 1",
                (intent.key_id, intent.key_id),
            ):
                raise ContentCleanupUnavailable("root allocation key is referenced by the current primary")
            keys = journal.scoped_key_intents(tenant_id, (session_id,), owned_only=True)
            allocations = journal.scoped_allocations(tenant_id, (session_id,), owned_only=True)
            if (not keys and (allocations or proof.retirement is None)) or (
                keys
                and (
                    len(keys) != 1
                    or keys[0].intent != intent
                    or (proof.before_put and keys[0].pin_until_ms != proof.pin_until_ms)
                    or tuple(item.allocation_id for item in allocations) != proof.allocations
                    or any(
                        item.owner is None or item.owner != objects._owner(intent, item.owner.content_id) for item in allocations
                    )
                )
            ):
                raise ContentCleanupUnavailable("rolled-back admission does not match the exact journal inventory")
            if any(not item.put_confirmed for item in allocations):
                return False
            if keys:
                pin_cutoff = journal._pin_until_ms(0)
                if (
                    keys[0].pin_until_ms > pin_cutoff
                    or any(item.pin_until_ms > pin_cutoff for item in allocations)
                    or (proof.before_put and keys[0].state == "reserved")
                ):
                    return False

            clock = self.clock.monotonic_ns
            tx._bind_persistence_deadline(clock() + 5_000_000_000, clock)
            with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, clock), provider._try_exact_key_state():

                def check_fence() -> None:
                    self._require_content_write_fence(tx)
                    tx._check_external_budget(deadline, clock)

                try:
                    if keys:
                        if proof.before_put:
                            check_fence()
                            try:
                                provider._verify_exact_retirement(intent, require_owned=True)
                            except ContentBindingMismatch:
                                return False
                        adapter._require_unversioned(adapter._transport_deadline(deadline, clock))
                        adapter._verify_retired_inventory(intent, [], deadline_ns=deadline, clock_ns=clock)
                        retired = objects._retire(provider, keys[0], journal=journal, check_fence=check_fence)
                        assert retired.evidence_id is not None
                        if proof.retirement is not None and proof.retirement != retired.evidence_id:
                            raise ContentCleanupUnavailable("rolled-back admission retirement evidence changed")
                        adapter._erase_retired_inventory(
                            allocations, check_fence=check_fence, deadline_ns=deadline, clock_ns=clock
                        )
                        check_fence()
                        if proof.retirement is None:
                            issuer.settle_rolled_back_admission(proof, journal_file, retired.evidence_id)
                            proof = issuer.rolled_back_admission(tenant_id, session_id, journal_file)
                            assert proof is not None
                        confirmed = journal.scoped_allocations(tenant_id, (session_id,), owned_only=True)
                        journal.release_confirmed_scope(intent, retired.evidence_id, confirmed)
                    if not proof.retirement or provider._verify_exact_retirement(intent) != proof.retirement:
                        raise ContentCleanupUnavailable("rolled-back admission lacks verified key retirement")
                    check_fence()
                    issuer.settle_rolled_back_admission(proof, journal_file, proof.retirement, released=True)
                except ContentUnavailable as exc:
                    raise ContentCleanupUnavailable("rolled-back admission still needs terminal storage evidence") from exc
            return True

    def collect_s3_orphan(self, tenant_id: str, allocation_id: bytes) -> bool:
        """Reclaim one expired confirmed upload for an active root of this enrolled primary."""
        from vv_agent.kernel._content_runtime import _verify_content_binding, content_runtime_binding_for

        _require_id(allocation_id)
        issuer = self._current_issuer
        binding = content_runtime_binding_for(self)
        objects = binding._object_content if binding is not None else None
        if issuer is None or binding is None or not isinstance(objects, _SQLiteObjectContent):
            raise ContentCleanupUnavailable("orphan collection requires the active enrolled SQLite primary")
        journal, adapter = objects.journal, objects.objects
        if (
            not isinstance(journal, SQLiteAllocationJournal)
            or not isinstance(adapter, S3CiphertextStore)
            or adapter._issuer is not issuer
        ):
            raise ContentCleanupUnavailable("orphan collection requires the enrolled SQLite object binding")

        with self.atomic() as tx:
            self._require_content_write_fence(tx)
            _verify_content_binding(self, binding)
            candidate = journal.expired_confirmed_bound(allocation_id)
            owner = candidate.owner if candidate is not None else None
            if candidate is None or owner is None or owner.tenant_id != tenant_id:
                return False
            scope = (tenant_id, owner.session_id)
            if owner.admission_session_id != owner.session_id or owner.admission_id != "session/create":
                return False
            if self._rows(
                "SELECT k.key_id,k.state,s.deletion_state,s.parent_session_id FROM sk_session_key k "
                "JOIN sk_session s ON s.tenant_id=k.tenant_id AND s.session_id=k.session_id "
                "WHERE k.tenant_id=%s AND k.session_id=%s",
                scope,
            ) != [(owner.key_id, "active", "live", None)]:
                return False
            if self._rows(
                "SELECT 1 FROM sk_content WHERE object_locator=%s OR (tenant_id=%s AND session_id=%s AND content_id=%s) LIMIT 1",
                (_LOCATOR_VERSION + allocation_id, *scope, owner.content_id),
            ):
                return False
            clock = self.clock.monotonic_ns
            tx._bind_persistence_deadline(clock() + 5_000_000_000, clock)
            with tx._external_call_budget(reserve_ns=250_000_000) as (deadline, deadline_clock):
                transport_deadline = adapter._transport_deadline(deadline, deadline_clock)
                try:
                    absent = issuer.require_retired_allocation(candidate, deadline_ns=transport_deadline)
                except ContentUnavailable as exc:
                    raise ContentCleanupUnavailable("S3 orphan deletion could not verify the retired write grant") from exc
                tx._check_external_budget(deadline, deadline_clock)
                if candidate.delete_confirmed:
                    if not absent:
                        raise ContentCleanupUnavailable("orphan deletion lacks its independent absence receipt")
                    return True
                claim = journal.claim_bound(candidate, require_expired_pin=True)
                if claim is None:
                    return False
                if not absent:
                    try:
                        adapter._require_unversioned(transport_deadline)
                        tx._check_external_budget(deadline, deadline_clock)
                        issuer.erase_retired_object(allocation_id, deadline_ns=transport_deadline)
                    except ContentUnavailable as exc:
                        raise ContentCleanupUnavailable("S3 orphan deletion could not verify terminal storage evidence") from exc
                tx._check_external_budget(deadline, deadline_clock)
                journal.confirm_bound_delete(claim)
            return True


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
