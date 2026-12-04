"""Private content capabilities used by the object-backed runtime."""

from __future__ import annotations

import secrets
from _thread import LockType, allocate_lock
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from hashlib import sha256
from typing import TYPE_CHECKING, Protocol, cast

from ._allocation_journal import (
    Allocation,
    AllocationOwner,
    JournalIdentity,
    KeyIntent,
    _JournalTemporarilyUnavailable,
)
from ._canonical_json import canonical_json_bytes
from ._content import (
    _EXACT_KEY_ID_PREFIX,
    ContentBindingMismatch,
    ContentCleanupUnavailable,
    ContentUnavailable,
    KeyDestroyOutcome,
    KeyDestroyStatus,
    KeyProvider,
    KeyUnavailable,
    WrappedDataKey,
    _ExactKeyIntent,
)

_AES_GCM_TAG_BYTES = 16
_ALLOCATION_PIN_MS = 5_000
type _ObjectCallBudget = tuple[int, Callable[[], int], Callable[[], None]]
type _PublicationAllocationCheck = Callable[[_ExactKeyIntent, tuple[tuple[str, bytes], ...], Callable[[], None]], None]

if TYPE_CHECKING:
    from ._postgres import PostgresStore


def _child_admission_id(parent_plan_record_id: str) -> str:
    return f"session/child-admission/{parent_plan_record_id}"


@contextmanager
def _journal_key_access() -> Iterator[None]:
    try:
        yield
    except _JournalTemporarilyUnavailable as exc:
        raise KeyUnavailable("external content key journal is temporarily unavailable") from exc


class _ObjectStore(Protocol):
    @property
    def _storage_identity(self) -> tuple[str, str, str]: ...

    def _uses_journal(self, journal: object) -> bool: ...

    def put(
        self,
        owner: AllocationOwner,
        ciphertext: bytes,
        *,
        pin_until_ms: int,
        check_fence: Callable[[], None],
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> bytes: ...

    def get(
        self, owner: AllocationOwner, locator: bytes, *, ciphertext_size: int, budget: _ObjectCallBudget | None = None
    ) -> bytes: ...

    def _bound_allocation(self, owner: AllocationOwner, locator: bytes) -> Allocation: ...

    def delete_claimed(
        self, claim: Allocation, *, check_fence: Callable[[], None], deadline_ns: int, clock_ns: Callable[[], int]
    ) -> None: ...


class _ExactAllocator(KeyProvider, Protocol):
    def _allocate_exact_key(self, intent: _ExactKeyIntent) -> WrappedDataKey: ...


class _SQLiteRollbackProvider(KeyProvider, Protocol):
    def _try_exact_key_state(self) -> AbstractContextManager[None]: ...


class _ContentJournal(Protocol):
    @property
    def identity(self) -> JournalIdentity: ...
    def verify_identity(self) -> JournalIdentity: ...
    def _pin_until_ms(self, ttl_ms: int) -> int: ...
    def get_key_intent(self, provider_instance_id: str, key_id: str) -> KeyIntent | None: ...
    def key_intents_for_admission(
        self, tenant_id: str, session_id: str, admission_root_id: str, admission_id: str
    ) -> tuple[KeyIntent, ...]: ...
    def _has_key_intent(self, tenant_id: str, session_id: str) -> bool: ...
    def reserve_key_intent(self, intent: _ExactKeyIntent, *, pin_until_ms: int) -> KeyIntent | None: ...
    def claim_key_allocation(self, expected: KeyIntent) -> KeyIntent | None: ...


class _PostgresContentJournal(_ContentJournal, Protocol):
    @property
    def tenant_id(self) -> str: ...

    @property
    def _key_retirement_journal(self) -> _KeyRetirementJournal | None: ...

    def _key_with_pin(self, provider_instance_id: str, key_id: str, ttl_ms: int) -> tuple[KeyIntent, int] | None: ...


class _KeyRetirementJournal(Protocol):
    def scoped_allocations(self, tenant_id: str, session_ids: tuple[str, ...]) -> tuple[Allocation, ...]: ...
    def scoped_key_intents(self, tenant_id: str, session_ids: tuple[str, ...]) -> tuple[KeyIntent, ...]: ...
    def claim_key_intent(self, expected: KeyIntent, *, require_expired_pin: bool) -> KeyIntent | None: ...
    def record_key_retirement(self, claim: KeyIntent, outcome: KeyDestroyOutcome) -> KeyIntent | None: ...


class _SQLiteContentJournal(_ContentJournal, _KeyRetirementJournal, Protocol):
    def finish_key_intent(self, retired: KeyIntent) -> bool: ...
    def has_root_before_put(self, key: KeyIntent) -> bool: ...


@dataclass(frozen=True, slots=True)
class _ObjectContent[JournalT: _ContentJournal]:
    journal: JournalT
    objects: _ObjectStore
    provider_instance_id: str

    def _binding_digest(self) -> str:
        identity = self.journal.identity
        endpoint, bucket, prefix = self.objects._storage_identity
        if not all(isinstance(value, str) and value for value in (endpoint, bucket, prefix)):
            raise ContentCleanupUnavailable("external content requires a stable object storage identity")
        binding = canonical_json_bytes(
            [identity.journal_id, identity.database_id, identity.namespace, self.provider_instance_id, endpoint, bucket, prefix]
        )
        return sha256(binding).hexdigest()

    def verify_installation(self, database_id: str, provider: KeyProvider) -> str:
        with _journal_key_access():
            identity = self.journal.verify_identity()
        if identity.database_id != database_id:
            raise ContentUnavailable("external content journal belongs to a different primary installation")
        if not self.objects._uses_journal(self.journal):
            raise ContentUnavailable("external content object adapter requires the same allocation journal")
        provider_instance_id = getattr(provider, "_exact_key_provider_instance_id", None)
        if (
            not callable(provider_instance_id)
            or provider_instance_id() != self.provider_instance_id
            or not all(
                callable(getattr(provider, method, None))
                for method in ("_allocate_exact_key", "_retire_exact_key", "_verify_exact_retirement")
            )
        ):
            raise ContentUnavailable("external content requires the provisioned exact key provider")
        return self._binding_digest()

    def _key_prefix(self) -> str:
        return _EXACT_KEY_ID_PREFIX + self._binding_digest()[:32]

    @staticmethod
    def _owner(key: _ExactKeyIntent, content_id: str) -> AllocationOwner:
        return AllocationOwner(
            key.tenant_id,
            key.session_id,
            content_id,
            key.admission_root_id,
            key.admission_id,
            key.provider_instance_id,
            key.key_id,
        )

    def _require_key_prefix(self, key_id: str) -> None:
        if not key_id.startswith(self._key_prefix()):
            raise ContentBindingMismatch("external content exact key does not match its storage binding")

    @staticmethod
    def _require_active_key(key: KeyIntent | None, tenant_id: str, session_id: str) -> KeyIntent:
        if key is None or key.state != "allocating":
            raise KeyUnavailable("external content exact key is unavailable")
        if (key.intent.tenant_id, key.intent.session_id) != (tenant_id, session_id):
            raise ContentBindingMismatch("external content exact key does not match its SQL owner")
        return key

    def _key(self, tenant_id: str, session_id: str, key_id: str) -> KeyIntent:
        self._require_key_prefix(key_id)
        with _journal_key_access():
            key = self.journal.get_key_intent(self.provider_instance_id, key_id)
        return self._require_active_key(key, tenant_id, session_id)

    def allocate(
        self,
        provider: KeyProvider,
        tenant_id: str,
        session_id: str,
        *,
        check_fence: Callable[[], None],
        child_admission: tuple[str, str] | None = None,
    ) -> WrappedDataKey:
        check_fence()
        if not callable(getattr(provider, "_allocate_exact_key", None)):
            raise KeyUnavailable("external content requires an exact key provider")
        admission_root_id, admission_id = child_admission or (session_id, "session/create")
        with _journal_key_access():
            if isinstance(self, _SQLiteObjectContent) or child_admission is not None:
                # A failed admission can leave an exact key for this child under an older plan.
                pending = self.journal._has_key_intent(tenant_id, session_id)
            else:
                pending = bool(self.journal.key_intents_for_admission(tenant_id, session_id, admission_root_id, admission_id))
        if pending:
            raise KeyUnavailable("external content key intent requires reconciliation")
        intent = _ExactKeyIntent(
            self._key_prefix() + secrets.token_hex(16),
            self.provider_instance_id,
            tenant_id,
            session_id,
            admission_root_id,
            admission_id,
        )
        pin_until_ms = self.pin()
        attempt = self._rollback_attempt.get() if isinstance(self, _PostgresObjectContent) else None
        if attempt is not None:
            attempt.incomplete += 1
        with _journal_key_access():
            reservation = self.journal.reserve_key_intent(intent, pin_until_ms=pin_until_ms)
        check_fence()
        with _journal_key_access():
            claimed = None if reservation is None else self.journal.claim_key_allocation(reservation)
        if claimed is None:
            raise KeyUnavailable("external content could not confirm key allocation authority")
        check_fence()
        wrapped = cast(_ExactAllocator, provider)._allocate_exact_key(intent)
        check_fence()
        if wrapped.key_id != intent.key_id:
            raise ContentBindingMismatch("external content provider returned a different exact key")
        if attempt is not None:
            attempt.keys.append(intent)
            attempt.incomplete -= 1
        return wrapped

    def pin(self) -> int:
        with _journal_key_access():
            return self.journal._pin_until_ms(_ALLOCATION_PIN_MS)

    def _key_for_put(self, tenant_id: str, session_id: str, key_id: str) -> tuple[_ExactKeyIntent, int]:
        return self._key(tenant_id, session_id, key_id).intent, self.pin()

    def put(
        self,
        tenant_id: str,
        session_id: str,
        content_id: str,
        key_id: str,
        ciphertext: bytes,
        *,
        plaintext_size: int,
        check_fence: Callable[[], None],
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> bytes:
        if len(ciphertext) != plaintext_size + _AES_GCM_TAG_BYTES:
            raise ContentUnavailable("external content requires AES-GCM ciphertext length")
        check_fence()
        key, pin_until_ms = self._key_for_put(tenant_id, session_id, key_id)
        owner = self._owner(key, content_id)
        check_fence()
        attempt = self._rollback_attempt.get() if isinstance(self, _PostgresObjectContent) else None
        if attempt is not None:
            attempt.incomplete += 1
        locator = self.objects.put(
            owner, ciphertext, pin_until_ms=pin_until_ms, check_fence=check_fence, deadline_ns=deadline_ns, clock_ns=clock_ns
        )
        if attempt is not None:
            attempt.puts.append((owner, locator))
            attempt.incomplete -= 1
        return locator

    def get(
        self,
        tenant_id: str,
        session_id: str,
        content_id: str,
        key_id: str,
        locator: bytes,
        *,
        size: int,
        budget: _ObjectCallBudget | None = None,
    ) -> bytes:
        key = self._key(tenant_id, session_id, key_id).intent
        owner = self._owner(key, content_id)
        ciphertext_size = size + _AES_GCM_TAG_BYTES
        result = self.objects.get(owner, locator, ciphertext_size=ciphertext_size, budget=budget)
        if not isinstance(result, bytes) or len(result) != ciphertext_size:
            raise ContentUnavailable("external ciphertext is incomplete")
        return result

    def require_bound(self, tenant_id: str, session_id: str, content_id: str, key_id: str, locator: bytes) -> None:
        key = self._key(tenant_id, session_id, key_id).intent
        self.objects._bound_allocation(self._owner(key, content_id), locator)

    def _retire_root_key(
        self,
        provider: KeyProvider,
        tenant_id: str,
        session_id: str,
        key_id: str,
        *,
        journal: _KeyRetirementJournal,
        check_fence: Callable[[], None],
    ) -> KeyIntent:
        check_fence()
        if not key_id.startswith(self._key_prefix()):
            raise ContentCleanupUnavailable("external key retirement requires its matching journal")
        expected = _ExactKeyIntent(key_id, self.provider_instance_id, tenant_id, session_id, session_id, "session/create")
        keys = journal.scoped_key_intents(tenant_id, (session_id,))
        if len(keys) != 1 or keys[0].intent != expected or keys[0].state == "reserved":
            raise ContentCleanupUnavailable("external key inventory does not match the fenced root")
        return self._retire(provider, keys[0], journal=journal, check_fence=check_fence)

    @staticmethod
    def _verify_retired_key(provider: KeyProvider, key: KeyIntent) -> None:
        verify = getattr(provider, "_verify_exact_retirement", None)
        if not callable(verify) or verify(key.intent) != key.evidence_id:
            raise ContentCleanupUnavailable("external key retirement evidence changed")

    def _retire(
        self, provider: KeyProvider, key: KeyIntent, *, journal: _KeyRetirementJournal, check_fence: Callable[[], None]
    ) -> KeyIntent:
        check_fence()
        if key.state == "retired":
            self._verify_retired_key(provider, key)
            check_fence()
            return key
        retire = getattr(provider, "_retire_exact_key", None)
        if not callable(retire):
            raise ContentCleanupUnavailable("external content requires exact key retirement")
        claim = journal.claim_key_intent(key, require_expired_pin=False)
        if claim is None:
            raise ContentCleanupUnavailable("external key retirement claim changed")
        check_fence()
        outcome = retire(claim.intent)
        check_fence()
        if not isinstance(outcome, KeyDestroyOutcome) or outcome.status not in {
            KeyDestroyStatus.DESTROYED,
            KeyDestroyStatus.ALREADY_DESTROYED,
        }:
            raise ContentCleanupUnavailable("external key retirement is unconfirmed")
        retired = journal.record_key_retirement(claim, outcome)
        if retired is None:
            raise ContentCleanupUnavailable("external key retirement record changed")
        return retired


@dataclass(slots=True)
class _PostgresRollbackAttempt:
    """Receipts from the current producer only, valid during its outer rollback."""

    operation: tuple[str, ...]
    keys: list[_ExactKeyIntent] = field(default_factory=list)
    puts: list[tuple[AllocationOwner, bytes]] = field(default_factory=list)
    incomplete: int = 0


@dataclass(frozen=True, slots=True)
class _PostgresObjectContent(_ObjectContent[_PostgresContentJournal]):
    check_activation: Callable[[PostgresStore, KeyProvider], None]
    clock_ns: Callable[[], int]
    reserve_publication: Callable[[str], Callable[[], None]] | None = None
    reserve_deletion_fence: Callable[[str], Callable[[], None]] | None = None
    reserve_key_retirement: Callable[[str, str, str, str], Callable[[], None]] | None = None
    root_model_turns: bool = False
    reserve_orphan_cleanup: Callable[[bytes, bool], Callable[[], None] | None] | None = None
    pending_key_retirement: Callable[[], tuple[str, str] | None] | None = None
    pending_subtree_retirement: Callable[[], str | None] | None = None
    _publication_lock: LockType = field(default_factory=allocate_lock, repr=False, compare=False)
    reserve_subtree_retirement: Callable[[str, str, str], Callable[[], None]] | None = None
    recover_rollback: Callable[[PostgresStore, _PostgresRollbackAttempt, str, Callable[[], None]], None] | None = None
    _rollback_attempt: ContextVar[_PostgresRollbackAttempt | None] = field(
        default_factory=lambda: ContextVar("postgres_publication_rollback", default=None), repr=False, compare=False
    )

    def _key_for_put(self, tenant_id: str, session_id: str, key_id: str) -> tuple[_ExactKeyIntent, int]:
        self._require_key_prefix(key_id)
        with _journal_key_access():
            result = self.journal._key_with_pin(self.provider_instance_id, key_id, _ALLOCATION_PIN_MS)
        if result is None:
            raise KeyUnavailable("external content exact key is unavailable")
        key, pin_until_ms = result
        return self._require_active_key(key, tenant_id, session_id).intent, pin_until_ms

    def _publication_allocation_check(self) -> _PublicationAllocationCheck | None:
        bind = getattr(type(self.objects), "_publication_allocation_check", None)
        return bind(self.objects, self.journal) if callable(bind) else None

    def require_bound_batch(
        self,
        tenant_id: str,
        session_id: str,
        key_id: str,
        placements: tuple[tuple[str, bytes], ...],
        check_fence: Callable[[], None],
        validate_allocations: _PublicationAllocationCheck,
    ) -> None:
        key = self._key(tenant_id, session_id, key_id).intent
        check_fence()
        validate_allocations(key, placements, check_fence)

    @property
    def supports_child_turns(self) -> bool:
        return (
            self.root_model_turns
            and self.reserve_publication is not None
            and self.reserve_deletion_fence is not None
            and self.reserve_key_retirement is not None
            and self.reserve_subtree_retirement is not None
            and self.journal._key_retirement_journal is not None
        )


@dataclass(frozen=True, slots=True)
class _SQLiteObjectContent(_ObjectContent[_SQLiteContentJournal]):
    rollback_key_provider: _SQLiteRollbackProvider | None = None
    registered_issuer: object | None = None

    def retire_rolled_back_key(
        self, provider: KeyProvider, tenant_id: str, session_id: str, key_id: str, *, check_fence: Callable[[], None]
    ) -> None:
        check_fence()
        if self.rollback_key_provider is not provider:
            raise ContentCleanupUnavailable("rolled-back key retirement requires its original local provider")
        key = self._key(tenant_id, session_id, key_id)
        if (key.intent.admission_root_id, key.intent.admission_id) != (session_id, "session/create"):
            raise ContentCleanupUnavailable("external key does not belong to the rolled-back root creation")
        if self.journal.has_root_before_put(key):
            return
        retired = self._retire(provider, key, journal=self.journal, check_fence=check_fence)
        self._verify_retired_key(provider, retired)
        check_fence()
        # A bound object can still have a late remote request. Keep its intent until object cleanup is terminal.
        self.journal.finish_key_intent(retired)

    def retire_root_key(
        self, provider: KeyProvider, tenant_id: str, session_id: str, key_id: str, *, check_fence: Callable[[], None]
    ) -> KeyIntent:
        return self._retire_root_key(provider, tenant_id, session_id, key_id, journal=self.journal, check_fence=check_fence)
