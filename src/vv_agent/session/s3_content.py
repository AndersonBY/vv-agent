"""S1 ciphertext placement over a verified, unversioned S3 endpoint."""

from __future__ import annotations

import re
import secrets
import time
from collections.abc import Callable
from contextlib import suppress
from hashlib import sha256
from typing import Protocol

from vv_agent.kernel._allocation_journal import _LOCATOR_VERSION as _LOCATOR_VERSION
from vv_agent.kernel._allocation_journal import Allocation, AllocationOwner, JournalIdentity, _allocation_id_from_locator
from vv_agent.kernel._content import (
    ContentBindingMismatch,
    ContentCleanupUnavailable,
    ContentIntegrityError,
    ContentUnavailable,
    KeyUnavailable,
    _ExactKeyIntent,
)
from vv_agent.kernel._external_content import _ObjectCallBudget, _PublicationAllocationCheck

from ._postgres_allocation_journal import PostgresAllocationJournal, PostgresObjectJournal
from ._s3_transport import _disable_region_redirect as _disable_region_redirect
from ._s3_transport import _S3ProcessTransport, _S3Reply, _S3Request, _S3Transport, _S3TransportError, _S3TransportTimeout
from ._sqlite_allocation_issuer import _SQLiteAllocationIssuer
from ._sqlite_allocation_journal import SQLiteAllocationJournal

_OPERATION_NS = 5_000_000_000
_MARKER_BYTES = 8
_RETIRED_VALUE = b"\x00"
_STRONG_ETAG = re.compile(r'"[\x21\x23-\x2b\x2d-\x7e]+"')
S3ProcessTransport = _S3ProcessTransport


def _valid_etag(etag: str | None) -> bool:
    return etag is not None and etag != '"*"' and _STRONG_ETAG.fullmatch(etag) is not None


def _allocation_root(namespace: str) -> str:
    return f"vv-agent-s1/{sha256(namespace.encode()).hexdigest()}/"


class CiphertextTemporarilyUnavailable(KeyUnavailable):
    """Object I/O shares the retry gate for unavailable content dependencies."""

    def __init__(self, message: str, *, may_have_dispatched: bool | None = None) -> None:
        super().__init__(message)
        self.may_have_dispatched = may_have_dispatched


class _ObjectJournal(Protocol):
    @property
    def identity(self) -> JournalIdentity: ...

    def reserve(self, allocation_id: bytes, *, pin_until_ms: int) -> bool: ...

    def bind(self, allocation_id: bytes, owner: AllocationOwner, *, reservation_etag: str) -> bool: ...

    def get_anonymous(self, allocation_id: bytes) -> Allocation | None: ...

    def get_owned(self, allocation_id: bytes, owner: AllocationOwner, *, published: bool = False) -> Allocation | None: ...

    def _live_allocation_ms(self, expected: Allocation) -> int | None: ...

    def _complete_put(self, expected: Allocation, *, check_deadline: Callable[[], None] | None = None) -> int | None: ...


class S3CiphertextStore:
    """Use a host-owned deadline-bound transport and a verified journal."""

    def __init__(
        self,
        transport: _S3Transport,
        *,
        bucket: str,
        journal: _ObjectJournal,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        _issuer: _SQLiteAllocationIssuer | None = None,
    ) -> None:
        if not bucket:
            raise ValueError("S3 ciphertext bucket is required")
        self._transport = transport
        self._bucket = bucket
        self._prefix = _allocation_root(journal.identity.namespace) + "alloc/" if _issuer is None else _issuer.storage_prefix
        self._journal = journal
        self._issuer = _issuer
        self._monotonic_ns = monotonic_ns
        self._require_unversioned(time.monotonic_ns() + _OPERATION_NS)

    @property
    def _storage_identity(self) -> tuple[str, str, str]:
        return self._transport.endpoint_url, self._bucket, self._prefix

    def _uses_journal(self, journal: object) -> bool:
        return self._journal is journal

    @property
    def _has_retirement_inventory(self) -> bool:
        return self._issuer is not None and self._issuer.policy_managed

    def _verify_retired_inventory(
        self,
        intent: _ExactKeyIntent,
        sql_locators: list[tuple[str, bytes]],
        *,
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> tuple[Allocation, ...]:
        issuer, journal = self._issuer, self._journal
        if issuer is None or not issuer.policy_managed or not isinstance(journal, SQLiteAllocationJournal):
            raise ContentUnavailable("external allocation inventory requires its SQLite journal")
        tenant_id, session_id = intent.tenant_id, intent.session_id
        issuer.recover_open_confirmation(journal, deadline_ns=self._transport_deadline(deadline_ns, clock_ns))
        allocations = journal.scoped_allocations(tenant_id, (session_id,), owned_only=True)
        if any(
            entry.owner is None
            or (
                entry.owner.tenant_id,
                entry.owner.session_id,
                entry.owner.admission_session_id,
                entry.owner.admission_id,
                entry.owner.provider_instance_id,
                entry.owner.key_id,
            )
            != (tenant_id, session_id, intent.admission_root_id, intent.admission_id, intent.provider_instance_id, intent.key_id)
            for entry in allocations
        ):
            raise ContentUnavailable("external allocation inventory has an inconsistent key owner")
        journal_locators = {
            (entry.owner.content_id, _LOCATOR_VERSION + entry.allocation_id) for entry in allocations if entry.owner is not None
        }
        if not set(sql_locators).issubset(journal_locators):
            raise ContentUnavailable("external allocation inventory is missing a primary locator")
        issuer.require_retired_inventory(
            tenant_id, session_id, allocations, deadline_ns=self._transport_deadline(deadline_ns, clock_ns), owned_only=True
        )
        return allocations

    def _erase_retired_inventory(
        self,
        allocations: tuple[Allocation, ...],
        *,
        check_fence: Callable[[], None],
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> None:
        issuer, journal = self._issuer, self._journal
        assert issuer is not None and isinstance(journal, SQLiteAllocationJournal)
        self._require_unversioned(self._transport_deadline(deadline_ns, clock_ns))
        for allocation in allocations:
            check_fence()
            if allocation.delete_confirmed:
                continue
            claim = journal.claim_bound(allocation)
            if claim is None:
                raise ContentUnavailable("retired allocation could not obtain its exact cleanup claim")
            self._require_cleanup_claim(claim, check_fence)
            issuer.erase_retired_object(claim.allocation_id, deadline_ns=self._transport_deadline(deadline_ns, clock_ns))
            check_fence()
            journal.confirm_bound_delete(claim)

    @staticmethod
    def _transport_deadline(deadline_ns: int | None, clock_ns: Callable[[], int]) -> int:
        started_ns = time.monotonic_ns()
        remaining_ns = _OPERATION_NS if deadline_ns is None else min(_OPERATION_NS, deadline_ns - clock_ns())
        return started_ns + remaining_ns

    def _require_unversioned(self, deadline_ns: int) -> None:
        try:
            reply = self._transport.execute(_S3Request("get_bucket_versioning", self._bucket), deadline_ns=deadline_ns)
        except _S3TransportError as exc:
            raise ContentCleanupUnavailable("external ciphertext requires a verified unversioned bucket") from exc
        if reply.status != 200 or reply.versioning is not None:
            raise ContentCleanupUnavailable("external ciphertext requires a verified unversioned bucket")

    def _put_object(self, request: _S3Request, *, deadline_ns: int, authorize: Callable[[], int]) -> _S3Reply:
        try:
            return self._transport.execute(request, deadline_ns=deadline_ns, authorize=authorize)
        except _S3TransportTimeout as exc:
            raise CiphertextTemporarilyUnavailable(
                "external ciphertext write deadline expired", may_have_dispatched=exc.may_have_dispatched
            ) from None
        except _S3TransportError as exc:
            raise CiphertextTemporarilyUnavailable(
                "external ciphertext transport is unavailable", may_have_dispatched=exc.may_have_dispatched
            ) from None

    def _key(self, allocation_id: bytes) -> str:
        return self._prefix + allocation_id.hex()

    def _lookup(
        self, allocation_id: bytes, *, owner: AllocationOwner | None = None, published: bool = False
    ) -> Allocation | None:
        try:
            if owner is None:
                return self._journal.get_anonymous(allocation_id)
            return self._journal.get_owned(allocation_id, owner, published=published)
        except ContentUnavailable:
            raise CiphertextTemporarilyUnavailable("external ciphertext journal is unavailable") from None

    def _require_live_pin(self, deadline_ns: int) -> None:
        if self._monotonic_ns() >= deadline_ns:
            raise CiphertextTemporarilyUnavailable("external ciphertext allocation pin expired")

    def _confirm_live_pin(
        self,
        expected: Allocation,
        check_fence: Callable[[], None],
        deadline_ns: int | None = None,
        *,
        check_confirmation_deadline: Callable[[], None] | None = None,
    ) -> int:
        check_fence()
        if deadline_ns is not None:
            self._require_live_pin(deadline_ns)
        started_ns = self._monotonic_ns()
        put_acknowledged = check_confirmation_deadline is not None
        try:
            if check_confirmation_deadline is None:
                remaining_ms = self._journal._live_allocation_ms(expected)
            else:
                remaining_ms = self._journal._complete_put(expected, check_deadline=check_confirmation_deadline)
        except ContentUnavailable:
            raise CiphertextTemporarilyUnavailable(
                "external ciphertext journal is unavailable", may_have_dispatched=True if put_acknowledged else None
            ) from None
        if remaining_ms is None:
            raise CiphertextTemporarilyUnavailable(
                "external ciphertext allocation could not be confirmed with a live pin",
                may_have_dispatched=True if put_acknowledged else None,
            )
        # Account for the whole journal round trip and the clock's millisecond resolution.
        observed_deadline_ns = started_ns + (remaining_ms - 1) * 1_000_000
        deadline_ns = min(observed_deadline_ns, deadline_ns) if deadline_ns is not None else observed_deadline_ns
        check_fence()
        self._require_live_pin(deadline_ns)
        return deadline_ns

    def put(
        self,
        owner: AllocationOwner,
        ciphertext: bytes,
        *,
        pin_until_ms: int,
        check_fence: Callable[[], None],
        deadline_ns: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> bytes:
        """Reserve one fresh anonymous key, then publish over its acknowledged marker."""
        if not isinstance(ciphertext, bytes) or len(ciphertext) <= _MARKER_BYTES:
            raise ValueError("ciphertext must be longer than the reservation marker")
        transport_deadline_ns = self._transport_deadline(deadline_ns, clock_ns)
        self._require_before_transport_deadline(transport_deadline_ns)
        check_fence()
        issuer = self._issuer
        try:
            if issuer is not None and issuer.policy_managed and isinstance(self._journal, SQLiteAllocationJournal):
                issuer.recover_open_confirmation(self._journal, deadline_ns=transport_deadline_ns)
            allocation_id = (
                secrets.token_bytes(32) if issuer is None else issuer.issue(deadline_ns=transport_deadline_ns, owner=owner)
            )
        except ContentUnavailable:
            raise CiphertextTemporarilyUnavailable("external ciphertext address issuer is unavailable") from None
        marker = secrets.token_bytes(_MARKER_BYTES)
        key = self._key(allocation_id)
        try:
            if not self._journal.reserve(allocation_id, pin_until_ms=pin_until_ms):
                raise CiphertextTemporarilyUnavailable("external ciphertext reservation is unavailable")
        except ContentUnavailable:
            # The exact live read below determines whether the reservation committed.
            pass

        expected = Allocation(self._journal.identity.journal_id, allocation_id, "unbound", pin_until_ms)
        pin_deadline_ns: int | None = None

        def authorize() -> int:
            nonlocal pin_deadline_ns, transport_deadline_ns
            pin_deadline_ns = self._confirm_live_pin(expected, check_fence, pin_deadline_ns)
            if issuer is not None:
                try:
                    issuer.consume_send(allocation_id, ciphertext=expected.owner is not None, owner=expected.owner)
                except ContentUnavailable:
                    raise CiphertextTemporarilyUnavailable(
                        "external ciphertext send grant is unavailable", may_have_dispatched=False
                    ) from None
                check_fence()
            transport_deadline_ns = min(
                transport_deadline_ns,
                self._transport_deadline(pin_deadline_ns, self._monotonic_ns),
                self._transport_deadline(deadline_ns, clock_ns),
            )
            return transport_deadline_ns

        reply = self._put_object(
            _S3Request("put_object", self._bucket, key, body=marker, if_none_match="*"),
            deadline_ns=transport_deadline_ns,
            authorize=authorize,
        )
        etag = reply.etag
        if reply.status != 200 or reply.version_id is not None or etag is None or not _valid_etag(etag):
            raise CiphertextTemporarilyUnavailable("external ciphertext marker did not confirm success", may_have_dispatched=True)
        check_fence()
        assert pin_deadline_ns is not None
        self._require_live_pin(pin_deadline_ns)
        self._require_before_transport_deadline(transport_deadline_ns)
        if issuer is not None:
            try:
                issuer.bind_owner(allocation_id, owner)
            except ContentUnavailable:
                raise CiphertextTemporarilyUnavailable(
                    "external ciphertext owner evidence is unavailable", may_have_dispatched=False
                ) from None
            check_fence()
        try:
            if not self._journal.bind(allocation_id, owner, reservation_etag=etag):
                raise CiphertextTemporarilyUnavailable("external ciphertext binding is unavailable")
        except ContentUnavailable:
            # Binding may have committed even if its acknowledgement was lost.
            pass

        expected = Allocation(self._journal.identity.journal_id, allocation_id, "bound", pin_until_ms, owner, etag)
        reply = self._put_object(
            _S3Request("put_object", self._bucket, key, body=ciphertext, if_match=etag),
            deadline_ns=transport_deadline_ns,
            authorize=authorize,
        )
        if reply.status != 200 or reply.version_id is not None:
            raise CiphertextTemporarilyUnavailable("external ciphertext upload did not confirm success", may_have_dispatched=True)

        def check_confirmation_deadline() -> None:
            if (
                time.monotonic_ns() >= transport_deadline_ns
                or (deadline_ns is not None and clock_ns() >= deadline_ns)
                or (pin_deadline_ns is not None and self._monotonic_ns() >= pin_deadline_ns)
            ):
                raise ContentUnavailable("external ciphertext confirmation deadline expired")

        self._confirm_live_pin(expected, check_fence, pin_deadline_ns, check_confirmation_deadline=check_confirmation_deadline)
        if issuer is not None:
            try:
                issuer.close_confirmed_grant(allocation_id, deadline_ns=transport_deadline_ns)
            except ContentUnavailable:
                raise CiphertextTemporarilyUnavailable(
                    "external ciphertext policy grant did not confirm closure", may_have_dispatched=True
                ) from None
            check_fence()
        transport_deadline_ns = min(transport_deadline_ns, self._transport_deadline(deadline_ns, clock_ns))
        self._require_before_transport_deadline(transport_deadline_ns)
        return _LOCATOR_VERSION + allocation_id

    @staticmethod
    def _require_before_transport_deadline(deadline_ns: int) -> None:
        if time.monotonic_ns() >= deadline_ns:
            raise CiphertextTemporarilyUnavailable("external ciphertext write deadline expired")

    def _bound_allocation(self, owner: AllocationOwner, locator: bytes) -> Allocation:
        allocation_id = _allocation_id_from_locator(locator)
        current = self._lookup(allocation_id, owner=owner, published=True)
        if current is None or current.state != "bound":
            raise ContentUnavailable("external ciphertext allocation is unavailable")
        if current.owner != owner:
            raise ContentBindingMismatch("external ciphertext locator does not match its exact owner")
        return current

    def _publication_allocation_check(self, journal: object) -> _PublicationAllocationCheck | None:
        if (
            type(self) is S3CiphertextStore
            and type(journal) is PostgresObjectJournal
            and type(journal._scope) is PostgresAllocationJournal
            and self._uses_journal(journal)
        ):
            return self._bound_publication_allocations
        return None

    def _bound_publication_allocations(
        self, key: _ExactKeyIntent, placements: tuple[tuple[str, bytes], ...], check_deadline: Callable[[], None]
    ) -> None:
        journal = self._journal
        if type(journal) is not PostgresObjectJournal:
            raise ContentUnavailable("external content batch requires its native object runtime")
        requested = tuple((content_id, _allocation_id_from_locator(locator)) for content_id, locator in placements)
        try:
            rows = journal._published_placements(key, tuple(allocation_id for _, allocation_id in requested), check_deadline)
        except ContentUnavailable:
            raise CiphertextTemporarilyUnavailable("external ciphertext journal is unavailable") from None
        bound = {(row.allocation_id, row.owner) for row in rows if row.state == "bound" and row.put_confirmed}
        for content_id, allocation_id in requested:
            owner = AllocationOwner(
                key.tenant_id,
                key.session_id,
                content_id,
                key.admission_root_id,
                key.admission_id,
                key.provider_instance_id,
                key.key_id,
            )
            if (allocation_id, owner) not in bound:
                raise ContentUnavailable("external ciphertext allocation is unavailable")

    def get(
        self, owner: AllocationOwner, locator: bytes, *, ciphertext_size: int, budget: _ObjectCallBudget | None = None
    ) -> bytes:
        allocation = self._bound_allocation(owner, locator)
        if type(ciphertext_size) is not int or ciphertext_size <= _MARKER_BYTES:
            raise ContentIntegrityError("external ciphertext size is invalid")
        authorize = None
        if budget is None:
            deadline_ns = time.monotonic_ns() + _OPERATION_NS
        else:
            deadline, clock, check_fence = budget

            def authorize() -> int:
                check_fence()
                return self._transport_deadline(deadline, clock)

            deadline_ns = authorize()
        try:
            reply = self._transport.execute(
                _S3Request("get_object", self._bucket, self._key(allocation.allocation_id), ciphertext_size=ciphertext_size),
                deadline_ns=deadline_ns,
                authorize=authorize,
            )
        except _S3TransportError:
            raise CiphertextTemporarilyUnavailable("external ciphertext read did not confirm success") from None
        if reply.error == "missing":
            raise ContentUnavailable("external ciphertext is unavailable")
        if reply.error == "integrity":
            raise ContentIntegrityError("external ciphertext reply does not match its reference")
        if reply.status != 200 or reply.body is None:
            raise CiphertextTemporarilyUnavailable("external ciphertext read did not confirm success")
        if reply.version_id is not None or len(reply.body) != ciphertext_size:
            raise ContentIntegrityError("external ciphertext reply does not match its reference")
        return reply.body

    def delete_claimed(
        self,
        claim: Allocation,
        *,
        check_fence: Callable[[], None],
        deadline_ns: int | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        """Delete an exact owned claim without completing the journal entry."""
        transport_deadline_ns = self._transport_deadline(deadline_ns, clock_ns)
        self._require_cleanup_claim(claim, check_fence)
        self._require_unversioned(transport_deadline_ns)

        def authorize() -> int:
            check_fence()
            return min(transport_deadline_ns, self._transport_deadline(deadline_ns, clock_ns))

        try:
            reply = self._transport.execute(
                _S3Request("delete_object", self._bucket, self._key(claim.allocation_id)),
                deadline_ns=transport_deadline_ns,
                authorize=authorize,
            )
        except _S3TransportError as exc:
            raise ContentCleanupUnavailable("external ciphertext deletion did not confirm success") from exc
        if reply.status != 204 or reply.version_id is not None or reply.delete_marker:
            raise ContentCleanupUnavailable("external ciphertext deletion did not confirm success")
        check_fence()
        if time.monotonic_ns() >= transport_deadline_ns or (deadline_ns is not None and clock_ns() >= deadline_ns):
            raise ContentCleanupUnavailable("external ciphertext deletion deadline expired")

    def _require_cleanup_claim(self, claim: Allocation, check_fence: Callable[[], None]) -> None:
        if claim.owner is None:
            # A historical journal can call an allocation anonymous while its current owner still uses this marker.
            raise ContentCleanupUnavailable("S3 reservation cleanup requires independent current ownership evidence")
        check_fence()
        try:
            current = self._lookup(claim.allocation_id, owner=claim.owner)
        except (ContentBindingMismatch, CiphertextTemporarilyUnavailable, ValueError):
            raise ContentCleanupUnavailable("external ciphertext journal claim is unavailable") from None
        if claim.state != "reaping" or current != claim:
            raise ContentCleanupUnavailable("external ciphertext deletion requires an exact cleanup claim")

    def _replace_claimed_ciphertext(
        self,
        claim: Allocation,
        *,
        check_fence: Callable[[], None],
        deadline_ns: int,
        clock_ns: Callable[[], int],
    ) -> None:
        """Compare and replace an owned object with the constant retirement value.

        The caller must fence the current inventory and exclude any write route
        that can remove or overwrite the retirement value.
        """
        if self._issuer is not None:
            raise ContentCleanupUnavailable("external ciphertext replacement requires separate storage authority")
        transport_deadline_ns = self._transport_deadline(deadline_ns, clock_ns)
        self._require_cleanup_claim(claim, check_fence)
        if not _valid_etag(claim.reservation_etag):
            raise ContentCleanupUnavailable("external ciphertext retirement requires its exact reservation validator")
        self._require_unversioned(transport_deadline_ns)
        key = self._key(claim.allocation_id)

        def authorize() -> int:
            self._require_cleanup_claim(claim, check_fence)
            return min(transport_deadline_ns, self._transport_deadline(deadline_ns, clock_ns))

        def read_value() -> _S3Reply:
            try:
                reply = self._transport.execute(
                    _S3Request("get_object", self._bucket, key, ciphertext_size=len(_RETIRED_VALUE)),
                    deadline_ns=transport_deadline_ns,
                    authorize=authorize,
                )
            except _S3TransportError as exc:
                raise ContentCleanupUnavailable("external ciphertext retirement value is unavailable") from exc
            if reply.error == "missing":
                return reply
            if (
                reply.status != 200
                or reply.version_id is not None
                or reply.delete_marker
                or not _valid_etag(reply.etag)
                or reply.error not in {None, "integrity"}
            ):
                raise ContentCleanupUnavailable("external ciphertext retirement requires its exact current validator")
            return reply

        def retired(reply: _S3Reply) -> bool:
            return reply.error is None and reply.body == _RETIRED_VALUE and reply.etag != claim.reservation_etag

        current = read_value()
        if not retired(current):
            if current.body == _RETIRED_VALUE:
                raise ContentCleanupUnavailable("external ciphertext retirement validator matches the reservation")
            absent = current.error == "missing"
            # A lost reply can leave the replacement committed.
            with suppress(_S3TransportError):
                self._transport.execute(
                    _S3Request(
                        "put_object",
                        self._bucket,
                        key,
                        body=_RETIRED_VALUE,
                        if_match=None if absent else current.etag,
                        if_none_match="*" if absent else None,
                    ),
                    deadline_ns=transport_deadline_ns,
                    authorize=authorize,
                )
            if not retired(read_value()):
                raise ContentCleanupUnavailable("external ciphertext retirement value did not confirm success")
        self._require_cleanup_claim(claim, check_fence)
        if time.monotonic_ns() >= transport_deadline_ns or clock_ns() >= deadline_ns:
            raise ContentCleanupUnavailable("external ciphertext retirement deadline expired")
