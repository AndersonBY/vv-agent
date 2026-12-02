# PostgreSQL object restore authority proposal

The PostgreSQL S3 development activation is scoped to the live provisioning
owner, the original key provider and its authenticated tenant. Restarting or
restoring the PostgreSQL primary, allocation journal or provider state requires
an independent activation authority.

Contract 41.0.5 supplies an independently retained `expected_head` for a
session's signed ledger. A lost ciphertext acknowledgement can leave journal
state after the SQL transaction rolls back. A provider can also retire an exact
key before the journal confirms retirement. Both events can leave the session
head unchanged. The primary installation ID, journal identity and provider
instance ID survive copying and cannot establish the current generation.

## Proposed host boundary

The host acquires an exclusive restore fence for one installation and tenant
from an authority outside the primary, journal, provider and object backup
domains. The authority supplies the latest signed activation manifest for that
scope. Its trusted public key and latest generation come from host
configuration and the independent authority. The authority issues generations
monotonically, accounts for unresolved writes, and prevents stale manifests
from becoming current again. A valid signature establishes who issued a
manifest. The current authority generation establishes whether it can still
authorize activation.

A manifest uses a closed versioned canonical encoding and binds one generation
to all of the following evidence.

- The primary installation and tenant, storage format and binding digest, and
  the complete inventory of signed session heads, admitted inputs, tombstones,
  key envelopes and content ownership links for that scope. The SDK verifies
  the ledger, ingestion and tombstone signatures against separately retained
  public keys.
- The journal identity, namespace and authoritative state digest or
  non-regressing checkpoint. Evidence covers allocation ownership, anonymous
  reservations, ciphertext PUT confirmations, deletion claims, key intents,
  and terminal outcomes.
- The provider instance and authoritative inventory or non-regressing
  checkpoint for exact-key allocation and retirement. Retirements recorded in
  the journal must match the provider's terminal evidence for the same key and
  owner. Pending or unknown outcomes remain fenced.
- The object endpoint, bucket and namespace and verified ciphertext versions
  or authenticated body digests for the journal's relevant allocations.
  Mutable object names and successful listing do not establish currentness.

The authority takes evidence under a fence shared by every writer that can
change it, including cleanup and provider operations. Begin with an isolated
journal and object namespace dedicated to the authenticated tenant so this
fence covers anonymous reservations as well. The authority retains independently
observed lifecycle advances or unresolved outcomes before issuing another
manifest. Where any participant cannot supply the evidence or enforce the
fence, the host cannot activate that snapshot.

The SDK verifies the exact manifest against the candidate components while the
fence is held. The authority binds the fence to the specific live restore
target with an activation identity issued outside the backups. Copies with the
same data and logical IDs cannot reuse that identity. The fence prevents
another generation or writer from taking over before all prior writes have
committed or rolled back. Revalidate it at activation and before the owning SQL
commit. A check that releases its exclusion before COMMIT leaves a race. Keep
the existing live primary and tenant advisory checks as local fences. Stale
generation, missing authority, indeterminate evidence, insufficient fence
lifetime, or any component mismatch rejects before activation or rolls back
publication. External outcomes with an unknown acknowledgement stay pending
under their original identities.

The private policy-managed PostgreSQL activation authorizes tenant-scoped
retained reads, signed root creation and immediate input, and a named
level-one root turn started through the local session driver. Its existing
worker claims only roots registered with that driver. Lease mutations and
record batches share the generation and PostgreSQL publication fences.
Transactional hydration of retained ciphertext is scoped to the current
leased session, shares the commit's external deadline, and reassesses
activation before reads. Continue to use the normal lease, ledger, and
provider outcome checks. Cross-tenant worker claims, arbitrary caller
transactions and child creation require separate authorization. The host
quiesces the old local driver before a planned owner handoff. The current
entry point supports new turns and retained reads after that handoff.

## Durable generation register prototype

`session/_restore_generation.py` provides a private single-host primitive. The
host provisions one SQLite file per installation and tenant on durable storage
outside all candidate backup domains. The file and its signing trust are host
configuration. All cooperating publishers must use the same file. The host
allocates the exact live target identity independently of the backup.

Draining atomically stops new admissions and issues a fresh seal ticket. A
trusted host signer attests the drained ticket, scope, target and four verified
component digests. The register seals that signed manifest. Activation compares
the signed data with the exact stored manifest and the independently observed
target and evidence, then consumes the sealed generation in a committed
transaction.

Before admitting each write the register durably records its operation ID.
Settlement follows an acknowledged SQL commit and confirmed external outcomes.
A process or PostgreSQL backend can exit while a commit is in flight. The
independent pending record survives either outcome and
blocks new publication and draining. A lease timeout or reconnect never clears
it. A live signed root deletion can retry fencing the same operation, session
and actor under the primary's tenant advisory lock. The reservation remains
pending after the synchronous fence COMMIT and prevents draining or unrelated
publication between the two transactions. The SDK verifies the committed
signed tombstone and exact key before advancing that same reservation to
retirement. A retry of retirement is bound to the same
signature and key. Settlement requires matching terminal key evidence from the
original provider and the tenant cleanup journal, followed by synchronous SQL
commit. Other unresolved operations require independent reconciliation.

The live opt-in for a dedicated, unversioned RustFS bucket additionally uses
an independent durable issuer and its one-shot provider policy. It matches
the exact journal owners and acknowledgments before cleanup, proves physical
absence at each retired address, and retains a receipt keyed to the
original tombstone signature. The same reservation can then retry across
journal cleanup or an uncertain SQL commit. The issuer drops its owner
records only after the synchronous COMMIT and before register settlement.
Generic S3 configurations keep their pending tombstone after key retirement.

The private opt-in for PostgreSQL S3 provisioning binds this register to the
authenticated tenant, live schema owner, host process and exact database
instance. Root creation and immediate user input take and retain the existing
tenant advisory transaction lock. The SDK records the pending operation before
the first bounded external operation, or before the outer COMMIT for SQL-only
work, and settles it after an acknowledged synchronous outer COMMIT. A local
rejection before reservation leaves the generation available. An unresolved
outer transaction or external result leaves the operation pending. Successful
savepoints do not settle the outer reservation.
The active generation is checked again before the SQL commit, and draining cannot
advance it while work is pending.

For an ordinary leased append on a live root or a registered live child, the
original active host can recover after PostgreSQL confirms that exact outer
transaction aborted. The host uses the existing key and reclaims only objects
whose PUT the attempt confirmed. For a child it checks the signed creation and
parent admission, and matches the existing key against the signed reference,
the primary, the journal and the provider. The same recovery covers immediate
root input and registered child delivery. Child delivery checks the original
consumer cursor and derives its parent from the signed admission. The host
clears a reservation without object cleanup when the original attempt tracked
no key allocations or PUTs and PostgreSQL confirms its rollback.

Cleanup requires absent SQL references, independent write retirement and object
absence. Objects staged under an existing key also require expired pins. This
applies to the parent's existing key in a child admission batch as well as to
ordinary appends. An unconfirmed PUT or a pin that outlasts the cleanup budget
leaves the reservation pending.

Managed root publishers on the owning host share a slot through generation
settlement. An append, deferral or release can wait up to 250 ms for a short
publication by the heartbeat, within the operation's persistence budget.

The registered child producer uses the signed parent plan as the admission owner
for each child key and allocation. The live generation, policy-managed issuer,
tenant cleanup journal and subtree retirement authority enable the child path.
A native child retains its existing
level-two bootstrap and requires an explicit level-two write ceiling and worker.
The atomic admission batch has a 15-second persistence window, capped by the
lease safety deadline. Each upload keeps its own dispatch deadline and pin.
Delivery copies the authenticated terminal result under the parent key and
acknowledges the child cursor in the same generation-fenced transaction.

The private planned-reopen path supports a Python owner process handoff on the
same running PostgreSQL server with the original dedicated journal, key provider,
allocation issuer and unversioned policy-managed bucket. The old owner drains
the register and retains the ticket. It can repeat evidence collection for
that ticket while its original owner connection holds the advisory lock. The
independent host signs and
retains that baseline outside the component backups. It also signs a manifest
for the new owner and the same ticket and evidence. A baseline binds the
PostgreSQL system identifier, database and schema OIDs and postmaster start
time. The schema owner needs permission to read the server system identifier.
The replacement owner acquires the tenant owner advisory lock after the old
backend exits, verifies the original placement and recomputes all four
components before atomically persisting the target manifest and consuming the
drained generation. Tenant connections continue
to use the existing authenticated root publication path.

The host pins the original journal endpoint, provider and issuer files, and
bucket behind the object endpoint. It retains exclusion across all storage
components and writer credentials for the handoff and maintains the supplied
fence for the active owner. The SDK enforces the generation and PostgreSQL
owner checks for cooperating runtimes. The external fence callback runs
inside the activation transaction just before commit and must avoid re-entering
the register. A failed fence check rolls back activation and leaves the ticket
available for fresh verification. An unresolved operation prevents draining
and remains pending. Recovering after a PostgreSQL restart,
failover or cross-backup restore still requires its own target and complete
external writer evidence.

The private PostgreSQL journal collector computes the journal component digest
from an idle trusted host connection with complete table visibility. It checks
the pinned journal binding and policies, rejects shared tenant journals, and
reads all anonymous reservations, bindings, deletion claims and key intents in
one read-only repeatable-read transaction. Terminal confirmations and receipts
are included while their rows remain. Cleanup can remove those rows, so the
digest attests to the observed snapshot and an independent authority still
needs to retain lifecycle advances and hold the host restore fence.

Under the same host fence, `session/content_store.py` collects the development
key provider component from one read-only SQLite snapshot. It binds the expected
instance and master fingerprint to the complete exact-key inventory, including
owner bindings and terminal receipts. The combined collector verifies those
owner bindings using the configured provider and compares every receipt with
its exact journal intent. After journal cleanup, the issuer's retained receipt
must match the verified signed root tombstone and the same provider key and
owner. Live provider keys must match the active journal intents and primary
envelopes. Missing, unmatched and unresolved receipts reject.

For a live child, the PostgreSQL collector matches its SQL parent and operation
to the signed creation record. The signed parent ledger must identify exactly
one original operation plan whose parked batch contains the child. The exact
key and all its objects carry that direct parent and plan identity. Restoring
purged child scopes requires independently retained admission ownership
evidence because a purge removes creation records and can remove the parent
ledger that established membership.

The private PostgreSQL primary collector uses a verified tenant connection to
collect one read-only repeatable-read snapshot. It checks the pinned S1 object
binding and authenticates retained session ledgers, inbox admissions and
complete tombstones, including those that outlive a purged session. Its digest
covers the tenant's full S1 SQL inventory, including key envelopes, content
locators and links. The digest excludes the physical identity of the live
target. The sealed generation still needs independent host target identity and
verified object evidence under exclusion for external writers.

For a dedicated unversioned bucket with the independent allocation issuer,
the private S3 collector compares the journal's complete confirmed allocations,
the issuer's closed grants and owner receipts, and the primary's live content
locators. It authenticates ciphertext returned by bounded GET requests against
the primary's wrapped keys, content references and labels, then hashes the actual
ciphertext. Object evidence binds the endpoint, bucket, namespace and prefix
along with the issuer's high-water mark and retained erasure receipts. Open or
unknown grants, incomplete inventories and unauthenticated bytes reject.
The caller holds exclusion across all stores and writer identities. This
collector verifies the recorded allocations and does not establish bucket-wide
physical absence outside that inventory.

## Acceptance

- Independently advance only the journal after a lost object acknowledgement
  and only the provider after a retirement. The same valid primary head still
  verifies. Each stale component, and an entirely stale set with matching
  installation IDs, is rejected before binding.
- Swap each component individually across snapshots or tenants. Reject an
  older correctly signed manifest, an untrusted signer, and an unavailable
  current authority.
- Race fence loss or a superseding generation against staged publication.
  Verify the SQL admission is absent, any unknown external effects remain
  fenced, and two snapshots cannot concurrently act as the current primary.
- On one verified current set, open a new tenant connection through the
  proposed host API, read eligible retained content, and publish one signed
  immediate input. Verify all existing restricted paths still reject.
