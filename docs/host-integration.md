# Cloud host integration

This guide is for a host that runs vv-agent sessions on many workers that share
one PostgreSQL database. vv-agent decides what a session does next and records
every step in a durable log. The host owns everything around that: the queue
and workers, database connections, authentication, how a runtime is built, and
the product tables it projects into.

The Celery example below lives in the host. The optional network gateway
and notification buses are available in the W5 development checkout.
See [gateway.md](gateway.md) for gateway and worker setup. Embedded
single-process hosts can use SQLite.

The core relocation to `vv_agent.kernel` does not require host SQL or API
changes. Contract 39 changes a failed closed-session diagnostic to exactly
`invalid session schema`; stored formats and canonical bytes remain unchanged.
Do not parse complete `jsonschema.ValidationError` text or schema dumps.

A few terms used throughout:

- A session's inbox holds inputs waiting to be applied: user messages, replies,
  control commands, provider results. Each input has a stable `input_id`.
  Pushing the same ID with the same bytes again is a no-op; different bytes
  raise a conflict.
- A lease is a time-limited claim on a session. Only the lease holder writes
  to the session's log, and every write is fenced by the lease epoch.
- A consumer cursor is a named position in the session log. A projection
  consumer reads the records after its cursor and then moves it forward (acks).
- A turn is one run of the agent in answer to an input. Each turn has a
  generation number, and replies must name the turn and generation they answer.
- An operation is one model call, tool call or child session inside a turn. A
  receipt is the committed record of an operation's outcome.

## Store and transactions

Use the host's own PostgreSQL database. Bind `PostgresStore(connection)` to a
psycopg v3 connection that the host owns. To write host rows and session rows
atomically, open the transaction yourself and join it:

```python
from vv_agent.session.postgres import join_transaction

with connection.transaction():
    tx = join_transaction(connection)
    batch = tx.consumer_batch(sid, "host")
    if batch is not None:
        project_records_and_bill(connection, batch)
        tx.ack(batch)
```

`join_transaction` requires a transaction that is already open. It never opens
a connection and never commits. A Django host extracts the psycopg connection
and checks that the transaction is open in its own adapter. See
[joining host transactions](session-kernel.md#joining-host-transactions).

Rules for host writes:

- Register consumers when you create the session.
- Commit host projections, billing rows and the consumer `ack` in the same
  transaction. The log is the source of truth and the cursor marks the last
  projected record, so there is no command outbox or reconciliation job.
- Admission writes (`tx.create`, `tx.push`, `tx.append`) can share a
  transaction with host rows in the same way.
- External sinks that cannot join the transaction deduplicate by the stable
  record or event ID.
- Keep transactions short. Never wrap a whole `drive` or a provider call in a
  host transaction.

### Schema

`PostgresStore.install_schema()` runs the current DDL, which is the `DDL`
string owned by `src/vv_agent/kernel/_postgres.py` and exported by
`src/vv_agent/session/postgres.py`. A host that manages its own DDL must copy
that literal from the installed release. SQLite files carry
`PRAGMA user_version` 4 for the S1 store, and the store refuses to open any other version.

The PostgreSQL DDL is the unisolated base schema. For credential-level tenant
isolation, call `install_tenant_rls()` after schema installation and use
`tenant_standalone()` when starting tenant work. Worker and shared-gateway
logins are separate explicit modes; neither satisfies the tenant credential
boundary. See [PostgreSQL tenant RLS](postgres-rls.md).

The store checks the complete S1 catalog fingerprint when it opens or installs
a non-empty database. SQLite uses an equivalent fingerprint and does not
reconfigure the journal on heartbeat connections. Both adapters carry the
worker feature level and input-admission configuration onto independent
heartbeat connections, so a worker can renew a higher-level session without
sharing its foreground connection.

For App Server integrations, return the authenticated identity from
`AppServerHost.resolve_principal(connection_id, method, params)`. The hook is
a trusted host boundary; request parameters remain closed and cannot contain
an actor or principal field. The runtime persists the identity and passes its
immutable form to tools and model adapters outside the prompt.

vv-agent has no schema migrator. Finish old sessions with the release that
created them, then provision the current schema. Any schema change the host
makes itself is the host's responsibility. See
[upgrading](upgrading.md#session-data-and-upgrades) for version history and what
an upgrade means for stored sessions.

## Runtime factory

Host-bound runs use `SessionDriver(..., runtime_factory=...)`. Its callable has
the signature `runtime_factory(store, agent, config, task, session_id)` and must
return a fresh `Runtime` for each call. `SessionDriver` can call it while
preparing a worker claim and always passes the exact tenant-bound drive store.

For a configured child claim, the agent, configuration, task and `session_id`
passed by the factory identify the registered root even when the physical claim
is the child. That call rebuilds the root template against the child claim's
store. `SessionDriver` then reconstructs the child from its durable
`child_admission`; it does not build the child from root agent/config/task
values. The child retains the admitted agent, prompt, policy, budget and
workspace, while inheriting the root runtime's tools and providers, child
factories, host bindings and lifecycle controls. The store, content reader,
heartbeat binding and final stream/hook are rebound to the child drive. Host
callbacks must take the active session from their operation context instead of
capturing the factory's root `session_id` as a child identity.

A trusted host can supply `SessionDriver(..., bind_runtime_claim=...)` to
configure the final runtime for a particular worker claim. The driver calls
`bind_runtime_claim(store, runtime, lease)` after resolving the actual root or
child runtime and before dispatch or workspace attachment. The store and
`Lease` describe the same tenant and session. The host can bind its own grant
transport to this claim. The signer still verifies current ownership and
authenticates the peer when issuing a grant. Session admission has its own
authority, independent of this worker callback.

A trusted supervisor that allocates a fresh worker identity for the driver
can pass it as `SessionDriver(..., claim_owner=...)`. The driver's worker
uses it for both named PostgreSQL object-store claims and due-work claims,
and passes it to the binder as `lease.owner`. Use nonempty UTF-8 text of
at most 512 bytes without NUL. Allocate a separate identity for each driver
instance and keep it out of Task and user configuration. Omitting it
generates a fresh random owner for the worker.

A custom `Runtime.children` child has no durable `child_admission`. Its
workspace is recorded on the child session, while its agent and configuration
come from the inherited root runtime. After rebuilding the root template,
`SessionDriver` calls the factory again with the child `session_id`, the child
workspace, and the inherited root agent/configuration to construct that derived
runtime. This second call must preserve the root host bindings and must bind its
callbacks, content reader and heartbeat store to the child claim.

The factory must rebuild the exact model and client, tools and providers,
workspace, child factories, host bindings, callbacks and handler version needed
by the root template. A callback that keeps a different store or raw connection
is not bound to this drive. A reconstructed child must never be exposed to the
factory as a root definition, and its child store must not be paired with the
root `session_id` as if that were the configured child runtime.

A resumed turn runs on the definition it retained when it started. The factory
must reproduce the retained logical model, tools, handler behavior and host
authorization. If a compatible worker rebuilds a different definition, the
session stops explicitly instead of continuing on different settings.

The worker's trusted support set is separate from persisted requirements.
Declare the worker feature level, every accepted handler version and every
statically reachable model/tool capability in `SessionDriver`. Include support
needed by configured sub-agents. Persisted bootstrap and input requirements are
checks against that declaration; they never add capabilities to a worker's
support set.

For Contract 42.0.0 with inline SQL content, opt in with
`SessionDriver(..., worker_level=4)`. A managed worker derives the exact
tokenizer capability from the trusted agent configuration and verified local
tokenizer. The database owner enables level-4 writes separately through the S1
write ceiling. When both are enabled, ordinary root turn submissions with a
stable model configuration receive a level-4 counting bound. Existing or
queued model selections keep a new submission on the prior counting path. A
pending or active level-4 route keeps its binding until the turn finishes.
Managed workers require inline SQL content when configured at level 4,
including static support upgrades and custom drive stores. Object-backed S3
stores reject level-4 session bootstrap before publication and level-4 input
bounds during admission.
An ordinary input from a gateway without a trusted counting registration keeps
its own lower bound, even while another turn has a level-4 route.
Workers configured at level 4 can replay a completed receipt without its
tokenizer and run a later turn that has lower requirements. The active route
still requires its original tokenizer. Level 4 does not enable W3 execution.

An explicitly authorized level-3 Sandbox Host integration can install
`SandboxHostCommandProvider` from `vv_agent.runtime.remote_environment` under
`runtime.providers["bash"]` in the host's `runtime_factory`. Supply the S1
session's retained principal and session ID, the authorized Sandbox Host runtime
ID and generation, and a store factory that opens a new content-key-enabled
connection on the calling thread. Configure the runtime's host
`EnvironmentProvider` and frozen environment binding for that same runtime.

The database owner calls `store.enable_w3_writes()` during the
[rolling upgrade](upgrading.md#session-data-and-upgrades). The host declares
`SessionDriver(..., worker_level=3, handler_versions=..., capabilities=...)`
with its complete trusted support set. For a new W3 session, use
`driver.create(session_id, workspace, w3_bootstrap=requirements)`, where
`static_session_requirements(..., level=3, handler_version=..., extra_capabilities=...)`
derives the pre-admission bound from the trusted configuration. Creation
validates that bound against the worker declaration and writes the usual
level-2 creation envelope with a level-3 bootstrap. Existing `create` calls
keep their current behavior. The private PostgreSQL object profile retains its
existing [root publication limits](design/postgres-object-restore-authority.md).

Bind the transport to the Host runtime identity and the Host's action grant
issuer. Start uses the existing live environment check before submission.
Lookup and stop read the original operation and operational policy from S1 and
send them to the bound transport. Restore the original runtime authorization
when a fresh worker takes over. The worker polls accepted commands, and a
terminal stop requires confirmed exit of the original execution.

After a managed worker restarts, `driver.start(sid, agent, config, None)`
reattaches to the active turn or the next ready or already-applied input. It
matches the verified route's handler and capabilities against the trusted host
configuration before projecting retained content. A level-4 counting route also
requires the matching local tokenizer, while a lower-level follow-up can use
retained level-4 history without one. The regular lease claim uses the original
input and turn identity.

There are two supported worker integrations, and both may build callbacks that
write host rows in the drive transaction:

- A direct host queue calls
  `drive(store, session_id, runtime=lambda sid: build_runtime(store))` on the
  worker thread. The closure binds the supplied `store` to the runtime, and the
  rebuilt callbacks use that same store and transaction.
- A managed local worker uses `SessionDriver(..., runtime_factory=runtime_factory)`.
  The factory receives the claimed tenant-bound drive store and rebuilds
  callbacks against it.

In either form, the failure is a callback that captured another store or worker
connection. `SessionDriver` is not required for a host queue to bind callbacks
to its supplied drive store.

`Runtime.heartbeat_store` is a factory that opens an independent connection to
the same session database. Built-in stores implement the needed factories. A
custom store, including a PostgreSQL subclass with host connection management,
must provide the drive connection opener used by direct `drive` or
`SessionDriver(open_store=...)`, plus an equivalent heartbeat-store factory.
Resolve thread-bound connection setup on the worker thread that opens the
store. Never use the foreground drive connection for renewal.

The default lease TTL is 60 seconds (`ttl_ms=60000`) and renewal interval is
250 ms (`heartbeat_seconds=0.25`). The interval must be at most 1 second and
less than half the TTL. File-backed SQLite heartbeat connections use a separate
250 ms busy timeout by default; set `heartbeat_busy_timeout_ms` to tune it, and
use the runtime's bounded SQLite heartbeat retry settings for lock contention.
Configure the model client for one external attempt per logical call because
the kernel owns retry accounting. Set `wake` to the host enqueue function or
local-worker wake. Bind live stream sinks separately from durable projection
consumers (see [streaming](#streaming-and-cancellation)).

## Submitting input and waking

1. In a host transaction, write the business row and push an inbox input with a
   stable `input_id` owned by the source (for example a message ID or command
   ID).
2. Commit that transaction.
3. Call `wake(sid)`.

A wake carries only the session ID. It gives the receiver no right to execute;
the worker still has to take the lease. A host transaction must not wait for the
drive it woke. If a wake is lost, the `LocalWorker` scan or a host
[tick](#periodic-tick) finds the session.

`RunHandle` and App Server ingress follow the same boundary. They write inbox
inputs and wake the worker; their cursor reads never turn the caller into the
lease holder.

The W5 gateway publishes a tenant and session wake hint after its inbox
transaction commits. A host that joins its own outer transaction publishes
only after that transaction commits. The worker scan recovers lost hints.

An input with a future `available_ms` is not applied before that time. The
`LocalWorker` scan or host tick picks it up when it becomes due.

## Workers: drive

`SessionDriver` owns a `LocalWorker` with one coordinator and one single-slot
drive executor. The coordinator reuses its own store for scans, observations
and projections. It claims runnable work with a database lease and filters the
claim by the worker's level, handler versions and capabilities. PostgreSQL
worker claims use `FOR NO KEY UPDATE ... SKIP LOCKED`; the lease epoch and
expiry remain the write-safety fence.

1. A wake hints the coordinator to scan. A wake is not a lease and may be
   dropped.
2. If the drive slot is free, the coordinator submits one claimed session to
   the executor. While a drive is active, the worker still scans observation
   and projection work but does not start a second drive.
3. The executor opens a fresh drive store on its own thread and invokes the
   drive callback with the claimed lease. Once invoked, that callback owns
   defer, release and error handling for the claim.
4. The drive applies inputs and runs operations until nothing is runnable.
   Duplicate, reordered or concurrent deliveries never redispatch committed
   work.
5. The worker records completion or failure and wakes the coordinator. The
   periodic scan recovers due work, expired leases and lost wakes even without
   another hint.

A direct host queue uses its own scanner and transport instead of the
`LocalWorker` coordinator. Each `drive` call receives that queue task's store,
and its runtime closure binds callbacks to the same store on the worker thread.

Each `ThreadLeaseKeeper` registration schedules renewal on its own thread.
That thread opens one independent heartbeat connection on first renewal,
reuses it for the registration lifetime, and closes it when renewal stops.
A heartbeat for runtime-factory preparation
starts at 60 seconds (`FACTORY_LEASE_TTL_MS`) and renews every 250 ms
(`FACTORY_HEARTBEAT_SECONDS`). The runtime's own TTL applies before execution.
A lost lease or changed epoch prevents use of the factory result, and every
append still checks the database fence.

A session is runnable when no live lease holds it, `drive_retry_at_ms <= now`,
and either `next_drive_ms <= now` or an unconsumed inbox input has
`available_ms <= now`. The tick scan and the per-session check use the same SQL
predicate, evaluated in database time.

An input that arrives while the holder is exiting is safe. If its wake finds the
lease still held, the holder's check after release sees the committed input. If
it arrives after that check, its own wake can take the released lease.

An App Server subscription is an observation view, not an execution owner.
Subscriptions select notification recipients and cursor positions; they do not
hold a drive slot or control the coordinator lifecycle. An observer-only
App Server can keep scanning without starting drives. Losing the last local
subscriber drops the live notification position; it does not stop or complete
the durable session.

### Observing work with no compatible worker

Hosts with a complete deployment inventory can pass `UnmatchedWorkObserver`
as the `observe` callback of a `WorkerSupport`. Configure one publisher per
observed tenant with a tenant-scoped SQLite or PostgreSQL store. If another
observer already uses the callback, call both from that callback. The normal
worker does not query this diagnostic unless the host installs it.

```python
from vv_agent.session.worker import LocalWorker, UnmatchedWorkObserver, WorkerSupport

observe = UnmatchedWorkObserver(
    profiles_for_tenant,
    publish_unmatched,
    interval_seconds=15,
    alert_after_seconds=120,
)
worker = LocalWorker(WorkerSupport(open_store=open_tenant_store, drive=drive, observe=observe))
```

`profiles_for_tenant()` supplies `(deployment_generation, profiles)` from the
host's deployment configuration. Each `WorkerSupports` in `profiles` describes
one independently eligible worker configuration for the tenant. Omit
observer-only workers. Return `None` while the inventory is incomplete. A
matching declared profile can route the work even if the host has no evidence
that the worker is currently online. Use separate availability monitoring for
that condition.

For shared SQLite and inline PostgreSQL, a flat profile tuple covers all live
sessions in the tenant, including descendants. For a local SessionDriver with
tracked runtime bindings, supply
`(deployment_generation, {session_id: (profile, ...)})` for the named sessions.
For each entry, supply the complete nonempty set of profiles for workers known
to scan it. Update the mapping when bindings change. A missing or non-live
session or an empty mapping produces an unknown sample.

To cover a native child in a named scope, provide its own profiles and include
its bound root in the same mapping. The observer verifies each original signed
parent admission back to that root. A root-only mapping measures root coverage.
A child without verified signed ancestry yields an unknown sample. For
managed PostgreSQL object storage, an authenticated tenant observer with a
ledger verifier and a named scope can sample without opening the object
store. A flat inventory yields an unknown sample on those primaries.

The local coordinator rotates the named scan after its last successful claim.
It skips a row locked by an unrelated transaction when the tenant publication
fence is available. Concurrent publication under the same tenant fence can
delay all named claims until a later scan. The rotation order is local to each
worker.

`publish_unmatched(count, oldest_age_seconds)` receives an aggregate, or
two `None` values when the sample is unknown. The age starts on first
observation and resets on changes to the deployment generation, the session's
profiles, or its scheduling and routing metadata. The worker logger warns once when
the oldest sample crosses the configured threshold, and can warn again after
the condition clears. Expire the last sample if the observing worker stops.

The query uses only routing and scheduling metadata from the tenant's SQL drive
queue. Future work, work under an unexpired lease and deferred work are
excluded. A transient row lock or a busy compatible worker does not change
profile compatibility. The warning and callback carry only aggregate values.
The observation uses the claim's SQL compatibility filter. The claim itself
validates the route and lease under the row lock.

### Readiness and failure backoff

If the host cannot build the runtime yet, raise
`RuntimeNotReady(retry_after_ms=...)` from the factory. `retry_after_ms` must be
a positive integer. `drive` then sets a retry gate in database time and releases
the lease. It consumes no input, admits no turn and writes no failure. A turn
that was already admitted keeps its frozen definition. Readiness is separate
from input guardrails: a guardrail denial still fails the turn.

A W3 `EnvironmentProvider.attach` can raise the same exception when its
read-only attachment is temporarily unavailable. The worker releases the
lease and tries the same operation or child again against its frozen binding.
For an operation, this gate runs before recording dispatch. An authorization
denial or a different live binding still rejects the attachment.

If the factory or the driver raises any other exception, `drive` sets the same
gate for `failure_backoff_ms` (default 1000) and re-raises to the worker. This
only happens with the factory form; a drive given a `Runtime` instance raises
without setting a gate, so scheduled workers should always pass the factory.

The retry gate (`drive_retry_at_ms`) delays every drive of that session until it
expires, including drives for ready input, direct wakes and duplicate wakes.
New input does not bypass it, and that includes cancel and suspend commands.
The gate expires on its own, so no new signal is needed. Keep
`retry_after_ms` short, from under a second to a few seconds, and raise again on
the next check if the host is still not ready. The design target for cancelling
a running session with healthy workers is two seconds or less, and long gates
would break it.

### At-least-once delivery and external effects

At-least-once transport is enough for dispatch. It does not make external
effects happen exactly once.

- After a worker dies, committed receipts are reused.
- A model call that was issued but has no committed receipt becomes unknown.
  It may repeat as a logged retry, at most `max(2, frozen endpoint count)`
  attempts in total. The duplicate cost and the missing measurement are
  recorded.
- A tool retries at most once, and only when its frozen metadata declares
  idempotency support. The retry uses the same operation key.
- Other unknown effects are never repeated blindly.
- A paused worker can still send an external request it had already admitted,
  even after losing its lease.

See [recovery semantics](session-kernel.md#repair-inputs-and-provider-evidence).

## Periodic tick

`tick(store, dispatch=enqueue_drive, project=project_to_django)` scans for
runnable sessions and lagging consumers, in cursor order. For each runnable
session it calls `dispatch(sid)`; for each lagging consumer it calls the
`project` callback inline. In dispatch mode it never calls the runtime factory
or drives anything itself. Passing `runtime=callable_sid_to_runtime` instead of
`dispatch` drives each session synchronously inside the scan. A running
`LocalWorker` performs its own scans and does not need an external tick for
execution, though a host may still use `tick` for a separate queue integration.

Hosts that use `tick` must schedule it periodically even with a reliable broker.
Future-available inputs, due provider polls, dropped wakes and expired worker
leases are recovered by a scan. For `LocalWorker`, `scan_interval` supplies that
periodic scan. Queue backlog and execution time come on top of discovery time.

### Host dispatch example

This code lives in the host, with Celery installed there. `store()` owns a
thread-local PostgreSQL connection.

```python
from celery import shared_task

from vv_agent.session.kernel import drive
from vv_agent.session.runtime import RuntimeNotReady
from vv_agent.session.supervisor import tick

TICK_SECONDS = 2


def enqueue_drive(sid):
    drive_session.apply_async(args=(sid,), expires=TICK_SECONDS)


def runtime_factory(sid):
    if not child_inputs_ready(sid):
        raise RuntimeNotReady(retry_after_ms=500)
    # This callback has no drive-store argument. Put host database callbacks on
    # the SessionDriver runtime_factory when they must use the claimed store.
    return build_runtime(sid, wake=enqueue_drive)


@shared_task(name="agent.drive", acks_late=True, reject_on_worker_lost=True,
             ignore_result=True)
def drive_session(sid):
    with store() as session_store:
        drive(session_store, sid, runtime=runtime_factory, failure_backoff_ms=1000)


@shared_task(name="agent.tick", ignore_result=True)
def tick_sessions():
    with store() as session_store:
        tick(session_store, dispatch=enqueue_drive, project=project_to_django,
             page_size=100, failure_backoff_ms=1000)
```

Schedule the tick every two seconds and expire tick messages after two seconds.

Queue settings that go with it:

- Give every wake and every scan dispatch an expiry no longer than the tick
  interval, or coalesce queued messages by session ID. Tick does not claim
  queue messages, so a queued session that no worker has leased yet is still
  runnable and is dispatched again on every scan.
- Bound reserved and prefetched deliveries too, for example prefetch 1 and a
  fixed worker concurrency.
- An expired or lost delivery leaves the SQL work runnable, and the next tick
  finds it without any new input. Leases protect active workers from duplicate
  deliveries.
- Set the broker visibility timeout above the longest drive you allow.
- Give provider and tool calls timeouts, and give workers time limits with
  room for cancellation cleanup. After hard process loss, recovery relies on
  lease expiry plus the tick.

Queue routing, concurrency and prefetch are host choices. Tick needs no Redis
scan, command outbox or reconciliation worker. The beat interval bounds neither
queue latency nor total drive duration.

### Timeouts and errors in tick

In dispatch mode, scan time does not depend on drive duration. In inline mode
the scan is synchronous and its time includes every drive. `tick` itself starts
no thread; `LocalWorker`, when used, owns the coordinator and drive threads. The
kernel does not interrupt host callbacks, so the host must put finite timeouts
on SQL locks and statements, broker publishes and projection I/O. Keep
projections short and transactional.

Tick isolates each item. If a drive or projection fails, tick sets a backoff
for that item (`failure_backoff_ms`, default 1000) and moves on. Projection
backoff (`project_retry_at_ms`) applies only to that one consumer and does not
delay execution or other consumers. After visiting every page, tick raises an
`ExceptionGroup` holding the original exceptions, each with a note naming the
session, work kind and consumer. A failure to store a backoff is reported in
the same group. A failure of the scan query itself, such as a database outage,
aborts the scan, and the next periodic tick retries.

## Waits, children and cancellation

### Waiting for approval, a reply or a child

When a turn waits for approval, a user reply or a child session, the worker
releases the lease and returns. To answer, push the reply into that session's
inbox with the waiting turn, generation and interaction ID it retained, then
wake the session. A wait with no deadline schedules no drive.

Children are scheduled independently through the same transport or the tick.
When a child finishes, the `child_delivery` projection consumer calls
`child_delivery(store, tx, child_sid)`. It pushes the child's verified terminal
result into the parent's inbox and acks the child's cursor in one transaction.
Wake the parent after that transaction commits. A child that is itself waiting
is not finished and sends nothing to the parent.

The `LocalWorker` scans child sessions independently. Child admission records
the new session and its input in the parent transaction; child completion is
delivered by the `child_delivery` projection consumer. `RunHandle` observes the
durable result and does not own a second child driver. An input that arrives
during lease release remains in SQL for the next coordinator scan or explicit
host wake.

### Provider waits

A provider is a host adapter for external jobs that finish later. When a
provider accepts a job, the turn parks with a `poll_at_ms` of now plus
`Runtime.poll_ms` (default 1000 ms).

- Provider queries read `next_drive_ms` under the held lease in database time,
  so duplicate deliveries still respect the first `poll_at_ms` and any later
  deferral.
- Each operation is queried at most once per drive. A query that returns
  `Accepted` again leaves `poll_at_ms` and the log unchanged.
- Before an idle driver releases its lease, it moves an overdue `next_drive_ms`
  to database now plus the poll interval. The new time is capped by the
  earliest future operation deadline, poll time, retry time or inbox
  availability, so deadlines still fire at their original time.
- New input is runnable at once through the inbox check and does not wait for
  the deferred poll, unless a retry gate is active.
- An authenticated `provider_result` input can continue the turn immediately.

Local `RunHandle`, `Runner`, interactive and App Server execution report the
parked turn when a provider wait is recorded. If `poll_at_ms` is in the future,
the worker releases its lease without querying; no drive slot remains occupied.
The `LocalWorker` scan, a host tick, a later wake or `Runner.resume` runs the
query at or after the due time. Broker workers return from an idle `drive` and
rely on their host scan and wakes.

### Custom child admission

`Runtime.children` maps a tool name to a callback that returns one
`ChildSession` or a nonempty sequence of them. The kernel calls the callback
inside the parent's admission transaction. It validates every member and checks
that they share one background flag.

An empty batch, an invalid member or a mix of background and blocking children
raises `session.children.InvalidChildBatch` (code `invalid_child_batch`) before
any child is created or the parent parks. Host rows written through the same
connection roll back too. Do no non-transactional I/O and no external side
effects inside this callback. A Django adapter must open the matching ORM
transaction.

Each child's creation and initial input, the parent's started and parked
records, the background admission result and the callback's host rows all
commit together.

- A blocking batch waits for every original sibling to finish. It
  authenticates each delivery, cancels every live sibling when the parent
  closes, and keeps late or duplicate deliveries as evidence.
- A blocking batch completes with a JSON array of `ToolExecutionResult`
  objects, one per child in admission order, with `metadata.children`. If any
  child failed, the batch result is `ERROR`.
- A background batch's admission result is a JSON array of admitted handles,
  with `metadata.children`.
- A single child keeps the single-result shape. Children configured through
  the SDK use the same admission and delivery path.

#### Transaction callbacks

`prepare`, child `admit` and `before_commit` run in the kernel's database
transaction. Keep them to short checks and database writes. A slow callback
holds business row locks and keeps the transaction open.

Copy files, download or upload data before entering this transaction, or in a
job after commit. Preparation before the transaction needs a stable request
identity and a receipt the host can check. Inside the transaction, recheck
permissions, the request and that receipt, then commit the children and parent
records together. Wake children after commit.

Host business rows must use the same database transaction. A callback must not
commit an independent business transaction or start a child execution loop.
Database rollback does not undo object storage requests or changes to Python
objects.

A `SessionDriver` drive uses the fresh store opened by `LocalWorker`; the
registered `runtime_factory` must rebuild host callbacks against that store.
Direct `drive` uses its supplied store, and `tick` scans the store supplied by
the host. Custom subclasses and per-instance acquire or inbox hooks remain part
of whichever store instance owns the work. Heartbeats use an independent
connection factory.

An admission callback may write a business row and an inbox item in the kernel
transaction. It must not wait for the drive that consumes that input, start an
independent native transaction, or leave work relying on an external side
effect. Wake the target session only after commit.

Lease renewal uses the registration's heartbeat thread and connection. The
drive callback owns its foreground store on the drive thread. Database owner,
epoch and expiry checks fence append, defer and release.

Do not drive or poll while holding a host outer write transaction. It can hold
database rows needed by independent renewal, and leaving a savepoint does not
release the outer transaction's locks. Do not run concurrent native transactions
on the raw connection shared with the runtime; this is unsupported, and the SDK
does not promise to detect it.

A declared provider or foreground-child wait follows the same yield-on-steer
path for a direct host queue and a managed `LocalWorker`. The yield may commit
observed results and applied steering without stopping the underlying work.
`on_yield` renderers may read host state but must not publish files, bill or send
messages. Undeclared waits remain pending until their normal result. See
[yielding an observation](session-kernel.md#yielding-an-observation-to-steering).
Child admission remains `admit(plan)`, or `admit(plan, summary)` for summary
bindings; `Runtime.hook` remains `(point, record)`.

Heartbeat renewal continues during these callbacks. A PostgreSQL heartbeat
allows 250 ms for a lock wait and 1 second for a statement, including on
connections opened by a host's custom factory. A renewal timeout or operational
error retries on the heartbeat interval while the last published Lease has
more time left than both two heartbeat intervals and 1 second. Otherwise the
heartbeat reports `LeaseLost`. A store's `LeaseLost` or a changed owner or epoch
stops renewal immediately. Append refuses an expired Lease even between retries.
Custom connection contexts must also bound connection setup and exit; each
`close()` waits at most 6 seconds and refuses handoff if the thread is still
running.

The final append bounds each SQL lock wait and statement by the remaining
Lease time, with a 1 ms minimum. It restores the host's previous timeout settings
before returning, including when the append rolls back inside an outer
transaction. The final expiry check still rejects writes that outlive the Lease.

Heartbeat renewal is neither a callback
timeout nor permission to run indefinitely. Give network and database operations
bounded timeouts. Once a callback locks the parent session row for writing, it must do no
file or network I/O: another connection cannot renew a row that this transaction
has locked for writing. Do not wrap a whole `drive` in an outer host transaction;
leaving a savepoint does not release the outer transaction's locks.

If the database lease expires or another owner takes over, the final append
raises `LeaseLost` and the transaction rolls back. Do not catch that error and
commit the business results. Admission that rolled back remains eligible for
another drive; external preparation needs its own deduplication and recovery.
SQLite serializes writers, so it cannot renew from another connection during a
long write transaction.

The `vv_agent.session.kernel` logger reports the duration of `prepare`,
`before_commit` and append after the kernel leaves `store.atomic()`, including
failed callbacks. Durations at least half the configured lease TTL produce a
WARNING; shorter phases produce DEBUG. Fields include `session_id`, `turn_id`,
`operation_id`, `request_digest`, `epoch`, `phase`, `callback_ms`, `append_ms`,
`kernel_atomic_ms`, `outcome` and `exception_type`. Arguments, contents and
exception messages are omitted. `kernel_atomic_ms` measures this kernel block,
not an enclosing host transaction. A callback that never returns cannot produce
a completed duration.

### A compact tool and fresh child summaries

A host may offer a `compact` tool through its usual registry. Return intent
from the handler; the kernel makes the paid call after the tool batch:

```python
from vv_agent import ToolExecutionResult, function_tool

@function_tool
def compact() -> ToolExecutionResult:
    return ToolExecutionResult(
        "", "Compaction requested.", metadata={"request_compaction": True}
    )
```

The kernel adds the source operation and context digest to the receipt.
`continue` remains the directive. Finish or wait-user in the same batch takes
precedence. Finish ends the turn without a summary; wait-user defers the intent
until a valid reply resumes that turn. Empty history, rejected output, and exhausted summary failures keep
the context. Requests in one batch share one operation, including when the
threshold also fires. The result acknowledges intent; it does not claim the
summary already succeeded. Memory lifecycle event metadata carries
`requested_by` with the source tool operation IDs. Its trigger category is
`full_threshold`, including forced full compaction below that threshold.

For a child tool that needs current parent history, bind `SummaryChildTool`:

```python
from vv_agent import SummaryChildTool

def admit_child(plan, summary):
    # Write host rows and return ChildSession values on the admission transaction.
    # Include summary in the child's input when it is not None.
    return make_child(plan, parent_summary=summary)

runtime.children["create_sub_task"] = SummaryChildTool(
    requires_summary=lambda plan: bool(
        plan.payload["request"]["arguments"].get("include_main_summary", False)
    ),
    admit=admit_child,
)
```

The predicate must be pure. Change `handler_version` when the binding's behavior changes, as for any
host callback. The callback receives `None` when the predicate is false.
Otherwise it receives accepted summary text, including its memory and evidence
tags. Strip parent-only artifact references in the host when appropriate.
The driver freezes the completed parent history before the current tool batch,
including its recent tail, and logs a tools-free summary operation. It leaves
the parent's context intact. Late input does not change this frozen source.

The callback runs only after selection and acceptance of the saved receipt.
It must not call a model. Invalid or oversized source, invalid output, and
exhausted failures return `child_summary_unavailable` without admitting a child.
Model attempts, usage, endpoint failover and Unknown outcomes follow the normal
kernel rules. A request sent without a durable receipt may be retried with the
existing duplicate-cost warning. Hosts bill durable model receipts by operation
and attempt and retain unknown usage as unavailable.

### Streaming and cancellation

Live token, reasoning and tool-argument deltas can go through a host side
channel such as Redis pub/sub. They are volatile and carry no authority:
losing one cannot affect execution. Durable events, final content and billing
come from record projection and consumer cursors. A reconnecting client replays
those records and events. It should not trust broker results or cached deltas.

To cancel:

1. Authenticate the caller.
2. Push a `control` input with a stable `input_id`, `action="cancel"`, and the
   target turn and generation.
3. Commit, then wake the session.

An active holder sees the cancel through its heartbeat and control polling and
stops at the next boundary. An idle or waiting session processes it on its next
drive or tick. The kernel requests cooperative cancellation, fences later
writes, and records external outcomes as unknown when it cannot confirm they
stopped. Killing or revoking a Celery delivery does not cancel a session.

The [dispatch tests](../tests/session/test_dispatch.py) show these guarantees
with a controlled at-least-once queue against SQLite files and PostgreSQL. They
need no broker.

## Model routing

Resolve the default model and selected models from current host settings.
Endpoint IDs are routing, so adding, removing or renaming one does not change
the session definition. Use `Runtime.definition_digest(turn_started_record)`
when checking a retained definition. Keep checks for logical model identity,
tools and host authorization.

A custom `VvLlmClient.ordered_targets` decides every new model operation's
order, including after a selection. For example, a host can always put its
own endpoints before a shared pool. See [the resolver and ordering rules](session-model-selection.md#resolver-contract).

Treat a completion with `execution_started=false`, empty usage and
`error_code=endpoint_unavailable` as non-chargeable. It has no provider dispatch
to reconcile. A removed endpoint on an already-started attempt still needs the
ordinary receipt and Unknown handling.

## Strict policy for new sessions

Enable strict policy on a new session from trusted configuration. On an
installed owner store, call `store.enable_strict_policy_writes()` before
admission. Use a file-backed SQLite store or PostgreSQL with inline SQL
content. Configure `SessionDriver(..., worker_level=5)` or
`AppServer(..., worker_level=5)` on each process that will recover that
session. Configure independent readers with `store.configure_reader(level=5)`.
Keep the original worker and content-key setup on fresh connections.

For `SessionDriver`, create the session with `strict_policy=True` and provide a
matching `RunConfig(strict_policy=True)` to `start`, including when reattaching
with `content=None`. Use the same `RunConfig` option through Runner or the App
Server host. A host serving both modes returns the configuration that matches
each retained session. The [upgrade steps](upgrading.md#0430) cover rollout
and recovery with older workers.

An explicit start of a strict root turn registers that call's configuration on
the submitting driver. Workers that share a handler version each resolve their
own process-local configuration. When workers with different permissions overlap,
declare distinct `handler_version` values and disjoint `handler_versions` sets.
A level-2 or level-3 session bootstrap with an explicit handler requires that
handler at `SessionDriver.start`. For changes that reuse a handler, take the
workers with the previous permissions out of service and wait for their leases
to release or expire before admitting work under the new permissions.

Declare `ToolMetadata.side_effect` for each tool and set `output_source` and
`output_classification` where the host knows the provenance. For example, a
public catalogue read can declare `side_effect="read"`,
`output_source="untrusted"` and `output_classification="public"`. A trusted
tool result can add `ToolExecutionResult.output_labels` for a single result.
The kernel joins that value with the tool declaration and invocation labels.

When session memory is enabled for the first time, a strict session treats
entries imported from the workspace as untrusted. Later turns recover saved
entries and their labels from the session store. The model request keeps the
memory in its own prompt section and checks its classification before dispatch.
A callback that creates or rewrites a system message cannot give it the
authority of the original host instructions.

`RunConfig.strict_policy_allowed_tools` lists exact tools the host authorizes
under the default approval rule. After untrusted input, external and network
tools require approval even when explicitly allowed. The same safeguard
applies to an execute tool that can reach the network, and an execute tool
with unknown egress always requires approval. Confidential or restricted
context cannot be dispatched into an open execution environment.

Submit an affirmative approval with the authenticated human actor. With an
SDK handle, use `handle.approve(request_id, ApprovalDecision.allow(), actor=actor)`.
The host supplies a same-tenant user principal in `actor`. With App Server,
resolve the actor through the host's trusted principal resolver for
`approval/resolve`. One approval binds the operation, attempt, prepared
request, scope, policy rule and expiry. `RunConfig.approval_timeout_seconds`
can set the finite timeout. The default is 900 seconds from the first durable
park, and recovery preserves that deadline.

Set `max_classification` and `region` on each eligible model endpoint in host
settings or its `EndpointTarget`. Classification is one of `public`, `internal`,
`confidential` or `restricted`. `RunConfig.model_allowed_regions` adds an exact
region filter. `None` leaves region selection unrestricted and an empty list
permits no region. Configure primary and fallback endpoints independently.
The governed `VvLlmClient` transport checks the actual endpoint before sending.
A route with missing authority, a mismatched destination, or insufficient
clearance yields an undispatched `model_endpoint_denied` result when no eligible
route can be used. Callbacks and adapters that cannot expose a governed route
are refused before sending strict-session content.

## Billing

Bill from canonical per-call usage, keyed by the stable `call_id`. Read it from
`project_result(...).token_usage.model_calls`, or from the typed
`ModelCallCompletedEvent` and `ModelCallFailedEvent` produced by
`project_records`. Each call carries its own `model` and `backend`; bill with
those, never with the session's current model selection. Include late normal
completions and audit completions, because an audit call still cost money at
the provider. Never decode usage from opaque result content.

A recovered provider call arrives as an inbox schema 3 `provider_result`. Along
with the operation, attempt, request digest, provider binding, result and
evidence, it must carry `usage`: a JSON object, `{}` only when no usage was
observed. The host's authentication must cover `usage` too. Replaying the same
result and usage adds no completion and no charge. Different usage for the same
result is a conflict, even after the operation completed.

Keep billing rows in the same transaction as the consumer `ack`, so
deduplication stays with the cursor.

## Ledger integrity

Configure every SQL connection used by a signed deployment with the trusted
ledger signer for writes and the verifier that retains the required public keys
for reads and exports. Signed sessions require checkpoints for every record and
a valid admission proof for every inbox item. Missing signer material, partial
proofs, an unavailable key or a key identifier that does not verify the stored
bytes fails closed. A duplicate input may carry its original proof for replay;
the store compares it with the first admission and rejects a changed proof or
body.

For a rollback-resistant recovery, retain a head anchor outside the session
database and pass it as `expected_head` when reading or appending. Check it
before signing the next record. `export_session` accepts the same anchor, while
`verify_ledger` verifies the complete SQL prefix and returns the observed head.
Without an independent anchor, signature checks still find altered retained
bytes but cannot prove that a signed tail was not deleted or rolled back.

`configure_input_admission(allow_unsigned=True)` selects the local hash-only
mode explicitly. It reports structural consistency only and must not be used to
claim database tamper resistance, historical authenticity or input identity.
Signed evidence cannot be exported under that mode. Export with a verifier that
holds the relevant historical public keys; current writes use the active key
identifier returned by the signer binding.

For local signed stores, pass `Ed25519LedgerSigner` from
`vv_agent.session.ledger` to `configure_input_admission`. Give it the active
key identifier and an Ed25519 private key loaded from trusted host
configuration outside the session database. Pass public keys needed to read
existing proofs as `retired_keys`. Rotate by configuring each connection with
a new signer, retaining the old public key under its original identifier.

For Aliyun KMS, install the `vv-agent[aliyun-kms]` extra. Pass an Alibaba SDK
`Config` from trusted host configuration to `aliyun_kms_ledger_signer` and
configure the resulting signer on each SQL connection.

```python
from vv_agent.session.ledger import aliyun_kms_ledger_signer

signer = aliyun_kms_ledger_signer(
    kms_config,
    key_id=cmk_id,
    key_version_id=version_id,
    retired_keys=retained_rsa_keys,
)
store.configure_input_admission(signer)
```

The factory fetches the active public key over HTTPS. Give it exact key and
version IDs for an RSA-2048 or RSA-3072 signing key. Retain the old public key
under its original ledger ID at each rotation. Reads verify locally with this
key set. The configured signing connection makes bounded KMS requests with SDK
retries disabled and checks the returned version and signature before commit.
Run these synchronous store writes on a worker thread when hosting them from an
async application. `timeout_ms` bounds initial key retrieval and the fallback
signing budget for SQL transactions without an existing deadline. The signing
budget reserves 250 ms for commit.

### CLI verification

For a signed SQLite ledger, supply a trusted public key for each signing key ID
used by the target scope. Use PEM SubjectPublicKeyInfo and repeat `--public-key`
for keys retained after rotation. Signature verification uses the retained ledger
and admission proofs. The CLI takes public keys only.

For Aliyun KMS RSA ledger proofs, retain each RSA-2048 or RSA-3072 public PEM
under the exact ledger identity `aliyun-kms-rsa-v1/<KeyId>/<KeyVersionId>`. The CLI
verifies `RSA_PKCS1_SHA_256` signatures offline and accepts these keys alongside
Ed25519 PEMs.

An explicitly selected forgotten session also verifies its complete tombstone
without loading a content key.
The Contract 42.0.0 CLI reads level-4 ledgers with public keys alone.

```bash
vv-agent ledger verify --sqlite ./sessions.sqlite --session SESSION_ID \
  --public-key current=./current.pub.pem --public-key retired=./retired.pub.pem \
  --expected-head SEQ,DIGEST

vv-agent ledger verify --sqlite ./sessions.sqlite --tenant TENANT_ID --allow-unsigned
```

`--session` reads the default tenant. `--tenant` enumerates only live sessions
visible through that tenant-bound store. The command never scans other tenants.
`--expected-head` is valid only with one session. The digest is a lowercase
SHA-256 value and must match that session's head exactly.

Before enabling `--allow-unsigned`, the command performs a read-only metadata
check for checkpoints or admission proofs in every target session. If any are
present, it returns `signed_evidence_requires_host_verifier` and exits nonzero.
Use `--allow-unsigned` for hash-only stores and `--public-key` for signed stores.
Omitting both options fails with `unconfigured_verifier`.

The command emits JSON on every executable verification attempt. Its checked
scope and observed heads identify what was read. `authenticity` reports the
proof mode, and `error` reports the first ledger or input-proof failure. Exit
status is zero only when every requested session verifies, one when verification
fails, and two for command-line usage errors. Without `--expected-head`,
`suffix_completeness` is always false because the database cannot prove that a
valid signed tail was not removed. An exact expected head sets it to true after
verification succeeds.

## What to keep in your own database

The session store is an execution ledger. Its records are readable only by the
vv-agent version that wrote them, and a record or inbox schema change makes
every stored session unreadable, finished ones included. Do not use it as your
product's long-term history.

When a session ends, copy what your product needs into host tables: the
messages to show the user and to seed a follow-up session, shared state, the
final outcome and usage. Write them in the same projection transaction that
acks the consumer cursor. See
[session data and upgrades](upgrading.md#session-data-and-upgrades).

### Encrypted content lifecycle

Bind content reads and writes to the exact tenant, session and content
reference. S1 encryption authenticates those boundaries in the key-wrap AAD,
content AAD and HMAC framing, so moving a ciphertext, reference, key or content
line to another tenant or session fails closed. Content export defaults to the
skeleton. Hydration is an explicit include-content operation: call
`SQLContentStore.export_content_lines(...)` only with the references selected
from an already verified session snapshot. Missing content raises
`ContentUnavailable`; an unavailable or destroyed key raises `KeyUnavailable`.
The skeleton path must not call either read or hydration.

On a registered PostgreSQL/RustFS primary, `export_session` captures ledger
and inbox metadata in a store-owned read-only snapshot. An include-content
export fetches only references selected from that snapshot and rechecks the
live session and active key before returning.

For Contract 42.0.0 sessions, configure the SDK store with
`configure_reader(level=4)` before reading a forgotten skeleton or exporting.
An include-content export reads the counting evidence through its original
record link. A skeleton export retains the reference.

S1 model dispatch disables request-message dumps on its per-attempt copy of
`VvLlmClient`. Direct calls to `VvLlmClient` can use an explicitly configured
`debug_dump_dir` to write the request messages.

The development `LocalKeyProvider` persists active and destroyed key identity in
a local SQLite state file. Configure its location with the provider's
`state_path` argument or `VV_AGENT_LOCAL_KEY_STATE`; preserve that file across
process restarts. Losing it fails reads closed because wrapped keys no longer
have active lifecycle state. It is still a development provider, not a
production KMS.

For ordinary SQL content, `vv-agent[aliyun-kms]` also provides
`AliyunKmsKeyProvider` in `vv_agent.session.content_store`. Provision a distinct
[Generic Secret](https://www.alibabacloud.com/help/en/kms/key-management-service/developer-reference/api-kms-2016-01-20-createsecret)
per session under a customer-managed symmetric key in the same KMS instance.
Use a never-reused opaque name, a random 32-character hexadecimal version,
and a text value containing a Base64-encoded random 32-byte wrapping key.
Keep the enrollment map outside primary SQL and supply it from trusted host
configuration when constructing the provider.

```python
provider = AliyunKmsKeyProvider(
    kms_config,
    account_id=kms_account_id,
    region_id=kms_region,
    instance_id=kms_instance_id,
    encryption_key_id=customer_cmk_id,
    secrets_by_session={(tenant_id, session_id): (secret_name, version_id)},
)
driver = SessionDriver(store=store, content_key_provider=provider)
```

Enroll session IDs before creation. Keep the secrets immutable, disable
rotation, and give the runtime credentials access only to the enrolled
namespace. Preserve the same enrollment across worker restart. SQL stores a
wrapped data key, and backups of SQL contain no secret value. Hosting must
exclude recoverable copies of the KMS Secret values from the restore domain.
Use a synchronous host worker. Content writes share the owning SQL
transaction's existing persistence deadline or establish one on the first
remote key request, with 250 ms reserved for SQL commit. Ordinary SQL
key destruction also uses this budget and reserve in the cleanup transaction.

The adapter uses
[force deletion without recovery](https://www.alibabacloud.com/help/en/kms/key-management-service/developer-reference/api-kms-2016-01-20-deletesecret)
against the enrolled name and requires both a matching acknowledgment and
an absence check for completion. While an acknowledged deletion propagates,
the provider fences the key, returns the request ID in the pending outcome,
and checks only for absence on retry. A host can persist that ID and pass it
as retirement evidence after restart. If an acknowledgment is lost, verify the
exact successful force deletion in the host's KMS audit evidence and retry
with `retirement_evidence={content_key_id: delete_request_id}` on a replacement
provider. A missing Secret alone leaves the tombstone pending. This
configuration covers ordinary SQL through the SDK content writer. The S3
allocation journal requires a separate exact-key lifecycle.

`SessionDeletionStore` fences a root and all descendants before deleting their
keys, content and SQL rows. Forget retains the reference-form ledger skeleton and
one complete tombstone per session; purge removes the registered session tables
and retains only those tombstones. Repeating either operation is idempotent.
The SQL content store deletes local ciphertext rows itself. A row with an
external object locator also requires an idempotent cleaner attached with
`set_object_locator_cleaner(...)`; without that capability deletion raises
`ContentCleanupUnavailable`, and any cleaner exception remains a failed,
retryable deletion rather than an assumed remote success. The SQL-only content
store requires inline ciphertext when deduplicating writes or publishing links.
An existing external locator remains available to structural link checks and
cleanup, while hydrating its content raises `ContentUnavailable`. Provider
copies, host tables, logs, exports and backups remain outside this deletion
boundary.

### SQLite S3 development configuration

Use `SQLiteStore.s3_standalone(...)` to open an explicitly bound SQLite
development store. Pass a host-owned `S3ProcessTransport`, an unversioned
bucket, the allocation journal path and namespace, and a `LocalKeyProvider`
with its own durable state file. Set `provision=True` for the initial
installation, then reopen it with the same endpoint, bucket, namespace, journal
and key provider. Start the transport before opening the store and close it
after closing the store and its `SessionDriver`.

New root sessions put authenticated ciphertext in the object store. The
SQLite transaction commits the ledger, reference links and opaque locators
together. The separate allocation journal records confirmation of the exact
owned ciphertext PUT after its successful storage reply and before the primary
can publish a locator. A confirmed allocation can outlive a primary rollback.
When the upload reply or journal confirmation is unavailable, the primary
publishes no locator. The journal retains the original allocation for reconciliation.
The private SQLite allocation journal uses version 5. Version 4 sidecars require
a fresh development installation. An old bound row carries no PUT confirmation.

For a fresh installation, set `allocation_issuer_path` to an owner-only
directory's unused SQLite file to opt in to non-reusing S3 allocation addresses.
Put the directory outside the primary, journal, key provider and object
backup and restore domains. Preserve the original live issuer state on restart.
Provisioning binds its identity to the primary, journal, endpoint, bucket and
namespace and gives the installation a dedicated allocation prefix. Reopen
with the original issuer path. The issuer durably increments its address
counter before reserving an object and consumes the marker and ciphertext
send grants before their respective transport dispatches. After a newer address
is issued, unused grants for the earlier address expire. A consumed grant
stays consumed across restart, including when the provider reply is lost.
An exhausted counter rejects issuance. The issuer stores no session owner data.

Use a direct `S3ProcessTransport` with one SDK attempt, dedicated publisher
credentials and an endpoint that excludes intermediary retries. Keep the
credentials and transport private to the trusted publisher. For a dedicated
single-node unversioned RustFS bucket, also pass `allocation_policy_transport` using a
separate `S3ProcessTransport` on the same endpoint. Give that authority
exclusive access to bucket policy updates and access to bucket policy reads,
versioning reads, and exact object reads and deletes. Use a fresh dedicated
bucket with no existing policy.
Ordinary publisher credentials need only object PUT/read and bucket inspection
for the dedicated target. Keep all publication inside the issuer and keep
versioning disabled.

The issuer replaces one bucket policy rule. It denies object PUTs across the
bucket while closed and excludes one exact issued address from that denial
while open. It persists the pending policy update before the single request,
and persists the resulting state after an HTTP 204 response. A confirmed
ciphertext write closes the grant before the SQLite transaction can publish
its locator. Reopening a settled issuer checks the live policy against the
recorded state. The bucket policy API supplies no conditional revision for
updates. If an update has no reliable acknowledgment, issuance stays fenced
across restart. A read of the expected rule cannot settle an earlier request.

For this policy profile the issuer records a digest of the exact owner before
binding the allocation in the journal and before authorizing its ciphertext
PUT. Under the primary deletion fence, the runtime compares the independent
receipt scope with the scoped journal, including allocations from primary
rollbacks, and checks that every primary locator is accounted for. It also
checks that each scoped PUT was confirmed and its address was retired under
the acknowledged policy state. Initialize the policy profile with a fresh
issuer file so its inventory covers the entire publication history.

The profile enrolls one current POSIX-local primary under a process-lifetime
exclusive lock on the independent issuer. The issuer binds the exact primary
file and its full SQLite image digest. Each changing write prepares a digest
before SQL commit, records possible commit dispatch, then runs the final lease
and deadline checks immediately before issuing COMMIT. An acknowledged COMMIT
settles the prepared digest. An acknowledged ROLLBACK can discard that digest
after checking the original image. Reopening at the original image also clears
a preparation that never reached the dispatch record. After possible dispatch,
reopening requires the exact prepared image. Host backup and maintenance
processes must keep the issuer outside candidate restores and avoid writing
directly to the enrolled primary.

The full-image checkpoint is an isolated experimental implementation. A
changing transaction serializes and hashes its staged image. It can reuse the
last verified image digest when the connection's SQLite data version and change
count are unchanged, and reuse the staged digest after a confirmed commit.
The checkpoint verifies the serialized page size, page count, matching header
change counters and SQLite writer version. It normalizes the two counter fields
and writer version, which SQLite can update during a WAL commit. On reopen, the
issuer upgrades an earlier raw-image checkpoint only when the exact image
matches the digest authorized by its recorded commit state.
An intervening write on another connection triggers another full-image check.
The cost grows with the SQLite image and warrants separate evaluation at the
intended workload.

Rotating an acknowledged grant prevents fresh authorization at its former
address. An already dispatched, unconfirmed PUT still needs storage-commit
evidence. A lost ciphertext acknowledgment retains its exact journal allocation
even after a later grant closes the older address. If the journal durably
confirmed the PUT before the issuer could close the grant, the publisher
consumes that exact owner's confirmation before reissuing an address or
verifying retirement. Under a verified signed
deletion fence, the runtime checks the complete inventory and its retired
addresses, then verifies exact key retirement and physical object absence.
The original pending operation can retry a missing DELETE acknowledgment by
checking the retired address. It commits primary content and key removal,
releases the settled journal claims and key intent, then releases the issuer
owner evidence before completing forget or purge. Hash-only deletion and
unconfirmed storage outcomes remain pending. See the
[issuer integration cases](../tests/session/test_sqlite_s3_deletion.py) and
[RustFS policy integration cases](../tests/session/test_sqlite_s3_allocation_policy.py).

Managed local workers can drive root sessions. After a process exits, a
replacement host worker can open the same current installation with the
original key authority, supply a compatible trusted runtime, and resume a root
through `session.kernel.drive` after the lease expires. It reuses a committed
model receipt from the bucket to complete the original turn. See the
[process handoff test](../tests/session/test_sqlite_s3_worker_handoff.py).

The enrolled current primary with a signed ledger admits delegated children
inside the parent's lease-fenced transaction. The child receives its own
exact key. Its allocation intent binds the direct parent and the record ID of
the original signed operation plan. An aborted transaction rolls back the
parent dispatch, child sessions and host SQL writes together. Unsettled exact
keys and object allocations remain in the independent journal for reconciliation,
including when a ciphertext PUT reply is lost. An unenrolled SQLite/S3 host
rejects child admission before reserving a child key or uploading its content.
Existing inline sessions still read their SQL ciphertext.

`collect_unbound_s3_reservations(limit=..., after=...)` visits one page of
root creations and child admissions with acknowledged SQLite rollback on the
enrolled current primary. It also visits ordinary root creations interrupted
before S3 address issuance when the issuer retained exact key evidence before
provider dispatch. The first issuance consumes this evidence in the same
issuer transaction as the address increment. After reopening the original
primary, cleanup requires the original journal and provider owner, an expired
key pin, and absence of SQL session or key references. Child admission requires
an outer transaction rollback. A root creation can also qualify when its own
savepoint rolls back and the outer transaction commits unrelated writes. The
issuer matches each exact key and its allocation addresses to the original
journal file. After a root issues an address, its rollback witness requires at
least one bound allocation and independent PUT confirmation for its complete
scope. Child attempts can qualify before they issue an object.
Cleanup checks current SQL ownership, expired pins and independent PUT
retirement, then retires the key, verifies physical absence and releases the
allocation records. Retry after interruption and follow the returned cursor
until it is `None`. Start each later sweep at the first page so pending
reservations can be revisited.

The issuer creates its private evidence tables as they are first needed.
Preserve those tables on restart. Older issuers open with their original
schema, and older binaries reject an issuer file once it has the new pre-PUT
evidence table. Older reservations, anonymous markers and unconfirmed PUTs
remain pending for reconciliation. An unenrolled store raises
`ContentCleanupUnavailable` because it lacks the independent authority. A
historical journal can show an expired unbound reservation while the current journal has
bound it and a PUT using the original marker's ETag is still in flight. The
published marker and its exact ETag can therefore match even for an allocation
with a current owner. Cleanup needs current ownership evidence outside the
restore set, a fence against binding through the delete, and a provider that
enforces DELETE with the verified reservation's exact ETag at storage commit.
An acknowledged DELETE leaves the journal identity pending while a delayed
PUT could still commit.

On the enrolled current primary, `collect_s3_orphan(tenant_id, allocation_id)`
processes one registered upload for a live root. The pin must have expired,
both the journal and issuer must confirm the PUT, and the current primary
must have no content owner for the address. The issuer verifies that the write
grant has retired and confirms physical absence in the unversioned bucket.
Retry the same allocation after an interrupted deletion. The journal and
issuer retain the terminal receipts for the root's eventual signed erasure.

Standalone retained content reads check the owner in a short SQLite snapshot,
release it before fetching ciphertext, and recheck the deletion and key state
before returning plaintext. Object reads by the transaction's content writer
share its persistence deadline with writes. Root input admission uses the SQLite
transaction deadline. A worker's leased write uses the last confirmed lease's
safety deadline, including the reserve for final SQL validation and commit.

After an acknowledged local key allocation, a root creation whose savepoint
rolls back under its original SQLite writer lock can retire that exact key. A
later create can use a fresh key once the journal confirms the retired key
owns no objects. Unbound markers stay in the journal pending reconciliation.
Bound objects and their retired key intents remain pending until terminal
storage evidence is available. On the enrolled current primary, the
rollback reservation collector can resume that cleanup after reopening if
the issuer durably witnessed the exact root's rollback or retained the exact
root key's pre-PUT evidence. Attempts interrupted without that evidence and
allocations with unconfirmed PUTs require reconciliation.

An authorized forget or purge fences the session and retires its exact key.
Without the dedicated terminal policy profile, the tombstone and object inventory stay pending until terminal storage evidence
is available. The SQL fence blocks new ledger publication and the exact key
retirement prevents decryption. A PUT already dispatched to storage can still
complete after both steps. An acknowledged DELETE and a subsequent missing
object establish deletion at that point in time. Storage must also rule out
every earlier PUT still reaching or committing to that allocation key. SDK
deadlines, stopping its worker process, and an expired journal pin leave that
storage-side question open.

A completion path requires durable write retirement for the exact bucket,
namespace, and allocation ID, followed by confirmed deletion under the same
authority. That authority must control all authorized write routes to the key,
finish or reject in-flight writes, and prevent subsequent use of their write
authorization. A provider or a trusted write gateway must enforce this rule at
write commit. Its evidence must survive retry and identify the current primary
and journal binding before the SDK can release the allocation owner. Any
write-retirement metadata retained after purge is part of the storage disposition
contract. The current S3 transport exposes bounded requests and deletion
acknowledgments. The
[SQLite S3 deletion integration tests](../tests/session/test_sqlite_s3_deletion.py)
exercise pending forget and purge against RustFS under delayed PUT and lost
DELETE acknowledgment.

The S3 adapter can conditionally replace an exact owned cleanup claim with a
constant containing no content or identity. It uses the observed current ETag,
or `If-None-Match: *` for an absent key, then reads back the exact value under a
different validator from the original reservation. The read can resolve a
conflict or a lost PUT reply. The provider must enforce the conditions atomically
at commit and keep the target unversioned throughout. RustFS 1.0.4 satisfies the
tested single-object conditions in the
[conditional-write integration cases](../tests/session/test_sqlite_s3_deletion.py).

Anonymous collection currently fails closed before any storage request.
A historical journal can misclassify a bound allocation as anonymous or omit
an allocation entirely, including a bound PUT after SQL rollback. Forget
completion needs current scoped inventory established outside the restore set
and an enforced write policy that preserves the constant through cleanup,
in-flight legacy deletes, alternate write routes and restore. The development
binding checks a copyable installation ID and uses a general S3 transport.
RustFS 1.0.4 rejects bucket policies with either `s3:if-match` or
`s3:if-none-match` condition keys. The deletion workflow keeps its pending
tombstone and allocation claims. Purge requires removal of the allocation
object and independent enforcement of write retirement after removal.

RustFS 1.0.4 accepts a bucket policy that denies `s3:PutObject` when
`s3:ExistingObjectTag/vv-retired` is `true`. A conditional PUT can install the
replacement value together with this tag. The tested policy also denies
`s3:DeleteObject`, `s3:PutObjectTagging`, and `s3:DeleteObjectTagging` in the
allocation namespace. Subsequent requests to overwrite the replacement,
remove its tag, or delete it receive HTTP 403. A neighboring session can
still allocate ciphertext. A supported completion path needs a documented
commit-time guarantee covering requests already authorized before replacement
and a deployment authority that preserves the policy and live inventory
across restarts. That policy retains the replacement object, so physical
purge needs provider-enforced retirement state independent of the object.
[Integration case](../tests/session/test_sqlite_s3_deletion.py)

Restored primaries and their independently held journal and provider state
require separate currentness evidence before activation. The development
constructor supports local validation with a current primary.

### PostgreSQL S3 development configuration

Before installing tenant RLS, use a quiesced, empty S1 schema and its owner
connection to call `provision_s3_content(...)`. After installing the primary
schema, read its installation ID from `sk_settings.database_id`. Provision the
journal in a separate database using that ID and the bucket namespace. The
private PostgreSQL journal uses revision 8. Provision a fresh development
journal for this layout. Give each role a separate login. The anonymous role
handles reservations. The binder, scope and key-intent roles are each bound to
the tenant. The binder records exact, one-shot ciphertext PUT acknowledgments.
Construct `PostgresObjectJournal` with these four connections and pass it as the
`journal` argument. The [PostgreSQL and S3 integration fixture](../tests/session/test_postgres_s3_content.py)
shows the provisioning order and role bindings. Pass the returned activation to
`PostgresStore.s3_tenant_standalone(...)` after installing the matching tenant
login. Keep the original owner connection and key provider open during this
isolated development run. New tenant connections use the same provider object.
Each activation check verifies the provider and the provisioning backend's
session advisory lock. Publication checks them again after staging and before
commit. The binding also checks the primary database and schema, server start
time, tenant, journal, endpoint and bucket. Recovery or restart requires an
independent activation authority. See the
[restore authority proposal](design/postgres-object-restore-authority.md).

The base configuration supports signed level-one root creation and immediate
root user input. Ciphertext publication uses a tenant advisory lock and the
owning SQL transaction's persistence deadline. It requires a durable journal
acknowledgment before publishing a locator. If the journal commit reply is
lost after an acknowledged S3 write, the same invocation can verify its exact
confirmed binding while the original deadline, pin and write fence remain live.
The journal checks the deadline before opening a confirmation or readback
connection and before issuing its query. A synchronous PostgreSQL call already
in progress can return after the cutoff. Retained reads
use store-owned SQL snapshots to check the owner and key lifecycle, with no SQL
transaction held during the ciphertext fetch. The final read snapshot also
rechecks activation. Generic host transactions cannot publish object content.

If root creation fails after allocating an exact key, PostgreSQL retains the
key intent even after a confirmed SQL rollback. A retry with the same root ID
raises `KeyUnavailable` while that intent remains. The publication logins
cannot retire the key or release the intent. Recovery requires a separate
cleanup authority, evidence from the current primary that the key has no SQL
owner, and terminal storage evidence for any bound ciphertext.

With the private restore-generation activation and a dedicated tenant cleanup
login supplied as `PostgresObjectJournal(..., _cleanup=...)`, signed forget and
purge can retire the exact key of a fenced standalone root on the live primary.
The restore register holds the operation through provider and journal
confirmation and the synchronous SQL commit. Under that live generation, an
authorized retry of the same operation, session and actor can finish fencing
after a rollback. The same reservation remains pending after the fence COMMIT
through verification of its signed tombstone and the transition to exact-key
retirement. Under the primary fence it checks the journal's owner and verifies a durable PUT
acknowledgment for every primary ciphertext locator. A bound allocation with
an uncertain PUT stays in the journal. The tombstone, ciphertext and
allocation ownership remain pending until terminal storage evidence becomes
available.

For a fresh dedicated single-node unversioned RustFS bucket, the private
`_allocation_policy=(issuer_path, policy_transport)` opt-in adds that storage
evidence. Use a path in a separate owner-only directory outside all candidate
restore sets, a separate policy transport on the same direct endpoint, and
the existing live generation and tenant cleanup login. The publisher has
only the documented object publication and read access. The deployment must
route every write through the one-shot publisher, exclude intermediary
retries, and reserve policy administration and physical deletion for
the independent policy transport. Keep the bucket unversioned and its
storage and issuer files outside rollback and replication workflows for
the duration of this activation.

The fully registered profile supports native child admission, execution and
delivery through the SDK's `SessionDriver`. The live generation, policy-managed
issuer, tenant cleanup journal and signed subtree retirement authority are
required. Install an explicit level-two SQL write ceiling and configure
`SessionDriver(worker_level=2)` for the native child's frozen bootstrap.
The child result and consumer acknowledgement commit together, with the result
encrypted under the parent session's key.

The issuer records exact PUT acknowledgments and closes each grant before
the locator can commit. Signed forget or purge checks that independent owner
inventory and the settled bucket policy, retires the exact key, and verifies
physical absence for each retired address. Unconfirmed PUTs remain pending.
Each retry checks the complete root inventory against both authorities within
the existing query and transaction deadlines. A partial inventory cannot
authorize terminal completion.
The bounded object pass skips an address once the issuer and journal both
confirm erasure, and obtains fresh absence evidence for a one-sided result.
An incomplete pass leaves the tombstone pending. The independent
issuer retains the signed scope digest, retired key ID and provider receipt
to distinguish retries after an unknown PostgreSQL commit. The journal
releases its confirmed claims and key intent, and the issuer releases its
owner rows after the primary's synchronous commit. The tombstone is
`COMPLETE` only after the required physical absence evidence. Successive
requests use the same signed actor for this private profile.

On that active primary, `PostgresStore.collect_s3_orphan(tenant_id, allocation_id)`
processes one expired allocation for a live root. It verifies both PUT
acknowledgments, the closed write grant and the absence of a matching current
SQL content row under the tenant publication fence. Keep the exact allocation
ID until the call completes. An unconfirmed deletion or inventory release
keeps the generation pending for a retry of that allocation. Unknown publication
stays reserved under its original operation. The live root's key and other
allocations remain available.

## Model selection

A user can switch the model for the next cycle while a session runs. The host
pushes a `model_selection` input in its own transaction, with a stable input ID
for each user command, and wakes the session after commit. No lease is needed.
The runtime needs a `model_resolver` that turns the selection into a client.
Bill each call from its own model and backend, as described in
[billing](#billing).

[Session model selection](session-model-selection.md) owns the details:
payload, when a selection takes effect, the resolver contract and rejection.

## If you implement your own store

`PostgresStore` and `SQLiteStore` implement the `SessionStore` protocol in
`vv_agent/session/store.py`. A custom store must also implement these
scheduling methods with the same semantics.

`max_feature_level` reports the highest session feature level the store can
durably write. It must be a positive integer and must not change the store's
write ceiling. App Server uses it before creating an L2 bootstrap and rejects
model selection when the store cannot persist level 2.

`next_drive_delay_ms(session_id, *, lease=None) -> int | None` returns `None`
when nothing is scheduled, `0` when the session is due, or the remaining
milliseconds in database time. Provider queries pass their lease, and the store
rejects a lost fence.

`defer_idle_drive(lease, *, poll_ms) -> bool` moves an overdue schedule forward
and returns whether it changed anything.

- Hold the session write lock and read database time after taking it.
- Reject a stale or expired lease with `LeaseLost`.
- Leave a null or future schedule untouched, so a newer future schedule from a
  concurrent commit survives.
- Set the new time to now plus `poll_ms`, capped by the earliest future time in
  `ExecutionState.due_ms` and the earliest future inbox `available_ms`. The
  reducer keeps every operation due time in `due_ms`, so the store does not
  need its own copy of the operation scheduling rules. The folded state's
  `next_drive_ms` is the minimum of that list.

`is_runnable(session_id) -> bool` uses the same lease, due-time and inbox
predicate as `list_runnable`.

`defer_drive(lease, *, retry_after_ms) -> None` locks the session, checks that
the lease owner, epoch and expiry are still current, and advances
`drive_retry_at_ms`. It never changes `next_drive_ms`, input availability, the
log or turn state. The gate applies to every `acquire`, including after the
schedule is rebuilt.

`defer_projection(session_id, consumer, *, retry_after_ms) -> None` advances
only that consumer's `project_retry_at_ms` under its row lock, independently of
the drive gate and of other consumers.

Neither backoff method shortens a retry time that is already later. Both gates
expire by database time.

The SQL schedule changes only when execution changes. A commit that only adds
input or usage, and leaves the turn and the reducer's due times unchanged, keeps
the existing schedule. A commit that changes execution recomputes the schedule
from the log.

## Artifact read authorization

Use the public scope predicate when implementing a host read_file or search_files:

```python
from vv_agent import is_task_artifact_path

allowed = is_task_artifact_path(
    path,
    task_id=host_task_id,
    session_id=current_session_id,
    session_task_id=current_sdk_task_id,
)
```

All identities must come from the admitted runtime or trusted host records. The
model supplies only the path. session_task_id is the SDK turn/task identity,
which can differ from the backend's host task id. Omit it only when those ids are
the same. The predicate accepts one canonical artifact filename in the current
task or current session/task compaction scope. It grants neither account access
nor inherited access from another task, turn or session. Apply your account and
organization ACLs and storage availability checks as well. Do not use raw
workspace read methods as model-facing authorization boundaries.

The built-in read_file accepts start_char with a fixed 12,000-character page. Search columns use the
same zero-based Unicode units; line numbers start at one. Hosts with their own
reader should provide this same mapping, bounded streaming and a next position.
An interrupted or windowed search must say it is incomplete.

Task scopes use the encoding described in [Python mapping](parity-contract.md).
The host must ensure task/session ids do not differ only by case on its chosen
storage. This includes filesystem alias rules such as ignored trailing dots.
Built-in remote object storage is case-sensitive. A scope predicate does not
check a custom filesystem's alias behavior. See [upgrading](upgrading.md) for
old compaction references and frozen turns.
