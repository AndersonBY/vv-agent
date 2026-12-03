"""Bounded recovery scenarios using real drive(), provider receipts and child delivery."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from scripts.s1_fixture_values import create_fixture_session, push_fixture_input
from vv_agent.kernel._boundary_hydration import hydrate_session_records
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._child_store import ChildSession, child_delivery
from vv_agent.kernel._content import CHILD_RESULT, INPUT_ACTOR_ATTRIBUTES, ContentRef
from vv_agent.kernel._content_runtime import SessionContentWriter
from vv_agent.kernel._provider_outcomes import Accepted, Definitive, Unknown
from vv_agent.kernel._records import InboxItem, copy_json
from vv_agent.kernel._requirements import (
    SessionRequirements,
    capability_supports,
    definition_requirements,
)
from vv_agent.kernel._sql import LedgerIntegrityError
from vv_agent.kernel._store import Conflict, LeaseLost, WorkerSupports
from vv_agent.kernel._tool_values import ToolExecutionResult
from vv_agent.kernel._worker_observation import _UnmatchedWorkObserver

if TYPE_CHECKING:
    from .world import SimWorld

SCENARIOS = (
    "tools",
    "unknown_idempotent",
    "unknown_unsafe",
    "model_unknown",
    "precommit",
    "postcommit",
    "reply_loss",
    "accepted",
    "accepted_lost",
    "late_result",
    "children",
    "cancel",
    "factory_not_ready",
    "lease_takeover",
    "definition_mismatch",
    "model_result_precommit",
    "metered_tool",
    "approval_reply",
    "future_input",
    "cancel_descendants",
    "context_compacted",
    "worker_compatibility",
)

POSTGRES_FUTURE_DELAYS_MS = (1500, 2000)
POSTGRES_FUTURE_POLL_SECONDS = 0.025
POSTGRES_FUTURE_WAIT_LIMIT_SECONDS = 4.0


def require(condition, invariant, detail):
    if not condition:
        from .world import InvariantViolation

        raise InvariantViolation(invariant, detail)


class Provider:
    """A scripted external service with durable truth outside the sk_* ledger."""

    def __init__(self, world):
        self.world = world
        self.store = world.connection("provider")
        with self.store.atomic():
            if isinstance(world.database, str):
                # Fixture DDL can wait for PostgreSQL I/O outside the simulated worker schedule.
                self.store._rows("SET LOCAL statement_timeout = '1s'")
            self.store._rows("CREATE TABLE sim_effect (key text PRIMARY KEY, handle text, result text, usage text)")
        self.ready = False
        self.queries = []

    def submit(self, plan, *, context):
        w = self.world
        key = context.idempotency_key
        w.calls.append((plan.session_id, plan.operation_id, plan.attempt, "tool", key))
        effect = key or f"effect/{len(w.calls)}"
        handle = {
            "kind": "provider",
            "provider": plan.payload["provider_binding"],
            "job_id": effect,
            "operation_id": plan.operation_id,
            "attempt": plan.attempt,
            "request_digest": plan.payload["request_digest"],
            "evidence": f"receipt/{effect}",
            "query_ref": "sim_effect",
            "cancel_ref": None,
        }
        content = "effect done " * 500 if w.scenario == "context_compacted" else "effect done"
        result = ToolExecutionResult(tool_call_id=plan.payload["request"]["id"], content=content).to_dict()
        with self.store.atomic():
            self.store._rows(
                "INSERT INTO sim_effect VALUES (%s,%s,%s,%s) ON CONFLICT DO NOTHING",
                (effect, json.dumps(handle), json.dumps(result), json.dumps(TOOL_USAGE if w.scenario == "metered_tool" else {})),
            )
        if w.scenario in {"accepted", "accepted_lost", "metered_tool"}:
            return Accepted(handle)
        if w.scenario in {"unknown_idempotent", "unknown_unsafe", "late_result"}:
            return Unknown("external receipt lost")
        usage = json.loads(self.store._one("SELECT usage FROM sim_effect WHERE key=%s", (effect,))[0])
        return Definitive(result, (handle["evidence"],), usage=usage)

    def query(self, handle):
        self.queries.append(handle)
        retained, result, usage = self.store._one("SELECT handle,result,usage FROM sim_effect WHERE key=%s", (handle["job_id"],))
        if canonical_json_bytes(handle) != canonical_json_bytes(json.loads(retained)):
            return Unknown("query handle does not match external service")
        return Definitive(json.loads(result), (handle["evidence"],), usage=json.loads(usage)) if self.ready else Accepted(handle)

    def cancel(self, handle):
        return Unknown("no trusted stop receipt")

    def authenticate(self, item, plan):
        for handle, result, usage in self.store._rows("SELECT handle,result,usage FROM sim_effect"):
            h = json.loads(handle)
            if (
                item.target_turn_id != plan.turn_id
                or item.generation != 0
                or h["operation_id"] != plan.operation_id
                or h["attempt"] != plan.attempt
                or h["request_digest"] != plan.payload["request_digest"]
            ):
                continue
            if item.kind == "provider_evidence":
                return canonical_json_bytes(item.payload["handle"]) == canonical_json_bytes(h)
            expected = {k: h[k] for k in ("operation_id", "attempt", "request_digest")}
            expected.update(
                provider_binding=h["provider"], result=json.loads(result), usage=json.loads(usage), evidence=[h["evidence"]]
            )
            return canonical_json_bytes(item.payload) == canonical_json_bytes(expected)
        return False

    def callback(self, *, evidence=False):
        handle, result, usage = self.store._one("SELECT handle,result,usage FROM sim_effect ORDER BY key LIMIT 1")
        h = json.loads(handle)
        payload = {k: h[k] for k in ("operation_id", "attempt", "request_digest")}
        if evidence:
            kind, input_id = "provider_evidence", "evidence"
            payload["handle"] = h
        else:
            kind, input_id = "provider_result", "receipt"
            payload.update(
                provider_binding=h["provider"], result=json.loads(result), usage=json.loads(usage), evidence=[h["evidence"]]
            )
        return InboxItem(input_id, kind, payload, "s/turn/initial", 0)


TOOL_USAGE = {"prompt_tokens": 12000, "completion_tokens": 300, "prompt_tokens_details": {"cached_tokens": 0}}


def _hydrated_records_by_id(w, sid, rows):
    hydrated = hydrate_session_records(rows, w.hydration(sid))
    return {row.record.record_id: row.record for row in hydrated}


def scan_after_hint_loss(w, provider, children, *, ready_active=False):
    observer = w.connection("observer")
    if ready_active:
        state, rows, _ = w.read_state("s")
        require(state.active_turn_id is not None and observer.is_runnable("s"), "I4", "hint loss did not reach READY ACTIVE work")
        w.events.append({"lost_hints": len(w.queue), "ready_active_head": rows[-1].seq})
    w.scan(provider=provider, children=children, participant="worker-1", rounds=4)
    require(w.read_state("s")[0].active_turn_id is None, "I4", "fair SQL scan did not finish READY ACTIVE work")


def lease_takeover(w, provider):
    """Two queued workers contend; the winner yields at real driver hooks."""
    cut = w.choices.choose("lease/cut", ["planned", "before_send", "after_model"])
    owner = []
    raced = []
    prepared = []
    heartbeats = {}
    contenders = ("worker-0", "worker-1")

    def entry(participant):
        if not owner:
            owner.append(participant)
        try:
            result = w.drive(participant=participant, provider=provider)
        except LeaseLost:
            w.events.append({"stale_drive_rejected": participant})
            return
        if owner and owner[0] != participant and not raced:
            require(result is False, "I2", "competing worker acquired an unexpired lease")
            w.events.append({"contender_refused": participant})

    for participant in contenders:
        rt = w.runtime("s", participant, provider=provider)
        start = rt.lease_keeper.start

        def capture_start(heartbeat, participant=participant, start=start):
            heartbeats[participant] = heartbeat
            start(heartbeat)

        rt.lease_keeper.start = capture_start
        original_hook = rt.hook

        def hook(point, record, participant=participant, original_hook=original_hook):
            is_model = record is not None and record.payload.get("op_kind") == "model"
            if (
                point == "after_commit"
                and record is not None
                and record.kind == "op_planned"
                and is_model
                and owner == [participant]
                and not prepared
            ):
                prepared.append(True)
                heartbeat = heartbeats[participant]
                before = heartbeat.lease
                if w.summary()["backend"] == "sqlite":
                    w.advance(w.choices.choose("lease/renew-after-ms", [1, 17, 31]))
                # Reuse the keeper's renewal action at this real driver checkpoint.
                w.enqueue(f"renew/{participant}", lambda: w.keepers[participant].poll(heartbeat))
                # The renewal and any remaining initial participants run in seeded order.
                for _ in range(4):
                    if not w.step():
                        break
                current = w.connection("observer")._one(
                    "SELECT lease_epoch,lease_owner,lease_until_ms FROM sk_session WHERE session_id='s'"
                )
                require(
                    current == (before.epoch, before.owner, heartbeat.lease.expires_at_ms), "I2", "renewal changed lease identity"
                )
                require(heartbeat.lease is not before, "I2", "scheduled renewal never reached the real store")
                w.events.append({"renewed_owner": participant, "epoch": before.epoch, "until": current[2]})
            matches = (
                (cut == "planned" and point == "after_commit" and record.kind == "op_planned" and is_model)
                or (cut == "before_send" and point == "before_external_call" and is_model)
                or (cut == "after_model" and point == "after_external_call" and is_model)
            )
            if owner == [participant] and matches and not raced:
                raced.append(cut)
                heartbeat = heartbeats[participant]
                successor = next(p for p in contenders if p != participant)
                w.events.append({"takeover_cut": cut, "owner": participant})

                def expire_then_take_over():
                    w.expire()
                    w.enqueue("lease/takeover", lambda: w.drive(participant=successor, provider=provider))

                w.enqueue("lease/expire", expire_then_take_over)
                for _ in range(4):
                    if not w.step():
                        break
                try:
                    w.keepers[participant].poll(heartbeat)
                except LeaseLost:
                    w.events.append({"stale_renewal_rejected": participant})
                else:
                    require(False, "I2", "old owner renewed after takeover")
            original_hook(point, record)

        rt.hook = hook
        from .world import FaultyStore

        w.workers[participant] = FaultyStore(w.connection(participant), w, participant)
        w.runtimes[("s", participant)] = rt
        w.enqueue(f"worker/{participant}", lambda participant=participant: entry(participant))
    for _ in range(8):
        if not w.step():
            break
    require(bool(raced) and not w.tasks, "scheduler", "lease schedule did not reach/drain its cut")
    require(any("contender_refused" in e for e in w.events), "I2", "no real competing claim was attempted")
    rows = w.connection("observer").read("s").records
    require(len({r.writer_epoch for r in rows if r.writer_epoch}) >= 2, "I2", "takeover did not commit a new epoch")


def reject_forged_tool_receipts(w, provider):
    valid = provider.callback()
    forged_usage = replace(valid, input_id="usage-forged", payload=valid.payload | {"usage": {"prompt_tokens": True}})
    forged_result = replace(valid, input_id="result-forged", payload=valid.payload | {"result": {"content": "invented"}})
    for item in (forged_usage, forged_result):
        w.push("s", item)
    w.drive(provider=provider, participant="worker-1")
    state, rows, _ = w.read_state("s")
    for item in (forged_usage, forged_result):
        require(
            state.applied_inputs[item.input_id].payload["disposition"] == "rejected",
            "I10",
            "external SQL truth did not reject forged settlement",
        )
    require(
        not any(r.record.kind == "op_completed" and "/tool/" in (r.record.operation_id or "") for r in rows),
        "I10",
        "forged receipt settled parked tool",
    )
    w.push("s", valid)
    w.push("s", replace(valid, input_id="usage-identical"))
    provider.ready = True


def check_metered_tool(w, provider):
    state, rows, _ = w.read_state("s")
    completion = next(r.record for r in rows if r.record.kind == "op_completed" and "/tool/" in (r.record.operation_id or ""))
    logical_completion = _hydrated_records_by_id(w, "s", rows)[completion.record_id]
    measured = json.loads(provider.store._one("SELECT usage FROM sim_effect")[0])
    raw_usage = ContentRef.from_dict(completion._payload["usage"])
    require(raw_usage.content_id, "I5", "tool completion did not retain a raw usage ContentRef")
    require(
        canonical_json_bytes(logical_completion.payload["usage"]) == canonical_json_bytes(measured),
        "I5",
        "tool usage differs from external SQL receipt",
    )
    require(
        state.applied_inputs["usage-identical"].payload["disposition"] == "noop",
        "I5",
        "identical metered receipt was charged again",
    )
    before = completion.encode()
    # The service issues an authenticated conflicting report for the same attempt.
    # Only its real service row changes; committed accounting must stay immutable.
    with provider.store.atomic():
        provider.store._rows("UPDATE sim_effect SET usage=%s", (json.dumps(measured | {"prompt_tokens": 12001}),))
    conflict = replace(provider.callback(), input_id="usage-conflict")
    plan = state.operations[completion.operation_id].attempts[completion.attempt].execution_plan
    require(provider.authenticate(conflict, plan), "I5", "conflict case never reached authenticated receipt admission")
    w.push("s", conflict)
    w.drive(provider=provider, participant="worker-1")
    state, rows, _ = w.read_state("s")
    applied = state.applied_inputs[conflict.input_id].payload
    require(
        applied["disposition"] == "rejected" and applied["reason"] == "result conflict",
        "I5",
        "authenticated conflicting usage replaced the original receipt",
    )
    completed = [r.record for r in rows if r.record.kind == "op_completed" and r.record.operation_id == completion.operation_id]
    require(len(completed) == 1 and completed[0].encode() == before, "I5", "conflicting redelivery changed/billed the tool twice")
    w.covered.update({"I5", "I10"})


def approval_reply(w, provider):
    w.drive(provider=provider)
    w.check()
    require(not any(call[3] == "tool" for call in w.calls), "I1", "unapproved effect was dispatched")
    w.connection("observer")
    state, rows, _ = w.read_state("s")
    park = next(row.record for row in rows if row.record.kind == "op_parked")
    handle = _hydrated_records_by_id(w, "s", rows)[park.record_id].payload["handle"]
    require(handle["kind"] == "approval", "approval", "tool did not wait for host approval")
    valid = InboxItem(
        "approval-valid",
        "approval_answer",
        {
            "operation_id": park.operation_id,
            "attempt": park.attempt,
            "request_id": handle["request_id"],
            "request_digest": handle["request_digest"],
            "scope": handle["scope"],
            "decision": "approve",
        },
        park.turn_id,
        0,
    )
    invalid = {
        "approval-request": replace(valid, input_id="approval-request", payload=valid.payload | {"request_id": "unrelated"}),
        "approval-digest": replace(valid, input_id="approval-digest", payload=valid.payload | {"request_digest": "0" * 64}),
        "approval-scope": replace(valid, input_id="approval-scope", payload=valid.payload | {"scope": ["other"]}),
        "approval-turn": replace(valid, input_id="approval-turn", target_turn_id="s/turn/obsolete"),
        "approval-generation": replace(valid, input_id="approval-generation", generation=1),
    }
    before = tuple(w.calls)
    while invalid:
        item = invalid.pop(w.choices.choose("approval/invalid-reply", sorted(invalid)))
        w.push("s", item)
        w.drive(provider=provider, participant="worker-1")
        state, rows, _ = w.read_state("s")
        require(tuple(w.calls) == before, "I1", "bad or stale approval dispatched external work")
        require(
            state.applied_inputs[item.input_id].payload["disposition"] == "rejected"
            and not state.operations[park.operation_id].attempts[park.attempt].started,
            "approval",
            "bad or stale approval authorized the parked attempt",
        )
        w.check()
    for item in (valid, valid, replace(valid, input_id="approval-copy")):
        w.push("s", item)
    w.scan(provider=provider, participant="worker-1")
    # A new input identity with the same resolved request also cannot send again.
    w.push("s", replace(valid, input_id="approval-late-copy"))
    w.scan(provider=provider, participant="worker-1")
    state, rows, _ = w.read_state("s")
    require(
        state.applied_inputs[valid.input_id].payload["disposition"] == "applied", "approval", "valid approval was not applied"
    )
    raw_applied = next(
        row.record
        for row in rows
        if row.record.kind == "input_applied" and row.record._payload["input"]["input_id"] == valid.input_id
    )
    raw_scope = ContentRef.from_dict(raw_applied._payload["input"]["payload"]["scope"])
    require(raw_scope.content_id, "approval", "approval answer did not retain a raw scope ContentRef")
    for key in ("approval-copy", "approval-late-copy"):
        require(state.applied_inputs[key].payload["disposition"] == "noop", "approval", "resolved approval was applied again")
    starts = [row for row in rows if row.record.kind == "op_started" and row.record.operation_id == park.operation_id]
    require(len(starts) == 1 and sum(call[3] == "tool" for call in w.calls) == 1, "I1", "approval did not dispatch exactly once")
    require(provider.store._one("SELECT count(*) FROM sim_effect")[0] == 1, "I1", "approval repeated the external effect")
    require(state.active_turn_id is None, "I4", "approved work did not finish")
    w.queue.clear()


def future_input(w, provider):
    # Warm the real runtime before establishing a real PostgreSQL due-time window.
    w.drive(provider=provider)
    w.check()
    observer = w.connection("observer")
    from .world import SimClock

    simulated_clock = isinstance(w.clock, SimClock)
    delay_options = (2000, 3000) if simulated_clock else POSTGRES_FUTURE_DELAYS_MS
    delay = w.choices.choose("input/delay-ms", delay_options)
    due = observer._now() + delay
    item = InboxItem("future", "user", {"content": "run when available"}, available_ms=due)
    w.push("s", item)
    immutable = observer._one("SELECT body,available_ms FROM sk_inbox WHERE session_id='s' AND input_id='future'")
    before = tuple(w.calls)
    require(not observer.peek_inbox("s"), "I3", "future input appeared in the ready inbox")
    w.deliver(provider=provider, participant="worker-1")
    w.scan(provider=provider, participant="worker-1")
    now = observer._now()
    require(now < due, "scheduler", "early-input probe missed its real-clock window")
    require(observer.read_input("s", "future").consumed_seq is None, "I3", "future input was consumed early")
    require(tuple(w.calls) == before, "I1", "future input dispatched work early")
    w.events.append({"future_input_held": "future", "available_ms": due, "observed_ms": now})
    # SQLite advances injected time; PostgreSQL sleeps against unchanged SQL time.
    if simulated_clock:
        w.clock.sleep(max(0, due - observer._now()) / 1000)
    else:
        wait_started = w.clock.monotonic()
        deadline = wait_started + POSTGRES_FUTURE_WAIT_LIMIT_SECONDS
        while (remaining := due - observer._now()) > 0:
            require(w.clock.monotonic() < deadline, "scheduler", "database due-time wait exceeded its bounded budget")
            w.clock.sleep(min(remaining / 1000, POSTGRES_FUTURE_POLL_SECONDS))
        elapsed_ms = round((w.clock.monotonic() - wait_started) * 1000)
        budget_ms = round(POSTGRES_FUTURE_WAIT_LIMIT_SECONDS * 1000)
        require(elapsed_ms <= budget_ms, "scheduler", "database due-time wait exceeded its bounded budget")
        w.events.append(
            {
                "future_input_wait": {
                    "delay_ms": delay,
                    "elapsed_ms": elapsed_ms,
                    "budget_ms": budget_ms,
                }
            }
        )
    require(observer.is_runnable("s"), "I4", "due input did not make SQL work runnable")
    require(w.scan(provider=provider, participant="worker-1"), "I4", "SQL scanner did not recover the due input")
    state, rows, _ = w.read_state("s")
    applications = [
        row for row in rows if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == "future"
    ]
    require(
        len(applications) == 1 and applications[0].created_ms >= due,
        "I3",
        "due input was not consumed exactly once at/after due time",
    )
    require(
        observer._one("SELECT body,available_ms FROM sk_inbox WHERE session_id='s' AND input_id='future'") == immutable,
        "I3",
        "input availability or immutable body was rewritten",
    )
    require(state.active_turn_id is None and state.turns["s/turn/future"].ended, "I4", "due input did not finish")
    require(
        sum(call[3] == "tool" for call in w.calls) == 2 and provider.store._one("SELECT count(*) FROM sim_effect")[0] == 2,
        "I1",
        "due input did not produce exactly one additional effect",
    )
    w.events.append({"future_input_applied": "future", "available_ms": due, "created_ms": applications[0].created_ms})
    w.queue.clear()


def _audit_executor_stops(w):
    """Record the stop that ``SimWorld.drive`` would otherwise reduce to a participant name."""
    from .world import WorkerDeath

    actual_drive_runtime = w._drive_runtime

    def observed_drive_runtime(store, sid, *, runtime, factory):
        try:
            return actual_drive_runtime(store, sid, runtime=runtime, factory=factory)
        except (WorkerDeath, LeaseLost, TimeoutError) as exc:
            w.events.append(
                {
                    "executor_stop": {
                        "session_id": sid,
                        "participant": runtime.participant,
                        "exception_type": type(exc).__name__,
                    }
                }
            )
            raise

    w._drive_runtime = observed_drive_runtime


def _drive_until_parked(w, sid, *, participant, provider, children):
    """Reschedule only an executor stop while establishing the I7 precondition."""
    w.connection("observer")
    for drive_number in range(1, 5):
        event_start = len(w.events)
        w.drive(sid, participant=participant, provider=provider, children=children)
        w.check()
        state, rows, _ = w.read_state(sid)
        terminals = [row.record for row in rows if row.record.kind == "turn_ended"]
        require(not terminals, "I7", f"{sid} ended before root cancellation")
        parked_tools = [op for op in state.operations.values() if op.kind == "tool" and op.state == "parked"]
        if state.active_turn_id is not None and bool(state.waits) and parked_tools:
            return
        window = w.events[event_start:]
        stops = [
            event["executor_stop"]
            for event in window
            if event.get("executor_stop", {}).get("session_id") == sid and event["executor_stop"]["participant"] == participant
        ]
        observed = [
            (event.get("worker_stopped"), event.get("executor_stop"))
            for event in window
            if "worker_stopped" in event or "executor_stop" in event
        ]
        require(
            bool(stops) and any(event.get("worker_stopped") == participant for event in window),
            "I7",
            f"{sid} never became active: no matching executor stop for {sid}/{participant}; observed {observed}",
        )
        if drive_number == 4:
            break
        w.events.append(
            {
                "precondition_redrive": {
                    "session_id": sid,
                    "participant": participant,
                    "redrive": drive_number,
                    "exception_type": stops[0]["exception_type"],
                }
            }
        )
        w.advance(1000)
    require(False, "I7", f"{sid} never became active after one drive and three bounded redrives")


def cancel_descendants(w, provider):
    _audit_executor_stops(w)
    parent_children = {"effect": lambda _plan: ChildSession(w.child_spec("s", "child"), "child work")}
    child_children = {"effect": lambda _plan: ChildSession(w.child_spec("child", "grandchild"), "grandchild work")}
    _drive_until_parked(w, "s", participant="worker-0", provider=provider, children=parent_children)
    _drive_until_parked(w, "child", participant="child-worker", provider=provider, children=child_children)
    _drive_until_parked(w, "grandchild", participant="grandchild-worker", provider=provider, children={})
    observer = w.connection("observer")
    turns = {}
    for sid, parent in (("s", None), ("child", "s"), ("grandchild", "child")):
        state, rows, _ = w.read_state(sid)
        require(
            state.active_turn_id is not None and bool(state.waits) and bool(state.operations), "I7", f"{sid} never became active"
        )
        require(not any(row.record.kind == "turn_ended" for row in rows), "I7", f"{sid} ended before root cancellation")
        require(rows[0].record.payload["parent_session_id"] == parent, "I7", f"{sid} has the wrong parent")
        turns[sid] = state.active_turn_id
    require({call[0] for call in w.calls} == set(turns), "I7", "cancellation tree contains an unstarted descendant")
    before = tuple(w.calls)
    w.events.append({"active_cancellation_tree": turns})
    w.push("s", InboxItem("cancel-tree", "control", {"action": "cancel"}, turns["s"], 0))
    w.drive(provider=provider, children=parent_children)
    w.check()
    for sid, participant, children in (("child", "child-worker", child_children), ("grandchild", "grandchild-worker", {})):
        controls = [item.item for item in observer.peek_inbox(sid) if item.item.kind == "control"]
        require(
            any(
                item.payload == {"action": "cancel"} and item.target_turn_id == turns[sid] and item.generation == 0
                for item in controls
            ),
            "I7",
            f"cancellation did not propagate to {sid}",
        )
        w.drive(sid, participant=participant, children=children, provider=provider)
        w.check()
    # Deliver actual child terminal receipts even though their parents have ended.
    delivery = w.connection("delivery")
    for sid, parent, participant, children in (
        ("grandchild", "child", "child-worker", child_children),
        ("child", "s", "worker-0", parent_children),
    ):
        for _ in range(2):
            with delivery.atomic() as tx:
                child_delivery(delivery, tx, sid)
        w.drive(parent, participant=participant, children=children, provider=provider)
        w.check()
    for sid in turns:
        state, rows, _ = w.read_state(sid)
        terminals = [row.record for row in rows if row.record.kind == "turn_ended"]
        require(
            state.active_turn_id is None and len(terminals) == 1 and terminals[0].payload["status"] == "cancelled",
            "I7",
            f"{sid} survived or restarted after cancellation",
        )
    require(
        tuple(w.calls) == before and provider.store._one("SELECT count(*) FROM sim_effect")[0] == 0,
        "I7",
        "cancelled descendants dispatched external work",
    )
    w.covered.add("I7")
    w.queue.clear()


def _create_level_two_work(world, store, session_id, requirements):
    store.configure_reader(level=2)
    create_fixture_session(
        store,
        session_id,
        consumers=(),
        feature_level=2,
        bootstrap=requirements,
    )
    push_fixture_input(
        store,
        session_id,
        InboxItem(
            "start",
            "user",
            {"content": session_id},
            feature_level=2,
            requirements=requirements,
        ),
    )


def _observe_worker_claim(world, store, owner, session_id, *, expected):
    store.configure_reader(level=2)
    before = store.lease_status(session_id)
    decrypts = world.content_cipher.decrypts
    claimed = store.claim_runnable(owner=owner, ttl_ms=30_000, limit=1)
    matches = tuple(
        item
        for item in claimed
        if item.work.kind == "drive" and item.work.session_id == session_id and item.work.tenant_id == store.tenant_id
    )
    matched = len(matches) == 1 and matches[0].lease is not None
    after = store.lease_status(session_id)
    world.worker_claims.append(
        {
            "owner": owner,
            "tenant_id": store.tenant_id,
            "session_id": session_id,
            "matched": matched,
            "lease_epoch_before": before[1],
            "lease_epoch_after": after[1],
            "decrypts_before": decrypts,
            "decrypts_after": world.content_cipher.decrypts,
        }
    )
    require(world.content_cipher.decrypts == decrypts, "I11", f"claim {owner} read encrypted content")
    require(matched == expected, "I11", f"worker support mismatch for {owner}: expected match={expected}")
    if not expected:
        require(after[1] == before[1], "I11", f"incompatible worker {owner} advanced lease epoch")
        require(not claimed, "I11", f"incompatible worker {owner} received work")
    return matches[0] if matches else None


def _close_probe_connection(world, participant):
    """Release a one-shot probe connection after its SQL transaction is complete."""

    store = world.connections[participant]
    if isinstance(world.database, Path):
        idle = not store.connection.in_transaction
    else:
        from psycopg.pq import TransactionStatus

        idle = store.connection.info.transaction_status == TransactionStatus.IDLE
    require(idle, "I11", f"probe connection {participant} still owns a transaction")
    store.connection.close()
    world.connections.pop(participant)


def _observe_unmatched_work(world, store, session_id, profiles):
    samples = []
    warnings = []
    now = 0
    observer = _UnmatchedWorkObserver(
        lambda: (1, profiles),
        lambda count, age: samples.append((count, age)),
        interval_seconds=1,
        alert_after_seconds=2,
        monotonic=lambda: now,
        warn=lambda count, age: warnings.append((count, age)),
    )
    lease_status = store.lease_status(session_id)
    decrypts = world.content_cipher.decrypts
    for now in range(4):
        observer(store)
        require(warnings == ([(1, 2)] if now >= 2 else []), "I11", "unmatched warning did not fire once at threshold")
    require(samples == [(1, 0), (1, 1), (1, 2), (1, 3)], "I11", "host did not publish unmatched count and age")
    require(store.lease_status(session_id) == lease_status, "I11", "unmatched observation changed the lease")
    require(world.content_cipher.decrypts == decrypts, "I11", "unmatched observation decrypted content")
    world.events.append({"unmatched_work_observation": {"samples": samples, "warnings": warnings}})


def worker_compatibility(w):
    """Exercise worker support filtering through real SQL claims and core execution."""

    session_id = "worker-compatible"
    unmatched_id = "worker-unmatched"
    shared_id = "worker-shared"

    creator = w.connection("worker/creator")
    creator._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    runtime = w.runtime(session_id, "compatible")
    task = runtime.compile_task("go", f"{session_id}/turn/start")
    definition = runtime._definitions.definition(
        task,
        runtime.definition_bindings(task),
        runtime.registry,
    )
    declared_requirements = definition_requirements(definition, handler_version=runtime.handler_version)
    target_capability = "deployment:worker-target"
    requirements = SessionRequirements.normalized(
        level=declared_requirements.level,
        handler_version=declared_requirements.handler_version,
        capabilities=(*declared_requirements.capabilities, target_capability),
    )
    _create_level_two_work(w, creator, session_id, requirements)

    schema = copy_json(runtime.registry.get_schema("effect"))
    metadata = runtime.registry.tool_metadata("effect")
    declared = capability_supports(tools=((schema, metadata),), models=(runtime.model_binding,))
    require(
        set(declared).issubset(requirements.capabilities),
        "I11",
        "worker declaration surface disagrees with the compiled definition requirements",
    )

    wrong_schema = copy_json(schema)
    wrong_schema["function"]["description"] = "different worker declaration"
    wrong_metadata = (
        {"idempotency": "supported"} if metadata is None else {"idempotency": "supported", "result_retention": "preserve"}
    )
    wrong_model = copy_json(runtime.model_binding) | {"model": "scripted-other"}
    mismatched = (
        ("level-1", 1, (runtime.handler_version,), requirements.capabilities, "feature level"),
        ("handler-other", 2, ("handler/other",), requirements.capabilities, "handler version"),
        ("capability-missing", 2, (runtime.handler_version,), requirements.capabilities[:-1], "missing capability"),
        (
            "tool-schema-other",
            2,
            (runtime.handler_version,),
            capability_supports(
                tools=((wrong_schema, metadata),),
                models=(runtime.model_binding,),
                extra_capabilities=(target_capability,),
            ),
            "tool schema",
        ),
        (
            "tool-metadata-other",
            2,
            (runtime.handler_version,),
            capability_supports(
                tools=((schema, wrong_metadata),),
                models=(runtime.model_binding,),
                extra_capabilities=(target_capability,),
            ),
            "tool metadata",
        ),
        (
            "model-other",
            2,
            (runtime.handler_version,),
            capability_supports(
                tools=((schema, metadata),),
                models=(wrong_model,),
                extra_capabilities=(target_capability,),
            ),
            "model identity",
        ),
    )
    for name, level, handlers, capabilities, detail in mismatched:
        store = w.connection(f"worker/{name}")
        store.configure_worker(level=level, handler_versions=handlers, capabilities=capabilities)
        require(
            not store.worker_supports.accepts(
                level=requirements.level,
                handler_version=requirements.handler_version,
                capabilities=requirements.capabilities,
            ),
            "I11",
            f"{detail} worker unexpectedly declared the exact support set",
        )
        _observe_worker_claim(w, store, name, session_id, expected=False)
        _close_probe_connection(w, f"worker/{name}")

    extra_schema = copy_json(schema)
    extra_schema["function"]["name"] = "extra"
    extra_capabilities = capability_supports(
        tools=((extra_schema, None),),
        extra_capabilities=requirements.capabilities,
    )
    extra = w.connection("worker/extra-capability")
    extra.configure_worker(
        level=requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=extra_capabilities,
    )
    require(
        extra.worker_supports.accepts(
            level=requirements.level,
            handler_version=requirements.handler_version,
            capabilities=requirements.capabilities,
        ),
        "I11",
        "extra tool support made an otherwise capable worker incompatible",
    )
    extra_claim = _observe_worker_claim(w, extra, "extra-capability", session_id, expected=True)
    assert extra_claim is not None and extra_claim.lease is not None
    require(extra.release(extra_claim.lease), "I11", "extra-capability worker could not release its claim")
    _close_probe_connection(w, "worker/extra-capability")

    exact = w.connection("worker/exact")
    exact.configure_reader(level=2)
    exact.configure_worker(
        level=requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=requirements.capabilities,
    )
    exact_claim = _observe_worker_claim(w, exact, "compatible", session_id, expected=True)
    assert exact_claim is not None and exact_claim.lease is not None
    heartbeat = w.connection("compatible/heartbeat")
    heartbeat.configure_reader(level=2)
    heartbeat.configure_worker(
        level=requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=requirements.capabilities,
    )
    w.events.append(
        {
            "preclaimed_core_drive": session_id,
            "tenant_id": exact_claim.lease.tenant_id,
            "owner": exact_claim.lease.owner,
            "epoch": exact_claim.lease.epoch,
        }
    )
    runtime.drive(exact, session_id, lease=exact_claim.lease)
    state, rows, _ = w.read_state(session_id)
    terminals = [stored.record for stored in rows if stored.record.kind == "turn_ended"]
    require(state.active_turn_id is None, "I11", "compatible preclaimed worker did not finish its turn")
    require(
        len(terminals) == 1 and terminals[0].payload["status"] == "completed",
        "I11",
        "compatible worker has no completed terminal",
    )
    require(
        all(call[3] == "model" for call in w.calls), "I11", "worker compatibility path unexpectedly dispatched a side-effect tool"
    )

    unmatched_requirements = SessionRequirements.normalized(
        level=requirements.level,
        handler_version=requirements.handler_version,
        capabilities=(*requirements.capabilities, "deployment:worker-unmatched"),
    )
    _create_level_two_work(w, creator, unmatched_id, unmatched_requirements)
    for name, level, handlers, capabilities, _detail in mismatched:
        store = w.connection(f"worker/{name}")
        store.configure_worker(level=level, handler_versions=handlers, capabilities=capabilities)
        _observe_worker_claim(w, store, f"unmatched/{name}", unmatched_id, expected=False)
        _close_probe_connection(w, f"worker/{name}")
    extra = w.connection("worker/extra-capability")
    extra.configure_worker(
        level=requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=extra_capabilities,
    )
    _observe_worker_claim(w, extra, "unmatched/extra-capability", unmatched_id, expected=False)
    extra_profile = extra.worker_supports
    _close_probe_connection(w, "worker/extra-capability")
    _observe_worker_claim(w, exact, "unmatched/compatible", unmatched_id, expected=False)

    profiles = tuple(
        WorkerSupports(max_level=level, handler_versions=handlers, capabilities=capabilities)
        for _, level, handlers, capabilities, _ in mismatched
    )
    _observe_unmatched_work(w, creator, unmatched_id, (*profiles, extra_profile, exact.worker_supports))

    pending = creator.read_input(unmatched_id, "start")
    require(pending is not None and pending.consumed_seq is None, "I11", "unmatched input was consumed")
    unmatched_rows = creator.read(unmatched_id, limit=100).records
    require(
        not any(stored.record.kind in {"turn_started", "turn_ended"} for stored in unmatched_rows),
        "I11",
        "unmatched input produced a false turn or terminal",
    )
    require(
        unmatched_id in {work.session_id for work in creator.list_runnable()},
        "I11",
        "unmatched input no longer has host-visible runnable evidence",
    )
    route_capability = "deployment:worker-cross-tenant"
    cross_requirements = SessionRequirements.normalized(
        level=requirements.level,
        handler_version=requirements.handler_version,
        capabilities=(*declared_requirements.capabilities, route_capability),
    )
    tenants = ("tenant-a", "tenant-b")
    for tenant_id in tenants:
        _create_level_two_work(w, creator.for_tenant(tenant_id), shared_id, cross_requirements)

    root = w.connection("worker/root")
    root.configure_reader(level=2)
    root.configure_worker(
        level=cross_requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=cross_requirements.capabilities,
        all_tenants=True,
    )
    decrypts = w.content_cipher.decrypts
    first_page = root.claim_runnable(owner="root/page-1", ttl_ms=30_000, limit=1)
    require(
        len(first_page) == 1 and first_page[0].lease is not None and first_page[0].work.tenant_id == tenants[0],
        "I11",
        f"root claim did not return the first same-SID tenant: {first_page}",
    )
    first_lease = first_page[0].lease
    assert first_lease is not None
    first_store = creator.for_tenant(first_lease.tenant_id)
    require(first_store.release(first_lease), "I11", "first cross-tenant claim could not be released")

    second_page = root.claim_runnable(
        owner="root/page-2",
        ttl_ms=30_000,
        limit=1,
        after=first_page[0].work.cursor,
    )
    require(
        len(second_page) == 1 and second_page[0].lease is not None and second_page[0].work.tenant_id == tenants[1],
        "I11",
        f"root cursor did not page to the second same-SID tenant: {second_page}",
    )
    second_lease = second_page[0].lease
    assert second_lease is not None
    second_store = creator.for_tenant(second_lease.tenant_id)
    require(w.content_cipher.decrypts == decrypts, "I11", "cross-tenant claims read encrypted content")
    w.worker_claims.append(
        {
            "owner": "root",
            "tenant_ids": [first_lease.tenant_id, second_lease.tenant_id],
            "session_id": shared_id,
            "same_session_id": first_page[0].work.session_id == second_page[0].work.session_id == shared_id,
            "paged": True,
            "tenant_fenced": True,
        }
    )

    tenant_store = creator.for_tenant(tenants[0])
    tenant_store.configure_worker(
        level=cross_requirements.level,
        handler_versions=(runtime.handler_version,),
        capabilities=cross_requirements.capabilities,
    )
    tenant_store.configure_reader(level=2)
    try:
        tenant_store.claim_runnable(
            owner="tenant-a/page",
            ttl_ms=30_000,
            limit=1,
            after=second_page[0].work.cursor,
        )
    except ValueError as exc:
        require("another tenant" in str(exc), "I11", "tenant cursor failed for the wrong reason")
    else:
        require(False, "I11", "tenant-scoped claim accepted another tenant's cursor")
    tenant_claim = tenant_store.claim_runnable(owner="tenant-a/own", ttl_ms=30_000, limit=1)
    require(
        len(tenant_claim) == 1 and tenant_claim[0].lease is not None and tenant_claim[0].work.tenant_id == tenants[0],
        "I11",
        "tenant-scoped claim escaped its tenant",
    )
    assert tenant_claim[0].lease is not None
    require(tenant_store.release(tenant_claim[0].lease), "I11", "tenant-scoped claim could not be released")

    try:
        runtime.drive(tenant_store, shared_id, lease=second_lease)
    except ValueError as exc:
        require("requested session and tenant" in str(exc), "I11", "cross-tenant lease failed the wrong core fence")
    else:
        require(False, "I11", "core accepted a lease from another tenant")
    finally:
        require(second_store.release(second_lease), "I11", "second cross-tenant claim could not be released")

    mutator = w.connection("worker/cache-mutator").for_tenant(tenants[1])
    old_capabilities = mutator._one(
        "SELECT required_capabilities FROM sk_session WHERE tenant_id=%s AND session_id=%s",
        (tenants[1], shared_id),
    )[0]
    try:
        with mutator.atomic():
            mutator._rows(
                "UPDATE sk_session SET required_capabilities=%s WHERE tenant_id=%s AND session_id=%s",
                (b"[]", tenants[1], shared_id),
            )
        tamper_worker = w.connection("worker/cache-tamper").for_tenant(tenants[1])
        tamper_worker.configure_reader(level=2)
        tamper_worker.configure_worker(
            level=cross_requirements.level,
            handler_versions=(runtime.handler_version,),
            capabilities=cross_requirements.capabilities,
        )
        decrypts = w.content_cipher.decrypts
        try:
            tamper_worker.claim_runnable(owner="cache-tamper", ttl_ms=30_000, limit=1)
        except LedgerIntegrityError:
            cache_rejected = True
        else:
            cache_rejected = False
        require(cache_rejected, "I11", "claim accepted an understated routing cache")
        require(w.content_cipher.decrypts == decrypts, "I11", "cache verification read encrypted content")
    finally:
        with mutator.atomic():
            mutator._rows(
                "UPDATE sk_session SET required_capabilities=%s WHERE tenant_id=%s AND session_id=%s",
                (old_capabilities, tenants[1], shared_id),
            )
    w.worker_claims.append({"owner": "cache-tamper", "session_id": shared_id, "cache_rejected": True})

    w.check()
    w.check_accounting()
    w.covered.add("I11")
    return w.summary()


def run_scenario(world: SimWorld, scenario=None, *, memory_settings=None):
    w = world
    w.scenario = w.choices.choose("scenario", [scenario] if scenario else SCENARIOS)
    if w.scenario == "context_compacted":
        configured = {
            "compact_threshold": 1,
            "keep_recent_messages": 1,
            "model_context_window": 2048,
            "reserved_output_tokens": 8,
            "autocompact_buffer_tokens": 0,
            "microcompaction_policy": {
                "trigger_ratio": 0.95,
                "target_ratio": 0.90,
                "keep_recent_cycles": 3,
                "min_result_chars": 4_294_967_295,
            },
        }
        if memory_settings is not None:
            configured.update(memory_settings)
        w.memory_settings = configured
    w.install_write_observer()
    if w.scenario == "worker_compatibility":
        return worker_compatibility(w)
    w.create()
    w.push("s", InboxItem("initial", "user", {"content": "go"}))
    w.stale_writer_probe()
    provider = Provider(w)
    if w.scenario in {"approval_reply", "future_input", "cancel_descendants"}:
        {"approval_reply": approval_reply, "future_input": future_input, "cancel_descendants": cancel_descendants}[w.scenario](
            w, provider
        )
        w.check(quiescent=True)
        w.check_accounting()
        return w.summary()
    children = {}
    if w.scenario in {"children", "cancel"}:
        children = {"effect": lambda _plan: ChildSession(w.child_spec("s", "child"), "child work")}
    fault = (w.scenario, "op_completed", "tool") if w.scenario in {"precommit", "postcommit", "reply_loss"} else None
    if w.scenario == "tools":
        fault = ("postcommit", "op_planned", "model")
    elif w.scenario == "model_result_precommit":
        fault = ("precommit", "op_completed", "model")
    elif w.scenario == "definition_mismatch":
        fault = ("postcommit", "op_completed", "tool")
    if w.scenario == "accepted_lost":
        w.after_external = lambda worker: worker.die("accepted before ledger commit")
    # An independent host and scanner can run while a real driver is at a safe hook.
    w.enqueue(
        "host/duplicate",
        lambda: w.push("s", w.connection("host").read_input("s", "initial").item),
    )
    w.enqueue("transport/wake", lambda: w.queue.extend(["s", "s"]))
    if w.scenario == "factory_not_ready":
        w.drive(provider=provider, factory=w.not_ready)
        require(not w.calls, "factory", "RuntimeNotReady dispatched externally")
        w.advance()
    if w.scenario == "lease_takeover":
        lease_takeover(w, provider)
    else:
        w.enqueue("worker/first", lambda: w.deliver(provider=provider, children=children, fault=fault))
    for _ in range(8):
        if not w.step():
            break
    require(not w.tasks, "scheduler", "initial participant schedule did not drain")
    w.check()
    if w.scenario in {"tools", "precommit", "postcommit", "accepted_lost", "model_result_precommit", "definition_mismatch"}:
        w.expire()
    if w.scenario == "accepted_lost":
        w.push("s", provider.callback(evidence=True))
    if w.scenario in {"accepted", "accepted_lost"}:
        # Evidence and the result remain pending until the scanner alone recovers.
        provider.ready = True
        w.push("s", provider.callback())
    if w.scenario == "definition_mismatch":
        rt = w.runtime("s", "worker-1", provider=provider)
        schema = json.loads(json.dumps(rt.registry.get_schema("effect")))
        schema["function"]["parameters"]["properties"]["mode"] = {"type": "string"}
        schema["function"]["parameters"]["required"] = ["mode"]
        rt.registry.register_schema("effect", schema)
        rt.verify_frozen_definition = True
        if "worker-1" not in w.workers:
            from .world import FaultyStore

            w.workers["worker-1"] = FaultyStore(w.connection("worker-1"), w, "worker-1")
        w.runtimes[("s", "worker-1")] = rt
    if w.scenario == "metered_tool":
        reject_forged_tool_receipts(w, provider)
    if w.scenario == "late_result":
        before = sum(c[3] == "tool" for c in w.calls)
        w.drive(provider=provider, participant="worker-1")
        require(sum(c[3] == "tool" for c in w.calls) == before, "I10", "unsafe unknown retried on recovery")
        w.push("s", provider.callback())
        w.push("s", replace(provider.callback(), input_id="late-duplicate"))
    if children:
        if w.scenario == "cancel":
            w.push("s", InboxItem("cancel", "control", {"action": "cancel"}, "s/turn/initial"))
            w.drive(provider=provider, children=children)
        w.drive("child", participant="child-worker")
        child_state, rows, _ = w.read_state("child")
        terminal = next(r for r in rows if r.record.kind == "turn_ended")
        delivery = w.connection("delivery")
        for _ in range(2):
            with delivery.atomic() as tx:
                child_delivery(delivery, tx, "child")
        delivered = delivery.read_input("s", f"child/child/{terminal.record.record_id}")
        assert delivered is not None
        template = delivered.item
        for input_id, payload in (
            ("child-redelivery", template.payload),
            ("child-forged", template.payload | {"session_id": "s"}),
        ):
            item = replace(template, input_id=input_id, payload=payload, admission_proof=None)
            if input_id == "child-forged":
                try:
                    with delivery.atomic() as tx:
                        tx.push("s", item)
                except Conflict as error:
                    require("does not belong" in str(error), "I6", "forged child rejected for the wrong reason")
                else:
                    require(False, "I6", "forged child accepted at inbox boundary")
                continue
            with delivery.atomic() as tx:
                writer = SessionContentWriter.bind(tx, tenant_id=delivery.tenant_id, session_id="s")
                tx.push("s", item)
                assert item.actor is not None
                writer.link_input(input_id, ContentRef.from_dict(item.actor["attributes"]), INPUT_ACTOR_ATTRIBUTES)
                if item.payload["result"] is not None:
                    writer.link_input(input_id, ContentRef.from_dict(item.payload["result"]), CHILD_RESULT)
            w.queue.append("s")
        w.drive(provider=provider, children=children)
        parent = w.read_state("s")[0]
        require("child-forged" not in parent.applied_inputs, "I6", "forged child entered the parent inbox")
        require(parent.applied_inputs["child-redelivery"].payload["disposition"] == "noop", "I6", "child result applied twice")
        if w.scenario == "cancel":
            require(
                child_state.active_turn_id is None and terminal.record.payload["status"] == "cancelled",
                "I7",
                "descendant survived cancel",
            )
        w.covered.update({"I6", "I7"} if w.scenario == "cancel" else {"I6"})
    before_recovery = tuple(w.calls)
    scan_after_hint_loss(
        w,
        provider,
        children,
        ready_active=w.scenario in {"tools", "accepted_lost", "model_result_precommit", "definition_mismatch", "metered_tool"},
    )
    state, rows, _ = w.read_state("s")
    require(state.active_turn_id is None, "I4", "fair SQL scan did not finish this bounded scenario")
    if w.scenario == "definition_mismatch":
        terminal = next(r for r in rows if r.record.kind == "turn_ended")
        logical_terminal = _hydrated_records_by_id(w, "s", (terminal,))[terminal.record.record_id]
        require(
            logical_terminal.payload["status"] == "failed"
            and logical_terminal.payload["reason"] == "handler_schema_or_capability_mismatch",
            "definition",
            "changed runtime did not fail its frozen definition check",
        )
        require(tuple(w.calls) == before_recovery, "definition", "definition-mismatched worker sent external work")
    if w.scenario == "model_result_precommit":
        model = next(op for op in state.operations.values() if op.kind == "model")
        first = model.attempts[1]
        require(
            first.unknown is not None
            and first.result is None
            and first.unknown.payload["measurement_missing"]
            and first.unknown.payload["duplicate_cost_risk"],
            "I5",
            "rolled-back model receipt lost its missing measurement/risk",
        )
        require(
            set(model.attempts) == {1, 2} and model.attempts[2].result is not None,
            "I1",
            "lost model result did not use one legal new attempt",
        )
    if w.scenario == "metered_tool":
        check_metered_tool(w, provider)
    if w.scenario == "context_compacted":
        compactions = [r.record for r in rows if r.record.kind == "context_compacted"]
        require(len(compactions) == 1, "I8", "real low-threshold context did not compact exactly once")
        compacted = compactions[0]
        require(compacted.payload["mode"] == "summary", "I8", "compaction did not use the summary algorithm")
        summary = state.operations[compacted.payload["summary_operation_id"]]
        require(
            summary.kind == "model" and summary.attempts[summary.selected_attempt].plan.payload["purpose"] == "compaction",
            "I8",
            "compaction record does not bind the adopted summary receipt",
        )
        require(
            compacted.payload["source_digest"]
            and compacted.payload["prefix_ids"]
            and compacted.payload["tail_ids"]
            and compacted.payload["replacement"],
            "I8",
            "compaction audit identities are incomplete",
        )
        w.covered.add("I8")
    effects = provider.store._one("SELECT count(*) FROM sim_effect")[0]
    calls = sum(c[3] == "tool" for c in w.calls)
    if w.scenario == "unknown_idempotent":
        require(calls == 2 and effects == 1, "I1", "idempotent retry was not deduplicated by the external service")
    elif w.scenario == "model_unknown":
        require(len(w.calls) == 2 and effects == 0, "I1", "ambiguous model did not stop at retry bound")
    elif w.scenario == "context_compacted":
        tool_calls = [call for call in w.calls if call[3] == "tool"]
        require(
            calls == effects == 2 and len({call[1] for call in tool_calls}) == 2,
            "I1",
            "two-cycle compaction history was not dispatched exactly once per operation",
        )
    elif w.scenario == "lease_takeover":
        require(calls == effects, "I1", "unsafe takeover redispatched external work")
    elif w.scenario not in {"children", "cancel"}:
        require(calls == effects == 1, "I1", "completed or unsafe operation was redispatched")
    # Delayed duplicate broker deliveries really reach drive(), after completion.
    w.queue.extend(["s", "s"])
    before = tuple(w.calls)
    for _ in range(2):
        w.deliver(provider=provider, children=children, participant="worker-1")
    require(tuple(w.calls) == before, "I1", "delayed duplicate wakes repeated external work")
    w.queue.clear()
    w.check(quiescent=True)
    w.check_accounting()
    return w.summary()
