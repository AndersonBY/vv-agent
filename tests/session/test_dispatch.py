"""Host-controlled at-least-once delivery against both durable SQL stores."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from itertools import pairwise
from threading import Event
from time import monotonic, monotonic_ns, sleep

import pytest

from vv_agent.events import RunStateChangedEvent
from vv_agent.model import ScriptedModelProvider
from vv_agent.run_handle import RunHandle, RunHandleState
from vv_agent.runner import Runner
from vv_agent.session.kernel import _Driver, drive, read_state
from vv_agent.session.records import InboxItem, SessionSpec
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.store import LeaseLost
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools.function import function_tool
from vv_agent.types import AgentStatus, LLMResponse, ToolCall

from .conftest import open_store
from .helpers import content_ref, fixture_content_reader, item, principal, push_fixture_input, read_fixture_state, record
from .test_children import parent_runtime
from .test_recovery_matrix import runtime
from .transport import PollingProvider, Transport, WorkerKilled

pytestmark = pytest.mark.persistent_store


class SessionTransport(Transport):
    pass


@pytest.fixture
def transport(store, database):
    with store.atomic():
        store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    return SessionTransport(store, database)


@pytest.fixture
def clock(store, monkeypatch):
    now = 1_000_000

    class FakeClock:
        def now_ms(self) -> int:
            return now

        def monotonic(self) -> float:
            return monotonic()

        def monotonic_ns(self) -> int:
            return monotonic_ns()

        def sleep(self, seconds: float) -> None:
            sleep(seconds)

    if isinstance(store, SQLiteStore):
        monkeypatch.setattr(type(store), "clock_sql", str(now))
        fake_clock = FakeClock()
        store.clock = fake_clock
        store.connection.create_function("session_now_ms", 0, fake_clock.now_ms)
    else:
        with store.atomic():
            store._rows("CREATE TABLE test_dispatch_clock (now_ms bigint NOT NULL)")
            store._rows("INSERT INTO test_dispatch_clock VALUES (%s)", (now,))
        # Worker connection factories capture the SQL expression when created.
        monkeypatch.setattr(type(store), "clock_sql", "(SELECT now_ms FROM test_dispatch_clock)")

    def advance(ms):
        nonlocal now
        now += ms
        if isinstance(store, SQLiteStore):
            monkeypatch.setattr(type(store), "clock_sql", str(now))
        else:
            with store.atomic():
                store._rows("UPDATE test_dispatch_clock SET now_ms=%s", (now,))
        return now

    return advance


def records(store, sid="s", kind=None):
    return [r.record for r in read_state(store, sid)[1] if kind is None or r.record.kind == kind]


def prompt(input_id="initial", **kw):
    return replace(item(input_id, actor=principal("test")), payload={"content": "go"}, **kw)


def test_idle_and_completed_turn_quiesce(transport):
    transport.create(steps=[LLMResponse("done")])
    transport.queue.append("s")
    transport.deliver()
    assert transport.wakes == []
    assert transport.queue == []
    transport.push("s", prompt())
    transport.drain()
    assert transport.wakes == ["s"]  # Only the input writer wakes.
    assert len(records(transport.store, kind="turn_ended")) == 1
    assert not transport.runtimes["s"].llm.steps


def test_duplicate_reordered_and_delayed_delivery(transport):
    calls = []

    @function_tool
    def effect() -> str:
        calls.append("effect")
        return "ok"

    transport.create(steps=[LLMResponse("", [ToolCall("a", "effect", {})]), LLMResponse("done")], tools=[effect])
    transport.create("other", steps=[LLMResponse("other done")])
    transport.push("s", prompt())
    transport.push("other", prompt())
    transport.queue.extend(["s", "other", "s"])
    transport.deliver(1)  # Reorder; keep s delayed while the other session finishes.
    assert len(transport.runtimes["s"].llm.steps) == 2
    transport.drain()
    assert calls == ["effect"]
    assert len(records(transport.store, kind="op_started")) == 3
    assert len(records(transport.store, kind="turn_ended")) == 1
    ids = [r.record_id for r in records(transport.store)]
    assert len(ids) == len(set(ids))
    assert transport.wakes == ["s", "other"]


def test_concurrent_duplicate_cannot_dispatch_or_wake(transport):
    entered, finish = Event(), Event()
    calls = []

    def model(_request):
        calls.append("model")
        entered.set()
        assert finish.wait(10)
        return LLMResponse("done")

    transport.create(steps=[model])
    transport.push("s", prompt())
    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(transport.deliver)
        try:
            assert entered.wait(10)
            with open_store(transport.database) as duplicate:
                drive(duplicate, "s", runtime=transport.runtimes["s"])
            assert transport.wakes == ["s"]
            assert calls == ["model"]
        finally:
            finish.set()
        holder.result(timeout=10)
    assert transport.queue == []
    assert len(records(transport.store, kind="op_started")) == 1
    assert len(records(transport.store, kind="turn_ended")) == 1


@pytest.mark.parametrize("window", ["before_release", "after_release"])
def test_input_racing_holder_exit_is_seen_after_release(transport, monkeypatch, window):
    transport.create(steps=[LLMResponse("first"), LLMResponse("second")])
    transport.push("s", prompt())
    store = transport.store
    release = store.release
    check = store.is_runnable
    raced = False

    def push():
        transport.push("s", prompt("racing"))

    def exiting(lease):
        nonlocal raced
        if raced:
            return release(lease)
        raced = True
        if window == "before_release":
            push()
            transport.queue.pop()
            with open_store(transport.database) as duplicate:
                drive(duplicate, "s", runtime=transport.runtimes["s"])
            assert transport.wakes == ["s", "s"]
        released = release(lease)
        if window == "after_release":
            push()
            transport.queue.pop()  # The post-release check must independently see it.
        return released

    def fresh_check(sid):
        with pytest.raises(RuntimeError, match="transaction"):
            store._transaction_id()
        assert store._rows("SELECT lease_owner FROM sk_session WHERE session_id=%s", (sid,)) == [(None,)]
        return check(sid)

    monkeypatch.setattr(store, "release", exiting)
    monkeypatch.setattr(store, "is_runnable", fresh_check)
    transport.deliver()
    assert transport.wakes == ["s", "s", "s"]
    # The racing input may already be owned by the contender. If it is still
    # pending, the periodic scan must claim it without relying on the dropped wake.
    if len(records(store, kind="turn_ended")) < 2:
        transport.tick()
    assert len(records(store, kind="turn_ended")) == 2


@pytest.mark.parametrize("committed", [False, True])
def test_abandoned_worker_recovers_from_committed_log_after_ttl(transport, clock, monkeypatch, committed):
    calls = []

    def model(_request):
        calls.append("model")
        return LLMResponse("", [ToolCall("a", "effect", {})])

    @function_tool
    def effect() -> str:
        calls.append("tool")
        return "ok"

    transport.create(steps=[model, LLMResponse("done")], tools=[effect])
    transport.push("s", prompt())

    def kill(point, record):
        if (
            point == ("after_commit" if committed else "before_commit")
            and record
            and record.kind == "op_planned"
            and record.payload["op_kind"] == "tool"
        ):
            # Both windows have issued the provider call; only one has its durable receipt.
            raise WorkerKilled

    rt = transport.runtimes["s"]
    rt.hook = kill
    with monkeypatch.context() as patch:
        patch.setattr(transport.store, "release", lambda _lease: False)
        with pytest.raises(WorkerKilled):
            transport.deliver()
    assert transport.queue == []
    assert calls == ["model"]
    assert not transport.store.is_runnable("s")
    transport.tick()
    assert calls == ["model"]
    clock(rt.ttl_ms)  # Heartbeat has stopped; equality at expiry is runnable.
    rt.hook = lambda *_: None
    if not committed:
        rt.llm.steps.insert(0, model)
    transport.tick()
    assert calls == (["model", "tool"] if committed else ["model", "model", "tool"])
    unknowns = records(transport.store, kind="op_unknown")
    assert len(unknowns) == (0 if committed else 1)
    if unknowns:
        _, hydrated, _ = read_fixture_state(transport.store, "s")
        hydrated_unknown = next(row.record for row in hydrated if row.record.kind == "op_unknown")
        assert hydrated_unknown.payload["observation"]["code"] == "duplicate_model_request_and_cost"
    assert len(records(transport.store, kind="turn_ended")) == 1
    assert transport.queue == []


def test_dropped_wake_is_recovered_by_tick_alone(transport):
    transport.create(steps=[LLMResponse("done")])
    transport.push("s", prompt())
    transport.queue.clear()
    transport.tick(page_size=1)
    assert len(records(transport.store, kind="turn_ended")) == 1
    assert transport.queue == []
    while transport.tick(page_size=1):
        pass
    assert not transport.runtimes["s"].llm.steps


@pytest.mark.parametrize("wait_kind", ["approval", "user"])
def test_reply_wakes_only_waiting_session_and_releases_worker(transport, wait_kind):
    calls = []

    @function_tool(needs_approval=wait_kind == "approval")
    def effect() -> str:
        calls.append("tool")
        return "ok"

    first = ToolCall("a", "effect", {}) if wait_kind == "approval" else ToolCall("a", "ask_user", {"question": "Which?"})
    transport.create(steps=[LLMResponse("", [first]), LLMResponse("done")], tools=[effect])
    transport.push("s", prompt())
    transport.deliver()
    assert transport.queue == [] and calls == []
    state, hydrated, _ = read_fixture_state(transport.store, "s")
    park = next(r.record for r in hydrated if r.record.kind == "op_parked" and r.record.payload["handle"]["kind"] == wait_kind)
    handle = park.payload["handle"]
    turn_started = next(r.record for r in hydrated if r.record.record_id == state.turns[park.turn_id].start.record_id)
    generation = turn_started.payload["generation"]
    assert transport.store._rows("SELECT lease_owner FROM sk_session") == [(None,)]
    assert not transport.store.is_runnable("s")
    transport.create("other", steps=[LLMResponse("worker free")])
    transport.push("other", prompt())
    transport.deliver()
    before = list(transport.wakes)
    if wait_kind == "approval":
        answer = replace(
            item("reply", "approval_answer", actor=principal("test")),
            payload={
                "operation_id": park.operation_id,
                "attempt": park.attempt,
                "request_id": handle["request_id"],
                "request_digest": handle["request_digest"],
                "scope": handle["scope"],
                "decision": "approve",
            },
            target_turn_id=park.turn_id,
        )
    else:
        answer = replace(
            item("reply", actor=principal("test")),
            payload={"content": {"interaction_id": handle["interaction_id"], "text": "blue-answer"}},
            target_turn_id=park.turn_id,
            generation=generation,
        )
    transport.push("s", answer)
    assert transport.wakes == [*before, "s"] and transport.queue == ["s"]
    transport.drain()
    assert calls == (["tool"] if wait_kind == "approval" else [])
    assert len(records(transport.store, kind="turn_ended")) == 1


def test_child_terminal_projection_wakes_only_parent(transport):
    transport.create()
    rt = parent_runtime(transport.store, transport.database)
    rt.wake = transport.wake
    transport.runtimes["s"] = rt
    transport.push("s", prompt())
    transport.deliver()
    assert read_state(transport.store, "s")[0].phase == "parked"
    assert transport.queue == []
    assert transport.store._rows("SELECT lease_owner FROM sk_session WHERE session_id='s'") == [(None,)]
    transport.runtimes["child"] = runtime(
        transport.database,
        [LLMResponse("child done")],
        wake=transport.wake,
        content_reader=fixture_content_reader(transport.store, "child"),
    )
    transport.wake("child")
    transport.deliver()
    assert transport.queue == []
    before = list(transport.wakes)
    transport.tick()
    assert transport.wakes == [*before, "s"] and transport.queue == ["s"]
    transport.drain()
    assert len(records(transport.store, kind="turn_ended")) == 1
    assert transport.queue == []


def _parked_user_reply(store):
    state, hydrated, _ = read_fixture_state(store, "s")
    assert state.phase == "parked"
    (park,) = (
        row.record for row in hydrated if row.record.kind == "op_parked" and row.record.payload["handle"]["kind"] == "user"
    )
    return InboxItem(
        "reply",
        "user",
        {"content": {"interaction_id": park.payload["handle"]["interaction_id"], "text": "Yes"}},
        park.turn_id,
        state.turns[park.turn_id].start.payload["generation"],
    )


@pytest.mark.parametrize("deferred_kind", ["model-selection", "background-child"])
def test_parked_deferred_input_does_not_requeue_direct_delivery(transport, deferred_kind):
    store = transport.store
    steps = [LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue?"})]), LLMResponse("done")]
    transport.create(steps=steps)
    if deferred_kind == "background-child":
        launch = LLMResponse("", [ToolCall("child-call", "child_task", {})])
        parent = parent_runtime(store, transport.database, background=True, steps=[launch, *steps])
        parent.wake = transport.wake
        transport.runtimes["s"] = parent
    transport.push("s", prompt())
    transport.deliver()
    reply = _parked_user_reply(store)
    assert transport.queue == []

    if deferred_kind == "background-child":
        transport.runtimes["child"] = runtime(
            transport.database,
            [LLMResponse("child done")],
            wake=transport.wake,
            content_reader=fixture_content_reader(store, "child"),
        )
        transport.wake("child")
        transport.deliver()
        transport.project("child", "child_delivery")
    else:
        transport.push("s", InboxItem("selection", "model_selection", {"selection": {"model": "scripted", "route": {}}}))

    (pending,) = store.peek_inbox("s")
    assert transport.queue == ["s"]
    parked_head = store.read("s", limit=1).head_seq
    transport.deliver()
    assert transport.queue == [], "A direct delivery with only a deferred inbox input must not enqueue another drive."
    assert store.read("s", limit=1).head_seq == parked_head
    assert store.peek_inbox("s") == (pending,)

    transport.push("s", reply)
    transport.deliver()
    assert transport.queue == [] and not store.peek_inbox("s")
    state, _, _ = read_state(store, "s")
    assert state.turns[reply.target_turn_id].ended
    assert state.applied_inputs[pending.item.input_id].payload["disposition"] == "applied"


@pytest.mark.parametrize("arrival", ["commit", "mature"])
def test_direct_delivery_wakes_for_reply_ready_after_drive(transport, clock, arrival):
    store = transport.store
    transport.create(steps=[LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue?"})]), LLMResponse("done")])
    transport.push("s", prompt())
    transport.deliver()
    reply = _parked_user_reply(store)
    assert transport.queue == []

    delay_ms = 100
    if arrival == "mature":
        push_fixture_input(store, "s", replace(reply, available_ms=clock(0) + delay_ms))
    parent = transport.runtimes["s"]
    previous_hook = parent.hook

    def on_release(point, _record):
        if point == "after_drive":
            parent.hook = previous_hook
            if arrival == "commit":
                push_fixture_input(store, "s", reply)
            else:
                clock(delay_ms)

    parent.hook = on_release
    transport.push("s", InboxItem("selection", "model_selection", {"selection": {"model": "scripted", "route": {}}}))
    assert [entry.item.input_id for entry in store.peek_inbox("s")] == ["selection"]
    before = list(transport.wakes)
    transport.deliver()
    assert {entry.item.input_id for entry in store.peek_inbox("s")} == {"selection", "reply"}
    assert transport.wakes == [*before, "s"] and transport.queue == ["s"]

    transport.deliver()
    assert transport.queue == [] and not store.peek_inbox("s")
    state, _, _ = read_state(store, "s")
    assert state.turns[reply.target_turn_id].ended
    assert state.applied_inputs["reply"].payload["disposition"] == "applied"


def test_delayed_input_becomes_runnable_exactly_when_due(transport, clock):
    transport.create(steps=[LLMResponse("done")])
    transport.push("s", prompt(available_ms=1_000_100))
    transport.deliver()
    assert transport.queue == []
    assert not transport.store.is_runnable("s")
    clock(99)
    transport.tick()
    assert len(transport.runtimes["s"].llm.steps) == 1
    clock(1)
    assert transport.store.is_runnable("s")
    transport.tick()
    assert len(records(transport.store, kind="turn_ended")) == 1
    assert transport.wakes == ["s"]


def test_cancel_from_other_worker_is_observed_at_next_boundary(transport):
    entered, finish = Event(), Event()

    def model(_request):
        entered.set()
        assert finish.wait(10)
        return LLMResponse("discarded")

    transport.create(steps=[model])
    transport.push("s", prompt())
    with ThreadPoolExecutor(max_workers=1) as pool:
        holder = pool.submit(transport.deliver)
        try:
            assert entered.wait(10)
            push_fixture_input(
                transport.store,
                "s",
                item("cancel", "control", actor=principal("test"), action="cancel", target_turn_id="s/turn/initial"),
            )
            transport.wake("s")
            transport.queue.pop()
            with open_store(transport.database) as duplicate:
                drive(duplicate, "s", runtime=transport.runtimes["s"])
        finally:
            finish.set()
        holder.result(timeout=10)
    assert [r.payload["status"] for r in records(transport.store, kind="turn_ended")] == ["cancelled"]
    assert transport.queue == []
    assert not transport.store.peek_inbox("s")


def test_tick_projection_pages_and_consumer_cursors_are_monotonic(transport):
    for sid in ("a", "b", "c"):
        transport.create(sid, [LLMResponse("done")], consumers=("billing", "events"))
    transport.tick(page_size=1)
    first = list(transport.projections)
    assert [(sid, consumer) for sid, consumer, _, _ in first] == [
        (sid, consumer) for sid in ("a", "b", "c") for consumer in ("billing", "events")
    ]
    for sid in ("a", "b", "c"):
        transport.push(sid, prompt())
    transport.queue.clear()
    while transport.tick(page_size=1):
        pass
    for sid in ("a", "b", "c"):
        for consumer in ("billing", "events"):
            batches = [(start, end) for s, c, start, end in transport.projections if (s, c) == (sid, consumer)]
            assert batches[0] == (1, 1)
            assert all(start == previous_end + 1 and end >= start for (_, previous_end), (start, end) in pairwise(batches))
            assert batches[-1][1] == transport.store.read(sid).head_seq


def test_post_release_check_and_scan_share_drive_predicate(transport, clock):
    transport.create()
    store = transport.store

    def agree(expected):
        assert store.is_runnable("s") is expected
        assert any(w.kind == "drive" for w in store.list_runnable()) is expected

    agree(False)  # Consumer lag alone must not wake execution.
    transport.push("s", prompt(available_ms=1_000_100))
    agree(False)
    clock(100)
    agree(True)
    lease = store.acquire("s", owner="held", ttl_ms=100)
    assert lease is not None
    agree(False)
    clock(100)
    agree(True)
    with pytest.raises(LeaseLost):
        store.renew(lease, ttl_ms=100)
    with store.atomic():
        store._rows(
            "DELETE FROM sk_content_link WHERE tenant_id=%s AND session_id=%s AND input_id IS NOT NULL",
            (store.tenant_id, "s"),
        )
        store._rows("DELETE FROM sk_inbox WHERE tenant_id=%s AND session_id=%s", (store.tenant_id, "s"))
        store._rows(
            "UPDATE sk_session SET next_drive_ms=%s WHERE tenant_id=%s AND session_id=%s",
            (1_000_201, store.tenant_id, "s"),
        )
    agree(False)
    clock(1)
    agree(True)


@pytest.fixture
def provider_wait(transport):
    @function_tool
    def effect() -> str:
        return "unused synchronous handler"

    provider = PollingProvider(transport.database)
    provider.install()
    transport.create(steps=[LLMResponse("", [ToolCall("job", "effect", {})]), LLMResponse("done")], tools=[effect])
    transport.runtimes["s"].providers["effect"] = provider
    return provider


def scheduled(store):
    return store._one("SELECT next_drive_ms FROM sk_session WHERE session_id='s'")[0]


def test_accepted_provider_poll_cadence_and_zero_immediate_rewakes(transport, clock, provider_wait, record_property):
    period, duration = 1000, 10_250
    transport.runtimes["s"].poll_ms = period
    transport.push("s", prompt())
    transport.drain()
    initial = tuple(r.encode() for r in records(transport.store))
    polls = []
    for elapsed in range(25, duration + 1, 25):
        clock(25)
        if elapsed % period == 0:
            assert transport.store.is_runnable("s")
        transport.tick()
        assert transport.queue == []
        assert transport.wakes == ["s"]
        assert not transport.store.is_runnable("s")
        assert scheduled(transport.store) == 1_000_000 + (1 + elapsed // period) * period
        assert tuple(r.encode() for r in records(transport.store)) == initial
        if elapsed % period == 0:
            polls.append(
                {
                    "clock_ms": 1_000_000 + elapsed,
                    "due_after_query": scheduled(transport.store),
                    "wakes": 0,
                    "runnable": False,
                    "queue_length": len(transport.queue),
                }
            )
    assert provider_wait.queries == [1_000_000 + n * period for n in range(1, 1 + duration // period)]
    assert len(provider_wait.queries) == 10 <= 1 + duration // period == 11
    assert scheduled(transport.store) == 1_011_000
    record_property("poll_queries_ms", provider_wait.queries)
    record_property("poll_count_bound", "1 + floor(T/P) = 11; T=10250ms, P=1000ms")
    record_property("immediate_rewakes", 0)
    record_property("accepted_queries", polls)


@pytest.mark.capability("provider-polling")
def test_provider_deadline_caps_idle_deferral(transport, clock, provider_wait, monkeypatch):
    provider_wait.deadline = 1_001_250
    from vv_agent.kernel import _driver_outcomes

    parked = _driver_outcomes.parked_steps

    def with_deadline(self, plan, handle, *, after):
        value = yield from parked(self, plan, handle, after=after)
        return replace(value, payload=value.payload | {"deadline_ms": provider_wait.deadline})

    monkeypatch.setattr(_driver_outcomes, "parked_steps", with_deadline)
    transport.push("s", prompt())
    transport.drain()
    clock(1000)
    transport.tick()
    assert scheduled(transport.store) == provider_wait.deadline
    clock(249)
    transport.tick()
    assert provider_wait.queries == [1_001_000]
    clock(1)
    transport.tick()
    assert provider_wait.queries[-1] == provider_wait.deadline
    assert records(transport.store, kind="turn_ended")[0].payload["status"] == "completed"
    assert transport.queue == []


def test_input_during_deferred_provider_wait_is_immediate(transport, clock, provider_wait):
    transport.push("s", prompt())
    transport.drain()
    clock(1000)
    transport.tick()
    assert scheduled(transport.store) == 1_002_000
    clock(1)
    transport.push("s", item("cancel", "control", actor=principal("test"), action="cancel", target_turn_id="s/turn/initial"))
    assert transport.store.is_runnable("s")
    transport.drain()
    assert records(transport.store, kind="turn_ended")[0].payload["status"] == "cancelled"
    assert provider_wait.queries == [1_001_000]
    assert transport.queue == []


def test_first_provider_poll_obeys_poll_at_even_with_early_drives(transport, clock, provider_wait):
    transport.push("s", prompt())
    transport.drain()
    assert provider_wait.queries == []
    park = records(transport.store, kind="op_parked")[-1]
    assert scheduled(transport.store) == park.payload["poll_at_ms"] == 1_001_000
    clock(999)
    transport.wake("s")
    transport.drain()
    assert provider_wait.queries == []
    clock(1)
    transport.wake("s")
    transport.drain()
    assert provider_wait.queries == [park.payload["poll_at_ms"]]


@pytest.mark.capability("provider-polling")
@pytest.mark.parametrize("kind", ["user", "follow_up", "stale"])
def test_unrelated_input_preserves_provider_deferral(transport, clock, provider_wait, kind):
    transport.push("s", prompt())
    transport.drain()
    clock(1000)
    transport.tick()
    due = scheduled(transport.store)
    clock(1)
    incoming = (
        item("unrelated", "control", actor=principal("test"), action="cancel", target_turn_id="stale")
        if kind == "stale"
        else item("unrelated", kind, actor=principal("test"))
    )
    transport.push("s", incoming)
    transport.drain()
    assert read_state(transport.store, "s")[0].applied_inputs["unrelated"].payload["disposition"] == (
        "queued" if kind == "follow_up" else "rejected"
    )
    assert not transport.store.peek_inbox("s")
    assert provider_wait.queries == [1_001_000]
    assert scheduled(transport.store) == due == 1_002_000
    assert transport.queue == []
    clock(999)
    transport.tick()
    assert provider_wait.queries == [1_001_000, due]


@pytest.mark.capability("provider-polling")
def test_authenticated_provider_result_is_immediate_before_poll_due(transport, clock, provider_wait):
    transport.push("s", prompt())
    transport.drain()
    clock(1)
    transport.push("s", provider_wait.callback())
    transport.drain()
    assert provider_wait.queries == []
    assert records(transport.store, kind="turn_ended")[0].payload["status"] == "completed"


@pytest.mark.capability("provider-polling")
@pytest.mark.parametrize("surface", ["run_sync", "handle"])
@pytest.mark.parametrize("continuation", ["tick", "resume"])
def test_local_accepted_returns_parked_until_due_drive(
    transport, clock, provider_wait, monkeypatch, surface, continuation, record_property
):
    from vv_llm.chat_clients.utils import get_gpt_4o_encoding

    get_gpt_4o_encoding()
    rt = transport.runtimes["s"]
    rt.poll_ms = 60_000
    provider = ScriptedModelProvider(
        backend=rt.resolved.backend,
        default_model=rt.resolved.model_id,
        llm=rt.llm,
        context_length=rt.resolved.context_length,
        max_output_tokens=rt.resolved.max_output_tokens,
    )
    run_config = replace(rt.config, model=rt.resolved, model_provider=provider)
    kernel = SessionDriver(store=transport.store)
    monkeypatch.setattr("vv_agent.session.surfaces.SessionDriver", lambda: kernel)

    def bound_runtime(agent, config, task=None, *, store, session_id, **_kwargs):
        del agent, config, task
        return replace(
            rt,
            heartbeat_store=store.heartbeat_store,
            content_reader=fixture_content_reader(store, session_id),
        )

    monkeypatch.setattr(kernel, "runtime", bound_runtime)
    timeout = 5

    def run():
        if surface == "run_sync":
            return Runner.run_sync(rt.agent, "go", run_config=run_config)
        return Runner.start(rt.agent, "go", run_config=run_config).result(timeout=timeout)

    with ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        # Stop the driver before the executor joins a blocking Runner on failure.
        stack.callback(kernel.close)
        started = monotonic()
        result = pool.submit(run).result(timeout=timeout)
        elapsed = monotonic() - started
        assert elapsed < timeout < rt.poll_ms / 1000
        record_property("parked_return_wall_ms", elapsed * 1000)
        handle = kernel.handles[0]
        assert handle.done()
        assert handle.state() == RunHandleState("wait_user", True)
        assert result.status is result.raw_result.status is AgentStatus.WAIT_USER
        assert result.raw_result.wait_reason == result.final_output == "provider_pending"
        assert any(isinstance(event, RunStateChangedEvent) and event.state == "parked" for event in result.events)
        sid, tid = handle.session_id, handle.run_id
        state, _, _ = read_state(transport.store, sid)
        assert state.active_turn_id == tid and not state.turns[tid].ended
        parked = records(transport.store, sid, "op_parked")[0]
        assert parked.payload["poll_at_ms"] == 1_000_000 + rt.poll_ms
        assert provider_wait.queries == []

        with transport.store.atomic():
            transport.store._rows("UPDATE provider_jobs SET ready=true")
        clock(rt.poll_ms - 1)
        assert provider_wait.queries == []
        assert not records(transport.store, sid, "turn_ended")
        clock(1)
        assert transport.store.is_runnable(sid)
        # Arm another cursor only to wake the sole LocalWorker. The advance is
        # still driven by the worker/DriveCore, never by this client thread.
        kernel.start(sid, rt.agent, run_config, None)
        completed = (
            handle.result(timeout=timeout)
            if continuation == "tick"
            else pool.submit(Runner.resume, sid, tid).result(timeout=timeout)
        )
        assert completed.status is AgentStatus.COMPLETED
        assert provider_wait.queries == [parked.payload["poll_at_ms"]]
        assert completed.final_output == "done"
        assert completed.raw_result.session_id == sid and completed.raw_result.turn_id == tid
        assert len(records(transport.store, sid, "turn_ended")) == 1
        assert provider_wait.counts() == (1, 1)
        assert all(h.done() for h in kernel.handles)


@pytest.mark.parametrize("loss", ["expired", "replaced", "released"])
def test_schedule_read_is_fenced_and_uses_database_time(transport, clock, loss):
    transport.create()
    store = transport.store
    lease = store.acquire("s", owner="worker", ttl_ms=1000)
    with store.atomic():
        store._rows("UPDATE sk_session SET next_drive_ms=%s WHERE session_id='s'", (1_000_500,))
    assert store.next_drive_delay_ms("s", lease=lease) == 500
    clock(100)
    assert store.next_drive_delay_ms("s", lease=lease) == 400
    if loss == "released":
        store.release(lease)
    else:
        clock(1000)
        if loss == "replaced":
            assert store.acquire("s", owner="other", ttl_ms=1000)
    with pytest.raises(LeaseLost):
        store.next_drive_delay_ms("s", lease=lease)


def test_schedule_read_includes_drive_retry_backoff(transport, clock):
    transport.create()
    store = transport.store
    with store.atomic():
        store._rows(
            "UPDATE sk_session SET next_drive_ms=%s,drive_retry_at_ms=%s WHERE session_id='s'",
            (1_000_000, 1_000_500),
        )
    assert not store.is_runnable("s")
    assert store.next_drive_delay_ms("s") == 500
    clock(500)
    assert store.is_runnable("s")
    assert store.next_drive_delay_ms("s") == 0


@pytest.mark.parametrize("surface", ["one_turn", "run_handle"])
def test_queued_turn_has_no_poll_delay(transport, clock, surface):
    starts = []

    def first(_request):
        starts.append(transport.store._now())
        transport.push("s", replace(item("next", "follow_up"), payload={"content": "next"}))
        return LLMResponse("first")

    def second(_request):
        starts.append(transport.store._now())
        return LLMResponse("second")

    transport.create(steps=[first, second])
    transport.push("s", prompt())
    rt = transport.runtimes["s"]
    rt.poll_ms = 10_000
    rt.config = replace(
        rt.config,
        model_provider=ScriptedModelProvider(
            backend=rt.resolved.backend,
            default_model=rt.resolved.model_id,
            llm=rt.llm,
            context_length=rt.resolved.context_length,
            max_output_tokens=rt.resolved.max_output_tokens,
        ),
    )
    kernel = SessionDriver(store=transport.store)

    def run(input_id):
        if surface == "one_turn":
            drive(transport.store, "s", runtime=rt, _one_turn=True)
        else:
            handle = RunHandle(kernel, "s", f"s/turn/{input_id}", rt, None)
            handle.start()
            assert handle.result(timeout=10).final_output in {"first", "second"}

    try:
        run("initial")
        if surface == "run_handle":
            next_handle = RunHandle(kernel, "s", "s/turn/next", None, None)
            kernel.handles.append(next_handle)
            assert next_handle.result(timeout=10).final_output == "second"
        else:
            assert starts == [1_000_000]
            assert scheduled(transport.store) == 0
            assert transport.store.is_runnable("s")
            run("next")
        assert starts == [1_000_000, 1_000_000]
        assert len(records(transport.store, kind="turn_ended")) == 2
    finally:
        kernel.close()


@pytest.mark.parametrize("loss", ["expired", "replaced", "released"])
def test_stale_holder_cannot_defer(transport, clock, loss):
    transport.create()
    store = transport.store
    lease = store.acquire("s", owner="stale", ttl_ms=100)
    assert lease is not None
    with store.atomic():
        store._rows("UPDATE sk_session SET next_drive_ms=0 WHERE session_id='s'")
    if loss == "released":
        assert store.release(lease)
    else:
        clock(100)
        if loss == "replaced":
            assert store.acquire("s", owner="new", ttl_ms=100) is not None
    with pytest.raises(LeaseLost):
        store.defer_idle_drive(lease, poll_ms=1000)
    assert scheduled(store) == 0


def test_any_idle_drive_defers_a_stale_due_without_records(transport, clock, monkeypatch):
    transport.create()
    store = transport.store
    initial = tuple(r.encode() for r in records(store))
    with store.atomic():
        store._rows("UPDATE sk_session SET next_drive_ms=0 WHERE session_id='s'")
    monkeypatch.setattr(_Driver, "step", lambda self: False)
    transport.queue.append("s")
    transport.drain()
    assert scheduled(store) == 1_001_000
    assert not store.is_runnable("s")
    assert transport.wakes == []
    assert transport.queue == []
    assert tuple(r.encode() for r in records(store)) == initial


@pytest.mark.parametrize("due_source", ["deadline", "poll", "not_before", "retry", "inbox"])
def test_idle_deferral_preserves_earliest_future_due(transport, clock, due_source):
    store = transport.store
    with store.atomic() as tx:
        tx.create(
            SessionSpec("s", principal("test"), content_ref("workspace"), attributes=content_ref("attributes")),
            consumers=("host",),
        )
    future = 1_000_250
    if due_source == "inbox":
        push_fixture_input(store, "s", prompt(available_ms=future))
    lease = store.acquire("s", owner="holder", ttl_ms=1000)
    assert lease is not None
    values = [record("turn_started"), record("op_planned"), record("op_started"), record("op_parked", poll_at_ms=0)]
    if due_source == "deadline":
        values[-1] = record("op_parked", poll_at_ms=0, deadline_ms=future)
    elif due_source == "poll":
        values += [record("op_planned", oid="future"), record("op_started", oid="future")]
        values.append(record("op_parked", oid="future", poll_at_ms=future))
    elif due_source in {"not_before", "retry"}:
        values.append(record("op_planned", oid="future", not_before_ms=future if due_source == "not_before" else None))
        if due_source == "retry":
            values += [record("op_started", oid="future"), record("op_unknown", oid="future", retry_at_ms=future)]
    with store.atomic() as tx:
        tx.append("s", lease=lease, expected_seq=1, commit_id="waiting", records=tuple(values))
    assert scheduled(store) == 0
    state = store.read_state("s")[0]
    assert state.due_ms == ((0,) if due_source == "inbox" else (0, future))
    assert state.next_drive_ms == min(state.due_ms) == 0
    assert store.defer_idle_drive(lease, poll_ms=1000)
    assert scheduled(store) == future
    assert store.read_state("s")[0].due_ms == state.due_ms


def test_idle_deferral_does_not_overwrite_new_commit_schedule(transport, clock, monkeypatch):
    store = transport.store
    with store.atomic() as tx:
        tx.create(
            SessionSpec("s", principal("test"), content_ref("workspace"), attributes=content_ref("attributes")),
            consumers=("host",),
        )
    lease = store.acquire("s", owner="holder", ttl_ms=1000)
    assert lease is not None
    with store.atomic():
        store._rows("UPDATE sk_session SET next_drive_ms=0 WHERE session_id='s'")
    transaction_store = getattr(store, "_store", store)
    transaction = transaction_store._transaction

    @contextmanager
    def commit_before_transaction():
        with open_store(transport.database) as concurrent, concurrent.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="future",
                records=(record("turn_started"), record("op_planned", not_before_ms=1_000_250)),
            )
        with transaction():
            yield

    monkeypatch.setattr(transaction_store, "_transaction", commit_before_transaction)
    assert not store.defer_idle_drive(lease, poll_ms=1000)
    assert scheduled(store) == 1_000_250


@pytest.mark.parametrize("exit_reason", ["error", "lease_loss"])
def test_failed_drive_does_not_defer(transport, clock, monkeypatch, exit_reason):
    transport.create()
    store = transport.store
    with store.atomic():
        store._rows("UPDATE sk_session SET next_drive_ms=0 WHERE session_id='s'")

    def stop(self):
        if exit_reason == "error":
            raise RuntimeError("failed step")
        self.scope.lost = True
        return False

    monkeypatch.setattr(_Driver, "step", stop)
    with pytest.raises(RuntimeError if exit_reason == "error" else LeaseLost):
        drive(store, "s", runtime=transport.runtimes["s"])
    assert scheduled(store) == 0


def test_dispatch_form_recovers_dropped_and_duplicate_messages_without_queue_growth(transport):
    calls = []

    def model(_request):
        calls.append("model")
        return LLMResponse("done")

    transport.create(steps=[model])
    transport.push("s", prompt())
    transport.queue.clear()  # Lost wake.
    for _ in range(20):
        transport.tick(page_size=1, dispatch=True)
    assert transport.queue == ["s"]  # Host coalesces queued/unleased duplicates.
    assert calls == []
    transport.queue.clear()  # A lost/expired dispatch needs no new input.
    transport.tick(dispatch=True)
    transport.queue.append("s")  # At-least-once worker delivery still remains safe.
    transport.drain()
    transport.tick(dispatch=True)
    assert calls == ["model"]
    assert transport.queue == []
    assert len(records(transport.store, kind="turn_ended")) == 1


def test_dispatch_form_preparation_failure_backs_off_worker_and_scan(transport, clock):
    from vv_agent.session.runtime import RuntimeNotReady

    transport.create(steps=[LLMResponse("done")])
    transport.push("s", prompt())
    transport.queue.clear()
    transport.tick(dispatch=True)
    sid = transport.queue.pop()

    def not_ready(_sid):
        raise RuntimeNotReady(250)

    drive(transport.store, sid, runtime=not_ready)
    for _ in range(5):
        transport.tick(dispatch=True)
    assert transport.queue == []
    assert not records(transport.store, kind="turn_ended")
    clock(250)
    transport.tick(dispatch=True)
    transport.drain()
    assert len(records(transport.store, kind="turn_ended")) == 1
