"""Child operations use real PostgreSQL logs, inboxes and consumer transactions."""

import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from threading import Event

import pytest
from support.interactions import target_of

from vv_agent.interaction import InteractionAnswer
from vv_agent.kernel._child_store import completion_input
from vv_agent.kernel._content import Classification, ContentLabels, ContentRef, SourceKind
from vv_agent.kernel._content_publication import link_declared_input_content
from vv_agent.kernel._sql import SQLSessionTx
from vv_agent.run_handle import RunHandle
from vv_agent.session import children, tool_result_read
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.interactions import InteractionError
from vv_agent.session.kernel import drive, read_state
from vv_agent.session.projection import SessionHydration, hydrate_records
from vv_agent.session.records import InboxItem
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools.function import function_tool
from vv_agent.types import LLMResponse, ToolCall

from .conftest import open_store
from .helpers import (
    content_ref,
    create_fixture_session,
    fixture_child_spec,
    fixture_content_reader,
    item,
    push_fixture_input,
    read_fixture_state,
    record,
    wrap_fixture_store,
)
from .test_recovery_matrix import runtime


@pytest.fixture
def store(store):
    return wrap_fixture_store(store)


@function_tool
def child_task() -> str:
    raise AssertionError("child must use the session kernel")


def start(store, sid="s"):
    create_fixture_session(store, sid, workspace=f"/tmp/{sid}")
    push_fixture_input(store, sid, InboxItem("initial", "user", {"content": "initial"}))


def fixture_runtime(store, database, sid, steps, tools=(), **kwargs):
    result = runtime(database, steps, tools, content_reader=fixture_content_reader(store, sid), **kwargs)
    return replace(result, heartbeat_store=lambda: open_fixture_store(database))


@contextmanager
def open_fixture_store(database):
    with open_store(database) as raw_store:
        yield wrap_fixture_store(raw_store)


def parent_runtime(store, database, *, sid="s", background=False, steps=None, hook=lambda *_: None):
    return fixture_runtime(
        store,
        database,
        sid,
        steps if steps is not None else [LLMResponse("", [ToolCall("child-call", "child_task", {})]), LLMResponse("parent done")],
        [child_task],
        children={
            "child_task": lambda plan: children.ChildSession(
                fixture_child_spec(store, plan.session_id, "child"), "do child", background=background
            )
        },
        hook=hook,
    )


def parked(store, database, **kwargs):
    start(store)
    rt = parent_runtime(store, database, **kwargs)
    drive(store, "s", runtime=rt)
    state, records, _ = read_state(store, "s")
    handle = next(r.record.payload["handle"] for r in records if r.record.kind == "op_parked")
    return rt, state, handle


def complete_child(store, database):
    drive(
        store,
        "child",
        runtime=fixture_runtime(store, database, "child", [LLMResponse("child done")]),
    )


def delivered(store):
    with store.atomic() as tx:
        return children.child_delivery(store, tx, "child")


def child_result(store):
    return next(i.item for i in store.peek_inbox("s") if i.item.kind == "child_result")


def push_published_input(store, session_id, value):
    with store.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=store.tenant_id, session_id=session_id)
        receipt = tx.push(session_id, value)
        link_declared_input_content(writer, value)
        return receipt


def test_blocking_child_success(store, database):
    rt, state, handle = parked(store, database)
    assert state.phase == "parked"
    assert handle["delivery_target"]["operation_id"] in state.operations
    assert not any(r.record.kind == "turn_ended" for r in read_state(store, "s")[1])
    complete_child(store, database)
    delivered(store)
    drive(store, "s", runtime=rt)
    state, records, _ = read_state(store, "s")
    assert state.active_turn_id is None
    applied = next(r for r in records if r.record.kind == "input_applied" and r.record.payload["input"]["kind"] == "child_result")
    result = next(
        r
        for r in records
        if r.record.kind == "op_completed" and r.record.operation_id == handle["delivery_target"]["operation_id"]
    )
    hydration = SessionHydration.from_store(store, tenant_id=store.tenant_id, session_id="s")
    hydrated_applied, hydrated_result = hydrate_records((applied, result), hydration)
    assert applied.commit_id == result.commit_id
    assert hydrated_applied.record.payload["input"]["payload"]["result"] == "child done"
    assert hydrated_result.record.payload["result"]["content"] == "child done"
    assert not rt.llm.steps


@pytest.mark.postgres
def test_stale_child_answer_and_delivery_lock_child_before_parent(store, database, monkeypatch):
    rt, _, handle = parked(store, database)
    child_id = handle["session_id"]
    wait_rt = fixture_runtime(
        store,
        database,
        child_id,
        [LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Child question"})])],
    )
    assert drive(store, child_id, runtime=wait_rt)

    owner = SessionDriver(store=store)
    target = target_of(next(wait["interaction"] for sid, _, wait in owner.waits("s") if sid == child_id))
    captured = Event()
    release_answer = Event()
    delivery_waiting = Event()
    release_delivery = Event()
    answer_locking_child = Event()
    original_validate = tool_result_read.validate_child_graph
    original_lock_session = SQLSessionTx.lock_session

    def gated_validate(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        if kwargs.get("active"):
            captured.set()
            assert release_answer.wait(10)
        return result

    def tracked_lock_session(tx, session_id):
        if release_answer.is_set() and session_id == child_id:
            answer_locking_child.set()
        original_lock_session(tx, session_id)

    def pause_delivery(point):
        if point == "before_parent_inbox":
            delivery_waiting.set()
            assert release_delivery.wait(10)

    def deliver():
        with open_store(database) as raw_delivery:
            delivery = wrap_fixture_store(raw_delivery)
            with delivery.atomic() as tx:
                return children.child_delivery(delivery, tx, child_id, hook=pause_delivery)

    monkeypatch.setattr(tool_result_read, "validate_child_graph", gated_validate)
    monkeypatch.setattr(SQLSessionTx, "lock_session", tracked_lock_session)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            answer_future = pool.submit(owner.answer, "s", rt, target, InteractionAnswer("text", text="late"), "late-answer")
            try:
                assert captured.wait(10)
                push_fixture_input(
                    store,
                    child_id,
                    item("cancel", "control", action="cancel", target_turn_id=target.turn_id, generation=target.generation),
                )
                assert drive(store, child_id, runtime=fixture_runtime(store, database, child_id, []))
                delivery_future = pool.submit(deliver)
                assert delivery_waiting.wait(10)
                release_answer.set()
                assert answer_locking_child.wait(10)
            finally:
                release_answer.set()
                release_delivery.set()
            assert delivery_future.result(timeout=10) > 0
            with pytest.raises(InteractionError, match="stale_interaction"):
                answer_future.result(timeout=10)
    finally:
        owner.close()

    assert store.read_input(child_id, "late-answer") is None
    assert delivered(store) == 0


def delivery_worker(database, pipe, point):
    with open_store(database) as raw_store:
        store = wrap_fixture_store(raw_store)
        with store.atomic() as tx:

            def hook(at):
                if at == point:
                    pipe.send("barrier")
                    pipe.recv()

            children.child_delivery(store, tx, "child", hook=hook)


@pytest.mark.parametrize("point", ["before_parent_inbox", "after_parent_inbox", "after_child_ack"])
@pytest.mark.persistent_store
def test_delivery_kill_replay(store, database, point):
    rt, _, _ = parked(store, database)
    complete_child(store, database)
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=delivery_worker, args=(database, child, point))
    process.start()
    child.close()
    try:
        assert parent.poll(15)
        assert parent.recv() == "barrier"
        process.kill()
        process.join(5)
        assert store.peek_inbox("s") == ()
        delivered(store)
        delivered(store)
        assert len(store.peek_inbox("s")) == 1
        drive(store, "s", runtime=rt)
        assert len([r for r in read_state(store, "s")[1] if r.record.kind == "turn_ended"]) == 1
    finally:
        if process.is_alive():
            process.kill()
        process.join(5)
        parent.close()


def test_twenty_concurrent_completion_duplicates_and_conflict(store, database):
    rt, _, _ = parked(store, database)
    complete_child(store, database)
    delivered(store)
    item = child_result(store)

    def push(_):
        with open_store(database) as raw_store:
            other = wrap_fixture_store(raw_store)
            with other.atomic() as tx:
                return tx.push("s", item).replayed

    with ThreadPoolExecutor(max_workers=20) as pool:
        assert all(pool.map(push, range(20)))
    with pytest.raises(Conflict), store.atomic() as tx:
        tx.push("s", replace(item, payload=item.payload | {"result": content_ref("forged")}))
    drive(store, "s", runtime=rt)
    push_published_input(store, "s", replace(item, input_id="identical-other-id"))
    drive(store, "s", runtime=rt)
    state, _, _ = read_state(store, "s")
    assert state.applied_inputs["identical-other-id"].payload["disposition"] == "noop"


@pytest.mark.parametrize("child_started", [False, True])
def test_parent_cancel_cascades_and_late_result_audit(store, database, child_started):
    rt, _, handle = parked(store, database)
    if child_started:
        complete_child(store, database)
    target = handle["delivery_target"]
    push_fixture_input(
        store,
        "s",
        item("cancel", "control", action="cancel", target_turn_id=target["turn_id"], generation=target["generation"]),
    )
    drive(store, "s", runtime=rt)
    if not child_started:
        assert any(i.item.payload == {"action": "cancel"} for i in store.peek_inbox("child"))
        drive(store, "child", runtime=fixture_runtime(store, database, "child", []))
    delivered(store)
    drive(store, "s", runtime=rt)
    state, records, _ = read_state(store, "s")
    attempt = state.operations[target["operation_id"]].attempts[1]
    assert attempt.context == "audit"
    assert state.active_turn_id is None
    assert [r.record.payload["status"] for r in records if r.record.kind == "turn_ended"] == ["cancelled"]


def test_background_child_notification_at_safe_point(store, database):
    captured = []

    def next_model(request):
        captured.append(request)
        return LLMResponse("parent done")

    def hook(point, record):
        if point == "after_commit" and record and record.kind == "op_completed" and "/tool/" in (record.operation_id or ""):
            complete_child(store, database)
            delivered(store)

    rt, state, _ = parked(
        store,
        database,
        background=True,
        steps=[LLMResponse("", [ToolCall("child-call", "child_task", {})]), next_model],
        hook=hook,
    )
    assert state.active_turn_id is None
    messages = captured[0].messages
    assert len([m for m in messages if m.role == "tool"]) == 1
    assert any(m.role == "user" and "child done" in m.content for m in messages)
    assert not rt.llm.steps


def test_background_completion_keeps_parked_user_wait_observable(store, database):
    def after_reply(request):
        assert sum(m.role == "user" and "child done" in m.content for m in request.messages) == 1
        return LLMResponse("parent done")

    rt, state, _ = parked(
        store,
        database,
        background=True,
        steps=[
            LLMResponse("", [ToolCall("child-call", "child_task", {})]),
            LLMResponse("", [ToolCall("ask", "ask_user", {"question": "Continue?"})]),
            after_reply,
        ],
    )
    assert state.active_turn_id is not None
    owner = SessionDriver(store=store)
    try:
        handle = RunHandle(owner, "s", state.active_turn_id, None, None)
        assert handle.done()
        (wait,) = (entry for sid, _, entry in owner.waits("s") if sid == "s")
        assert wait["kind"] == "user"
        complete_child(store, database)
        delivered(store)
        (pending,) = store.peek_inbox("s")
        assert pending.item.kind == "child_result" and pending.consumed_seq is None
        assert handle.done(), "A pending background completion must leave the parked user wait observable."

        owner.answer("s", rt, target_of(wait["interaction"]), InteractionAnswer("text", text="Yes"), "reply")
        assert not handle.done(), "A ready answer must keep the handle active until the worker applies it."
        assert drive(store, "s", runtime=rt)
        finished, records, _ = read_state(store, "s")
        assert finished.turns[handle.run_id].ended
        (completion,) = (
            r for r in records if r.record.kind == "input_applied" and r.record._payload["input"]["kind"] == "child_result"
        )
        assert completion.record._payload["input"]["input_id"] == pending.item.input_id
        assert completion.record._payload["disposition"] == "applied"
    finally:
        owner.close()


@pytest.mark.parametrize(
    "field,value",
    [
        ("attempt", 2),
        ("operation_id", "unknown"),
        ("session_id", "wrong-child"),
        ("turn_id", "wrong-turn"),
        ("terminal_seq", 1),
        ("terminal_digest", "0" * 64),
        ("result", "forged"),
        ("generation", 99),
        ("target_turn_id", "wrong-parent-turn"),
    ],
)
def test_child_completion_rejects_untrusted_or_mismatched_identity(store, database, field, value):
    rt, _, handle = parked(store, database)
    complete_child(store, database)
    terminal = next(r for r in read_state(store, "child")[1] if r.record.kind == "turn_ended")
    item = completion_input(handle, terminal)
    item = (
        replace(item, **{field: value})
        if field in {"generation", "target_turn_id"}
        else replace(item, payload=item.payload | {field: value})
    )
    if field == "session_id":
        with pytest.raises(Conflict, match="missing child session"):
            push_fixture_input(store, "s", item)
    else:
        push_fixture_input(store, "s", item)
    drive(store, "s", runtime=rt)
    state, _, _ = read_state(store, "s")
    assert state.phase == "parked"
    if field == "session_id":
        assert item.input_id not in state.applied_inputs
    else:
        assert state.applied_inputs[item.input_id].payload["disposition"] == "rejected"


def test_child_completion_rejects_same_content_with_different_labels(store, database):
    rt, _, handle = parked(store, database)
    complete_child(store, database)
    terminal = next(row for row in read_state(store, "child")[1] if row.record.kind == "turn_ended")
    terminal_ref = ContentRef.from_dict(terminal.record.payload["result"])
    assert terminal_ref.labels == ContentLabels()

    with store.atomic() as tx:
        child_writer = SessionContentWriter.bind(tx, tenant_id=store.tenant_id, session_id="child")
        parent_writer = SessionContentWriter.bind(tx, tenant_id=store.tenant_id, session_id="s")
        result = child_writer.get_json(child_writer.assert_record(terminal.seq, terminal_ref, "turn_ended_result"))
        actor, _ = parent_writer.service_principal("child-delivery")
        for input_id, labels in (
            ("changed-source", ContentLabels((SourceKind.SYSTEM,))),
            ("changed-classification", ContentLabels(classification=Classification.PUBLIC)),
        ):
            copied_ref = parent_writer.put_json(result, labels=labels)
            item = replace(completion_input(handle, terminal, actor=actor, result_ref=copied_ref), input_id=input_id)
            tx.push("s", item)
            link_declared_input_content(parent_writer, item)

    drive(store, "s", runtime=rt)
    state, _, _ = read_state(store, "s")
    assert state.phase == "parked"
    for input_id in ("changed-source", "changed-classification"):
        assert state.applied_inputs[input_id].payload["disposition"] == "rejected"

    assert delivered(store) > 0
    delivered_item = child_result(store)
    assert ContentRef.from_dict(delivered_item.payload["result"]).labels == terminal_ref.labels
    drive(store, "s", runtime=rt)
    state, _, _ = read_state(store, "s")
    assert state.applied_inputs[delivered_item.input_id].payload["disposition"] == "applied"
    assert state.active_turn_id is None


def test_store_rejects_success_with_waiting_live_child(store, database):
    from vv_agent.session.reducer import TransitionError

    _, state, handle = parked(store, database)
    lease = store.acquire("s", owner="bad-terminal", ttl_ms=15000)
    assert lease is not None
    terminal = record("turn_ended", tid=state.active_turn_id, unconfirmed_operations=[handle["delivery_target"]["operation_id"]])
    try:
        with pytest.raises(TransitionError, match="HasLiveDescendants"), store.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=store.read("s").head_seq, commit_id="bad-terminal", records=(terminal,))
    finally:
        store.release(lease)


def test_child_creation_rolls_back_with_parent_park(store, database):
    start(store)

    def hook(point, record):
        if point == "before_commit" and record and record.kind == "op_parked":
            raise RuntimeError("crash before parent park")

    rt = parent_runtime(store, database, hook=hook)
    with pytest.raises(RuntimeError, match="crash before parent park"):
        drive(store, "s", runtime=rt)
    assert store.list_sessions() == ("s",)
    drive(store, "s", runtime=parent_runtime(store, database, steps=[]))
    assert store.list_sessions() == ("child", "s")
    assert read_state(store, "s")[0].phase == "parked"


def test_background_notification_waits_for_frozen_model_then_forces_next_model(store, database):
    captured = []

    def frozen(request):
        captured.append(request)
        with open_store(database) as raw_store:
            other = wrap_fixture_store(raw_store)
            complete_child(other, database)
            delivered(other)
        return LLMResponse("candidate before child completion")

    def after(request):
        captured.append(request)
        return LLMResponse("done after notification")

    _, state, _ = parked(
        store,
        database,
        background=True,
        steps=[
            LLMResponse("", [ToolCall("child-call", "child_task", {})]),
            frozen,
            after,
        ],
    )
    assert state.active_turn_id is None
    assert len(captured) == 2
    assert not any(m.role == "user" and "child done" in m.content for m in captured[0].messages)
    assert sum(m.role == "user" and "child done" in m.content for m in captured[1].messages) == 1


def test_late_background_notification_does_not_open_turn(store, database):
    rt, _, _ = parked(store, database, background=True)
    complete_child(store, database)
    delivered(store)
    drive(store, "s", runtime=rt)
    state, records, _ = read_fixture_state(store, "s")
    assert state.active_turn_id is None
    assert len([r for r in records if r.record.kind == "turn_ended"]) == 1
    assert (
        next(r.payload for r in state.applied_inputs.values() if r.payload["input"]["kind"] == "child_result")["reason"]
        == "late background completion: audit only"
    )


def test_child_completion_older_generation_cannot_overwrite_successor(store, database):
    rt, _, handle = parked(store, database)
    target = handle["delivery_target"]
    push_fixture_input(
        store,
        "s",
        item("cancel", "control", action="cancel", target_turn_id=target["turn_id"], generation=target["generation"]),
    )
    drive(store, "s", runtime=rt)
    complete_child(store, database)  # The durable cancel wins before the child's first model.
    push_fixture_input(store, "s", InboxItem("next", "follow_up", {"content": "new generation"}, generation=2))
    drive(store, "s", runtime=fixture_runtime(store, database, "s", [LLMResponse("new result")]))
    delivered(store)
    drive(store, "s", runtime=rt)
    state, records, _ = read_fixture_state(store, "s")
    assert state.operations[target["operation_id"]].attempts[1].context == "audit"
    assert [r.record.payload["result"] for r in records if r.record.kind == "turn_ended"] == [None, "new result"]


def test_twenty_concurrent_child_consumers_deliver_once(store, database):
    rt, _, _ = parked(store, database)
    complete_child(store, database)

    def deliver(_):
        with open_store(database) as raw_store:
            return delivered(wrap_fixture_store(raw_store))

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(deliver, range(20)))
    assert sum(bool(value) for value in results) == 1
    assert len(store.peek_inbox("s")) == 1
    drive(store, "s", runtime=rt)
    assert read_state(store, "s")[0].active_turn_id is None


def test_store_cannot_forge_child_completion_without_terminal_input(store, database):
    from vv_agent.session.reducer import TransitionError

    _, state, handle = parked(store, database)
    oid = handle["delivery_target"]["operation_id"]
    plan = state.operations[oid].attempts[1].plan
    result = record(
        "op_completed",
        tid=plan.turn_id,
        oid=oid,
        provider_binding=plan.payload["provider_binding"],
        request_digest=plan.payload["request_digest"],
    )
    lease = store.acquire("s", owner="forged-completion", ttl_ms=15000)
    assert lease is not None
    try:
        with pytest.raises(TransitionError, match="child completion needs terminal input"), store.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=store.read("s").head_seq, commit_id="forged", records=(result,))
    finally:
        store.release(lease)


def test_cancel_live_child_recursively_reaches_grandchild(store, database):
    parent_rt, _, handle = parked(store, database)
    child_rt = parent_runtime(store, database, sid="child")
    child_rt.children = {
        "child_task": lambda plan: children.ChildSession(fixture_child_spec(store, plan.session_id, "grandchild"), "nested child")
    }
    drive(store, "child", runtime=child_rt)
    assert read_state(store, "child")[0].phase == "parked"
    target = handle["delivery_target"]
    push_fixture_input(
        store,
        "s",
        item("cancel", "control", action="cancel", target_turn_id=target["turn_id"], generation=target["generation"]),
    )
    drive(store, "s", runtime=parent_rt)
    drive(store, "child", runtime=child_rt)
    assert any(i.item.payload == {"action": "cancel"} for i in store.peek_inbox("grandchild"))
    drive(store, "grandchild", runtime=fixture_runtime(store, database, "grandchild", []))
    for sid in ("s", "child", "grandchild"):
        assert [r.record.payload["status"] for r in read_state(store, sid)[1] if r.record.kind == "turn_ended"] == ["cancelled"]


def test_child_input_and_parent_result_rollback_together(store, database):
    rt, _, _ = parked(store, database)
    complete_child(store, database)
    delivered(store)
    item = child_result(store)

    def hook(point, record):
        if point == "before_commit" and record and record.kind == "op_completed":
            raise RuntimeError("parent result transaction lost")

    rt.hook = hook
    with pytest.raises(RuntimeError, match="parent result transaction lost"):
        drive(store, "s", runtime=rt)
    assert item.input_id not in read_state(store, "s")[0].applied_inputs
    assert len(store.peek_inbox("s")) == 1
    rt.hook = lambda *_: None
    drive(store, "s", runtime=rt)
    assert read_state(store, "s")[0].active_turn_id is None


def test_handler_version_stop_with_child_wait_retains_unconfirmed_child(store, database):
    rt, state, handle = parked(store, database)
    assert state.phase == "parked"
    assert store.peek_inbox("s") == ()
    assert store.next_drive_delay_ms("s") is None
    rt.handler_version = "replaced"
    drive(store, "s", runtime=rt)
    terminal = next(r.record for r in read_fixture_state(store, "s")[1] if r.record.kind == "turn_ended")
    assert terminal.payload["status"] == "failed"
    assert terminal.payload["reason"] == "handler_version_mismatch"
    assert handle["delivery_target"]["operation_id"] in terminal.payload["unconfirmed_operations"]
    assert any(i.item.payload == {"action": "cancel"} for i in store.peek_inbox("child"))


def test_old_child_audit_during_new_model_does_not_force_another_model(store, database):
    rt, _, handle = parked(store, database)
    target = handle["delivery_target"]
    push_fixture_input(
        store,
        "s",
        item("cancel", "control", action="cancel", target_turn_id=target["turn_id"], generation=target["generation"]),
    )
    drive(store, "s", runtime=rt)
    complete_child(store, database)
    push_fixture_input(store, "s", InboxItem("next", "follow_up", {"content": "new generation"}, generation=2))

    def newer_model(request):
        with open_store(database) as raw_store:
            delivered(wrap_fixture_store(raw_store))
        return LLMResponse("new generation result")

    drive(store, "s", runtime=fixture_runtime(store, database, "s", [newer_model]))
    state, records, _ = read_fixture_state(store, "s")
    assert state.operations[target["operation_id"]].attempts[1].context == "audit"
    assert [r.record.payload["result"] for r in records if r.record.kind == "turn_ended"] == [None, "new generation result"]
    assert sum(op.kind == "model" and op.turn_id == "s/turn/next" for op in state.operations.values()) == 1


def test_read_schema_drift_closes_parent_and_requests_child_cancellation(store, database):
    from copy import deepcopy

    start(store)
    rt = parent_runtime(store, database)
    current = rt.registry.get_schema("read_file")
    old = deepcopy(current)
    old["function"]["parameters"]["properties"].pop("start_char")
    rt.registry.register_schema("read_file", old)
    drive(store, "s", runtime=rt)
    assert any(row.record.kind == "op_parked" for row in read_state(store, "s")[1])
    rt.registry.register_schema("read_file", current)
    drive(store, "s", runtime=rt)
    ended = next(row for row in read_state(store, "s")[1] if row.record.kind == "turn_ended")
    ended = hydrate_records((ended,), SessionHydration.from_store(store, tenant_id=store.tenant_id, session_id="s"))[0].record
    assert ended.payload["reason"] == "handler_schema_or_capability_mismatch"
    assert any(row.item.kind == "control" and row.item.payload["action"] == "cancel" for row in store.peek_inbox("child"))
