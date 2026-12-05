"""Public parked results with authenticated RustFS-backed child delivery."""

from contextlib import closing
from threading import Event, get_ident

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from support.interactions import target_of

from vv_agent import Agent, RunConfig, ScriptedModelProvider, SubAgentConfig
from vv_agent.interaction import InteractionAnswer
from vv_agent.kernel._content import ContentRef
from vv_agent.kernel._content_runtime import content_runtime_binding_for
from vv_agent.kernel._sql import SQLStore
from vv_agent.session import surfaces as session_surfaces
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.s3_content import S3CiphertextStore
from vv_agent.session.surfaces import SessionDriver, _tenant_bound_sql_store
from vv_agent.types import AgentStatus, LLMResponse, ToolCall

from . import test_postgres_s3_content as postgres_s3
from . import test_sqlite_s3_allocation_policy as sqlite_s3

object_primary = postgres_s3.object_primary
publication_authority = postgres_s3.publication_authority
rustfs = postgres_s3.rustfs
rustfs_policy = postgres_s3.rustfs_policy
enrolled_bucket = sqlite_s3.enrolled_bucket

WAIT_ASSERTION = "A pending object-backed child completion must leave the parked user wait observable."


def _exercise_parked_background_wait(driver, tmp_path, monkeypatch, record_property, *, can_reply):
    parent_id = "root"
    parent_model, child_model = "fixture-parent", "fixture-child"
    child_output, parent_output = "background child finished", "parent finished after reply"
    question = "Continue after the background task?"
    delivery_allowed, delivery_committed = Event(), Event()
    worker, store = driver._worker, driver.store
    deliver_child = driver._deliver_child_session

    def deliver_after_parent_parks(drive_store, child_id):
        if not delivery_allowed.is_set():
            return 0
        count = deliver_child(drive_store, child_id)
        if count and any(entry.item.kind == "child_result" for entry in drive_store.peek_inbox(parent_id)):
            delivery_committed.set()
        return count

    def respond(request):
        if request.model == child_model:
            return LLMResponse(child_output)
        cycle = request.metadata["vv_session"]["cycle_index"]
        if cycle == 1:
            return LLMResponse(
                "",
                [
                    ToolCall(
                        "delegate",
                        "create_sub_task",
                        {"agent_id": "worker", "task_description": "Work", "wait_for_completion": False},
                    )
                ],
            )
        if cycle == 2:
            return LLMResponse("", [ToolCall("ask", "ask_user", {"question": question})])
        assert cycle == 3
        assert sum(m.role == "user" and isinstance(m.content, str) and child_output in m.content for m in request.messages) == 1
        return LLMResponse(parent_output)

    monkeypatch.setattr(driver, "_deliver_child_session", deliver_after_parent_parks)
    parent = Agent(
        "parent",
        "Launch the worker and then ask the user.",
        model=parent_model,
        sub_agents={"worker": SubAgentConfig(model=child_model, description="Finish in the background.")},
    )
    config = RunConfig(model_provider=ScriptedModelProvider.from_callback("fixture", parent_model, respond), workspace=tmp_path)
    driver.create(parent_id, str(tmp_path))
    handle = driver.start(parent_id, parent, config, "Start the background task.")
    turn_id = handle.run_id
    handle.join(timeout=100)
    state, _, _ = store.read_state(parent_id)
    if state.active_turn_id != turn_id or not any(wait["handle"]["kind"] == "user" for wait in state.waits.values()):
        # Surface an early execution error without hydrating a healthy setup turn.
        handle.result(timeout=0)
        pytest.fail("The parent must commit its user wait before child delivery.")
    assert handle.done()
    assert not store.peek_inbox(parent_id)
    record_property("wait_probe_boundary", "parent_wait_committed")

    delivery_allowed.set()
    worker.wake(parent_id)
    assert delivery_committed.wait(100), "The signed child terminal must reach the parent through child_delivery."
    scan_paused = Event()
    with monkeypatch.context() as pause:
        # Capture the real pending completion after local claims have drained.
        pause.setattr(worker, "_periodic_scan", lambda _store: scan_paused.set())
        worker.wake(parent_id)
        assert scan_paused.wait(30)
        worker.wait_idle(timeout=30)
        assert store.lease_status(parent_id)[2] == 0
        (pending,) = store.peek_inbox(parent_id)
        assert pending.item.kind == "child_result" and pending.consumed_seq is None
        assert pending.item.admission_proof is not None
        child_id = pending.item.payload["session_id"]
        terminal = store.read(child_id).records[-1]
        assert terminal.record.kind == "turn_ended"
        assert terminal.seq == pending.item.payload["terminal_seq"]
        assert terminal.record.digest == pending.item.payload["terminal_digest"]
        parent_ref = ContentRef.from_dict(pending.item.payload["result"])
        child_ref = ContentRef.from_dict(terminal.record.payload["result"])
        assert parent_ref.key_id != child_ref.key_id

        binding = content_runtime_binding_for(store)
        assert binding is not None and binding._object_content is not None
        objects = binding._object_content.objects
        assert isinstance(objects, S3CiphertextStore)
        record_property("wait_probe_boundary", "fixture_state_verified")

        transport = objects._transport
        execute = transport.execute
        scoped = _tenant_bound_sql_store(store)
        assert isinstance(scoped, SQLStore)
        observer_thread = get_ident()
        reads_in_transaction = []

        def observe_object_read(request, **kwargs):
            if get_ident() == observer_thread and request.operation == "get_object":
                reads_in_transaction.append(scoped._transaction_in_progress())
            return execute(request, **kwargs)

        pause.setattr(transport, "execute", observe_object_read)
        record_property("wait_probe_boundary", "wait_assertion_reached")
        try:
            assert handle.done(), WAIT_ASSERTION
            parked = handle.result(timeout=0)
        except RuntimeError as exc:
            if str(exc) != "retained SQLite object reads require a connection outside a caller transaction":
                raise
            record_property("wait_probe_error", type(exc).__name__)
            raise AssertionError(WAIT_ASSERTION) from None
        finally:
            record_property("wait_probe_get_count", len(reads_in_transaction))
        assert parked.status is AgentStatus.WAIT_USER and parked.run_id == turn_id
        (wait,) = parked.metadata["session_waits"]
        assert wait["session_id"] == parent_id and wait["interaction"]["prompt"] == question
        assert not any(reads_in_transaction)
        assert store.read_input(parent_id, pending.item.input_id) == pending

        if can_reply:
            verify = session_surfaces._verify_held_child_result
            target = target_of(wait["interaction"])
            receipts = []

            def verify_then_publish_reply(observed_store, sid, child_handle, item):
                completion = verify(observed_store, sid, child_handle, item)
                if observed_store is store and sid == parent_id and item.input_id == pending.item.input_id:
                    assert completion is not None and not scoped._transaction_in_progress()
                    receipts.append(driver.answer(sid, handle.runtime, target, InteractionAnswer("text", text="Yes"), "reply"))
                return completion

            # The second snapshot must see a reply committed after proof verification.
            pause.setattr(session_surfaces, "_verify_held_child_result", verify_then_publish_reply)
            assert not handle.done(), "A reply committed before the second snapshot must keep the handle active."
            (receipt,) = receipts
            assert not receipt.replayed
            accepted = store.read_input(parent_id, "reply")
            assert accepted is not None and accepted.consumed_seq is None
            record_property("wait_probe_boundary", "reply_observed_before_second_snapshot")

    if can_reply:
        result = handle.result(timeout=100)
        assert result.status is AgentStatus.COMPLETED and result.final_output == parent_output
        assert result.run_id == parked.run_id
        state, _, _ = store.read_state(parent_id)
        assert state.applied_inputs["reply"].payload["disposition"] == "applied"
        assert state.applied_inputs[pending.item.input_id].payload["disposition"] == "applied"


def test_sqlite_rustfs_parked_wait_preserves_pending_background_completion(
    enrolled_bucket, tmp_path, monkeypatch, record_property
):
    open_store, _, _, _ = enrolled_bucket
    with open_store(provision=True) as (store, driver, _, _):
        with store.atomic():
            store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        _exercise_parked_background_wait(driver, tmp_path, monkeypatch, record_property, can_reply=True)


@pytest.mark.postgres
@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_postgres_rustfs_parked_wait_preserves_pending_background_completion(
    object_primary, publication_authority, tmp_path, monkeypatch, record_property
):
    owner, dsn, _, provider, objects, _, _, _ = object_primary
    assert objects.supports_child_turns
    owner._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    signer = Ed25519LedgerSigner("object-child-wait", Ed25519PrivateKey.generate())
    with PostgresStore.s3_tenant_standalone(dsn, objects=objects, key_provider=provider) as store:
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, worker_level=2)) as driver:
            # The object-backed PostgreSQL public ingress accepts immediate root inputs only.
            _exercise_parked_background_wait(driver, tmp_path, monkeypatch, record_property, can_reply=False)
