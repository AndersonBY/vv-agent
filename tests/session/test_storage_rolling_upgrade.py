"""Exercise the S1 write ceiling during a signed two-node rolling upgrade."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Barrier

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.kernel._sql import SQLStore, UnsupportedFeatureLevel
from vv_agent.session.children import ChildSession, child_delivery
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.kernel import drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.projection import hydrate_stored_record, hydration_for_session_store
from vv_agent.session.records import InboxItem
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import LLMResponse, ToolCall

from .conftest import open_store
from .helpers import fixture_child_spec


@function_tool
def rolling_child() -> str:
    raise AssertionError("the runtime must delegate through the durable child session")


@pytest.mark.persistent_store
def test_signed_two_node_write_level_rolling_upgrade(database, tmp_path, monkeypatch):
    agent = Agent("rolling", "Answer.", model="scripted")
    parent_agent = Agent("parent", "Delegate.", model="scripted", tools=[rolling_child])

    def config(*steps: LLMResponse):
        return RunConfig(
            model_provider=ScriptedModelProvider.new("scripted", "scripted", list(steps)),
            workspace=tmp_path,
            session_memory_enabled=False,
        )

    high = static_session_requirements(agent, config(), level=2, handler_version="1")
    keys = {name: Ed25519PrivateKey.generate() for name in ("A", "B")}
    signers = {
        name: Ed25519LedgerSigner(
            f"node-{name}",
            key,
            retired_keys={f"node-{other}": value.public_key() for other, value in keys.items() if other != name},
        )
        for name, key in keys.items()
    }

    @contextmanager
    def node(name, level):
        with open_store(database, allow_unsigned=False) as raw:
            raw.configure_input_admission(signers[name])
            driver = SessionDriver(
                store=raw, content_key_provider=content_keys, worker_level=level, capabilities=high.capabilities
            )
            raw.configure_reader(level=level)
            try:
                yield raw, driver
            finally:
                driver.close()

    def submit(driver, sid, input_id="start", *, level=1):
        return driver.push(
            sid,
            InboxItem(
                input_id,
                "user",
                {"content": sid},
                feature_level=level,
                requirements=high if level == 2 else None,
            ),
        )

    def drive_turn(driver, sid, text):
        runtime = driver.runtime(agent, config(LLMResponse(text)), session_id=sid)
        return drive(driver.store, sid, runtime=runtime)

    def parent_runtime(driver, response):
        runtime = driver.runtime(parent_agent, config(response), session_id="parent")
        runtime.children = {
            "rolling_child": lambda plan: ChildSession(fixture_child_spec(driver.store, plan.session_id, "child"), "delegate"),
        }
        return runtime

    def assert_completed(driver, sid, levels):
        state, records, _ = driver.store.read_state(sid)
        assert state.active_turn_id is None
        assert [row.record.payload["requirements"]["level"] for row in records if row.record.kind == "turn_started"] == levels
        hydration = hydration_for_session_store(driver.store, sid)
        terminal = [hydrate_stored_record(row, hydration).record.payload for row in records if row.record.kind == "turn_ended"]
        assert [payload["status"] for payload in terminal] == ["completed"] * len(levels), [
            payload["reason"] for payload in terminal
        ]

    def create_and_submit(driver, sid, *, level=1):
        driver.create(sid, str(tmp_path))
        assert not submit(driver, sid, level=level).replayed

    def lease_epoch(store, sid):
        return store._one("SELECT lease_epoch FROM sk_session WHERE tenant_id=%s AND session_id=%s", (store.tenant_id, sid))[0]

    with ExitStack() as cleanup, open_store(database, allow_unsigned=False) as operator:
        content_keys = LocalKeyProvider(b"r" * 32, state_path=tmp_path / "content-keys.sqlite3")
        cleanup.callback(content_keys.close)
        operator.install_schema()
        assert operator.max_feature_level == 1

        with node("A", 1) as (_, a1):
            b1_stack = cleanup.enter_context(ExitStack())
            b1_raw, b1 = b1_stack.enter_context(node("B", 1))
            create_and_submit(a1, "parent")
            assert drive(
                a1.store,
                "parent",
                runtime=parent_runtime(a1, LLMResponse("", [ToolCall("delegate", "rolling_child", {})])),
            )
            assert a1.store.read_state("parent")[0].phase == "parked"

        _, a2 = cleanup.enter_context(node("A", 2))
        assert a2.store.max_feature_level == 1
        assert b1_raw.worker_supports.max_level == 1
        with ThreadPoolExecutor(max_workers=2) as pool:
            together = Barrier(2)

            def mixed_node_submit():
                together.wait(timeout=10)
                create_and_submit(a2, "mixed")

            def finish_child():
                together.wait(timeout=10)
                assert drive_turn(b1, "child", "child done")

            pending = (pool.submit(mixed_node_submit), pool.submit(finish_child))
            for future in pending:
                future.result(timeout=20)

        created = b1.store.read("mixed", limit=1).records[0].record
        assert created.feature_level == 1 and "bootstrap" not in created._payload
        old_input = b1.store.read_input("mixed", "start").item
        assert old_input.feature_level == 1 and "requirements" not in old_input.to_dict()
        assert old_input.admission_proof["admission_key_id"] == "node-A"
        assert drive_turn(a2, "mixed", "still using the old form")
        assert_completed(b1, "mixed", [1])
        assert_completed(a2, "child", [1])
        assert not any(entry.item.kind == "child_result" for entry in a2.store.peek_inbox("parent"))
        with b1.store.atomic() as tx:
            delivery = tx.consumer_batch("child", "child_delivery")
            assert any(row.record.kind == "turn_ended" for row in delivery.records)

        with pytest.raises(UnsupportedFeatureLevel, match="write level 1"):
            submit(a2, "mixed", "upgraded", level=2)
        assert a2.store.read_input("mixed", "upgraded") is None

        b1_stack.close()
        b2_raw, b2 = cleanup.enter_context(node("B", 2))
        assert b2_raw.worker_supports.max_level == 2
        assert b2.store.max_feature_level == 1
        with operator.atomic():
            operator._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")

        with ThreadPoolExecutor(max_workers=2) as pool:
            together = Barrier(2)

            def upgraded_node_submit():
                together.wait(timeout=10)
                create_and_submit(b2, "new", level=2)
                assert not submit(b2, "mixed", "upgraded", level=2).replayed

            def deliver_child():
                together.wait(timeout=10)
                with a2.store.atomic() as tx:
                    assert child_delivery(a2.store, tx, "child") == delivery.through_seq

            pending = (pool.submit(upgraded_node_submit), pool.submit(deliver_child))
            for future in pending:
                future.result(timeout=20)

        queued = a2.store.read_input("mixed", "upgraded").item
        assert queued.feature_level == 2 and queued.requirements == high.to_dict()
        assert queued.admission_proof["admission_key_id"] == "node-B"
        assert {work.session_id for work in a2.store.list_runnable(work_kinds=("drive",))} == {"mixed", "new", "parent"}

        # Reconnect with the retired node's configuration and guard both SQL body readers.
        with node("B", 1) as (stale, old), monkeypatch.context() as patch:
            epochs = {sid: lease_epoch(stale, sid) for sid in ("mixed", "new")}
            parent_reads = set()

            def forbid_high_session_decode(original):
                def checked(store, sid, *args, **kwargs):
                    if store.connection is stale.connection:
                        assert sid not in epochs, f"level-1 worker read a stored body for {sid}"
                        if sid == "parent":
                            parent_reads.add(original.__name__)
                    return original(store, sid, *args, **kwargs)

                return checked

            patch.setattr(SQLStore, "_verified_records", forbid_high_session_decode(SQLStore._verified_records))
            patch.setattr(SQLStore, "_stored_input", forbid_high_session_decode(SQLStore._stored_input))
            for sid in epochs:
                assert old.store.acquire(sid, owner="stale", ttl_ms=15_000) is None
            claims = old.store.claim_runnable(owner="stale", ttl_ms=15_000)
            assert not (set(epochs) & {claim.work.session_id for claim in claims})
            assert {sid: lease_epoch(stale, sid) for sid in epochs} == epochs
            (parent_lease,) = [claim.lease for claim in claims if claim.lease is not None]
            assert parent_lease.session_id == "parent" and old.store.release(parent_lease)
            assert parent_reads == {"_verified_records", "_stored_input"}

        assert drive_turn(a2, "mixed", "upgraded")
        assert drive_turn(a2, "new", "new session")
        assert drive(b2.store, "parent", runtime=parent_runtime(b2, LLMResponse("parent done")))
        assert_completed(b2, "mixed", [1, 2])
        assert_completed(b2, "new", [2])
        assert_completed(b2, "parent", [1])
        _, records, _ = b2.store.read_state("parent")
        (applied_child,) = [
            row for row in records if row.record.kind == "input_applied" and row.record.payload["input"]["kind"] == "child_result"
        ]
        hydration = hydration_for_session_store(b2.store, "parent")
        applied = hydrate_stored_record(applied_child, hydration).record.payload
        assert applied["disposition"] == "applied"
        assert applied["input"]["payload"]["result"] == "child done"
        stored_child = b2.store.read_input("parent", applied["input"]["input_id"])
        assert stored_child.consumed_seq == applied_child.seq
        assert stored_child.item.admission_proof["admission_key_id"] == "node-A"
        with b2.store.atomic() as tx:
            assert child_delivery(b2.store, tx, "child") == 0
