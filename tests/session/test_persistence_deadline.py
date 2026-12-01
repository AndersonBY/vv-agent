"""Deadline boundaries for an external transport inside SQL admission."""

from contextlib import nullcontext

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent.kernel._content import KeyUnavailable
from vv_agent.kernel._sql import SQLSessionTx
from vv_agent.session import kernel
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.sqlite import SQLiteStore

from .helpers import create_fixture_session, fixture_content_reader, wrap_fixture_store
from .test_recovery_matrix import runtime
from .test_sim_injection import ManualClock

_COMMIT_RESERVE_NS = 200_000_000


@pytest.mark.parametrize("cut", ["within", "next_call", "late_reply", "late_failure", "commit"])
def test_transaction_retains_one_external_budget(store, cut):
    clock = ManualClock()
    deadline_ns = 1_000_000_000
    store._rows("CREATE TABLE business_write (id integer PRIMARY KEY)")
    expected = nullcontext() if cut == "within" else pytest.raises(KeyUnavailable, match="deadline expired")

    with expected, store.atomic() as tx:
        tx._bind_persistence_deadline(deadline_ns, clock.monotonic_ns)
        store._rows("INSERT INTO business_write VALUES (1)")
        with tx._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS) as (cutoff, now):
            assert cutoff - now() == 800_000_000
            clock.advance(300)

        if cut == "next_call":
            clock.advance(500)
            with pytest.raises(KeyUnavailable, match="deadline expired"), tx._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS):
                pytest.fail("external call started inside the commit reserve")
        else:
            transport_error = pytest.raises(TimeoutError) if cut == "late_failure" else nullcontext()
            with transport_error, tx._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS) as (cutoff, now):
                assert cutoff - now() == 500_000_000
                clock.advance(500 if cut in {"late_reply", "late_failure"} else 400)
                if cut == "late_failure":
                    raise TimeoutError("simulated timeout")

        if cut == "commit":
            clock.advance(300)

    assert store._rows("SELECT id FROM business_write") == ([(1,)] if cut == "within" else [])


def test_external_budget_requires_commit_ownership(store):
    clock = ManualClock()
    with (
        store.atomic() as owner,
        pytest.raises(KeyUnavailable, match="deadline-bound outer transaction"),
        owner._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS),
    ):
        pytest.fail("external call started without a deadline")

    with store.atomic(), store.atomic() as nested:
        nested._bind_persistence_deadline(1_000_000_000, clock.monotonic_ns)
        with (
            pytest.raises(KeyUnavailable, match="deadline-bound outer transaction"),
            nested._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS),
        ):
            pytest.fail("external call started without owning COMMIT")


@pytest.mark.parametrize("use_external_budget", [False, True])
def test_driver_checks_frozen_budget_after_the_final_sql_fence(tmp_path, monkeypatch, use_external_budget):
    clock = ManualClock()
    path = tmp_path / "deadline.sqlite3"
    with SQLiteStore.standalone(str(path), clock=clock) as raw:
        raw.install_schema()
        raw.configure_input_admission(Ed25519LedgerSigner("local-test", Ed25519PrivateKey.generate()))
        store = wrap_fixture_store(raw)
        create_fixture_session(store, "target", consumers=())
        selected = runtime(path, [], ttl_ms=4000)
        selected.clock = clock
        selected.content_reader = fixture_content_reader(store, "target")
        lease = store.acquire("target", owner="driver", ttl_ms=4000)
        assert lease is not None
        scope = kernel._Scope(lease, selected, now_ms=raw._now())
        scope.poll(store)
        deadline = scope.safety_deadline
        driver = kernel._Driver(store, "target", selected, scope)
        record = driver.record(
            "usage_observed",
            dict(meter_id="host", observation=1, mode="cumulative", usage={"elapsed_ms": 7}, source="host"),
        )

        def prepare(tx):
            clock.advance(100)
            scope.poll(store)
            assert scope.safety_deadline > deadline
            if use_external_budget:
                with tx._external_call_budget(reserve_ns=_COMMIT_RESERVE_NS) as (cutoff, now):
                    assert cutoff + _COMMIT_RESERVE_NS == int(deadline * 1_000_000_000)
                    assert now() == clock.monotonic_ns()
            return []

        finalize = SQLSessionTx._finalize_lease_fence
        lock = type(raw)._lock

        def slow_fence(tx):
            def cross_deadline(store, session_id):
                row = lock(store, session_id)
                clock.advance(round((deadline - clock.monotonic()) * 1000))
                assert clock.monotonic() < scope.expires_deadline
                return row

            with monkeypatch.context() as patch:
                patch.setattr(type(raw), "_lock", cross_deadline)
                finalize(tx)

        monkeypatch.setattr(SQLSessionTx, "_finalize_lease_fence", slow_fence)
        expected = pytest.raises(KeyUnavailable, match="deadline expired") if use_external_budget else nullcontext()
        with expected:
            driver.commit([record], prepare=prepare)

        assert store.read("target").head_seq == (1 if use_external_budget else 2)
