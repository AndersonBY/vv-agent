"""Append preparation must not serialize unrelated inbox pushes."""

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from vv_agent.session.reducer import Fold

from .conftest import open_store
from .helpers import item, runtime_turn_record
from .test_recovery_matrix import start


@pytest.mark.postgres
def test_append_cold_preparation_tolerates_concurrent_inbox_push(store, database, monkeypatch):
    start(store)
    lease = store.acquire("s", owner="writer", ttl_ms=60000)
    assert lease is not None

    entered = threading.Event()
    finish = threading.Event()
    append_thread = []
    extend = Fold.extend

    def paused(self, *args, **kwargs):
        if threading.get_ident() in append_thread and not entered.is_set():
            entered.set()
            assert finish.wait(10)
        return extend(self, *args, **kwargs)

    monkeypatch.setattr(Fold, "extend", paused)

    def append():
        append_thread.append(threading.get_ident())
        with open_store(database) as writer, writer.atomic() as tx:
            return tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="turn",
                records=(runtime_turn_record(),),
            )

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(append)
        assert entered.wait(10)
        with store.atomic() as tx:
            tx.push("s", item("racing"))
        finish.set()
        receipt = future.result(timeout=10)

    assert receipt.head_seq == 2
    assert store.read("s").inbox_seq == 2
