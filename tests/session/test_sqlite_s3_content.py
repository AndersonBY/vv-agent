from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import partial
from pathlib import Path
from typing import Any

import pytest

from vv_agent.kernel._content import ContentCleanupUnavailable, ContentRef, ContentUnavailable, KeyUnavailable, Principal
from vv_agent.session import _sqlite_allocation_journal
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.content_runtime import SESSION_WORKSPACE, ContentRuntimeUnavailable
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.records import InboxItem
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.session.surfaces import SessionDriver

from .test_s3_reservation_adapter import _Client


class JournalTransport(_Client):
    def __init__(self, path: Path) -> None:
        super().__init__(lambda allocation: SQLiteAllocationJournal.open(path).get(allocation))

    def put_object(self, **request: Any) -> dict[str, Any]:
        if "IfMatch" not in request:
            return super().put_object(**request)
        key = request["Key"]
        row = self.lookup(bytes.fromhex(key.rsplit("/", maxsplit=1)[1]))
        assert row is not None and row.owner is not None
        assert row.state == "bound" and row.reservation_etag == request["IfMatch"]
        self.calls.append(request)
        self.objects[key] = request["Body"]
        if self.fail == "ciphertext":
            raise TimeoutError
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}


def test_host_sqlite_s3_store_publishes_and_preserves_pending_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    journal_path = tmp_path / "journal.sqlite"
    transport = JournalTransport(journal_path)
    with closing(LocalKeyProvider(b"s" * 32, state_path=tmp_path / "provider.sqlite")) as provider:
        open_store = partial(
            SQLiteStore.s3_standalone,
            journal_path=journal_path,
            transport=transport,
            namespace="fixture",
            bucket="fixture",
            key_provider=provider,
        )
        primary = str(tmp_path / "primary.sqlite")
        restored_primary = str(tmp_path / "restored.sqlite")
        with SQLiteStore.standalone(primary) as inline_store:
            inline_store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=inline_store, content_key_provider=provider)) as driver:
                driver.create("inline", "/inline")
                inline_record = driver.store.read("inline", limit=1).records[0].record
                inline_workspace = ContentRef.from_dict(inline_record.payload["workspace"])
        with open_store(primary, provision=True) as store:
            store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=store)) as driver:
                assert driver.read_record_content("inline", 1, inline_workspace, slot=SESSION_WORKSPACE) == "/inline"
                driver.create("root", "/outside")
                record = driver.store.read("root", limit=1).records[0].record
                workspace = ContentRef.from_dict(record.payload["workspace"])
                assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
                item = InboxItem("input", "user", {"content": "external payload"})
                assert not driver.push("root", item).replayed
                assert driver.push("root", item).replayed
                [(body,)] = store._rows("SELECT body FROM sk_inbox WHERE session_id=%s", ("root",))
                stored_input = InboxItem.parse(body)
                input_ref = ContentRef.from_dict(stored_input.payload["content"])
                assert driver.read_input_content("root", "input", input_ref) == "external payload"
                assert store._rows("SELECT 1 FROM sk_content WHERE session_id=%s AND ciphertext IS NOT NULL", ("root",)) == []
                assert all(b"external payload" not in value for value in transport.objects.values())
                with closing(sqlite3.connect(restored_primary)) as restored:
                    store.connection.backup(restored)

                transport.fail = "ciphertext"
                with pytest.raises(CiphertextTemporarilyUnavailable):
                    driver.create("failed", "/outside")
                assert store._rows("SELECT session_id FROM sk_session WHERE session_id=%s", ("failed",)) == []
                assert store._rows("SELECT content_id FROM sk_content WHERE session_id=%s", ("failed",)) == []
                reopened = SQLiteAllocationJournal.open(journal_path)
                (orphan,) = reopened.scoped_allocations("default", ("failed",))
                assert orphan.state == "bound" and not orphan.delete_confirmed
                transport.fail = "marker"
                with pytest.raises(CiphertextTemporarilyUnavailable):
                    driver.create("unbound", "/outside")
                with monkeypatch.context() as scope:
                    scope.setattr(_sqlite_allocation_journal, "_NOW_MS", str(reopened._pin_until_ms(10_000)))
                    assert store.collect_unbound_s3_reservations(limit=1) is not None
                    (claim,) = reopened.anonymous_candidates(limit=1)
                    assert claim.state == "reaping" and not claim.delete_confirmed
                assert reopened.get(orphan.allocation_id) == orphan
                transport.fail = ""

        with open_store(primary) as store:
            store.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=store)) as driver:
                assert driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE) == "/outside"
                actor = Principal.from_dict(record.payload["principal"])
                content = SQLiteContentStore(store, provider)
                wrapped = content._wrapped_key(content._session_key("default", "root"))
                deletion = SessionDeletionStore(store, content)
                for _ in range(2):
                    with pytest.raises(ContentCleanupUnavailable, match="pending terminal storage evidence"):
                        deletion.forget_session("default", "root", actor=actor)
                assert store._one("SELECT deletion_state FROM sk_session WHERE session_id=%s", ("root",)) == ("forgetting",)
                assert store._one("SELECT state FROM sk_tombstone WHERE session_id=%s", ("root",)) == ("pending",)
                assert store._one("SELECT state FROM sk_session_key WHERE session_id=%s", ("root",)) == ("destroying",)
                assert store._one("SELECT COUNT(*) FROM sk_content WHERE session_id=%s", ("root",))[0] > 0
                with pytest.raises(KeyUnavailable):
                    provider.unwrap("default", "root", wrapped)
                with pytest.raises(ContentUnavailable):
                    driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)

        with open_store(restored_primary) as restored:
            restored.configure_input_admission(allow_unsigned=True)
            with closing(SessionDriver(store=restored)) as driver, pytest.raises(KeyUnavailable):
                driver.read_record_content("root", 1, workspace, slot=SESSION_WORKSPACE)

        with SQLiteStore.standalone(primary) as raw, pytest.raises(ContentRuntimeUnavailable, match="external content binding"):
            SessionDriver(store=raw, content_key_provider=provider)
