"""S1 exports from the enrolled PostgreSQL/RustFS primary."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from functools import partial
from threading import Event

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from psycopg.pq import TransactionStatus

from vv_agent.kernel._content import ContentUnavailable, ExportContentMode, ExportLineKind, Principal
from vv_agent.kernel._content_runtime import ContentRuntimeUnavailable
from vv_agent.kernel._content_sql import CoreSQLContentStore
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.export import export_session
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.records import InboxItem
from vv_agent.session.surfaces import SessionDriver

from .test_postgres_s3_content import TENANT
from .test_postgres_s3_content import object_primary as object_primary
from .test_postgres_s3_content import publication_authority as publication_authority
from .test_postgres_s3_content import rustfs as rustfs
from .test_postgres_s3_content import rustfs_policy as rustfs_policy

pytestmark = pytest.mark.postgres


@pytest.mark.parametrize("object_primary", ["terminal"], indirect=True)
def test_registered_root_export_keeps_one_authorized_snapshot_and_rechecks_erase(object_primary, monkeypatch):
    _, dsn, _, provider, objects, _, _, _ = object_primary
    signer = Ed25519LedgerSigner("export-signing-key", Ed25519PrivateKey.generate())
    open_store = partial(PostgresStore.s3_tenant_standalone, dsn, objects=objects, key_provider=provider)
    with open_store() as store, open_store() as writer_store, ThreadPoolExecutor(max_workers=2) as threads:
        store.configure_input_admission(signer)
        writer_store.configure_input_admission(signer)
        with closing(SessionDriver(store=store)) as driver, closing(SessionDriver(store=writer_store)) as writer:
            writer.create("root", "/retained-export-marker")
            writer.push("root", InboxItem("old", "user", {"content": "sealed pending input marker"}))
            head = store.verify_ledger("root")
            principal = Principal.from_dict(store.read("root", limit=1).records[0].record.payload["principal"])
            actor = replace(principal, subject_kind="user")

            def allow(request_actor, session_id, action):
                return (request_actor, session_id, action) == (actor, "root", "export")

            def export(mode=ExportContentMode.SKELETON):
                return export_session(driver.store, "root", actor=actor, authorize=allow, content_mode=mode, expected_head=head)

            with monkeypatch.context() as patch:

                def unexpected_store_access(*_args, **_kwargs):
                    pytest.fail("denied export touched the session store")

                patch.setattr(store, "_session_row", unexpected_store_access)
                with pytest.raises(PermissionError):
                    export_session(driver.store, "root", actor=actor, authorize=lambda *_: False)
                with pytest.raises(PermissionError):
                    export_session(driver.store, "root", actor=replace(actor, tenant_id="foreign"), authorize=lambda *_: True)

            with pytest.raises(ContentRuntimeUnavailable, match="fenced root publication"), driver.store.atomic():
                pytest.fail("object export enabled the ordinary write transaction")

            with monkeypatch.context() as patch:

                def unexpected_key_read(*_args, **_kwargs):
                    pytest.fail("skeleton export opened the content key")

                patch.setattr(provider, "unwrap", unexpected_key_read)
                skeleton = export()
                assert export_session(store, "root", actor=actor, authorize=allow) == skeleton
            assert skeleton.header.head_seq == head[0]
            assert not any(line.kind is ExportLineKind.CONTENT for line in skeleton.lines)
            assert [line.value["input"]["input_id"] for line in skeleton.lines if line.kind is ExportLineKind.INBOX] == ["old"]
            with store.connection.transaction(), pytest.raises(ContentUnavailable, match="store-owned snapshot"):
                export()

            begun, resume = Event(), Event()
            snapshot_inbox = store._snapshot_inbox

            def pause_at_inbox(*args, **kwargs):
                assert store.connection.execute("SHOW transaction_isolation").fetchone() == ("repeatable read",)
                assert store.connection.execute("SHOW transaction_read_only").fetchone() == ("on",)
                begun.set()
                assert resume.wait(15)
                return snapshot_inbox(*args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(store, "_snapshot_inbox", pause_at_inbox)
                exporting = threads.submit(export, ExportContentMode.INCLUDE_CONTENT)
                try:
                    assert begun.wait(15)
                    append = threads.submit(
                        writer.push, "root", InboxItem("late", "user", {"content": "new pending input marker"})
                    )
                    assert not append.result(10).replayed
                finally:
                    resume.set()
                complete = exporting.result(30)

            assert [line.value["input"]["input_id"] for line in complete.lines if line.kind is ExportLineKind.INBOX] == ["old"]
            bodies = [line.value["decoded_value"] for line in complete.lines if line.kind is ExportLineKind.CONTENT]
            assert "/retained-export-marker" in bodies
            assert "sealed pending input marker" in bodies
            assert "new pending input marker" not in bodies
            assert [entry.item.input_id for entry in store.peek_inbox("root")] == ["old", "late"]

            fetched, validate = Event(), Event()
            export_lines = CoreSQLContentStore._content_export_lines

            def pause_before_validation(content, *args, **kwargs):
                result = export_lines(content, *args, **kwargs)
                assert store.connection.info.transaction_status == TransactionStatus.IDLE
                fetched.set()
                assert validate.wait(30)
                return result

            with monkeypatch.context() as patch:
                patch.setattr(CoreSQLContentStore, "_content_export_lines", pause_before_validation)
                exporting = threads.submit(export, ExportContentMode.INCLUDE_CONTENT)
                try:
                    assert fetched.wait(30)
                    deletion = SessionDeletionStore(writer_store, PostgresContentStore(writer_store, provider))
                    receipt = deletion.forget_session(TENANT, "root", actor=replace(actor, subject_kind="service"))
                    assert receipt.session_ids == ("root",)
                finally:
                    validate.set()
                with pytest.raises(ContentUnavailable, match="fenced for deletion"):
                    exporting.result(30)

            forgotten = export()
            assert forgotten.header == skeleton.header
            with pytest.raises(ContentUnavailable, match="fenced for deletion"):
                export(ExportContentMode.INCLUDE_CONTENT)
