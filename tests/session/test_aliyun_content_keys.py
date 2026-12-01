"""Exercise the locked KMS SDK and ordinary encrypted SQL behind local HTTPS."""

import base64
import json
import sqlite3
import ssl
from contextlib import closing
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from ipaddress import IPv4Address
from secrets import token_bytes, token_hex
from threading import Event, Thread
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography import x509
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat
from cryptography.x509.oid import NameOID

from vv_agent.kernel._content import ContentRef, KeyUnavailable, Principal, TombstoneState, WrappedDataKey
from vv_agent.session.content_runtime import SESSION_WORKSPACE
from vv_agent.session.content_store import AliyunKmsKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.records import InboxItem
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.session.surfaces import SessionDriver

from .helpers import principal

_ACCOUNT = "12345678901234"
_REGION = "cn-hangzhou"
_INSTANCE = "kst-fixture"
_CMK = "key-fixture"


@pytest.fixture
def kms(tmp_path, monkeypatch):
    pytest.importorskip("alibabacloud_kms20160120.client")
    config_type = import_module("alibabacloud_tea_openapi.utils_models").Config
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(name, raising=False)

    bindings = {("default", sid): (f"vv-agent/{token_hex(16)}", token_hex(16)) for sid in ("target", "sibling")}
    vault = {name: (version, base64.b64encode(token_bytes(32)).decode()) for name, version in bindings.values()}
    calls = []
    mode = {}
    delete_receipts = {}
    release = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            action = self.headers["x-acs-action"]
            assert self.headers["x-acs-version"] == "2016-01-20"
            request = dict(parse_qsl(urlsplit(self.path).query, strict_parsing=True))
            name = request["SecretName"]
            calls.append((action, name))
            if mode.get(action) == "stall":
                release.wait(2)
                return
            status = 200
            body = {"SecretName": name, "RequestId": token_hex(16), "SecretType": "Generic"}
            if mode.get(action) == "unavailable" or (mode.get(action) == "unavailable_after_delete" and name in delete_receipts):
                status, body = 500, {"Code": "InternalFailure", "Message": "fixture private diagnostics"}
            elif name not in vault or (mode.get(action) == "propagated" and name in delete_receipts):
                status, body = 404, {"Code": "Forbidden.ResourceNotFound", "Message": "absent", "RequestId": token_hex(16)}
            elif action == "DescribeSecret":
                body.update(Arn=f"acs:kms:{_REGION}:{_ACCOUNT}:secret/{name}", DKMSInstanceId=_INSTANCE, EncryptionKeyId=_CMK)
            elif action == "GetSecretValue":
                version, key = vault[name]
                assert request == {"SecretName": name, "VersionId": version}
                body.update(VersionId=version, SecretData=key, SecretDataType="text")
            elif action == "DeleteSecret":
                assert request == {"SecretName": name, "ForceDeleteWithoutRecovery": "true"}
                if mode.get(action) != "delayed":
                    del vault[name]
                delete_receipts[name] = body["RequestId"]
                if mode.get(action) == "lost_reply":
                    return
            else:
                raise AssertionError("unexpected KMS action")
            payload = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    certificate_key = Ed25519PrivateKey.generate()
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vv-agent test KMS")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(certificate_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(IPv4Address("127.0.0.1"))]), critical=False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(certificate_key, None)
    )
    cert_path, key_path = tmp_path / "ca.pem", tmp_path / "server.key"
    cert_path.write_bytes(cert.public_bytes(Encoding.PEM))
    key_path.write_bytes(certificate_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.socket = context.wrap_socket(server.socket, server_side=True)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            config = config_type(
                endpoint=f"127.0.0.1:{server.server_port}",
                ca=str(cert_path),
                access_key_id=token_hex(16),
                access_key_secret=token_hex(32),
            )

            def provider(**kwargs):
                return AliyunKmsKeyProvider(
                    config,
                    account_id=_ACCOUNT,
                    region_id=_REGION,
                    instance_id=_INSTANCE,
                    encryption_key_id=_CMK,
                    secrets_by_session=bindings,
                    **kwargs,
                )

            yield provider, bindings, calls, mode, delete_receipts
        finally:
            release.set()
            server.shutdown()
            thread.join()


@pytest.mark.sqlite_file
@pytest.mark.parametrize("lose_reply", [False, True])
def test_https_content_key_erasure_blocks_restored_sql(tmp_path, kms, lose_reply):
    factory, bindings, calls, mode, receipts = kms
    provider = factory()
    signer = Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate())
    actor = Principal.from_dict(principal("operator", "service"))
    backup = tmp_path / "before-erasure.db"
    with SQLiteStore.standalone(str(tmp_path / "primary.db")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        with closing(SessionDriver(store=store, content_key_provider=provider)) as driver:
            driver.create("target", "/target")
            driver.create("sibling", "/sibling")
            refs = {
                sid: ContentRef.from_dict(store.read(sid).records[0].record.payload["workspace"]) for sid in ("target", "sibling")
            }
            assert refs["target"].key_id != refs["sibling"].key_id
            assert driver.read_record_content("target", 1, refs["target"], slot=SESSION_WORKSPACE) == "/target"
            with closing(sqlite3.connect(backup)) as target:
                store.connection.backup(target)
            key_id = refs["target"].key_id
            key_row = store._one("SELECT wrapped_key FROM sk_session_key WHERE session_id='target'")
            assert key_row is not None
            old_envelope = WrappedDataKey("default", "target", key_id, key_row[0])
            before = len(calls)
            assert provider.destroy("wrong-tenant", key_id).status.value == "binding_mismatch"
            assert len(calls) == before
            deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
            if lose_reply:
                mode["DeleteSecret"] = "lost_reply"
                for _ in range(2):
                    with pytest.raises(KeyUnavailable, match="unconfirmed"):
                        deletion.forget_session("default", "target", actor=actor)
                tombstone = store._tombstone("target")
                assert tombstone is not None and tombstone.state is TombstoneState.PENDING
                assert store._rows("SELECT content_id FROM sk_content WHERE session_id='target'")
                name = bindings["default", "target"][0]
                settled = factory(retirement_evidence={key_id: receipts[name]})
                deletion = SessionDeletionStore(store, SQLiteContentStore(store, settled))

            assert deletion.forget_session("default", "target", actor=actor).authenticity == "signed"
            tombstone = store._tombstone("target")
            assert tombstone is not None and tombstone.state is TombstoneState.COMPLETE
            assert not store._rows("SELECT content_id FROM sk_content WHERE session_id='target'")
            assert store.verify_ledger("target")[0] == 1
            with pytest.raises(KeyUnavailable):
                provider.unwrap("default", "target", old_envelope)
            assert driver.read_record_content("sibling", 1, refs["sibling"], slot=SESSION_WORKSPACE) == "/sibling"
    with SQLiteStore.standalone(str(backup)) as restored:
        restored.configure_input_admission(signer)
        with closing(SessionDriver(store=restored, content_key_provider=factory())) as driver:
            with pytest.raises(KeyUnavailable):
                driver.read_record_content("target", 1, refs["target"], slot=SESSION_WORKSPACE)
            assert driver.read_record_content("sibling", 1, refs["sibling"], slot=SESSION_WORKSPACE) == "/sibling"
    assert sum(action == "DeleteSecret" for action, _ in calls) == 1


@pytest.mark.parametrize("status_after_delete", ["visible", "unavailable_after_delete"])
def test_https_acknowledged_delete_only_polls_for_absence(kms, status_after_delete):
    factory, bindings, calls, mode, receipts = kms
    provider = factory()
    wrapped = provider.generate_data_key("default", "target")
    key_id = wrapped.key_id
    name = bindings["default", "target"][0]
    mode["DeleteSecret"] = "delayed"
    mode["DescribeSecret"] = status_after_delete
    pending = provider.destroy("default", key_id)
    expected = "destroying" if status_after_delete == "visible" else "key_unavailable"
    assert (pending.status.value, pending.evidence_id) == (expected, receipts[name])
    restored = factory(retirement_evidence={key_id: pending.evidence_id})
    before = len(calls)
    for active in (provider, restored):
        with pytest.raises(KeyUnavailable, match="retired"):
            active.unwrap("default", "target", wrapped)
        assert active.destroy("default", key_id) == pending
    mode["DescribeSecret"] = "propagated"
    for active in (provider, restored):
        outcome = active.destroy("default", key_id)
        assert (outcome.status.value, outcome.evidence_id) == ("already_destroyed", receipts[name])
    assert calls[before:] == [("DescribeSecret", name)] * 4
    assert calls.count(("DeleteSecret", name)) == 1


@pytest.mark.sqlite_file
def test_https_content_key_outage_and_deadline_roll_back_sql(tmp_path, kms):
    factory, _, calls, mode, _ = kms
    provider = factory(timeout_ms=700)
    with SQLiteStore.standalone(str(tmp_path / "primary.db")) as store:
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store, content_key_provider=provider)) as driver:
            mode["GetSecretValue"] = "unavailable"
            with pytest.raises(KeyUnavailable, match="request unavailable"):
                driver.create("target", "/target")
            assert store._rows("SELECT session_id FROM sk_session") == []
            del mode["GetSecretValue"]
            driver.create("target", "/target")
            before = store._rows("SELECT content_id FROM sk_content")
            call_count = len(calls)

            mode["GetSecretValue"] = "stall"
            with pytest.raises(KeyUnavailable, match="request unavailable"):
                driver.push("target", InboxItem("stalled", "user", {"content": "opaque fixture"}))
            assert len(calls) == call_count + 1
            assert store._rows("SELECT content_id FROM sk_content") == before
            assert store.peek_inbox("target") == ()

            del mode["GetSecretValue"]
            assert not driver.push("target", InboxItem("stalled", "user", {"content": "opaque fixture"})).replayed

            deletion = SessionDeletionStore(store, SQLiteContentStore(store, provider))
            actor = Principal.from_dict(principal("operator", "service"))
            mode["DeleteSecret"] = "stall"
            with pytest.raises(KeyUnavailable, match="unconfirmed"):
                deletion.forget_session("default", "target", actor=actor)
            tombstone = store._tombstone("target")
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            assert store._rows("SELECT content_id FROM sk_content WHERE session_id='target'")

            del mode["DeleteSecret"]
            assert deletion.forget_session("default", "target", actor=actor).authenticity == "signed"


@pytest.mark.sqlite_file
def test_https_content_key_create_shares_original_sql_cutoff(tmp_path, kms, monkeypatch):
    factory, _, calls, _, _ = kms
    provider = factory()
    now = 1_000_000_000
    call = provider._call

    def advance_after_describe(*args, **kwargs):
        nonlocal now
        reply = call(*args, **kwargs)
        assert args[0] == "describe_secret"
        now += 600_000_000
        return reply

    monkeypatch.setattr(provider, "_call", advance_after_describe)
    monkeypatch.setattr(provider, "_fallback_persistence_deadline", lambda: (now + 750_000_000, lambda: now))
    with SQLiteStore.standalone(str(tmp_path / "primary.db")) as store:
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store, content_key_provider=provider)) as driver:
            with pytest.raises(KeyUnavailable, match="deadline expired"):
                driver.create("target", "/target")
            assert [action for action, _ in calls] == ["DescribeSecret"]
            assert store._rows("SELECT session_id FROM sk_session") == []
            assert store._rows("SELECT content_id FROM sk_content") == []


@pytest.mark.postgres
def test_https_content_keys_on_ordinary_postgres(database, kms, monkeypatch):
    factory, _, calls, _, _ = kms
    provider = factory()
    with PostgresStore.standalone(database) as store:
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner("fixture", Ed25519PrivateKey.generate()))
        with closing(SessionDriver(store=store, content_key_provider=provider)) as driver:
            driver.create("target", "/target")
            ref = ContentRef.from_dict(store.read("target").records[0].record.payload["workspace"])
            assert driver.read_record_content("target", 1, ref, slot=SESSION_WORKSPACE) == "/target"
            deletion = SessionDeletionStore(store, PostgresContentStore(store, provider))
            actor = Principal.from_dict(principal("operator", "service"))

            now = 1_000_000_000
            call = provider._call

            def advance_after_describe(operation, *args, **kwargs):
                nonlocal now
                reply = call(operation, *args, **kwargs)
                if operation == "describe_secret":
                    now += 600_000_000
                return reply

            before = len(calls)
            with monkeypatch.context() as patch:
                patch.setattr(provider, "_call", advance_after_describe)
                patch.setattr(provider, "_fallback_persistence_deadline", lambda: (now + 750_000_000, lambda: now))
                with pytest.raises(KeyUnavailable, match="unconfirmed"):
                    deletion.forget_session("default", "target", actor=actor)
            assert [action for action, _ in calls[before:]] == ["DescribeSecret"]
            tombstone = store._tombstone("target")
            assert tombstone is not None and tombstone.state is TombstoneState.PENDING
            assert store._rows("SELECT key_id FROM sk_session_key WHERE session_id='target'") == [(ref.key_id,)]
            assert store._rows("SELECT content_id FROM sk_content WHERE session_id='target'")

            assert deletion.forget_session("default", "target", actor=actor).authenticity == "signed"
            assert store.verify_ledger("target")[0] == 1
