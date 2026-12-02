"""Local Aliyun API emulator using real RSA signatures and SQL admission."""

import asyncio
import base64
import json
import ssl
from contextlib import contextmanager, suppress
from copy import copy
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from ipaddress import IPv4Address
from secrets import token_hex
from threading import Event, Thread
from time import monotonic_ns
from urllib.parse import parse_qsl, urlsplit

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa, utils
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from vv_agent import cli
from vv_agent.kernel._content import KeyUnavailable, Principal
from vv_agent.kernel._records import InboxItem
from vv_agent.kernel._sql import LedgerIntegrityError
from vv_agent.session._aliyun_kms_ledger import _AliyunKmsLedgerSigner, _get_public_key, _KeyVersion, _SdkTransport
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner, aliyun_kms_ledger_signer
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore

from .helpers import (
    append_fixture_records,
    create_fixture_session,
    fixture_key_provider,
    item,
    principal,
    push_fixture_input,
    push_fixture_inputs,
    record,
    wrap_fixture_store,
)
from .test_sim_injection import ManualClock

_KEY = _KeyVersion("2fb93026-952f-4cf8-894c-787fe9fa3d75", "88f2049a-eb88-4715-ba2c-0a19ddc77b2a")
_SECOND_KEY = _KeyVersion(_KEY.cmk_id, "37fb22d2-a538-43f2-8d28-1f1ee6e09a74")
_BUDGET = 1_000_000_000
_RESERVE = 200_000_000


class _KmsEmulator:
    def __init__(self, clock):
        self.clock = clock
        self.keys = {key: rsa.generate_private_key(public_exponent=65537, key_size=2048) for key in (_KEY, _SECOND_KEY)}
        self.calls = []
        self.reply_override = {}
        self.delay_ms = 0
        self.fail = False

    def execute(self, action, request, *, deadline_ns, clock_ns):
        self.calls.append((action, dict(request), deadline_ns, clock_ns()))
        self.clock.advance(self.delay_ms)
        if self.fail:
            raise RuntimeError("simulated private SDK diagnostics")
        version = _KeyVersion(request["KeyId"], request["KeyVersionId"])
        key = self.keys[version]
        reply = {"KeyId": version.cmk_id, "KeyVersionId": version.version_id}
        if action == "GetPublicKey":
            assert set(request) == {"KeyId", "KeyVersionId"}
            reply["PublicKey"] = key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo).decode()
        else:
            assert action == "AsymmetricSign"
            assert set(request) == {"KeyId", "KeyVersionId", "Algorithm", "Digest"}
            assert request["Algorithm"] == "RSA_PKCS1_SHA_256"
            digest = base64.b64decode(request["Digest"], validate=True)
            result = key.sign(digest, padding.PKCS1v15(), utils.Prehashed(hashes.SHA256()))
            reply["Value"] = base64.b64encode(result).decode()
        return reply | self.reply_override


class _BudgetedStore:
    def __init__(self, store, clock):
        self._store, self._clock = store, clock

    def __getattr__(self, name):
        return getattr(self._store, name)

    @contextmanager
    def atomic(self):
        deadline = self._clock.monotonic_ns() + _BUDGET
        with self._store.atomic() as tx:
            tx._bind_persistence_deadline(deadline, self._clock.monotonic_ns)
            yield tx


def _signer(transport, version=_KEY, *, retired_keys=None):
    public_key = _get_public_key(transport, version, deadline_ns=_BUDGET, clock_ns=transport.clock.monotonic_ns)
    return _AliyunKmsLedgerSigner(version, public_key, transport, reserve_ns=_RESERVE, retired_keys=retired_keys)


@pytest.mark.parametrize("cmk,version", [("alias/current", "one"), ("cmk", "alias/current"), ("cmk", ""), (" cmk", "one")])
def test_alias_or_missing_version_is_rejected(cmk, version):
    with pytest.raises(ValueError, match="explicit key and version"):
        _KeyVersion(cmk, version)


@pytest.mark.parametrize("changed_id", ["KeyId", "KeyVersionId"])
def test_public_key_reply_must_match_the_requested_version(changed_id):
    clock = ManualClock()
    transport = _KmsEmulator(clock)
    transport.reply_override[changed_id] = "different"
    with pytest.raises(LedgerIntegrityError, match="does not match"):
        _signer(transport)


def test_remote_signing_fails_closed_without_the_outer_budget(store):
    clock = ManualClock()
    transport = _KmsEmulator(clock)
    signer = _signer(transport)
    store.configure_input_admission(signer)
    with pytest.raises(KeyUnavailable, match="deadline-bound outer transaction"):
        signer.bind_key().sign(b"ordinary signer calls have no transaction budget")
    with pytest.raises(KeyUnavailable, match="deadline-bound outer transaction"):
        create_fixture_session(wrap_fixture_store(store), "target")
    assert store.list_sessions() == ()
    assert [action for action, *_ in transport.calls] == ["GetPublicKey"]


@pytest.mark.parametrize("failure", ["wrong_key", "wrong_version", "malformed_signature", "wrong_signature", "timeout", "sdk"])
def test_bad_signing_response_rolls_back_the_original_transaction(store, failure):
    clock = ManualClock()
    transport = _KmsEmulator(clock)
    store.configure_input_admission(_signer(transport))
    wrapped = _BudgetedStore(wrap_fixture_store(store), clock)
    if failure == "wrong_key":
        transport.reply_override["KeyId"] = "different"
    elif failure == "wrong_version":
        transport.reply_override["KeyVersionId"] = _SECOND_KEY.version_id
    elif failure == "malformed_signature":
        transport.reply_override["Value"] = "!"
    elif failure == "wrong_signature":
        transport.reply_override["Value"] = base64.b64encode(b"\x00" * 256).decode()
    elif failure == "timeout":
        transport.delay_ms = 800
    else:
        transport.fail = True

    with pytest.raises(KeyUnavailable if failure in {"timeout", "sdk"} else LedgerIntegrityError) as error:
        create_fixture_session(wrapped, "target")
    assert "private SDK diagnostics" not in str(error.value)
    assert store.list_sessions() == ()
    assert store._rows("SELECT count(*) FROM sk_checkpoint") == [(0,)]
    assert store._rows("SELECT count(*) FROM sk_content") == [(0,)]
    assert [action for action, *_ in transport.calls] == ["GetPublicKey", "AsymmetricSign"]


def test_exact_version_rotates_and_cli_verifies_history_offline(tmp_path, capsys):
    clock = ManualClock()
    transport = _KmsEmulator(clock)
    old_signer = _signer(transport)
    public_keys = {version.ledger_id: key.public_key() for version, key in transport.keys.items()}
    local_key = Ed25519PrivateKey.generate()
    path = tmp_path / "sessions.sqlite3"
    with SQLiteStore.standalone(str(path), clock=clock) as store:
        store.install_schema()
        wrapped = _BudgetedStore(wrap_fixture_store(store), clock)
        store.configure_input_admission(old_signer)
        create_fixture_session(wrapped, "target")
        retired_keys = {_KEY.ledger_id: public_keys[_KEY.ledger_id]}
        store.configure_input_admission(_signer(transport, _SECOND_KEY, retired_keys=retired_keys))
        push_fixture_input(wrapped, "target", item("single"))
        transport.delay_ms = 100
        push_fixture_inputs(wrapped, "target", (item("batch-one"), item("batch-two")))
        last_calls = transport.calls[-2:]
        assert last_calls[0][2] == last_calls[1][2]
        assert last_calls[1][3] - last_calls[0][3] == 100_000_000
        append_fixture_records(wrapped, "target", (record("turn_started", sid="target"),), commit_id="append")
        seq, digest = store.verify_ledger("target")
        assert seq == 2
        store.configure_input_admission(Ed25519LedgerSigner("local-key", local_key))
        create_fixture_session(wrapped, "local")

    variables = ("--sqlite", str(path), "--session", "target", "--expected-head", f"{seq},{digest}")
    args = []
    for index, (key_id, public_key) in enumerate(public_keys.items()):
        pem_path = tmp_path / f"ali-key-{index}.pem"
        pem_path.write_bytes(public_key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
        args.extend(("--public-key", f"{key_id}={pem_path}"))
    local_path = tmp_path / "local.pem"
    local_path.write_bytes(local_key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))

    calls_before = len(transport.calls)
    assert cli._main(["ledger", "verify", *variables, *args[2:]]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "ledger_integrity_error"
    assert cli._main(["ledger", "verify", *variables, *args]) == 0
    assert json.loads(capsys.readouterr().out)["suffix_completeness"] is True
    tenant_args = ["--sqlite", str(path), "--tenant", "default", *args, "--public-key", f"local-key={local_path}"]
    assert cli._main(["ledger", "verify", *tenant_args]) == 0
    assert json.loads(capsys.readouterr().out)["checked_scope"]["sessions_verified"] == 2
    assert len(transport.calls) == calls_before


def test_late_second_signature_never_commits_half_a_batch(store):
    clock = ManualClock()
    transport = _KmsEmulator(clock)
    store.configure_input_admission(_signer(transport))
    wrapped = _BudgetedStore(wrap_fixture_store(store), clock)
    create_fixture_session(wrapped, "target")

    transport.delay_ms = 400
    with pytest.raises(KeyUnavailable):
        push_fixture_inputs(wrapped, "target", (InboxItem("one", "user", {"content": "one"}), item("two")))
    assert store._rows("SELECT count(*) FROM sk_inbox") == [(0,)]
    assert store.verify_ledger("target")[0] == 1


@pytest.fixture
def sdk_fixture(monkeypatch):
    pytest.importorskip("alibabacloud_kms20160120.client")
    sdk_config = import_module("alibabacloud_tea_openapi.utils_models").Config
    sdk_core = import_module("darabonba.core")
    retry_options = import_module("darabonba.policy.retry").RetryOptions

    config = sdk_config(
        region_id="cn-hangzhou",
        protocol="HTTP",
        retry_options=retry_options(retryable=True),
        access_key_id="fixture-id",
        access_key_secret="fixture-secret",
    )
    emulator = _KmsEmulator(ManualClock())
    stalled = False
    attempted = []

    async def call_api(request, runtime):
        action = request.headers["x-acs-action"]
        attempted.append(action)
        assert request.headers["x-acs-version"] == "2016-01-20"
        assert request.protocol == "HTTPS" and config.protocol == "HTTP"
        assert runtime["retryOptions"].retryable is False and config.retry_options.retryable is True
        assert runtime["ignoreSSL"] is False
        assert 0 < runtime["connectTimeout"] == runtime["readTimeout"] <= 3000
        if stalled:
            await asyncio.Future()
        body = emulator.execute(action, request.query, deadline_ns=0, clock_ns=emulator.clock.monotonic_ns)
        if action == "GetPublicKey":
            body["PublicKey"] = body["PublicKey"].replace("\n", "\\n")
        response = sdk_core.DaraResponse()
        response.status_code = 200
        response.body = json.dumps(body).encode()
        response.headers = {}
        return response

    def stall():
        nonlocal stalled
        stalled = True

    monkeypatch.setattr(sdk_core.DaraCore, "async_do_action", staticmethod(call_api))
    return config, emulator, attempted, stall


@pytest.fixture
def https_sdk_fixture(tmp_path, monkeypatch):
    pytest.importorskip("alibabacloud_kms20160120.client")
    sdk_config = import_module("alibabacloud_tea_openapi.utils_models").Config
    for variable in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
        monkeypatch.delenv(variable, raising=False)

    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    server_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "vv-agent KMS test CA")])
    now = datetime.now(UTC)

    def certificate(name, key):
        return (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        )

    ca = (
        certificate(ca_name, ca_key)
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    server_cert = (
        certificate(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "KMS test endpoint")]), server_key)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(IPv4Address("127.0.0.1"))]), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    ca_path, cert_path, key_path = (tmp_path / name for name in ("ca.pem", "server.pem", "server.key"))
    ca_path.write_bytes(ca.public_bytes(Encoding.PEM))
    cert_path.write_bytes(server_cert.public_bytes(Encoding.PEM))
    key_path.write_bytes(server_key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert_path, key_path)

    emulator = _KmsEmulator(ManualClock())
    access_key_id = f"fixture-{token_hex(16)}"
    trickle_signature = Event()
    trickle_requests: list[str] = []
    first_trickle_chunks: dict[str, int] = {}
    stop = Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def do_POST(self) -> None:
            assert self.headers["x-acs-version"] == "2016-01-20"
            authorized = f"Credential={access_key_id}," in self.headers.get("Authorization", "")
            assert authorized, "KMS request must use the fixture access key"
            action = self.headers["x-acs-action"]
            request = dict(parse_qsl(urlsplit(self.path).query, strict_parsing=True))
            trickle = action == "AsymmetricSign" and trickle_signature.is_set()
            if trickle:
                trickle_requests.append(request["Digest"])
            body = json.dumps(emulator.execute(action, request, deadline_ns=0, clock_ns=emulator.clock.monotonic_ns)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError, ssl.SSLEOFError):
                if not trickle:
                    self.wfile.write(body)
                    return
                # Keep each socket read active while the full response exceeds the transaction budget.
                for offset in range(0, len(body), 32):
                    self.wfile.write(body[offset : offset + 32])
                    if offset == 0:
                        first_trickle_chunks[request["Digest"]] = monotonic_ns()
                    if stop.wait(0.06):
                        break

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.socket = tls.wrap_socket(server.socket, server_side=True)
        config = sdk_config(
            endpoint=f"127.0.0.1:{server.server_port}",
            protocol="HTTP",
            ca=str(ca_path),
            access_key_id=access_key_id,
            access_key_secret=token_hex(32),
        )
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            yield config, emulator, trickle_signature, trickle_requests, first_trickle_chunks
        finally:
            stop.set()
            server.shutdown()
            thread.join()


def test_https_sdk_signer_on_ordinary_store_rotates_and_verifies_tombstone(tmp_path, https_sdk_fixture, capsys):
    config, emulator, *_ = https_sdk_fixture
    untrusted_config = copy(config)
    untrusted_config.ca = None
    with pytest.raises(KeyUnavailable, match="Aliyun KMS request unavailable"):
        aliyun_kms_ledger_signer(untrusted_config, key_id=_KEY.cmk_id, key_version_id=_KEY.version_id)
    assert emulator.calls == []
    path = tmp_path / "sessions.sqlite3"
    provider = fixture_key_provider()
    public_keys = {key.ledger_id: value.public_key() for key, value in emulator.keys.items()}
    with SQLiteStore.standalone(str(path)) as root:
        root.install_schema()
        store = wrap_fixture_store(root, provider)
        root.configure_input_admission(aliyun_kms_ledger_signer(config, key_id=_KEY.cmk_id, key_version_id=_KEY.version_id))
        create_fixture_session(store, "target")
        root.configure_input_admission(
            aliyun_kms_ledger_signer(
                config,
                key_id=_SECOND_KEY.cmk_id,
                key_version_id=_SECOND_KEY.version_id,
                retired_keys={_KEY.ledger_id: public_keys[_KEY.ledger_id]},
            )
        )
        push_fixture_input(store, "target", item("input"))
        append_fixture_records(store, "target", (record("turn_started", sid="target"),), commit_id="append")
        head_seq, digest = root.verify_ledger("target")
        actor = Principal.from_dict(principal("deletion", "service"))
        deletion = SessionDeletionStore(root, SQLiteContentStore(root, provider))
        assert deletion.forget_session(root.tenant_id, "target", actor=actor).authenticity == "signed"
        tombstone = root._tombstone("target")
        assert tombstone is not None and tombstone.key_id == _SECOND_KEY.ledger_id

    key_arguments = []
    for index, (key_id, key) in enumerate(public_keys.items()):
        pem = tmp_path / f"key-{index}.pem"
        pem.write_bytes(key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
        key_arguments.extend(("--public-key", f"{key_id}={pem}"))
    args = ["ledger", "verify", "--sqlite", str(path), "--session", "target", "--expected-head", f"{head_seq},{digest}"]
    actions = [action for action, *_ in emulator.calls]
    assert actions.count("GetPublicKey") == 2
    assert "AsymmetricSign" in actions
    assert cli.main([*args, *key_arguments]) == 0
    assert json.loads(capsys.readouterr().out)["suffix_completeness"] is True
    assert [action for action, *_ in emulator.calls] == actions


def test_https_sdk_signature_deadline_rolls_back_admission(tmp_path, https_sdk_fixture, monkeypatch):
    config, emulator, trickle_signature, trickle_requests, first_trickle_chunks = https_sdk_fixture
    with SQLiteStore.standalone(str(tmp_path / "sessions.sqlite3")) as root:
        root.install_schema()
        signer = aliyun_kms_ledger_signer(config, key_id=_KEY.cmk_id, key_version_id=_KEY.version_id, timeout_ms=500)
        root.configure_input_admission(signer)
        store = wrap_fixture_store(root)
        create_fixture_session(store, "target")
        counts = root._one("SELECT (SELECT count(*) FROM sk_content),(SELECT count(*) FROM sk_inbox)")
        head = root.verify_ledger("target")
        assert head[0] == 1
        assert [action for action, *_ in emulator.calls] == ["GetPublicKey", "AsymmetricSign"]

        execute = _SdkTransport.execute
        attempts: list[tuple[str, int]] = []

        def record_sign(transport, action, request, *, deadline_ns, clock_ns):
            assert action == "AsymmetricSign"
            assert deadline_ns - clock_ns() <= 250_000_000
            attempts.append((request["Digest"], deadline_ns))
            return execute(transport, action, request, deadline_ns=deadline_ns, clock_ns=clock_ns)

        monkeypatch.setattr(_SdkTransport, "execute", record_sign)
        trickle_signature.set()
        # The deadline may expire before HTTPS is established. Each sample is a fresh admission.
        for index in range(3):
            with pytest.raises(KeyUnavailable, match="Aliyun KMS request unavailable"):
                push_fixture_input(store, "target", item(f"late-{index}"))
            assert len(attempts) == index + 1
            assert root._one("SELECT (SELECT count(*) FROM sk_content),(SELECT count(*) FROM sk_inbox)") == counts
            assert root.verify_ledger("target") == head
            digest, cutoff = attempts[-1]
            if first_trickle_chunks.get(digest, cutoff) < cutoff:
                break
        else:
            pytest.fail("No real HTTPS signature response began trickling before its deadline")

    attempted = {digest for digest, _ in attempts}
    assert len(attempted) == len(attempts)
    calls = emulator.calls[2:]
    received = tuple(trickle_requests)
    assert len(received) == len(set(received)) and set(received) <= attempted
    assert all(action == "AsymmetricSign" for action, *_ in calls)
    processed = [request["Digest"] for _, request, *_ in calls]
    assert len(processed) == len(set(processed)) and digest in processed and set(processed) <= set(received)


def test_sdk_signature_timeout_does_not_commit_ordinary_admission(tmp_path, sdk_fixture):
    config, emulator, attempted, stall = sdk_fixture
    with SQLiteStore.standalone(str(tmp_path / "sessions.sqlite3")) as root:
        root.install_schema()
        signer = aliyun_kms_ledger_signer(config, key_id=_KEY.cmk_id, key_version_id=_KEY.version_id, timeout_ms=400)
        root.configure_input_admission(signer)
        store = wrap_fixture_store(root)
        create_fixture_session(store, "target")
        counts = root._one("SELECT (SELECT count(*) FROM sk_content),(SELECT count(*) FROM sk_inbox)")
        with root.atomic(), pytest.raises(KeyUnavailable, match="deadline-bound outer transaction"):
            push_fixture_input(store, "target", item("nested"))
        assert attempted == ["GetPublicKey", "AsymmetricSign"]
        stall()
        with pytest.raises(KeyUnavailable):
            push_fixture_input(store, "target", item("failed"))
        assert root._one("SELECT (SELECT count(*) FROM sk_content),(SELECT count(*) FROM sk_inbox)") == counts
        assert attempted == ["GetPublicKey", "AsymmetricSign", "AsymmetricSign"]
        assert [action for action, *_ in emulator.calls] == ["GetPublicKey", "AsymmetricSign"]
        assert root.verify_ledger("target")[0] == 1
