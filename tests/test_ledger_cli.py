from __future__ import annotations

import base64
import json
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from session.helpers import item
from support.s1_fixture_values import (
    create_fixture_session,
    fixture_key_provider,
    push_fixture_input,
    wrap_fixture_store,
)

import vv_agent.cli as cli
import vv_agent.session.ledger as ledger
from vv_agent.kernel._content import Principal, _tombstone_message
from vv_agent.kernel._sql import LedgerIntegrityError, _checkpoint_message
from vv_agent.kernel._store import DEFAULT_TENANT_ID
from vv_agent.session.content_runtime import durable_content_store
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.ledger import Ed25519LedgerSigner, Ed25519LedgerVerifier
from vv_agent.session.sqlite import SQLiteStore


def _signer() -> Ed25519LedgerSigner:
    return Ed25519LedgerSigner("ledger/test-key", Ed25519PrivateKey.generate())


def _checkpoint(seq: int, *, session_id: str = "session") -> bytes:
    return _checkpoint_message("tenant", session_id, seq, "a" * 64, "current", 1)


def test_verified_signature_cache_binds_exact_native_key_message_and_signature() -> None:
    key = Ed25519PrivateKey.generate()
    message = _checkpoint(1)
    signature = key.sign(message)
    verifier = Ed25519LedgerVerifier({"current": key.public_key()})

    assert verifier.verify("current", message, signature)
    assert verifier.verify("current", bytes(bytearray(message)), bytes(bytearray(signature)))
    assert verifier._verified_signature.cache_info().hits == 1

    assert not verifier.verify("current", _checkpoint(2), signature)
    assert not verifier.verify("current", message, key.sign(_checkpoint(2)))
    verifier._public_keys["current"] = Ed25519PrivateKey.generate().public_key()
    assert not verifier.verify("current", message, signature)
    del verifier._public_keys["current"]
    assert not verifier.verify("current", message, signature)
    assert verifier._verified_signature.cache_info().currsize == 1


def test_verified_signature_cache_bounds_entries_and_message_size(monkeypatch) -> None:
    monkeypatch.setattr(ledger, "_VERIFIED_SIGNATURE_LIMIT", 2)
    key = Ed25519PrivateKey.generate()
    verifier = Ed25519LedgerVerifier({"current": key.public_key()})
    for seq in (1, 2, 3):
        message = _checkpoint(seq)
        assert verifier.verify("current", message, key.sign(message))
    assert verifier._verified_signature.cache_info().currsize == 2

    assert verifier.verify("current", _checkpoint(1), key.sign(_checkpoint(1)))
    before = verifier._verified_signature.cache_info()
    assert before.hits == 0 and before.misses == 4
    large_message = _checkpoint(1, session_id="x" * (1024 * 1024))
    large_signature = key.sign(large_message)
    assert verifier.verify("current", large_message, large_signature)
    assert not verifier.verify("current", large_message + b"x", large_signature)
    assert verifier._verified_signature.cache_info() == before


@pytest.mark.parametrize(
    "message",
    [
        b"caller-provided plaintext",
        b'{"domain":"another/signing/domain","text":"caller-provided plaintext"}',
        _checkpoint(1)[:-1] + b',"text":"caller-provided plaintext"}',
        _checkpoint(1, session_id='a quoted "session"'),
    ],
)
def test_verified_signature_cache_keeps_only_closed_ledger_metadata(message: bytes) -> None:
    key = Ed25519PrivateKey.generate()
    verifier = Ed25519LedgerVerifier({"current": key.public_key()})
    signature = key.sign(message)
    assert verifier.verify("current", message, signature)
    assert verifier.verify("current", message, signature)
    assert not verifier.verify("current", message + b"x", signature)
    assert verifier._verified_signature.cache_info().misses == 0


def test_custom_public_key_verification_rechecks_live_policy() -> None:
    custom_key = Mock(spec=Ed25519PublicKey)
    verifier = Ed25519LedgerVerifier({"current": custom_key})
    signature = b"x" * 64
    assert verifier.verify("current", _checkpoint(1), signature)
    custom_key.verify.side_effect = InvalidSignature
    assert not verifier.verify("current", _checkpoint(1), signature)
    assert custom_key.verify.call_count == 2
    custom_key.public_bytes_raw.assert_not_called()


def _create_hash_only_session(path: Path, session_id: str = "session-1") -> tuple[int, str]:
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        create_fixture_session(wrap_fixture_store(store, fixture_key_provider()), session_id)
        head = store._head(session_id)[0]
        return head, store._chain_anchor(session_id, head)


def _create_signed_session(path: Path, session_id: str = "session-1", *, tenant_id: str = DEFAULT_TENANT_ID) -> None:
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(_signer())
        tenant_store = store if tenant_id == DEFAULT_TENANT_ID else store.for_tenant(tenant_id)
        create_fixture_session(wrap_fixture_store(tenant_store, fixture_key_provider()), session_id)
        assert (
            store._one(
                "SELECT count(*) FROM sk_checkpoint WHERE tenant_id=%s AND session_id=%s",
                (tenant_id, session_id),
            )[0]
            > 0
        )


def _leave_only_admission_proof(path: Path, session_id: str = "session-1") -> None:
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(_signer())
        wrapped = wrap_fixture_store(store, fixture_key_provider())
        create_fixture_session(wrapped, session_id)
        push_fixture_input(wrapped, session_id, item("input-1"))
        store.connection.execute(
            "DELETE FROM sk_checkpoint WHERE tenant_id=? AND session_id=?",
            (store.tenant_id, session_id),
        )
        assert (
            store._one("SELECT count(*) FROM sk_checkpoint WHERE tenant_id=%s AND session_id=%s", (store.tenant_id, session_id))[
                0
            ]
            == 0
        )
        assert (
            store._one(
                "SELECT count(*) FROM sk_inbox WHERE tenant_id=%s AND session_id=%s AND admission_signature IS NOT NULL",
                (store.tenant_id, session_id),
            )[0]
            > 0
        )


def _run_verify(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict, str]:
    code = cli._main(["ledger", "verify", *args])
    captured = capsys.readouterr()
    assert captured.err == ""
    return code, json.loads(captured.out), captured.out


def _write_public_key(directory: Path, key_id: str, key: Ed25519PublicKey) -> tuple[str, str]:
    path = directory / f"{key_id}.pem"
    path.write_bytes(key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
    return "--public-key", f"{key_id}={path}"


def test_signed_ledger_verifies_retained_checkpoints_and_admission_proofs(tmp_path, capsys) -> None:
    path = tmp_path / "signed.sqlite"
    old, new = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    old_public, new_public = old.public_key(), new.public_key()
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner("old", old))
        wrapped = wrap_fixture_store(store, fixture_key_provider())
        create_fixture_session(wrapped, "session-1")
        store.configure_input_admission(Ed25519LedgerSigner("new", new, retired_keys={"old": old_public}))
        push_fixture_input(wrapped, "session-1", item("input-1"))
        seq, digest = store.verify_ledger("session-1")

    old_arg = _write_public_key(tmp_path, "old", old_public)
    new_arg = _write_public_key(tmp_path, "new", new_public)
    session = ("--sqlite", str(path), "--session", "session-1")
    code, payload, output = _run_verify(capsys, *session, *old_arg, *new_arg, "--expected-head", f"{seq},{digest}")
    assert code == 0
    assert payload["authenticity"] == "signed"
    assert payload["observed_heads"] == [{"session_id": "session-1", "seq": seq, "digest": digest}]
    assert payload["checked_scope"]["sessions_verified"] == 1
    assert payload["suffix_completeness"] is True
    assert str(tmp_path) not in output

    code, payload, _ = _run_verify(capsys, *session, *old_arg, *new_arg)
    assert code == 0
    assert payload["suffix_completeness"] is False

    code, payload, _ = _run_verify(capsys, *session, *old_arg, *new_arg, "--expected-head", f"{seq + 1},{digest}")
    assert code == 1
    assert payload["error"]["code"] == "expected_head_mismatch"

    code, payload, _ = _run_verify(capsys, *session, *new_arg)
    assert code == 1
    assert payload["error"] == {
        "code": "ledger_integrity_error",
        "message": "ledger checkpoint signature is invalid at seq 1",
    }

    code, payload, _ = _run_verify(capsys, *session, *old_arg)
    assert code == 1
    assert payload["error"] == {
        "code": "input_proof_error",
        "message": "signed input admission signature is invalid at input_seq 1",
    }

    with pytest.raises(LedgerIntegrityError, match="cannot sign"):
        Ed25519LedgerVerifier({"old": old_public}).bind_key()


def test_signed_ledger_verifies_forgotten_session_with_public_keys(tmp_path, capsys) -> None:
    path = tmp_path / "forgotten.sqlite"
    old, new = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    old_public, new_public = old.public_key(), new.public_key()
    with (
        SQLiteStore.standalone(str(path)) as store,
        closing(LocalKeyProvider(bytes(32), state_path=tmp_path / "content-key-state.sqlite")) as key_provider,
    ):
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner("old", old))
        wrapped = wrap_fixture_store(store, key_provider)
        create_fixture_session(wrapped, "session-1")
        push_fixture_input(wrapped, "session-1", item("input-1"))
        seq, digest = store.verify_ledger("session-1")
        created = store.read("session-1", limit=1).records[0].record
        actor = Principal.from_dict(created.payload["principal"])

        signer = Ed25519LedgerSigner("new", new, retired_keys={"old": old_public})
        store.configure_input_admission(signer)
        deletion = SessionDeletionStore(store, durable_content_store(wrapped))
        deletion.forget_session(DEFAULT_TENANT_ID, "session-1", actor=actor)
        assert store.connection.execute("SELECT count(*) FROM sk_content").fetchone() == (0,)
        tombstone = store._tombstone("session-1")
        assert tombstone is not None
        before = signer._verified_signature.cache_info()
        signature = base64.b64decode(tombstone.signature)
        message = _tombstone_message(tombstone)
        assert signer.verify(tombstone.key_id, message, signature)
        assert signer.verify(tombstone.key_id, message, signature)
        assert signer._verified_signature.cache_info() == before

    old_arg = _write_public_key(tmp_path, "old", old_public)
    new_arg = _write_public_key(tmp_path, "new", new_public)
    session = ("--sqlite", str(path), "--session", "session-1")
    code, payload, _ = _run_verify(capsys, *session, *old_arg, *new_arg, "--expected-head", f"{seq},{digest}")
    assert code == 0, payload["error"]
    assert payload["authenticity"] == "signed"
    assert payload["observed_heads"] == [{"session_id": "session-1", "seq": seq, "digest": digest}]
    assert payload["suffix_completeness"] is True

    code, payload, _ = _run_verify(capsys, *session, *old_arg)
    assert code == 1
    assert payload["checked_scope"]["sessions_verified"] == 0
    assert payload["suffix_completeness"] is False


@pytest.mark.parametrize("key_file", ["missing", "malformed", "wrong-algorithm"])
def test_signed_mode_rejects_invalid_key_file_without_disclosing_path(tmp_path, capsys, key_file) -> None:
    path = tmp_path / "signed.sqlite"
    _create_signed_session(path)
    key_path = tmp_path / "key.pem"
    if key_file == "malformed":
        key_path.write_bytes(b"malformed")
    elif key_file == "wrong-algorithm":
        key = ec.generate_private_key(ec.SECP256R1()).public_key()
        key_path.write_bytes(key.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))

    code, payload, output = _run_verify(
        capsys, "--sqlite", str(path), "--session", "session-1", "--public-key", f"key={key_path}"
    )
    assert code == 1
    assert payload["authenticity"] == "signed"
    assert payload["error"]["code"] == "invalid_public_key"
    assert payload["observed_heads"] == []
    assert str(key_path) not in output


def test_public_key_mode_requires_checkpoints_on_hash_only_store(tmp_path, capsys) -> None:
    path = tmp_path / "hash-only.sqlite"
    _create_hash_only_session(path)
    public_key = _write_public_key(tmp_path, "key", Ed25519PrivateKey.generate().public_key())
    code, payload, _ = _run_verify(capsys, "--sqlite", str(path), "--session", "session-1", *public_key)
    assert code == 1
    assert payload["error"] == {
        "code": "ledger_integrity_error",
        "message": "ledger checkpoint is missing at seq 1",
    }


def test_hash_only_sqlite_session_reports_observable_scope_and_anchor(tmp_path, capsys) -> None:
    path = tmp_path / "sessions.sqlite"
    head_seq, chain_digest = _create_hash_only_session(path)

    code, payload, output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--session",
        "session-1",
        "--allow-unsigned",
    )

    assert code == 0
    assert payload["ok"] is True
    assert payload["backend"] == "sqlite"
    assert payload["checked_scope"] == {
        "kind": "session",
        "tenant_id": DEFAULT_TENANT_ID,
        "session_id": "session-1",
        "session_count": 1,
        "sessions_verified": 1,
    }
    assert payload["observed_heads"] == [
        {"session_id": "session-1", "seq": head_seq, "digest": chain_digest},
    ]
    assert payload["authenticity"] == "hash-only"
    assert payload["expected_head_present"] is False
    assert payload["suffix_completeness"] is False
    assert payload["error"] is None
    assert str(path) not in output

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--session",
        "session-1",
        "--allow-unsigned",
        "--expected-head",
        f"{head_seq},{chain_digest}",
    )

    assert code == 0
    assert payload["expected_head_present"] is True
    assert payload["suffix_completeness"] is True


def test_expected_head_mismatch_reports_observed_head_and_nonzero(tmp_path, capsys) -> None:
    path = tmp_path / "sessions.sqlite"
    head_seq, chain_digest = _create_hash_only_session(path)

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--session",
        "session-1",
        "--allow-unsigned",
        "--expected-head",
        f"{head_seq + 1},{chain_digest}",
    )

    assert code == 1
    assert payload["ok"] is False
    assert payload["observed_heads"] == [
        {"session_id": "session-1", "seq": head_seq, "digest": chain_digest},
    ]
    assert payload["checked_scope"]["sessions_verified"] == 0
    assert payload["expected_head_present"] is True
    assert payload["suffix_completeness"] is False
    assert payload["error"] == {
        "code": "expected_head_mismatch",
        "message": f"ledger head does not match expected_head at seq {head_seq}",
    }


def test_ledger_integrity_failure_reports_the_store_first_failure(tmp_path, capsys) -> None:
    path = tmp_path / "sessions.sqlite"
    head_seq, _chain_digest = _create_hash_only_session(path)
    with SQLiteStore.standalone(str(path)) as store:
        store.connection.execute("UPDATE sk_record SET chain_digest=? WHERE seq=?", ("0" * 64, head_seq))

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--session",
        "session-1",
        "--allow-unsigned",
    )

    assert code == 1
    assert payload["error"] == {
        "code": "ledger_integrity_error",
        "message": f"stored record chain digest mismatch at seq {head_seq}",
    }


@pytest.mark.parametrize("evidence", ["checkpoint", "admission-proof"])
def test_signed_evidence_requires_host_verifier_before_hash_only_mode(tmp_path, capsys, monkeypatch, evidence) -> None:
    path = tmp_path / "signed.sqlite"
    if evidence == "checkpoint":
        _create_signed_session(path)
    else:
        _leave_only_admission_proof(path)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("hash-only mode must not be configured or invoked")

    monkeypatch.setattr(SQLiteStore, "configure_input_admission", forbidden)
    monkeypatch.setattr(SQLiteStore, "verify_ledger", forbidden)

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--session",
        "session-1",
        "--allow-unsigned",
    )

    assert code == 1
    assert payload["ok"] is False
    assert payload["authenticity"] == "signed"
    assert payload["checked_scope"]["sessions_verified"] == 0
    assert payload["observed_heads"] == []
    assert payload["error"] == {
        "code": "signed_evidence_requires_host_verifier",
        "message": (
            "signed ledger evidence was detected; a host-configured verifier is required and hash-only "
            "verification was not performed"
        ),
    }


def test_tenant_hash_only_refuses_when_any_target_session_has_signed_evidence(tmp_path, capsys, monkeypatch) -> None:
    path = tmp_path / "mixed.sqlite"
    _create_hash_only_session(path, "hash-only-session")
    _create_signed_session(path, "signed-session")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("hash-only mode must not be configured or invoked")

    monkeypatch.setattr(SQLiteStore, "configure_input_admission", forbidden)
    monkeypatch.setattr(SQLiteStore, "verify_ledger", forbidden)

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--tenant",
        DEFAULT_TENANT_ID,
        "--allow-unsigned",
    )

    assert code == 1
    assert payload["checked_scope"]["session_count"] == 2
    assert payload["checked_scope"]["sessions_verified"] == 0
    assert payload["error"]["code"] == "signed_evidence_requires_host_verifier"


def test_signed_mode_fails_closed_without_a_host_configured_verifier(tmp_path, capsys) -> None:
    path = tmp_path / "does-not-exist.sqlite"

    code, payload, _output = _run_verify(capsys, "--sqlite", str(path), "--session", "session-1")

    assert code == 1
    assert payload["ok"] is False
    assert payload["authenticity"] == "signed"
    assert payload["observed_heads"] == []
    assert payload["error"] == {
        "code": "unconfigured_verifier",
        "message": (
            "signed ledger verification requires --public-key KEY_ID=PEM_PATH. "
            "Use --allow-unsigned only for local SQLite hash-only verification."
        ),
    }
    assert not path.exists()


def test_tenant_scope_does_not_enumerate_other_tenants(tmp_path, capsys) -> None:
    path = tmp_path / "sessions.sqlite"
    _create_hash_only_session(path, "default-session")
    _create_signed_session(path, "other-session", tenant_id="other-tenant")

    code, payload, _output = _run_verify(
        capsys,
        "--sqlite",
        str(path),
        "--tenant",
        DEFAULT_TENANT_ID,
        "--allow-unsigned",
    )

    assert code == 0
    assert payload["checked_scope"] == {
        "kind": "tenant",
        "tenant_id": DEFAULT_TENANT_ID,
        "session_count": 1,
        "sessions_verified": 1,
    }
    assert [head["session_id"] for head in payload["observed_heads"]] == ["default-session"]


@pytest.mark.parametrize(
    ("extra_args", "message"),
    [
        (("--session", "one", "--tenant", "two"), "not allowed with argument --session"),
        (
            ("--tenant", "one", "--expected-head", f"1,{'0' * 64}"),
            "--expected-head requires --session and cannot be used with --tenant",
        ),
        (("--session", "one", "--expected-head", "1,not-a-digest"), "digest must be 64 lowercase"),
        (("--session", "one", "--allow-unsigned", "--public-key", "one=key.pem"), "not allowed with argument --allow-unsigned"),
        (("--session", "one", "--public-key", "not-a-key"), "must use KEY_ID=PEM_PATH"),
        (("--session", "one", "--public-key", "one=first.pem", "--public-key", "one=second.pem"), "key IDs must be unique"),
    ],
)
def test_conflicting_or_malformed_arguments_fail_during_parsing(tmp_path, capsys, extra_args, message) -> None:
    code = cli._main(
        [
            "ledger",
            "verify",
            "--sqlite",
            str(tmp_path / "sessions.sqlite"),
            *extra_args,
        ]
    )
    captured = capsys.readouterr()

    assert code == 2
    assert captured.out == ""
    assert message in captured.err
