from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from unittest.mock import Mock

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import vv_agent.kernel._sql as ledger_sql
from vv_agent.kernel._canonical_json import MAX_WIRE_INTEGER, canonical_json_bytes
from vv_agent.kernel._content import ContentBindingMismatch
from vv_agent.kernel._record_codec import RecordError
from vv_agent.kernel._records import InboxItem
from vv_agent.kernel._sql import (
    InputAdmissionProofError,
    LedgerIntegrityError,
    SQLStore,
    UnsupportedFeatureLevel,
)
from vv_agent.session.export import export_session
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import SessionSpec
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore

from .conftest import open_store
from .helpers import content_ref, item, principal, record

EMPTY_CHAIN = "a2d9c7a09d36dc9a7d96c74bc641caa1d46fecffb66b884945e32c5d03cf2409"


class Signer:
    def __init__(self) -> None:
        self.key = Ed25519PrivateKey.generate()
        self.key_id = "ledger-key"
        self.fail = False
        self.reject_signed_messages = False
        self.reject_input_messages = False

    def bind_key(self):
        signer = self

        class Bound:
            key_id = signer.key_id

            @staticmethod
            def sign(message: bytes) -> bytes:
                if signer.fail:
                    raise RuntimeError("signing failed")
                return signer.key.sign(message)

        return Bound()

    def verify(self, key_id: str, message: bytes, signature: bytes) -> bool:
        if (
            self.reject_signed_messages
            or (self.reject_input_messages and b'"domain":"vv-agent/S1/input"' in message)
            or key_id != self.key_id
        ):
            return False
        try:
            self.key.public_key().verify(signature, message)
        except InvalidSignature:
            return False
        return True


def create(store: SQLStore, session_id: str = "s") -> None:
    with store.atomic() as tx:
        tx.create(
            SessionSpec(
                session_id,
                principal() | {"tenant_id": store.tenant_id},
                content_ref("workspace"),
                attributes=content_ref("attributes"),
            ),
            consumers=(),
        )


def extend(previous: str, seq: int, record_digest: str) -> str:
    return sha256(bytes.fromhex(previous) + seq.to_bytes(8, "big") + bytes.fromhex(record_digest)).hexdigest()


@pytest.mark.parametrize(("column", "value"), [("input_id", "renamed"), ("kind", "control")])
def test_verify_ledger_rejects_input_sql_identity_mismatch(store, column, value):
    store.configure_input_admission(Signer())
    create(store)
    with store.atomic() as tx:
        tx.push("s", item("input"))
    assert store.verify_ledger("s")[0] == 1
    retained = store.read_input("s", "input")
    assert retained is not None and retained.item.input_id == "input"

    store._rows(f"UPDATE sk_inbox SET {column}=%s WHERE session_id=%s", (value, "s"))
    with pytest.raises(InputAdmissionProofError, match="SQL identity does not match its body at input_seq 1"):
        store.verify_ledger("s")
    with pytest.raises(InputAdmissionProofError, match="SQL identity does not match its body at input_seq 1"):
        export_session(store, "s")


@pytest.mark.parametrize("repair_digest", [False, True])
def test_stored_input_normalizes_json_without_bypassing_stored_digest(store, database, repair_digest):
    create(store)
    with store.atomic() as tx:
        tx.push_many("s", (item("first"),))
    body, digest = store._one("SELECT body,digest FROM sk_inbox WHERE input_id='first'")
    noncanonical = json.dumps(dict(reversed(list(json.loads(body).items()))), indent=1).encode()
    assert noncanonical != body
    assert InboxItem.parse(noncanonical).encode() == body

    checksum = sha256(noncanonical).hexdigest() if repair_digest else digest
    store._rows("UPDATE sk_inbox SET body=%s,digest=%s WHERE input_id='first'", (noncanonical, checksum))
    with open_store(database) as reader:
        if not repair_digest:
            with pytest.raises(InputAdmissionProofError, match="digest mismatch"):
                reader.read_input("s", "first")
            return
        assert reader.projection_prefix("s").stored_inputs[0].item.encode() == body
        assert reader.peek_inbox("s")[0].item.encode() == body


def test_stored_input_with_proof_in_body_does_not_enter_parse_cache(store, database):
    create(store)
    source = item("first")
    with store.atomic() as tx:
        tx.push("s", source)
    with_proof = replace(
        source,
        admission_proof={"admission_key_id": "k", "admission_signature": "c2ln", "admission_signed_ms": 1},
    ).encode()
    checksum = sha256(with_proof).hexdigest()
    store._rows("UPDATE sk_inbox SET body=%s,digest=%s WHERE input_id='first'", (with_proof, checksum))
    with open_store(database) as reader:
        with pytest.raises(InputAdmissionProofError, match="body duplicates admission proof"):
            reader.read_input("s", "first")
        assert (reader.tenant_id, "s", checksum) not in reader._input_item_parse_cache


def test_verified_input_cache_owns_the_validated_values(store):
    create(store)
    store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    source = item(
        "first",
        feature_level=2,
        requirements={"level": 2, "handler_version": "1", "capabilities": ["tool:original"]},
    )
    canonical = source.encode()
    with store.atomic() as tx:
        tx.push_many("s", (source,))
    source.payload["content"]["content_id"] = "content/admitter-mutation"
    prefix = store.projection_prefix("s")
    assert prefix.stored_inputs[0].item.encode() == canonical

    stored = store.read_input("s", "first")
    assert stored is not None and stored.item.actor is not None
    assert isinstance(stored.item.requirements, dict)
    stored.item.payload["content"]["content_id"] = "content/reader-mutation"
    stored.item.actor["attributes"]["content_id"] = "content/reader-mutation"
    stored.item.requirements["capabilities"].append("tool:reader-mutation")
    assert store.peek_inbox("s")[0].item.encode() == canonical

    store.configure_input_admission(Signer())
    with pytest.raises(InputAdmissionProofError, match="signed input admission proof is missing"):
        store.read_input("s", "first")


def test_projection_prefix_rechecks_reader_level_for_cached_inputs(store, database):
    create(store)
    store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    with store.atomic() as tx:
        tx.push("s", item("first", feature_level=2, requirements={"level": 2, "handler_version": "1", "capabilities": []}))
    assert store.projection_prefix("s").stored_inputs[0].item.feature_level == 2

    # An understated SQL level must not hide the level of an already cached item.
    store._rows("UPDATE sk_session SET level=1 WHERE session_id='s'")
    store.configure_reader(level=1)
    with open_store(database) as cold:
        cold.configure_reader(level=1)
        for reader in (store, cold):
            with pytest.raises(UnsupportedFeatureLevel, match="level 2 exceeds reader feature level 1"):
                reader.projection_prefix("s")


def test_projection_prefix_detaches_consumed_inputs_from_retained_fold(store):
    create(store)
    incoming = item("first", kind="follow_up")
    with store.atomic() as tx:
        tx.push("s", incoming)
    lease = store.acquire("s", owner="worker", ttl_ms=10_000)
    assert lease is not None
    with store.atomic() as tx:
        tx.append(
            "s",
            lease=lease,
            expected_seq=1,
            commit_id="apply-first",
            records=(
                replace(
                    record(
                        "input_applied",
                        sid="s",
                        input=incoming.to_dict(),
                        input_digest=incoming.digest,
                        disposition="queued",
                    ),
                    turn_id=None,
                ),
            ),
            consume_input_ids=("first",),
        )

    prefix = store.projection_prefix("s")
    inbox_item = prefix.stored_inputs[0].item
    consumed_item = prefix.reducer.consumed["first"]
    assert inbox_item.encode() == consumed_item.encode() == incoming.encode()
    inbox_item.payload["content"]["content_id"] = "content/inbox-prefix-mutation"
    assert consumed_item.actor is not None
    consumed_item.actor["attributes"]["content_id"] = "content/fold-prefix-mutation"

    subsequent = store.projection_prefix("s")
    assert subsequent.stored_inputs[0].item.encode() == incoming.encode()
    assert subsequent.reducer.consumed["first"].encode() == incoming.encode()


def test_chain_vector_uses_binary_length_framing_and_sequence(tmp_path):
    with SQLiteStore.standalone(str(tmp_path / "chain.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        create(store)
        body, digest, chain = store._one("SELECT body,digest,chain_digest FROM sk_record WHERE seq=1")
        assert sha256(body).hexdigest() == digest
        assert chain == extend(EMPTY_CHAIN, 1, digest)

        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        with store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="turn",
                records=(record("turn_started"),),
            )
        next_digest, next_chain = store._one("SELECT digest,chain_digest FROM sk_record WHERE seq=2")
        assert next_chain == extend(chain, 2, next_digest)
        commit = store._one("SELECT body,digest FROM sk_commit WHERE commit_id='turn'")
        manifest = json.loads(commit[0])
        assert manifest["head_seq"] == 1
        assert manifest["head_chain_digest"] == chain
        assert manifest["records"] == [{"record_id": record("turn_started").record_id, "digest": next_digest}]
        assert commit[0] == canonical_json_bytes(manifest)
        assert commit[1] == sha256(commit[0]).hexdigest()


@pytest.mark.parametrize(
    "column,value",
    [
        ("record_id", "forged-record"),
        ("schema_version", "S2"),
        ("kind", "usage_observed"),
        ("turn_id", "forged-turn"),
        ("operation_id", "forged-operation"),
        ("attempt", 1),
    ],
)
def test_cached_record_body_requires_matching_fresh_sql_identity(tmp_path, column, value):
    with SQLiteStore.standalone(str(tmp_path / f"identity-{column}.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        create(store)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        with store.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started", sid="s"),))
        assert store.read("s").head_seq == 2

        if column == "schema_version":
            store.connection.execute("PRAGMA ignore_check_constraints=ON")
            try:
                store.connection.execute(f"UPDATE sk_record SET {column}=? WHERE seq=2", (value,))
            finally:
                store.connection.execute("PRAGMA ignore_check_constraints=OFF")
        else:
            store.connection.execute(f"UPDATE sk_record SET {column}=? WHERE seq=2", (value,))
        with pytest.raises(LedgerIntegrityError, match="SQL identity does not match its body at seq 2"):
            store.read("s")


@pytest.mark.parametrize("append_suffix", [False, True], ids=["same-head", "extended-head"])
def test_warm_records_use_verified_sql_metadata(store, database, append_suffix):
    signer = Ed25519LedgerSigner("ledger-key", Ed25519PrivateKey.generate())
    store.configure_input_admission(signer)
    create(store)
    original = store.read_state("s")[1][0]

    with open_store(database, allow_unsigned=False) as writer:
        writer.configure_input_admission(signer)
        metadata = writer._one(
            "UPDATE sk_record SET writer_epoch=writer_epoch+7,created_ms=created_ms+101 "
            "WHERE tenant_id=%s AND session_id=%s AND seq=1 RETURNING writer_epoch,created_ms",
            (store.tenant_id, "s"),
        )
        if append_suffix:
            lease = writer.acquire("s", owner="worker", ttl_ms=10_000)
            assert lease is not None
            with writer.atomic() as tx:
                tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started", sid="s"),))

    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold_state, cold_records, cold_inbox = cold.read_state("s")
    warm_state, warm_records, warm_inbox = store.read_state("s")

    assert (cold_records[0].writer_epoch, cold_records[0].created_ms) == metadata
    assert (warm_state, warm_records, warm_inbox) == (cold_state, cold_records, cold_inbox)
    assert warm_records[0].record is original.record
    assert store.read_state("s")[1] is warm_records


@pytest.mark.parametrize(
    "target,message",
    [
        ("chain", "chain digest mismatch at seq 2"),
        ("checkpoint", "checkpoint signature is invalid at seq 2"),
        ("commit", "commit body digest mismatch"),
    ],
)
def test_warm_record_bytes_still_revalidate_chain_checkpoints_and_commits(store, target, message, monkeypatch):
    signer = Ed25519LedgerSigner("ledger-key", Ed25519PrivateKey.generate())
    store.configure_input_admission(signer)
    create(store)
    lease = store.acquire("s", owner="worker", ttl_ms=10_000)
    assert lease is not None
    with store.atomic() as tx:
        tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started", sid="s"),))
    store.read_state("s")
    query = Mock(wraps=store._rows)
    with monkeypatch.context() as patch:
        patch.setattr(store, "_rows", query)
        _, records, _ = store.read_state("s")
    assert records[-1].seq == 2
    assert query.call_count == 4
    assert signer._verified_signature.cache_info().hits > 0

    if target == "chain":
        store._rows("UPDATE sk_record SET chain_digest=%s WHERE seq=2", ("0" * 64,))
    elif target == "checkpoint":
        store._rows("UPDATE sk_checkpoint SET signature=%s WHERE seq=2", (b"forged",))
    else:
        store._rows("UPDATE sk_commit SET body=%s WHERE commit_id='turn'", (b"{}",))

    with pytest.raises(LedgerIntegrityError, match=message):
        store.read_state("s")


def test_batched_commit_proofs_preserve_prior_record_ownership(store, monkeypatch) -> None:
    monkeypatch.setattr(ledger_sql, "_RECORD_READ_PAGE_SIZE", 2)
    store.configure_input_admission(Ed25519LedgerSigner("ledger-key", Ed25519PrivateKey.generate()))
    create(store)
    lease = store.acquire("s", owner="worker", ttl_ms=10_000)
    assert lease is not None
    first = record("turn_started")
    with store.atomic() as tx:
        tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(first,))

    additions = tuple(record("usage_observed", meter_id=f"proof/{index}", observation=index) for index in range(1, 4))
    records = (first, *additions)
    with store.atomic() as tx:
        receipt = tx.append("s", lease=lease, expected_seq=2, commit_id="usage", records=records)
    with store.atomic() as tx:
        replay = tx.append("s", lease=lease, expected_seq=2, commit_id="usage", records=records)

    assert (
        receipt.record_sequences == replay.record_sequences == tuple((item.record_id, seq) for seq, item in enumerate(records, 2))
    )
    assert store.verify_ledger("s")[0] == receipt.head_seq == 5
    _, stored, _ = store.read_state("s")
    assert [row.commit_id for row in stored[1:]] == ["turn", "usage", "usage", "usage"]


def test_append_rolls_back_when_a_written_record_loses_its_commit_binding(store, monkeypatch) -> None:
    store.configure_input_admission(Ed25519LedgerSigner("ledger-key", Ed25519PrivateKey.generate()))
    create(store)
    lease = store.acquire("s", owner="worker", ttl_ms=10_000)
    assert lease is not None
    write = ledger_sql.SQLSessionTx._write

    def change_commit_digest(tx, value, **fields):
        write(tx, value, **fields)
        store._rows("UPDATE sk_record SET commit_digest=%s WHERE session_id='s' AND seq=%s", ("0" * 64, fields["seq"]))

    monkeypatch.setattr(ledger_sql.SQLSessionTx, "_write", change_commit_digest)
    with pytest.raises(LedgerIntegrityError, match="commit references a record outside its transaction"), store.atomic() as tx:
        tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started"),))

    assert store.verify_ledger("s")[0] == 1
    assert store._rows("SELECT 1 FROM sk_commit WHERE commit_id='turn'") == []


def test_native_signature_cache_rejects_changed_warm_proofs_and_distrusted_keys(store) -> None:
    old, new = Ed25519PrivateKey.generate(), Ed25519PrivateKey.generate()
    store.configure_input_admission(Ed25519LedgerSigner("old", old))
    create(store)
    signer = Ed25519LedgerSigner("new", new, retired_keys={"old": old.public_key()})
    store.configure_input_admission(signer)
    with store.atomic() as tx:
        tx.push("s", item("rotation-proof"))
    head = store.verify_ledger("s")
    hits = signer._verified_signature.cache_info().hits
    assert store.verify_ledger("s", expected_head=head) == head
    assert signer._verified_signature.cache_info().hits == hits + 2

    original_signature = store._one("SELECT signature FROM sk_checkpoint WHERE seq=1")[0]
    wrong_signature = old.sign(b"wrong checkpoint")
    store._rows("UPDATE sk_checkpoint SET signature=%s WHERE seq=1", (wrong_signature,))
    with pytest.raises(LedgerIntegrityError, match="checkpoint signature is invalid"):
        store.verify_ledger("s", expected_head=head)
    store._rows("UPDATE sk_checkpoint SET signature=%s WHERE seq=1", (original_signature,))

    store._rows("UPDATE sk_inbox SET admission_signed_ms=admission_signed_ms+1 WHERE input_seq=1")
    with pytest.raises(InputAdmissionProofError, match="admission signature is invalid"):
        store.verify_ledger("s", expected_head=head)
    store._rows("UPDATE sk_inbox SET admission_signed_ms=admission_signed_ms-1 WHERE input_seq=1")

    store.configure_input_admission(Ed25519LedgerSigner("new", new))
    with pytest.raises(LedgerIntegrityError, match="checkpoint signature is invalid"):
        store.verify_ledger("s", expected_head=head)


def test_warm_checkpoint_preimages_recheck_live_verifier_and_signed_timestamp(store, database, monkeypatch) -> None:
    signer = Signer()
    store.configure_input_admission(signer)
    create(store)
    encode = Mock(wraps=ledger_sql._checkpoint_message)
    verify = Mock(wraps=signer.verify)
    monkeypatch.setattr(ledger_sql, "_checkpoint_message", encode)
    monkeypatch.setattr(signer, "verify", verify)

    state = store.read_state("s")
    assert store.read_state("s") == state
    assert encode.call_count == 1
    assert verify.call_count == 2

    signer.reject_signed_messages = True
    with pytest.raises(LedgerIntegrityError, match="checkpoint signature is invalid at seq 1"):
        store.read_state("s")
    assert encode.call_count == 1
    assert verify.call_count == 3
    signer.reject_signed_messages = False

    with open_store(database) as writer:
        writer._rows("UPDATE sk_checkpoint SET signed_ms=signed_ms+1 WHERE seq=1")
    with pytest.raises(LedgerIntegrityError, match="checkpoint signature is invalid at seq 1"):
        store.read_state("s")
    assert encode.call_count == 2
    assert len(store._checkpoint_preimages) == 1


def test_checkpoint_preimages_only_keep_bounded_closed_metadata(store, monkeypatch) -> None:
    monkeypatch.setattr(ledger_sql, "_CHECKPOINT_PREIMAGE_CACHE_LIMIT", 1)
    signer = Signer()
    store.configure_input_admission(signer)

    def create_session(target, session_id):
        create(target, session_id)
        assert target.verify_ledger(session_id)[0] == 1

    tenant_view = store.for_tenant("other-tenant")
    create_session(store, "first")
    create_session(tenant_view, "first")
    [(tenant_id, session_id, *_)] = store._checkpoint_preimages
    assert (tenant_id, session_id) == (tenant_view.tenant_id, "first")

    create_session(store, 'has "quotes"')
    create_session(store, "x" * 1024)
    [(tenant_id, session_id, *_)] = store._checkpoint_preimages
    assert (tenant_id, session_id) == (tenant_view.tenant_id, "first")


def test_signed_checkpoint_rejects_recomputed_keyless_chain(tmp_path):
    path = tmp_path / "tamper.sqlite"
    signer = Signer()
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        body = store._one("SELECT body FROM sk_record WHERE seq=1")[0]
        value = json.loads(body)
        value["payload"]["attributes"]["content_id"] = "content/test/tampered"
        tampered = canonical_json_bytes(value)
        tampered_digest = sha256(tampered).hexdigest()
        tampered_chain = extend(EMPTY_CHAIN, 1, tampered_digest)
        store.connection.execute(
            "UPDATE sk_record SET body=?,digest=?,chain_digest=? WHERE seq=1",
            (tampered, tampered_digest, tampered_chain),
        )
        manifest = json.loads(store._one("SELECT body FROM sk_commit WHERE commit_id='session/create'")[0])
        manifest["records"][0]["digest"] = tampered_digest
        commit_body = canonical_json_bytes(manifest)
        store.connection.execute(
            "UPDATE sk_commit SET body=?,digest=? WHERE commit_id='session/create'",
            (commit_body, sha256(commit_body).hexdigest()),
        )
        store.connection.execute("UPDATE sk_record SET commit_digest=? WHERE seq=1", (sha256(commit_body).hexdigest(),))
        store.connection.execute("UPDATE sk_checkpoint SET chain_digest=? WHERE seq=1", (tampered_chain,))

    with SQLiteStore.standalone(str(path)) as reopened:
        reopened.configure_input_admission(signer)
        with pytest.raises(LedgerIntegrityError, match="checkpoint signature"):
            reopened.read("s")


def test_recovery_rejects_sequence_gap_after_recomputed_digest(tmp_path):
    path = tmp_path / "gap.sqlite"
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        create(store)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        with store.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started"),))
        store.connection.execute("DELETE FROM sk_record WHERE seq=2")

    with SQLiteStore.standalone(str(path)) as reopened:
        reopened.configure_input_admission(allow_unsigned=True)
        with pytest.raises(LedgerIntegrityError, match="sequence gap"):
            reopened.read("s")


def test_checkpoint_signing_failure_rolls_back_append(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "rollback.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        signer.fail = True
        with pytest.raises(RuntimeError, match="signing failed"), store.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=1, commit_id="turn", records=(record("turn_started"),))
        assert store.read("s").head_seq == 1
        assert store._one("SELECT count(*) FROM sk_record")[0] == 1
        assert store._one("SELECT count(*) FROM sk_commit")[0] == 1
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 1


def test_signer_key_binding_is_verified_before_checkpoint_or_input_commit(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "key-binding.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        signer.reject_signed_messages = True
        with pytest.raises(LedgerIntegrityError, match=r"key binding.*seq 1"), store.atomic() as tx:
            tx.create(
                SessionSpec("s", principal(), content_ref("workspace"), attributes=content_ref("attributes")),
                consumers=(),
            )
        assert store._one("SELECT count(*) FROM sk_session")[0] == 0
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 0

        signer.reject_signed_messages = False
        create(store)
        signer.reject_input_messages = True
        with pytest.raises(InputAdmissionProofError, match=r"key binding.*input_seq 1"), store.atomic() as tx:
            tx.push("s", item("input"))
        assert store._one("SELECT count(*) FROM sk_inbox")[0] == 0
        assert store._one("SELECT inbox_seq FROM sk_session WHERE session_id='s'")[0] == 0


def test_signed_input_duplicate_reuses_and_verifies_the_original_proof(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "input-replay.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        with store.atomic() as tx:
            first = tx.push("s", item("input"))
        stored = store.read_input("s", "input")
        assert stored is not None and stored.item.admission_proof is not None

        with store.atomic() as tx:
            replay = tx.push("s", stored.item)
        assert replay.replayed is True
        assert (replay.input_seq, replay.received_ms) == (first.input_seq, first.received_ms)
        assert store.read_input("s", "input") == stored

        proof = stored.item.admission_proof
        signature = proof["admission_signature"]
        forged = replace(
            stored.item,
            admission_proof=proof | {"admission_signature": ("A" if signature[0] != "A" else "B") + signature[1:]},
        )
        with pytest.raises(InputAdmissionProofError, match="does not match the original"), store.atomic() as tx:
            tx.push("s", forged)
        assert store._one("SELECT count(*) FROM sk_inbox")[0] == 1

        signer.reject_input_messages = True
        with pytest.raises(InputAdmissionProofError, match="signed input admission signature is invalid"):
            store.read_input("s", "input")


@pytest.mark.parametrize(
    ("proof_index", "value", "reason"),
    [
        (5, "", "invalid session schema"),
        (5, b"blob-key", "invalid session schema"),
        (6, b"", "invalid session schema"),
        (7, float("inf"), "invalid session schema"),
        (7, MAX_WIRE_INTEGER + 1, "I-JSON safe range"),
    ],
)
def test_cached_clear_input_still_validates_sql_proof_fields(tmp_path, monkeypatch, proof_index, value, reason):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "malformed-proof.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        with store.atomic() as tx:
            tx.push("s", item("input"))
        assert store.read_input("s", "input") is not None

        rows = store._rows

        def malformed_proof(query, params=()):
            selected = rows(query, params)
            # Inject at read time because the STRICT table rejects some types on write.
            if query.startswith("SELECT body,input_seq,received_ms,consumed_seq,digest,admission_key_id,"):
                return [(*row[:proof_index], value, *row[proof_index + 1 :]) for row in selected]
            return selected

        def unexpected_verify(*_args):
            raise AssertionError("malformed proof reached signature verification")

        monkeypatch.setattr(store, "_rows", malformed_proof)
        monkeypatch.setattr(signer, "verify", unexpected_verify)
        with pytest.raises(RecordError, match=reason):
            store.read_input("s", "input")


def test_expected_head_gates_reads_and_appends_before_signing(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "expected-head.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        first_chain = store._one("SELECT chain_digest FROM sk_record WHERE seq=1")[0]
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        with store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="first-tail",
                records=(record("turn_started", sid="s"),),
            )
        second_chain = store._one("SELECT chain_digest FROM sk_record WHERE seq=2")[0]
        assert store.read("s", expected_head=(2, second_chain)).head_seq == 2
        with pytest.raises(ContentBindingMismatch, match=r"expected_head.*seq 2"):
            store.read("s", expected_head=(2, first_chain))

        assert store.release(lease)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        before = store._one("SELECT count(*) FROM sk_checkpoint")[0]
        with pytest.raises(ContentBindingMismatch, match=r"expected_head.*seq 2"), store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=2,
                commit_id="wrong-anchor",
                records=(record("usage_observed", sid="s", meter_id="m", observation=1),),
                expected_head=(2, first_chain),
            )
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == before
        assert store._head("s")[0] == 2
        with store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=2,
                commit_id="correct-anchor",
                records=(record("usage_observed", sid="s", meter_id="m", observation=1),),
                expected_head=(2, second_chain),
            )
        assert store._head("s")[0] == 3
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == before + 1


def test_expected_head_detects_deleted_signed_tail_without_a_db_derived_anchor(tmp_path):
    path = tmp_path / "rollback.sqlite"
    signer = Signer()
    with SQLiteStore.standalone(str(path)) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        with store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="tail",
                records=(record("turn_started", sid="s"),),
            )
        trusted_head = (
            2,
            store._one("SELECT chain_digest FROM sk_record WHERE seq=2")[0],
        )
        # Renewal must prove the intact source before it grants a lease. Keep this
        # earlier lease valid while simulating a deleted persisted tail.
        assert lease.expires_at_ms > store._now()
        store.connection.execute("DELETE FROM sk_checkpoint WHERE seq=2")
        store.connection.execute("DELETE FROM sk_record WHERE seq=2")
        store.connection.execute("DELETE FROM sk_commit WHERE commit_id='tail'")
        store.connection.execute("UPDATE sk_session SET head_seq=1 WHERE session_id='s'")

    with SQLiteStore.standalone(str(path)) as reopened:
        reopened.configure_input_admission(signer)
        assert reopened.verify_ledger("s") == (1, reopened._one("SELECT chain_digest FROM sk_record WHERE seq=1")[0])
        with pytest.raises(ContentBindingMismatch, match=r"expected_head.*seq 1"):
            reopened.read("s", expected_head=trusted_head)
        with pytest.raises(ContentBindingMismatch, match=r"expected_head.*seq 1"), reopened.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="after-rollback",
                records=(record("turn_started", sid="s", tid="after-rollback"),),
                expected_head=trusted_head,
            )
        assert reopened._head("s")[0] == 1
        assert reopened._one("SELECT count(*) FROM sk_checkpoint")[0] == 1


def test_unsigned_or_rehashed_tail_after_checkpoint_256_cannot_be_extended(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "unsigned-tail.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        observations = (
            record("turn_started", sid="s"),
            *(record("usage_observed", sid="s", meter_id="m", observation=number) for number in range(1, 259)),
        )
        with store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="tail-257-260",
                records=observations,
            )
        assert store._head("s")[0] == 260
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 260

        store.connection.execute("DELETE FROM sk_checkpoint WHERE seq>256")
        previous = store._one("SELECT chain_digest FROM sk_record WHERE seq=256")[0]
        for seq in range(257, 261):
            body, _digest = store._one("SELECT body,digest FROM sk_record WHERE seq=?", (seq,))
            value = json.loads(body)
            if value["kind"] == "usage_observed":
                value["payload"]["observation"] += 1000
            else:
                value["payload"]["handler_version"] = "forged"
            forged = canonical_json_bytes(value)
            forged_digest = sha256(forged).hexdigest()
            previous = extend(previous, seq, forged_digest)
            store.connection.execute(
                "UPDATE sk_record SET body=?,digest=?,chain_digest=? WHERE seq=?",
                (forged, forged_digest, previous, seq),
            )

        with pytest.raises(LedgerIntegrityError, match="checkpoint is missing at seq 257"), store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=260,
                commit_id="honest-extension",
                records=(record("usage_observed", sid="s", meter_id="m", observation=260),),
            )
        assert store._head("s")[0] == 260
        assert store._one("SELECT count(*) FROM sk_record")[0] == 260
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 256


def test_existing_hash_only_history_cannot_be_retroactively_signed(tmp_path):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "retroactive-sign.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(allow_unsigned=True)
        create(store)
        store.configure_input_admission(signer)
        with pytest.raises(LedgerIntegrityError, match="checkpoint is missing at seq 1"):
            store.acquire("s", owner="worker", ttl_ms=10_000)
        assert store._head("s")[0] == 1
        assert store._one("SELECT count(*) FROM sk_record")[0] == 1
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 0


def test_tampered_signed_input_blocks_recovery_before_any_append_or_content_use(tmp_path, monkeypatch):
    signer = Signer()
    with SQLiteStore.standalone(str(tmp_path / "input-proof.sqlite")) as store:
        store.install_schema()
        store.configure_input_admission(signer)
        create(store)
        with store.atomic() as tx:
            tx.push("s", item("input", actor=principal("attacker", "user")))
        assert store.read("s").head_seq == 1
        lease = store.acquire("s", owner="worker", ttl_ms=10_000)
        assert lease is not None
        body, checksum = store._one("SELECT body,digest FROM sk_inbox WHERE input_id='input'")
        original = InboxItem.parse(body)
        assert original.actor is not None
        forged = replace(original, actor=original.actor | {"subject_id": "forged"})
        forged_body = forged.encode()
        store.connection.execute(
            "UPDATE sk_inbox SET body=?,digest=? WHERE input_id='input'",
            (forged_body, sha256(forged_body).hexdigest()),
        )

        def forbidden_content_read(*_args, **_kwargs):
            raise AssertionError("content must not be read before input admission verification")

        monkeypatch.setattr(SQLiteContentStore, "get", forbidden_content_read)
        with pytest.raises(InputAdmissionProofError, match="input_seq 1"):
            store.read("s")
        with pytest.raises(InputAdmissionProofError, match="input_seq 1"), store.atomic() as tx:
            tx.append(
                "s",
                lease=lease,
                expected_seq=1,
                commit_id="must-not-land",
                records=(record("turn_started", sid="s"),),
            )
        assert store._head("s")[0] == 1
        assert store._one("SELECT count(*) FROM sk_record")[0] == 1
        assert store._one("SELECT count(*) FROM sk_checkpoint")[0] == 1
        assert checksum != sha256(forged_body).hexdigest()
        assert store.release(lease)
