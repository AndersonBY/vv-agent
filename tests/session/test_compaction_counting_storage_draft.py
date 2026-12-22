"""Draft A17 producer publication and cold replay on real SQL stores."""

import json
import multiprocessing
import traceback
from contextlib import nullcontext
from dataclasses import replace
from unittest.mock import patch

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import _token_counting as counting
from vv_agent.kernel._boundary_hydration import hydrate_and_fold_records
from vv_agent.kernel._content import (
    ContentRef,
    ContentUnavailable,
    ExportContentMode,
    ExportDocument,
    InvalidExport,
    Principal,
    SessionHead,
)
from vv_agent.kernel._content_publication import COUNTING_EVIDENCE
from vv_agent.kernel._content_runtime import SessionContentWriter, content_key_provider_for
from vv_agent.kernel._content_sql import CoreSQLContentStore
from vv_agent.kernel._hydration import IntegrityFailure, MissingContentLink
from vv_agent.kernel._records import InboxItem, SessionSpec, digest, make_record
from vv_agent.kernel._reducer import TransitionError
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.kernel._store import Conflict, Lease, SessionStore
from vv_agent.llm.scripted import ScriptStep
from vv_agent.microcompaction import MicrocompactionPolicy
from vv_agent.session import _compaction_counting as draft
from vv_agent.session.context import project_context
from vv_agent.session.deletion import SessionDeletionStore
from vv_agent.session.export import export_session
from vv_agent.session.kernel import _Driver, drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresContentStore, PostgresStore
from vv_agent.session.projection import hydration_for_session_store
from vv_agent.session.reducer import Fold
from vv_agent.session.result import project_result
from vv_agent.session.runtime import static_session_requirements
from vv_agent.session.sqlite import SQLiteContentStore, SQLiteStore
from vv_agent.types import LLMResponse, Message
from vv_agent.workspace import MemoryWorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import open_store
from .helpers import content_ref, create_fixture_session, principal, push_fixture_input, wrap_fixture_store
from .test_compaction import SUMMARY, configured, history, tool_history
from .test_compaction_counting_draft import _too_long
from .test_recovery_matrix import kill, receive


class _Interrupted(BaseException):
    pass


def _configured_draft_runtime(database, mode, *, hook=None, workspace_backend=None):
    steps: list[ScriptStep] = [LLMResponse(SUMMARY), LLMResponse("done")]
    messages = history()
    if mode == "emergency":
        steps[1:1] = [_too_long, _too_long, LLMResponse(SUMMARY)]
        messages += [Message("assistant", "tail one " * 1000), Message("assistant", "tail two " * 1000)]
    elif mode == "micro":
        steps.pop(0)
        messages = tool_history()
        messages[4:4] = messages[2:4]
    rt = configured(database, steps, **({"hook": hook} if hook is not None else {}))
    rt.config = replace(
        rt.config,
        initial_messages=messages,
        workspace_backend=MemoryWorkspaceBackend() if workspace_backend is None else workspace_backend,
    )
    rt.resolved = replace(
        rt.resolved,
        backend="deepseek",
        requested_model="deepseek-chat",
        selected_model="deepseek-chat",
        model_id="deepseek-chat",
    )
    if mode == "emergency":
        rt.memory_manager.keep_recent_messages = 3
    elif mode == "micro":
        rt.memory_manager.microcompaction_policy = MicrocompactionPolicy(keep_recent_cycles=1)
    return rt, messages


@pytest.fixture
def signed_workspace(store, database):
    signer = Ed25519LedgerSigner("a17-storage", Ed25519PrivateKey.generate())
    store.configure_input_admission(signer)
    store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
    wrapped = wrap_fixture_store(store)

    def activate(mode, *, hook=None, initial_kind="user", protect_unseen=False, workspace_backend=None):
        rt, messages = _configured_draft_runtime(database, mode, hook=hook, workspace_backend=workspace_backend)
        rt.heartbeat_store = store.heartbeat_store_factory()
        model = rt.model_binding(rt.llm, rt.resolved)
        binding = counting._draft_message_counting_binding(model)
        requirements = static_session_requirements(
            rt.agent,
            rt.config,
            rt.resolved,
            level=4,
            handler_version="1",
            extra_capabilities=(draft._tokenizer_capability(binding),),
        )
        store.configure_worker(level=4, capabilities=requirements.capabilities)
        create_fixture_session(
            wrapped,
            "s",
            attributes={
                "seed": {
                    "messages": [message.to_dict() for message in messages],
                    "shared_state": {},
                    "unseen_input_protection": protect_unseen,
                    "response_rejection": True,
                }
            },
        )
        push_fixture_input(
            wrapped,
            "s",
            InboxItem(
                "initial",
                initial_kind,
                {"content": "go"},
                feature_level=2,
                requirements=requirements,
            ),
        )
        return rt, binding

    return wrapped, signer, activate


@pytest.mark.parametrize("mode", ["summary", "emergency", "micro"])
def test_fenced_receipt_cold_reopen(store, database, signed_workspace, monkeypatch, mode):
    wrapped, signer, activate = signed_workspace
    rt, binding = activate(mode)
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)
    rows = wrapped.read("s").records
    row = next(row for row in rows if row.record.kind == "context_compacted" and row.record.payload["mode"] == mode)
    assert row.record.feature_level == 4
    ref = ContentRef.from_dict(row.record.payload[COUNTING_EVIDENCE])
    scope = ("default", "s", ref.content_id)
    assert store._rows(
        "SELECT record_seq,slot FROM sk_content_link WHERE tenant_id=%s AND session_id=%s AND content_id=%s", scope
    ) == [(row.seq, COUNTING_EVIDENCE)]
    ciphertext, locator = store._one(
        "SELECT ciphertext,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s AND content_id=%s", scope
    )
    assert locator is None and ciphertext is not None and b"observations" not in ciphertext
    hydration = hydration_for_session_store(wrapped, "s")
    evidence = hydration.read(f"record:{row.seq}", COUNTING_EVIDENCE, ref)
    assert evidence["tokenizer_binding_digest"] == digest(binding) and evidence["observations"]
    assert all(entry["input_digest"].encode() not in row.record.encode() for entry in evidence["observations"])
    batch = tuple(stored for stored in rows if stored.commit_id == row.commit_id)
    head = store.verify_ledger("s")
    with wrapped.atomic() as tx:
        replay = tx.append(
            "s",
            lease=Lease("s", "already-fenced", row.writer_epoch, 0, "default"),
            expected_seq=batch[0].seq - 1,
            commit_id=row.commit_id,
            records=tuple(stored.record for stored in batch),
        )
    assert replay.replayed and replay.record_sequences == tuple((stored.record.record_id, stored.seq) for stored in batch)
    assert store.verify_ledger("s") == head

    expected = hydrate_and_fold_records(rows, Fold, hydration)
    expected_projection = project_context(expected.fold.history, expected.state)

    monkeypatch.setattr(counting, "_CAPACITY_POLICY", {"implementation_id": "unavailable"})
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        thin = wrap_fixture_store(cold)
        with pytest.raises(UnsupportedFeatureLevel):
            thin.read("s")
        cold.configure_reader(level=4)
        assert cold.worker_level == 1 and thin.acquire("s", owner="thin", ttl_ms=30_000) is None
        reopened = thin.read("s").records
        assert reopened[row.seq - 1].record.encode() == row.record.encode()
        cold_hydration = hydration_for_session_store(thin, "s")
        replayed = hydrate_and_fold_records(reopened, Fold, cold_hydration)
        assert project_context(replayed.fold.history, replayed.state) == expected_projection
        assert replayed.fold.history[row.seq - 1].record.payload[COUNTING_EVIDENCE] == ref.to_dict()
        cold._rows("UPDATE sk_content SET ciphertext=%s WHERE content_id=%s", (b"corrupt" + ciphertext[7:], ref.content_id))
        with pytest.raises(IntegrityFailure):
            hydrate_and_fold_records(thin.read("s").records, Fold, cold_hydration)
        cold._rows("UPDATE sk_content SET ciphertext=%s WHERE content_id=%s", (ciphertext, ref.content_id))
        cold._rows("UPDATE sk_content_link SET record_seq=%s WHERE content_id=%s", (row.seq - 1, ref.content_id))
        with pytest.raises(MissingContentLink):
            hydrate_and_fold_records(thin.read("s").records, Fold, cold_hydration)


def _inline_fixture_deletion_store(store: PostgresStore | SQLiteStore, wrapped: SessionStore) -> SessionDeletionStore:
    provider = content_key_provider_for(wrapped)
    assert provider is not None
    adapter = SQLiteContentStore(store, provider) if isinstance(store, SQLiteStore) else PostgresContentStore(store, provider)
    return SessionDeletionStore(store, adapter)


def test_draft_offline_export_verifies_reader_and_counting_content(database, signed_workspace, monkeypatch):
    wrapped, signer, activate = signed_workspace
    runtime, _ = activate("summary")
    assert drive(wrapped, "s", runtime=runtime, _one_turn=True)
    rows = wrapped.read("s").records
    actor = Principal.from_dict(rows[0].record.payload["principal"])
    (receipt,) = (row for row in rows if row.record.kind == "context_compacted")
    ref = ContentRef.from_dict(receipt.record.payload[COUNTING_EVIDENCE])
    seq, chain_digest = wrapped.verify_ledger("s")
    head = SessionHead(wrapped.tenant_id, "s", seq, chain_digest, signer.bind_key().key_id)

    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        thin = wrap_fixture_store(cold)
        deletion = _inline_fixture_deletion_store(cold, thin)
        for mode in ExportContentMode:
            with pytest.raises(UnsupportedFeatureLevel, match="exceeds reader feature level"):
                export_session(thin, "s", content_mode=mode)

        cold.configure_reader(level=4)
        include = ExportContentMode.INCLUDE_CONTENT
        document = export_session(thin, "s", content_mode=include)
        (evidence,) = (line for line in document.lines if line.value.get("slot") == COUNTING_EVIDENCE)
        assert evidence.value["content_id"] == ref.content_id
        assert evidence.value["decoded_value"] == hydration_for_session_store(thin, "s").read(
            f"record:{receipt.seq}", COUNTING_EVIDENCE, ref
        )
        missing = ExportDocument(document.header, tuple(line for line in document.lines if line is not evidence))
        with pytest.raises(InvalidExport, match="does not cover every referenced content object"):
            missing.verify(head, signer)

        get = CoreSQLContentStore.get

        def read_content(content, tenant_id, session_id, requested):
            if requested == ref:
                raise ContentUnavailable("counting evidence unavailable")
            return get(content, tenant_id, session_id, requested)

        with monkeypatch.context() as unavailable:
            unavailable.setattr(CoreSQLContentStore, "get", read_content)
            with pytest.raises(ContentUnavailable, match="counting evidence unavailable"):
                export_session(thin, "s", content_mode=include)
            assert export_session(thin, "s").header.head_seq == len(rows)

        deletion.forget_session(cold.tenant_id, "s", actor=actor)
        cold.configure_reader(level=3)
        with pytest.raises(UnsupportedFeatureLevel, match="exceeds reader feature level"):
            deletion.read_skeleton(cold.tenant_id, "s")
        with pytest.raises(UnsupportedFeatureLevel, match="exceeds reader feature level"):
            export_session(thin, "s")

        cold.configure_reader(level=4)
        skeleton = deletion.read_skeleton(cold.tenant_id, "s")
        assert skeleton.tombstone is not None
        assert skeleton.records[receipt.seq - 1].record.payload[COUNTING_EVIDENCE] == ref.to_dict()
        assert export_session(thin, "s").header.chain_digest == skeleton.chain_digest


@pytest.mark.sqlite_file
def test_draft_offline_cli_verifies_live_and_forgotten_counting_ledgers(store, database, signed_workspace, tmp_path, capsys):
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    from vv_agent import cli

    wrapped, signer, activate = signed_workspace
    runtime, _ = activate("summary")
    assert drive(wrapped, "s", runtime=runtime, _one_turn=True)
    seq, head = wrapped.verify_ledger("s")
    actor = Principal.from_dict(wrapped.read("s", limit=1).records[0].record.payload["principal"])
    key = signer.bind_key()
    pem = tmp_path / "ledger.pub.pem"
    pem.write_bytes(key.private_key.public_key().public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
    args = [
        "ledger",
        "verify",
        "--sqlite",
        str(database),
        "--session",
        "s",
        "--public-key",
        f"{key.key_id}={pem}",
        "--expected-head",
        f"{seq},{head}",
    ]

    def verify() -> None:
        assert cli._main(args) == 0
        result = json.loads(capsys.readouterr().out)
        assert result["authenticity"] == "signed" and result["suffix_completeness"]
        assert result["observed_heads"] == [{"session_id": "s", "seq": seq, "digest": head}]

    verify()
    _inline_fixture_deletion_store(store, wrapped).forget_session(store.tenant_id, "s", actor=actor)
    verify()


def test_fenced_receipt_link_failure_rolls_back_signed_record_and_ciphertext(store, database, signed_workspace, monkeypatch):
    wrapped, signer, activate = signed_workspace
    rt, _ = activate("summary")
    original = SessionContentWriter.link_record
    attempted = []

    def fail_after_link(self, record_seq, ref, slot):
        original(self, record_seq, ref, slot)
        if slot == COUNTING_EVIDENCE:
            attempted.append((record_seq, ref.content_id))
            raise _Interrupted

    monkeypatch.setattr(SessionContentWriter, "link_record", fail_after_link)
    with pytest.raises(_Interrupted):
        drive(wrapped, "s", runtime=rt, _one_turn=True)
    [(seq, content_id)] = attempted

    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_reader(level=4)
        assert cold.verify_ledger("s")[0] == seq - 2  # usage in the same append rolled back
        assert cold._rows("SELECT 1 FROM sk_record WHERE seq=%s", (seq,)) == []
        assert cold._rows("SELECT 1 FROM sk_checkpoint WHERE seq=%s", (seq,)) == []
        assert cold._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (content_id,)) == []
        assert cold._rows("SELECT 1 FROM sk_content_link WHERE slot=%s", (COUNTING_EVIDENCE,)) == []


@pytest.mark.parametrize("level_three_wire", [False, True])
def test_draft_worker_never_claims_w3(store, database, signed_workspace, level_three_wire):
    wrapped, signer, _ = signed_workspace
    store.configure_reader(level=4)
    create_fixture_session(wrapped, "s")
    if level_three_wire:
        with wrapped.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id="default", session_id="s")
            actor, actor_ref = writer.service_principal("w3-provider")
            lookup = writer.put_json({"status": "pending"})
            tx.push(
                "s",
                InboxItem(
                    "w3",
                    "provider_evidence",
                    {"operation_id": "op", "attempt": 1, "request_digest": digest({}), "provider_lookup": lookup.to_dict()},
                    actor=actor,
                    target_turn_id="s/turn/1",
                    generation=0,
                    feature_level=3,
                ),
            )
            writer.link_input_actor("w3", actor_ref)
            writer.link_input("w3", lookup, "provider_lookup")
    else:
        push_fixture_input(
            wrapped,
            "s",
            InboxItem(
                "legacy",
                "user",
                {"content": "later"},
                feature_level=2,
                requirements=SessionRequirements(3, "1", ("legacy-worker",)),
            ),
        )
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_worker(level=4, capabilities=("legacy-worker",))
        assert cold.read("s").head_seq == 1
        assert cold.acquire("s", owner="draft", ttl_ms=30_000) is None
        assert cold.claim_runnable(owner="draft", ttl_ms=30_000, work_kinds=("drive",)) == ()
        assert cold.lease_status("s")[1:] == (0, 0)
        stored = cold.read_input("s", "w3" if level_three_wire else "legacy")
        assert stored is not None
        replay = replace(stored.item, admission_proof=None)
        before = cold.verify_ledger("s"), cold.read("s").inbox_seq
        with cold.atomic() as tx:
            assert tx.push("s", replay).replayed
            assert tx.push_many("s", (replay,))[0].replayed
        with pytest.raises(UnsupportedFeatureLevel, match="publish inputs to a W3 session"), cold.atomic() as tx:
            tx.push("s", InboxItem("new", "control", {"action": "close"}, actor=principal()))
        assert (cold.verify_ledger("s"), cold.read("s").inbox_seq) == before


@pytest.mark.parametrize("level_three_wire", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_draft_input_publication_rejects_w3_and_rolls_back(store, database, signed_workspace, level_three_wire, batch):
    wrapped, signer, _ = signed_workspace
    store.configure_worker(level=4, capabilities=("legacy-worker",))
    create_fixture_session(wrapped, "s")
    before = store.verify_ledger("s"), store.read("s").inbox_seq
    attempted = []
    with pytest.raises(UnsupportedFeatureLevel, match="cannot publish W3 inputs"), wrapped.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id="default", session_id="s")
        actor, _ = writer.service_principal("unauthorized-w3-writer")
        ref = writer.put_json({"not_committed": True})
        attempted.append(ref.content_id)
        if level_three_wire:
            item = InboxItem(
                "w3",
                "provider_evidence",
                {"operation_id": "op", "attempt": 1, "request_digest": digest({}), "provider_lookup": ref.to_dict()},
                actor=actor,
                target_turn_id="s/turn/1",
                generation=0,
                feature_level=3,
            )
        else:
            item = InboxItem(
                "w3",
                "user",
                {"content": ref.to_dict()},
                actor=actor,
                feature_level=2,
                requirements=SessionRequirements(3, "1", ("legacy-worker",)),
            )
        if batch:
            ordinary = InboxItem("ordinary", "control", {"action": "close"}, actor=actor)
            tx.push_many("s", (ordinary, item))
        else:
            tx.push("s", item)
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        assert (cold.verify_ledger("s"), cold.read("s").inbox_seq) == before
        assert cold._rows("SELECT 1 FROM sk_inbox") == []
        assert cold._rows("SELECT 1 FROM sk_content WHERE content_id=%s", (attempted[0],)) == []


def test_draft_create_rejects_w3_but_preserves_exact_replay(store, database, signed_workspace):
    _, signer, _ = signed_workspace
    store.configure_reader(level=4)
    spec = SessionSpec(
        "legacy",
        principal(),
        content_ref("workspace"),
        attributes=content_ref("attributes"),
        feature_level=2,
        bootstrap=SessionRequirements(3, "1", ("legacy-worker",)),
    )
    with store.atomic() as tx:
        original = tx.create(spec, consumers=("effects",))
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_worker(level=4, capabilities=("legacy-worker",))
        head = cold.verify_ledger("legacy")
        with cold.atomic() as tx:
            with pytest.raises(UnsupportedFeatureLevel, match="cannot create a W3 session"):
                tx.create(replace(spec, session_id="forbidden"), consumers=("effects",))
            assert tx.create(spec, consumers=("effects",)) == replace(original, replayed=True)
        assert cold.verify_ledger("legacy") == head
        for table in ("sk_session", "sk_record", "sk_commit", "sk_checkpoint", "sk_consumer"):
            assert cold._rows(f"SELECT 1 FROM {table} WHERE session_id='forbidden'") == []


def test_active_cut_requires_the_tokenizer_and_lower_next_turn_hands_off(store, database, signed_workspace, monkeypatch):
    wrapped, signer, activate = signed_workspace

    def stop_after_compaction(point, record):
        if point == "after_commit" and record is not None and record.kind == "context_compacted":
            raise _Interrupted

    rt, binding = activate("summary", hook=stop_after_compaction)
    with pytest.raises(_Interrupted):
        drive(wrapped, "s", runtime=rt, _one_turn=True)
    inherited = store.worker_supports.capabilities
    plain = tuple(capability for capability in inherited if capability != draft._tokenizer_capability(binding))

    def resume(cold, response):
        resumed = configured(database, [response])
        resumed.resolved = rt.resolved
        resumed.config = replace(rt.config, initial_messages=[])
        resumed.heartbeat_store = cold.heartbeat_store_factory()
        return resumed

    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_worker(level=4, capabilities=inherited)
        thin = wrap_fixture_store(cold)
        cut = thin.read("s")
        compacted = cut.records[-1].record
        assert compacted.kind == "context_compacted"
        lease = cold.acquire("s", owner="forgery-attempt", ttl_ms=30_000)
        assert lease is not None
        forged = make_record(
            "context_compacted",
            session_id="s",
            turn_id=compacted.turn_id,
            payload=compacted.payload | {"source_digest": "0" * 64},
            feature_level=4,
        )
        as_level_one = make_record(
            "context_compacted",
            session_id="s",
            turn_id=compacted.turn_id,
            payload={key: value for key, value in forged.payload.items() if key != COUNTING_EVIDENCE},
        )
        with pytest.raises(TransitionError, match="evidence captured for this publication"), thin.atomic() as tx:
            tx._stage_counting_evidence(as_level_one)
        with pytest.raises(Conflict, match="requires fresh fenced counting evidence"), cold.atomic() as tx:
            tx.append("s", lease=lease, expected_seq=cut.head_seq, commit_id="forged", records=(forged,))
        cold.release(lease)
        with monkeypatch.context() as unavailable:
            unavailable.setattr(counting, "_CAPACITY_POLICY", {"implementation_id": "unavailable"})
            with pytest.raises(ValueError, match="cannot reproduce the frozen tokenizer binding"):
                drive(thin, "s", runtime=resume(cold, LLMResponse("first")), _one_turn=True, failure_backoff_ms=1)
            assert thin.read("s").head_seq == cut.head_seq
        assert drive(thin, "s", runtime=resume(cold, LLMResponse("first")), _one_turn=True)
        assert project_result(thin, "s", "s/turn/initial").final_output == "first"
        push_fixture_input(
            thin,
            "s",
            InboxItem(
                "next", "follow_up", {"content": "continue"}, feature_level=2, requirements=SessionRequirements(2, "1", plain)
            ),
        )

    monkeypatch.setattr(counting, "_CAPACITY_POLICY", {"implementation_id": "unavailable"})
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_worker(level=2, capabilities=plain)
        before = cold.lease_status("s")
        assert cold.acquire("s", owner="older", ttl_ms=30_000) is None
        assert cold.claim_runnable(owner="older", ttl_ms=30_000, work_kinds=("drive",)) == ()
        assert cold.lease_status("s") == before
        cold.configure_worker(level=4, capabilities=plain)
        thin = wrap_fixture_store(cold)
        assert cold._one("SELECT level FROM sk_session WHERE session_id='s'")[0] == 4
        assert drive(thin, "s", runtime=resume(cold, LLMResponse("second")), _one_turn=True)
        assert project_result(thin, "s", "s/turn/next").final_output == "second"
        second = [row.record for row in thin.read("s").records if row.record.turn_id == "s/turn/next"]
        assert [record.payload["requirements"]["level"] for record in second if record.kind == "turn_started"] == [2]
        assert sum(record.kind == "op_started" for record in second) == 1


def test_noncompacting_turn_retains_admission_floor_for_lower_follow_up(store, database, signed_workspace):
    wrapped, signer, activate = signed_workspace
    rt, binding = activate("summary")
    rt.memory_manager.compact_threshold = 999_999
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)
    push_fixture_input(
        wrapped,
        "s",
        InboxItem("lower", "follow_up", {"content": "next"}, feature_level=2, requirements=SessionRequirements(2, "1", ())),
    )

    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_reader(level=4)
        records = cold.read("s").records
        assert all(row.record.feature_level <= 2 for row in records)
        start = next(row.record for row in records if row.record.kind == "turn_started")
        assert start.payload["requirements"]["level"] == 4
        assert start.payload["tokenizer_binding"] == binding
        with cold._transaction():
            row = cold._lock("s")
            routing = cold._require_routing_cache("s", row)
        assert routing.route_level == 2 and routing.requirements == SessionRequirements(4, "1", ())
        assert cold._one("SELECT level FROM sk_session WHERE session_id='s'")[0] == 4
        cold.configure_worker(level=2)
        cold.configure_reader(level=2)
        before = cold.lease_status("s")
        assert cold.acquire("s", owner="older", ttl_ms=30_000) is None
        assert cold.claim_runnable(owner="older", ttl_ms=30_000, work_kinds=("drive",)) == ()
        assert cold.lease_status("s") == before


def test_warm_reuse_rejects_changed_counting_ciphertext_before_dispatch(store, database, signed_workspace, monkeypatch):
    wrapped, _, activate = signed_workspace
    rt, _ = activate("summary")
    step = _Driver.step
    tampered_at = []

    def corrupt_before_next_step(driver):
        prefix = driver._logical_prefix
        if prefix is not None and not tampered_at:
            compacted = next((row for row in prefix.raw_records if row.record.feature_level == 4), None)
            if compacted is not None:
                assert len(prefix.raw_records) == len(driver.records)
                ref = ContentRef.from_dict(compacted.record.payload[COUNTING_EVIDENCE])
                key = ("default", "s", f"record:{compacted.seq}", COUNTING_EVIDENCE, ref)
                assert key in driver._logical_prefix_fingerprints
                ciphertext = store._one("SELECT ciphertext FROM sk_content WHERE content_id=%s", (ref.content_id,))[0]
                store._rows(
                    "UPDATE sk_content SET ciphertext=%s WHERE content_id=%s", (b"corrupt" + ciphertext[7:], ref.content_id)
                )
                tampered_at.append(driver.records[-1].seq)
        return step(driver)

    monkeypatch.setattr(_Driver, "step", corrupt_before_next_step)
    with pytest.raises(IntegrityFailure, match="content frame changed"):
        drive(wrapped, "s", runtime=rt, _one_turn=True)
    [head] = tampered_at
    assert store.verify_ledger("s")[0] == head
    assert sum(row.record.kind == "op_started" for row in store.read("s").records) == 1


def test_ready_input_clock_cut_retries_admission_before_dispatch(store, database, signed_workspace, monkeypatch):
    wrapped, _, activate = signed_workspace
    now, ready = 50_000, 50_001
    monkeypatch.setattr(type(store), "clock_sql", str(now))
    candidates = []

    def advance_after_turn_selection(point, record):
        if point == "before_commit" and record is not None and record.kind == "turn_started":
            candidates.append(record.turn_id)
            if record.turn_id == "s/turn/initial":
                assert store._now() == now
                monkeypatch.setattr(type(store), "clock_sql", str(ready))

    rt, _ = activate("summary", hook=advance_after_turn_selection, initial_kind="follow_up")
    rt.memory_manager.compact_threshold = 999_999
    push_fixture_input(
        wrapped,
        "s",
        InboxItem(
            "late",
            "user",
            {"content": "priority work"},
            available_ms=ready,
            feature_level=2,
            requirements=SessionRequirements(2, "1", store.worker_supports.capabilities),
        ),
    )
    assert [stored.item.input_id for stored in store.peek_inbox("s")] == ["initial"]
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)

    assert candidates == ["s/turn/initial", "s/turn/late"]
    rows = wrapped.read("s").records
    assert [row.record.turn_id for row in rows if row.record.kind == "turn_started"] == ["s/turn/late"]
    assert [row.record.turn_id for row in rows if row.record.kind == "op_started"] == ["s/turn/late"]


def test_cold_historical_result_replays_protected_compaction(store, database, signed_workspace, monkeypatch):
    wrapped, signer, activate = signed_workspace
    rt, binding = activate("summary", protect_unseen=True)
    bound = SessionRequirements(4, "1", store.worker_supports.capabilities)

    def follow_up(input_id, requirements):
        push_fixture_input(
            wrapped,
            "s",
            InboxItem(input_id, "follow_up", {"content": input_id}, feature_level=2, requirements=requirements),
        )

    # A primary result must cover the imported history before it can be summarized.
    rt.memory_manager.compact_threshold = 999_999
    rt.llm.steps[:] = [LLMResponse("first")]
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)

    follow_up("compacted", bound)
    rt.config = replace(rt.config, initial_messages=[])
    rt.memory_manager.compact_threshold = 1000
    rt.llm.steps[:] = [LLMResponse(SUMMARY), LLMResponse("second")]
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)
    turn_id = "s/turn/compacted"
    rows = wrapped.read("s").records
    compaction = next(row.record for row in rows if row.record.kind == "context_compacted")
    assert (compaction.turn_id, compaction.feature_level) == (turn_id, 4)
    expected = project_result(wrapped, "s", turn_id)
    assert expected.final_output == "second"

    follow_up(
        "current",
        SessionRequirements(2, "1", tuple(cap for cap in bound.capabilities if cap != draft._tokenizer_capability(binding))),
    )
    rt.llm.steps[:] = [LLMResponse("third")]
    assert drive(wrapped, "s", runtime=rt, _one_turn=True)

    monkeypatch.setattr(counting, "_CAPACITY_POLICY", {"implementation_id": "unavailable"})
    with open_store(database, allow_unsigned=False) as cold:
        cold.configure_input_admission(signer)
        cold.configure_reader(level=4)
        result = project_result(wrap_fixture_store(cold), "s", turn_id)
        assert result.final_output == expected.final_output
        assert result.raw_result.messages == expected.raw_result.messages


def _committed_context_digest(store):
    rows = store.read("s").records
    result = hydrate_and_fold_records(rows, Fold, hydration_for_session_store(store, "s"))
    return digest([message.to_dict() for message in project_context(result.fold.history, result.state)])


def _crash_compaction_worker(database, workspace, mode, key_bytes, capabilities, cut_kind, pipe):
    def stop_at_commit(point, record):
        if point != "after_commit" or record is None or record.kind != cut_kind:
            return
        if cut_kind == "context_compacted" and record.payload["mode"] != mode:
            return
        pipe.send(("barrier", record.record_id))
        pipe.recv()

    try:
        with open_store(database, allow_unsigned=False) as store:
            store.configure_input_admission(Ed25519LedgerSigner("a17-storage", Ed25519PrivateKey.from_private_bytes(key_bytes)))
            store.configure_worker(level=4, capabilities=capabilities)
            rt, _ = _configured_draft_runtime(
                database, mode, hook=stop_at_commit, workspace_backend=LocalWorkspaceBackend(workspace)
            )
            rt.heartbeat_store = store.heartbeat_store_factory()
            drive(wrap_fixture_store(store), "s", runtime=rt, _one_turn=True)
        pipe.send(("error", "writer completed without reaching its durable cut"))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


def _resume_compaction_worker(database, workspace, mode, key_bytes, capabilities, active, pipe):
    calls = []

    def respond(text):
        def respond_on_dispatch(request):
            calls.append(request.metadata["purpose"])
            return LLMResponse(text)

        return respond_on_dispatch

    tokenizer = nullcontext() if active else patch.object(counting, "_CAPACITY_POLICY", {"implementation_id": "unavailable"})
    try:
        with open_store(database, allow_unsigned=False) as store, tokenizer:
            store.configure_input_admission(Ed25519LedgerSigner("a17-storage", Ed25519PrivateKey.from_private_bytes(key_bytes)))
            store.configure_worker(level=4, capabilities=capabilities)
            wrapped = wrap_fixture_store(store)
            projection = _committed_context_digest(wrapped)
            rt, _ = _configured_draft_runtime(database, mode, workspace_backend=LocalWorkspaceBackend(workspace))
            rt.config = replace(rt.config, initial_messages=[])
            rt.heartbeat_store = store.heartbeat_store_factory()
            rt.llm.steps[:] = ([respond("done")] if active else []) + [respond("next worker")]
            if active:
                assert drive(wrapped, "s", runtime=rt, _one_turn=True)
                assert project_result(wrapped, "s", "s/turn/initial").final_output == "done"
            # The active turn above verifies its original frozen memory policy.
            rt.memory_manager.compact_threshold = 999_999
            assert drive(wrapped, "s", runtime=rt, _one_turn=True)
            assert not rt.llm.steps
        pipe.send(("done", (projection, calls)))
    except Exception:
        pipe.send(("error", traceback.format_exc()))
    finally:
        pipe.close()


@pytest.mark.parametrize("mode", ["summary", "emergency", "micro"])
@pytest.mark.parametrize("cut_kind", ["context_compacted", "turn_ended"])
def test_draft_counting_worker_kill_and_independent_handoff(store, database, signed_workspace, tmp_path, mode, cut_kind):
    wrapped, signer, activate = signed_workspace
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    _, binding = activate(mode, workspace_backend=LocalWorkspaceBackend(workspace))
    capabilities = store.worker_supports.capabilities
    plain = tuple(tag for tag in capabilities if tag != draft._tokenizer_capability(binding))
    key_bytes = signer.bind_key().private_key.private_bytes_raw()
    ctx = multiprocessing.get_context("spawn")
    pipe, child = ctx.Pipe()
    writer = ctx.Process(
        target=_crash_compaction_worker, args=(database, workspace, mode, key_bytes, capabilities, cut_kind, child)
    )
    writer.start()
    child.close()
    try:
        cut_id = receive(pipe, "barrier", timeout=45)
        recorded = wrapped.read("s").records
        assert recorded[-1].record.record_id == cut_id
        receipt = next(row for row in recorded if row.record.kind == "context_compacted" and row.record.payload["mode"] == mode)
        assert receipt.record.feature_level == 4
        if cut_kind == "context_compacted":
            assert receipt.record.record_id == cut_id
        projection = _committed_context_digest(wrapped)
        prior_head = store.verify_ledger("s")
    finally:
        if writer.is_alive():
            kill(writer, pipe, database)
        else:
            pipe.close()
    assert writer.exitcode is not None and writer.exitcode < 0
    assert store.verify_ledger("s") == prior_head

    push_fixture_input(
        wrapped,
        "s",
        InboxItem(
            "next",
            "follow_up",
            {"content": "continue"},
            feature_level=2,
            requirements=SessionRequirements(2, "1", plain),
        ),
    )
    active = cut_kind == "context_compacted"
    pipe, child = ctx.Pipe()
    successor = ctx.Process(
        target=_resume_compaction_worker,
        args=(database, workspace, mode, key_bytes, capabilities if active else plain, active, child),
    )
    successor.start()
    child.close()
    try:
        successor_projection, calls = receive(pipe, "done", timeout=45)
        successor.join(10)
        assert successor.exitcode == 0
    finally:
        if successor.is_alive():
            kill(successor, pipe, database)
        else:
            pipe.close()
    assert successor_projection == projection
    assert calls == ["primary"] * (2 if active else 1)

    rows = wrapped.read("s").records
    assert tuple(row.record.encode() for row in rows[: len(recorded)]) == tuple(row.record.encode() for row in recorded)
    assert sum(row.record.feature_level == 4 for row in rows) == sum(row.record.feature_level == 4 for row in recorded)
    newly_dispatched = [row for row in rows[len(recorded) :] if row.record.kind == "op_started"]
    assert [row.record.turn_id for row in newly_dispatched] == (["s/turn/initial"] if active else []) + ["s/turn/next"]
    assert all(row.writer_epoch > receipt.writer_epoch for row in newly_dispatched)
    assert project_result(wrapped, "s", "s/turn/initial").final_output == "done"
    assert project_result(wrapped, "s", "s/turn/next").final_output == "next worker"
