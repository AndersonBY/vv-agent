"""Capture and independently verify A17 receipts on the locked release pair.

Verify the historical Contract 41.1 capture with its archived Python and Contract source revisions.
"""

from __future__ import annotations

import argparse
import base64
import hmac
import importlib
import json
import subprocess
import sys
from collections.abc import Generator
from contextlib import closing, contextmanager
from copy import deepcopy
from functools import cache, partial
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

if __package__:
    from .contract_snapshot import check_lock
else:
    from contract_snapshot import check_lock

ROOT = Path(__file__).resolve().parents[1]
MODES = ("summary", "emergency", "micro")
SLOT = "counting_evidence"
SCHEMA = "vv-agent.session-compaction-counting-producer-capture.v1"
# These releases retain the same level-4 A17 vectors and receipt semantics.
CAPTURE_CONTRACT_VERSIONS = frozenset(
    {"42.0.0", "43.0.0", "43.0.1", "43.0.2", "44.0.0", "44.1.0", "44.2.0", "45.0.0", "45.1.0", "46.0.0", "46.0.1"}
)
KEY_ID = "vv-agent-a17-capture-fixture-ed25519-v1"
PUBLIC_KEY = "TXinInq+fAvZvAI2Mc0jtcJsCNTjeQ2GAJ39k7VgC8E="
FIXTURE_BLOCKS_PER_MODE = 1024


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def bytes_fact(raw: bytes) -> dict[str, str]:
    return {"bytes_base64": base64.b64encode(raw).decode(), "sha256": sha256(raw).hexdigest()}


def count_preimage(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"domain": "vv-agent/S1/compaction-count-input", "framing_version": 1, "messages": messages}


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(message)


def capture_identity(contract: Path, source_revision: str) -> dict[str, str]:
    require(source_revision == git(ROOT, "rev-parse", "HEAD"), "capture requires the exact Python HEAD revision")
    require(not git(ROOT, "status", "--porcelain", "--untracked-files=all"), "dirty Python checkout")
    require(not git(contract, "status", "--porcelain", "--untracked-files=all"), "dirty Contract checkout")
    locked = check_lock(ROOT, "contract.lock.json", source=contract)
    require(locked["contract_version"] in CAPTURE_CONTRACT_VERSIONS, "capture requires a reviewed Contract lock for A17")
    release = locked["contract_revision"]
    execution = git(contract, "rev-parse", "HEAD")
    # check_lock has already verified ancestry and compared all fixture bytes.
    if execution != release:
        differences = git(contract, "diff", "--no-renames", "--name-only", release, execution, "--").splitlines()
        require(
            set(differences) <= {"support-matrix.json"}, "Contract execution differs from the release outside adoption metadata"
        )
    return {
        "contract_version": locked["contract_version"],
        "contract_revision": execution,
        "contract_release_revision": release,
        "contract_manifest_sha256": locked["manifest_sha256"],
        "source_revision": source_revision,
        "source_tree": git(ROOT, "rev-parse", f"{source_revision}^{{tree}}"),
        "generator_revision": source_revision,
    }


@contextmanager
def observe_counts():
    from vv_agent.kernel import _compaction_counting as core
    from vv_agent.kernel._message_values import Message
    from vv_agent.kernel._token_count import TokenCount

    original_capture = core._capture_counts
    original_checks = core._counting_checks
    observations: dict[str, list[tuple[list[dict[str, Any]], int]]] = {}

    def capture(fold, record, factory):
        observed = observations.setdefault(record.record_id, [])
        require(not observed, "a receipt was captured twice")

        def checks(*args):
            binding, model, steps = original_checks(*args)

            def observe() -> Generator[TokenCount, int, list[Message] | None]:
                try:
                    try:
                        request = next(steps)
                        while True:
                            messages = request.messages if isinstance(request.messages, list) else [request.messages]
                            tokens = yield request
                            observed.append(([message.to_dict() for message in messages], tokens))
                            request = steps.send(tokens)
                    except StopIteration as done:
                        return done.value
                finally:
                    steps.close()

            return binding, model, observe()

        with patch.object(core, "_counting_checks", checks):
            return original_capture(fold, record, factory)

    with patch.object(core, "_capture_counts", capture):
        yield observations


def run_producer(directory: Path, mode: str, key: Ed25519PrivateKey) -> dict[str, Any]:
    from s1_fixture_values import (
        create_fixture_session,
        deterministic_content_secrets,
        fixture_key_provider,
        push_fixture_input,
        wrap_fixture_store,
    )
    from session_kernel_fixtures import NOW, FixedDatetime, Fixtures, _FixtureClock, independent_bytes

    from tests.session.test_compaction_counting_storage_draft import _configured_draft_runtime
    from vv_agent._token_counting import _draft_message_counting_binding
    from vv_agent.budget import BudgetEvaluator
    from vv_agent.kernel._compaction_counting import _tokenizer_capability
    from vv_agent.kernel._content import ContentRef
    from vv_agent.kernel._records import InboxItem
    from vv_agent.session import content_store
    from vv_agent.session.kernel import drive
    from vv_agent.session.ledger import Ed25519LedgerSigner
    from vv_agent.session.projection import hydration_for_session_store
    from vv_agent.session.runtime import static_session_requirements
    from vv_agent.session.sqlite import SQLiteStore

    database = directory / f"{mode}.sqlite"
    session = f"fixture/a17/{mode}"
    clock = _FixtureClock(Mock(spec=Fixtures, clock=NOW))
    with (
        SQLiteStore.standalone(str(database), clock=clock) as store,
        closing(fixture_key_provider(directory / f"{mode}.keys.sqlite")) as provider,
        deterministic_content_secrets(),
        patch("vv_agent.prompt.builder.datetime", FixedDatetime),
        patch("vv_agent.session.kernel.BudgetEvaluator", partial(BudgetEvaluator, clock_ns=clock.monotonic_ns)),
    ):
        offset = MODES.index(mode) * FIXTURE_BLOCKS_PER_MODE
        if offset:
            content_store.secrets.token_bytes(offset * 32)
        store.install_schema()
        store.configure_input_admission(Ed25519LedgerSigner(KEY_ID, key))
        store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
        wrapped = wrap_fixture_store(store, provider)
        runtime, seed = _configured_draft_runtime(database, mode)
        runtime.clock = clock
        runtime.heartbeat_store = store.heartbeat_store_factory()
        binding = _draft_message_counting_binding(runtime.model_binding(runtime.llm, runtime.resolved))
        requirements = static_session_requirements(
            runtime.agent,
            runtime.config,
            runtime.resolved,
            level=4,
            handler_version="1",
            extra_capabilities=(_tokenizer_capability(binding),),
        )
        store.configure_worker(level=4, capabilities=requirements.capabilities)
        create_fixture_session(
            wrapped,
            session,
            attributes={
                "seed": {
                    "messages": [message.to_dict() for message in seed],
                    "shared_state": {},
                    "unseen_input_protection": False,
                    "response_rejection": True,
                }
            },
            workspace="/fixture/a17",
            subject_id="fixture/a17",
        )
        push_fixture_input(
            wrapped,
            session,
            InboxItem("initial", "user", {"content": "go"}, feature_level=2, requirements=requirements),
        )
        with observe_counts() as observed:
            require(drive(wrapped, session, runtime=runtime, _one_turn=True), f"{mode} drive failed")
        require(store._ledger_integrity_mode() == "signed", "fixture ledger is not signed")
        store.verify_ledger(session)
        rows = store.read(session).records
        [receipt] = [row for row in rows if row.record.kind == "context_compacted" and row.record.payload["mode"] == mode]
        require(receipt.record.feature_level == 4, "receipt did not commit at level 4")
        prefix = rows[: receipt.seq]
        [start] = [row for row in prefix if row.record.kind == "turn_started" and row.record.turn_id == receipt.record.turn_id]
        binding = start.record.payload["tokenizer_binding"]
        ref = ContentRef.from_dict(receipt.record.payload[SLOT])
        owner = f"record:{receipt.seq}"
        tenant = store.tenant_id
        [link] = store._rows(
            "SELECT record_seq,slot FROM sk_content_link WHERE tenant_id=%s AND session_id=%s AND content_id=%s",
            (tenant, session, ref.content_id),
        )
        require(link == (receipt.seq, SLOT), "committed SQL owner link differs from the receipt")
        ciphertext, locator = store._one(
            "SELECT ciphertext,object_locator FROM sk_content WHERE tenant_id=%s AND session_id=%s AND content_id=%s",
            (tenant, session, ref.content_id),
        )
        reader = hydration_for_session_store(wrapped, session).reader
        retained_body = reader.read(tenant, session, owner, SLOT, ref)
        require(ciphertext is not None and ciphertext != retained_body and locator is None, "evidence is not inline ciphertext")
        body = json.loads(retained_body)
        chain, key_id, signature, signed_ms = store._one(
            "SELECT chain_digest,key_id,signature,signed_ms FROM sk_checkpoint WHERE tenant_id=%s AND session_id=%s AND seq=%s",
            (tenant, session, receipt.seq),
        )
        measured = observed[receipt.record.record_id]
        wires = [row.record.to_dict() for row in prefix]
        wire_bytes = independent_bytes(wires)
        require(wire_bytes == [row.record.encode() for row in prefix], "record bytes differ from independent JCS")
        binding_raw, body_raw, *request_bytes = independent_bytes(
            [binding, body, *(count_preimage(messages) for messages, _ in measured)]
        )
        require(body_raw == retained_body, "owner content differs from independent JCS")
        unique, request_order = {}, []
        for (messages, tokens), raw in zip(measured, request_bytes, strict=True):
            jcs = bytes_fact(raw)
            digest = jcs["sha256"]
            request_order.append(digest)
            previous = unique.setdefault(digest, {"input_digest": digest, "messages": messages, "tokens": tokens, "jcs": jcs})
            require(previous["tokens"] == tokens, "observed duplicate count disagrees")
        require(
            {item["input_digest"]: item["tokens"] for item in body["observations"]}
            == {digest: item["tokens"] for digest, item in unique.items()},
            "committed observations differ from actual reducer counts",
        )
        return {
            "owner": {
                "tenant_id": tenant,
                "session_id": session,
                "record_seq": receipt.seq,
                "record_id": receipt.record.record_id,
                "owner": owner,
                "slot": SLOT,
                "ref": ref.to_dict(),
            },
            "turn_started_seq": start.seq,
            "tokenizer_binding": binding,
            "binding_jcs": bytes_fact(binding_raw),
            "count_requests": list(unique.values()),
            "request_order": request_order,
            "body": body,
            "body_jcs": bytes_fact(retained_body),
            "ciphertext_sha256": sha256(ciphertext).hexdigest(),
            "ledger_prefix": [{"seq": row.seq, **bytes_fact(raw)} for row, raw in zip(prefix, wire_bytes, strict=True)],
            "checkpoint": {
                "seq": receipt.seq,
                "chain_digest": chain,
                "key_id": key_id,
                "signed_ms": signed_ms,
                "signature": base64.b64encode(signature).decode(),
            },
        }


def generate(contract: Path, source_revision: str) -> dict[str, Any]:
    import vv_agent

    require(Path(vv_agent.__file__).resolve().is_relative_to(ROOT / "src"), "use this checkout's src directory on PYTHONPATH")
    identity = capture_identity(contract, source_revision)
    key = Ed25519PrivateKey.from_private_bytes(sha256(b"public test-only vv-agent A17 capture fixture signer v1").digest())
    with TemporaryDirectory(prefix="vva-a17-capture-") as temp:
        modes = {mode: run_producer(Path(temp), mode, key) for mode in MODES}
    return {
        "schema_version": SCHEMA,
        "contract_version": identity.pop("contract_version"),
        "status": "producer-captured",
        "provenance": {
            "producer_capture": True,
            "adoption_evidence": False,
            "producer_repository": "https://github.com/AndersonBY/vv-agent",
            **identity,
            "source_worktree_dirty": False,
            "input_origin": "synthetic deterministic fixture",
            "ledger_authority": "public test-only Ed25519 fixture signer",
            "store": "SQLite file",
            "fixture_content_randomness": "S1 public fixture sequence with a distinct per-mode offset",
            "vv_llm_version": version("vv-llm"),
            "capacity_method": "utf8_estimate",
        },
        "signer": {"key_id": KEY_ID, "public_key": base64.b64encode(key.public_key().public_bytes_raw()).decode()},
        "modes": modes,
    }


@cache
def contract_validator(contract: Path):
    scripts = contract / "scripts"
    sys.path.insert(0, str(scripts))
    validator = importlib.import_module("session_validation")
    path = validator.__file__
    require(path is not None and Path(path).resolve() == scripts / "session_validation.py", "wrong Contract validator")
    return validator


def verify_capture(contract: Path, capture: dict[str, Any]) -> None:
    require(capture["schema_version"] == SCHEMA and capture["status"] == "producer-captured", "capture format/provenance")
    provenance = capture["provenance"]
    require(
        provenance["producer_capture"] is True
        and provenance["adoption_evidence"] is False
        and provenance["source_worktree_dirty"] is False,
        "capture provenance",
    )
    identity = capture_identity(contract, provenance["source_revision"])
    require(capture["contract_version"] == identity.pop("contract_version"), "wrong Contract version")
    for name, expected in identity.items():
        require(provenance.get(name) == expected, f"capture provenance mismatch: {name}")
    validator = contract_validator(contract)
    require(set(capture["modes"]) == set(MODES), "capture mode coverage")
    signer = capture["signer"]
    require(signer == {"key_id": KEY_ID, "public_key": PUBLIC_KEY}, "unexpected fixture signer")
    public = Ed25519PublicKey.from_public_bytes(base64.b64decode(PUBLIC_KEY, validate=True))
    for mode in MODES:
        item = capture["modes"][mode]
        owner, checkpoint, rows = item["owner"], item["checkpoint"], item["ledger_prefix"]
        sid, tenant = owner["session_id"], owner["tenant_id"]
        require(sid == f"fixture/a17/{mode}" and tenant == "default", "expected synthetic fixture scope")
        record_bytes = [validator.decode(row) for row in rows]
        wires = [validator.strict_json_loads(raw.decode("utf-8")) for raw in record_bytes]
        codec = validator.Codec(contract, wires)
        request_preimages = [count_preimage(row["messages"]) for row in item["count_requests"]]
        checkpoint_message = {name: value for name, value in checkpoint.items() if name != "signature"} | {
            "domain": "vv-agent/S1/checkpoint",
            "tenant_id": tenant,
            "session_id": sid,
        }
        binding_raw, body_raw, checkpoint_raw, *rest = validator.jcs_batch(
            contract, [item["tokenizer_binding"], item["body"], checkpoint_message, *request_preimages, *wires]
        )
        request_raw = rest[: len(request_preimages)]
        require(rest[len(request_preimages) :] == record_bytes, "prefix record JCS")
        require(
            bytes_fact(binding_raw) == item["binding_jcs"] and bytes_fact(body_raw) == item["body_jcs"], "binding or body JCS"
        )
        chain = validator.initial_chain(tenant, sid)
        for seq, (row, wire) in enumerate(zip(rows, wires, strict=True), 1):
            require(row["seq"] == seq and wire["session_id"] == sid, "authenticated prefix sequence or scope")
            codec.validate(wire)
            chain = validator.frame_chain(chain, seq, row["sha256"])
        require(checkpoint["seq"] == len(rows) and checkpoint["chain_digest"] == chain, "checkpoint chain")
        require(checkpoint["key_id"] == signer["key_id"], "checkpoint key")
        try:
            public.verify(base64.b64decode(checkpoint["signature"], validate=True), checkpoint_raw)
        except InvalidSignature as exc:
            raise ValueError("fixture checkpoint signature") from exc
        receipt = wires[-1]
        require(
            owner["record_seq"] == len(rows)
            and owner["owner"] == f"record:{len(rows)}"
            and owner["record_id"] == receipt["record_id"]
            and owner["slot"] == SLOT
            and receipt["kind"] == "context_compacted"
            and receipt["feature_level"] == 4
            and receipt["payload"]["mode"] == mode
            and receipt["payload"][SLOT] == owner["ref"],
            "receipt owner or scope",
        )
        require(owner["ref"]["size"] == len(body_raw), "owner evidence size")
        # Independently derive only the public data-key fixture after its ID and wrapping nonce.
        offset = MODES.index(mode) * FIXTURE_BLOCKS_PER_MODE
        expected_id = base64.urlsafe_b64encode(sha256(f"vv-agent-s1-fixture-content:{offset + 1}".encode()).digest()).decode()
        require(owner["ref"]["key_id"] == "key_" + expected_id.rstrip("="), "owner fixture key identifier")
        fixture_data_key = sha256(f"vv-agent-s1-fixture-content:{offset + 3}".encode()).digest()
        mac_frame = validator.jcs_bytes(
            contract,
            {
                "domain": "vv-agent/S1/content-mac",
                "framing_version": 1,
                "purpose": "content-ref",
                "tenant_id": tenant,
                "session_id": sid,
            },
        )
        expected_mac = hmac.new(fixture_data_key, mac_frame + b"\0" + body_raw, "sha256").hexdigest()
        require(hmac.compare_digest(owner["ref"]["mac"], expected_mac), "owner evidence MAC")
        require(0 < item["turn_started_seq"] < len(rows), "turn start order")
        start = wires[item["turn_started_seq"] - 1]
        require(
            start["kind"] == "turn_started"
            and start["turn_id"] == receipt["turn_id"]
            and start["payload"]["requirements"]["level"] == 4
            and start["payload"]["tokenizer_binding"] == item["tokenizer_binding"],
            "owning turn or binding",
        )
        selected = start["payload"]["input_ids"]
        require(selected == ["initial"], "owning turn selected input")
        [application] = [
            wire["payload"]
            for wire in wires[: item["turn_started_seq"] - 1]
            if wire["kind"] == "input_applied" and wire["payload"]["input"]["input_id"] == selected[0]
        ]
        inbox, proof = application["input"], application["input_proof"]
        require(
            inbox["requirements"]["level"] == 4
            and "tokenizer:" + sha256(binding_raw).hexdigest() in inbox["requirements"]["capabilities"]
            and proof["key_id"] == KEY_ID,
            "selected level-4 bound or proof",
        )
        inbox_raw = validator.jcs_bytes(contract, inbox | {"admission_proof": None})
        input_message = validator.jcs_bytes(
            contract,
            {name: value for name, value in proof.items() if name != "signature"}
            | {
                "domain": "vv-agent/S1/input",
                "tenant_id": tenant,
                "session_id": sid,
                "input_id": selected[0],
                "body_digest": sha256(inbox_raw).hexdigest(),
            },
        )
        try:
            public.verify(base64.b64decode(proof["signature"], validate=True), input_message)
        except InvalidSignature as exc:
            raise ValueError("fixture input admission signature") from exc
        totals = {}
        for row, raw in zip(item["count_requests"], request_raw, strict=True):
            fact = bytes_fact(raw)
            digest = row["input_digest"]
            require(fact == row["jcs"] and fact["sha256"] == digest, "count request preimage")
            require(digest not in totals and type(row["tokens"]) is int, "distinct measured requests")
            totals[digest] = row["tokens"]
        require(list(dict.fromkeys(item["request_order"])) == list(totals), "measured request order")
        validator.validate_counting_evidence(item["body"], codec.record_schema, sha256(binding_raw).hexdigest(), set(totals))
        require({row["input_digest"]: row["tokens"] for row in item["body"]["observations"]} == totals, "measured count mismatch")


def check_negatives(contract: Path, captured: dict[str, Any]) -> list[str]:
    cases = (
        ("owner sequence", ("owner", "record_seq"), 1, "receipt owner or scope"),
        ("owner slot", ("owner", "slot"), "evidence_manifest", "receipt owner or scope"),
        ("checkpoint signature", ("checkpoint", "signature"), base64.b64encode(bytes(64)).decode(), "signature"),
        ("logical preimage", ("count_requests", 0, "messages", 0, "content"), "changed", "count request preimage"),
        ("measured count", ("count_requests", 0, "tokens"), -1, "measured count mismatch"),
    )
    completed = []
    for name, path, replacement, expected in cases:
        altered = deepcopy(captured)
        target = altered["modes"]["summary"]
        for step in path[:-1]:
            target = target[step]
        target[path[-1]] = replacement
        try:
            verify_capture(contract, altered)
        except ValueError as exc:
            require(expected in str(exc), f"{name} rejected by the wrong check: {exc}")
        else:
            raise ValueError(f"invalid {name} was accepted")
        completed.append(name)
    changed = deepcopy(captured)
    case = changed["modes"]["summary"]
    case["body"]["observations"][0]["tokens"] += 1
    case["body_jcs"] = bytes_fact(contract_validator(contract).jcs_bytes(contract, case["body"]))
    try:
        verify_capture(contract, changed)
    except ValueError as exc:
        require("owner evidence MAC" in str(exc), f"receipt substitution rejected by the wrong check: {exc}")
    else:
        raise ValueError("invalid receipt substitution was accepted")
    return [*completed, "receipt body with recomputed JCS"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract-root", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--output", type=Path)
    actions.add_argument("--verify", type=Path)
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    contract = args.contract_root.resolve()
    if args.output is not None:
        if not args.source_revision:
            parser.error("--output requires --source-revision")
        result = generate(contract, args.source_revision)
        verify_capture(contract, result)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(",", ":")) + "\n")
    else:
        capture_identity(contract, git(ROOT, "rev-parse", "HEAD"))
        result = contract_validator(contract).strict_json_loads(args.verify.read_text(encoding="utf-8"))
        verify_capture(contract, result)
        print(json.dumps({"verified_modes": sorted(result["modes"]), "negative_cases": check_negatives(contract, result)}))


if __name__ == "__main__":
    main()
