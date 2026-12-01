"""Draft A17 turn authority through the signed S1 SQLite and PostgreSQL stores."""

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent.kernel._records import InboxItem, SessionSpec
from vv_agent.kernel._reducer import TransitionError
from vv_agent.kernel._requirements import SessionRequirements, model_capability_tag
from vv_agent.kernel._sql import InputAdmissionProofError, UnsupportedFeatureLevel, stored_input_proof
from vv_agent.kernel._store import SequenceConflict
from vv_agent.session._compaction_counting import _tokenizer_capability, _verify_turn_counting_authority
from vv_agent.session.ledger import Ed25519LedgerSigner

from .helpers import content_ref, item, principal, record

_BINDING = {
    "model_identity": model_capability_tag(
        {"backend": "test", "model": "scripted", "context_length": None, "max_output_tokens": None}
    ),
    "counting_method": "tokenizer",
    "implementation_id": "test-counter",
    "asset_identity": "test-asset",
    "normalization_id": "test-normalization",
}
_CAPABILITY = _tokenizer_capability(_BINDING)


def _requirements(level, *, capabilities=(_CAPABILITY,)):
    return SessionRequirements(level, "1", capabilities)


def _turn(input_id, requirements, *, binding=_BINDING):
    return record(
        "turn_started",
        tid=f"s/turn/{input_id}",
        input_ids=[input_id],
        generation=0,
        requirements=requirements.to_dict(),
        tokenizer_binding=binding,
    )


def _append(store, lease, *records, consume=()):
    with store.atomic() as tx:
        return tx.append(
            "s",
            lease=lease,
            expected_seq=store.read("s").head_seq,
            commit_id=records[0].record_id,
            records=records,
            consume_input_ids=consume,
        )


def _queue(store, lease, incoming, *, tid):
    with store.atomic() as tx:
        tx.push("s", incoming)
    _apply_queued(store, lease, incoming.input_id, tid=tid)


def _application(stored, *, tid):
    assert stored.item.admission_proof is not None
    return record(
        "input_applied",
        tid=tid,
        input=stored.item.to_dict(),
        input_digest=stored.item.digest,
        input_proof=stored_input_proof(stored),
        disposition="queued",
    )


def _apply_queued(store, lease, *input_ids, tid):
    pending = {entry.item.input_id: entry for entry in store.peek_inbox("s")}
    applications = [_application(pending[input_id], tid=tid) for input_id in input_ids]
    _append(store, lease, *applications, consume=input_ids)


def _active_session(store, bootstrap):
    store.configure_input_admission(Ed25519LedgerSigner("a17-test", Ed25519PrivateKey.generate()))
    store.configure_worker(level=2, capabilities=(_CAPABILITY,))
    store.configure_reader(level=4)
    store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
    with store.atomic() as tx:
        tx.create(
            SessionSpec(
                "s",
                principal(),
                content_ref("workspace"),
                attributes=content_ref("attributes"),
                feature_level=2,
                bootstrap=bootstrap,
            ),
            consumers=(),
        )
        tx.push("s", item("first", feature_level=2, requirements=_requirements(2)))
    lease = store.acquire("s", owner="level-two", ttl_ms=30_000)
    assert lease is not None
    _apply_queued(store, lease, "first", tid=None)
    _append(store, lease, _turn("first", _requirements(2), binding=None))
    return lease


def _follow_up(input_id, requirements):
    if requirements is None:
        return item(input_id, "follow_up")
    return item(input_id, "follow_up", feature_level=2, requirements=requirements)


@pytest.mark.parametrize("bootstrap_level,explicit_level", [(2, 4), (4, None)])
def test_signed_selected_opt_in(store, bootstrap_level, explicit_level):
    lease = _active_session(store, _requirements(bootstrap_level))
    explicit = None if explicit_level is None else _requirements(explicit_level)
    with store.atomic() as tx:
        tx.push_many("s", (_follow_up("selected", explicit), _follow_up("later", _requirements(2))))
    _apply_queued(store, lease, "selected", "later", tid="s/turn/first")
    _append(store, lease, record("turn_ended", tid="s/turn/first"))

    start = _turn("selected", _requirements(4))
    assert _verify_turn_counting_authority(store, start) == _requirements(4)
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(2)))
    for binding in (None, _BINDING | {"counting_method": "provider_reported"}):
        with pytest.raises(TransitionError, match="requires a frozen tokenizer binding"):
            _verify_turn_counting_authority(store, _turn("selected", _requirements(4), binding=binding))
    with pytest.raises(TransitionError, match="requires the bound and actual tokenizer capability"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(4, capabilities=())))
    with pytest.raises(TransitionError, match="requires the bound and actual tokenizer capability"):
        other_asset = _BINDING | {"asset_identity": "other"}
        _verify_turn_counting_authority(store, _turn("selected", _requirements(4), binding=other_asset))
    with pytest.raises(UnsupportedFeatureLevel, match="worker feature level 4 exceeds supported level 2"):
        store.configure_worker(level=4, capabilities=(_CAPABILITY,))
    with pytest.raises(UnsupportedFeatureLevel):
        _append(store, lease, start)

    consumed_seq = store.read_input("s", "selected").consumed_seq
    later_seq = store.read_input("s", "later").consumed_seq
    # Both applications share a commit. Its manifest alone cannot detect this substitution.
    store._rows("UPDATE sk_inbox SET consumed_seq=%s WHERE input_id='selected'", (later_seq,))
    with pytest.raises(TransitionError, match="does not match its authenticated application"):
        _verify_turn_counting_authority(store, start)
    store._rows("UPDATE sk_inbox SET consumed_seq=%s WHERE input_id='selected'", (consumed_seq,))

    # The persisted signature, rather than the cached level or a caller's claimed proof, owns the bound.
    store._rows("UPDATE sk_inbox SET admission_signature=%s WHERE input_id='selected'", (bytes(64),))
    with pytest.raises(InputAdmissionProofError, match="signature is invalid"):
        _verify_turn_counting_authority(store, start)


@pytest.mark.parametrize("bootstrap_level", [2, 4])
def test_explicit_lower_input_owns_turn_despite_later_level_four_input(store, bootstrap_level):
    lease = _active_session(store, _requirements(bootstrap_level))
    _queue(store, lease, _follow_up("selected", _requirements(2)), tid="s/turn/first")
    _queue(store, lease, _follow_up("later", _requirements(4)), tid="s/turn/first")
    _append(store, lease, record("turn_ended", tid="s/turn/first"))

    assert _verify_turn_counting_authority(store, _turn("selected", _requirements(2))) is None
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(4)))
    with pytest.raises(TransitionError, match="next queued input"):
        _verify_turn_counting_authority(store, _turn("later", _requirements(4)))

    with store.atomic() as tx:
        tx.push("s", item("ready-user", feature_level=2, requirements=_requirements(2)))
    with pytest.raises(SequenceConflict, match="ready new-turn inputs must be applied"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(2)))
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(4)))
    _apply_queued(store, lease, "ready-user", tid=None)
    assert _verify_turn_counting_authority(store, _turn("ready-user", _requirements(2))) is None
    with pytest.raises(TransitionError, match="next queued input"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(2)))

    with store.atomic() as tx:
        tx.push(
            "s",
            InboxItem(
                "selection",
                "model_selection",
                {"selection": content_ref("selection")},
                actor=principal(),
                feature_level=2,
                requirements=_requirements(4, capabilities=(_BINDING["model_identity"],)),
            ),
        )
    assert store._one("SELECT level FROM sk_session WHERE session_id='s'")[0] == 4
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        _verify_turn_counting_authority(store, _turn("ready-user", _requirements(4)))

    store.configure_worker(level=4, capabilities=(_CAPABILITY, _BINDING["model_identity"]), _draft_compaction_counting=True)
    forged = _turn("ready-user", _requirements(4))
    before = store.verify_ledger("s")
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        _append(store, lease, forged)
    assert store.verify_ledger("s") == before

    # The raw proof rejects independently of the live SQL admission checks.
    raw_prefix = store._prefix("s", store._require_live("s"), require_worker=False).reducer.fork()
    with pytest.raises(TransitionError, match="both the selected bound and actual"):
        raw_prefix.extend([forged])


def test_level_four_selected_bound_must_declare_the_tokenizer(store):
    lease = _active_session(store, _requirements(4))
    _queue(store, lease, _follow_up("selected", _requirements(4, capabilities=())), tid="s/turn/first")
    _append(store, lease, record("turn_ended", tid="s/turn/first"))

    with pytest.raises(TransitionError, match="requires the bound and actual tokenizer capability"):
        _verify_turn_counting_authority(store, _turn("selected", _requirements(4)))
