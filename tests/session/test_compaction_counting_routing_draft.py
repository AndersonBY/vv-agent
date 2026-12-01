"""Draft A17 routing at real signed lease and child delivery boundaries."""

from dataclasses import replace
from threading import Event

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import _token_counting as counting
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.session import children
from vv_agent.session._compaction_counting import _tokenizer_capability
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.kernel import drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem, SessionSpec
from vv_agent.session.result import project_result
from vv_agent.session.runtime import static_session_requirements
from vv_agent.types import LLMResponse

from .conftest import open_store
from .helpers import create_fixture_session, push_fixture_input, wrap_fixture_store
from .test_children import fixture_runtime, parent_runtime
from .test_compaction_counting_storage_draft import _configured_draft_runtime


@pytest.fixture
def signed_workspace(store):
    signer = Ed25519LedgerSigner("a17-routing", Ed25519PrivateKey.generate())
    store.configure_input_admission(signer)
    store._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
    return wrap_fixture_store(store), signer


def _lease(store, *, runnable, sid="s"):
    if not runnable:
        return store.acquire(sid, owner="route-test", ttl_ms=30_000)
    claims = store.claim_runnable(owner="route-test", ttl_ms=30_000, work_kinds=("drive",))
    if not claims:
        return None
    (claim,) = claims
    assert claim.lease is not None and claim.lease.session_id == sid
    return claim.lease


def _cache_level(store, sid="s"):
    return store._one("SELECT level FROM sk_session WHERE tenant_id=%s AND session_id=%s", (store.tenant_id, sid))[0]


@pytest.mark.parametrize(
    ("runnable", "delayed", "content"),
    [
        pytest.param(False, False, "go", id="direct-ready"),
        pytest.param(False, True, "go", id="direct-delayed"),
        pytest.param(True, False, "go", id="runnable-ready"),
        pytest.param(True, True, "go", id="runnable-delayed"),
        pytest.param(False, False, {"interaction_id": "resolved"}, id="rejected-reply"),
    ],
)
def test_explicit_lower_turn_runs_before_level_four_bootstrap(store, database, signed_workspace, runnable, delayed, content):
    wrapped, _ = signed_workspace
    rt, _ = _configured_draft_runtime(database, "summary")
    rt.heartbeat_store = store.heartbeat_store_factory()
    rt.config = replace(rt.config, initial_messages=[], session_memory_enabled=False)
    rt.llm.steps[:] = [LLMResponse("lower turn finished")]
    rt.memory_manager.compact_threshold = 999_999
    model = rt.model_binding(rt.llm, rt.resolved)
    binding = counting._draft_message_counting_binding(model)
    low = static_session_requirements(rt.agent, rt.config, rt.resolved, level=2, handler_version="1")
    bootstrap = SessionRequirements.normalized(
        level=4, handler_version="1", capabilities=(*low.capabilities, _tokenizer_capability(binding))
    )
    with wrapped.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=store.tenant_id, session_id="s")

        def session_spec(content):
            actor, _ = content.service_principal("routing-host")
            return SessionSpec(
                "s",
                actor,
                content.put_json("/tmp").to_dict(),
                attributes={"seed": {"messages": [], "shared_state": {}}},
                feature_level=2,
                bootstrap=bootstrap,
            )

        writer.create_session(session_spec, consumers=())

    store.configure_worker(level=2, capabilities=low.capabilities)
    available = store._now() + 1_000 if delayed else 0
    push_fixture_input(
        wrapped,
        "s",
        InboxItem("first", "user", {"content": content}, available_ms=available, feature_level=2, requirements=low),
    )
    assert _cache_level(store) == (4 if delayed else 2)
    if delayed:
        assert _lease(store, runnable=runnable) is None
        assert store.lease_status("s")[1:] == (0, 0)
        Event().wait(max(0, available - store._now()) / 1000 + 0.02)

    lease = _lease(store, runnable=runnable)
    assert lease is not None and lease.epoch == 1
    assert _cache_level(store) == 2
    assert drive(wrapped, "s", runtime=rt, _lease=lease)
    assert _cache_level(store) == 4
    assert store.lease_status("s")[1:] == (1, 0)
    assert _lease(store, runnable=runnable) is None

    store.configure_reader(level=4)
    if isinstance(content, dict):
        _, last = store.read("s").records
        assert last.record.kind == "input_applied"
        assert last.record.payload["disposition"] == "rejected"
        assert len(rt.llm.steps) == 1
        return
    assert project_result(wrapped, "s", "s/turn/first").final_output == "lower turn finished"
    start = next(row.record for row in store.read("s").records if row.record.kind == "turn_started")
    assert start.payload["requirements"]["level"] == 2 and start.payload["tokenizer_binding"] is None


@pytest.mark.parametrize("dependency", ["ready-result", "delayed-result", "level-four-result", "parked"])
def test_draft_worker_never_claims_parent_with_live_w3_dependency(store, database, signed_workspace, dependency):
    wrapped, signer = signed_workspace
    create_fixture_session(wrapped, "s")
    push_fixture_input(wrapped, "s", InboxItem("initial", "user", {"content": "initial"}))
    parent = parent_runtime(wrapped, database)
    parent.heartbeat_store = store.heartbeat_store_factory()
    assert drive(wrapped, "s", runtime=parent)
    assert wrapped.read_state("s")[0].phase == "parked"

    child = fixture_runtime(wrapped, database, "child", [LLMResponse("child finished")])
    child.heartbeat_store = store.heartbeat_store_factory()
    assert drive(wrapped, "child", runtime=child, _one_turn=True)

    # A trusted publisher can schedule new work before delivering the previous terminal.
    store.configure_reader(level=4)
    delayed = dependency in {"delayed-result", "level-four-result"}
    push_fixture_input(
        wrapped,
        "child",
        InboxItem(
            "w3-follow-up",
            "follow_up",
            {"content": "continue"},
            available_ms=store._now() + 60_000 if delayed else 0,
            feature_level=2,
            requirements=SessionRequirements(3, "1", ()),
        ),
    )
    assert _cache_level(store, "child") == (2 if delayed else 3)
    capabilities = ()
    if dependency == "level-four-result":
        rt, _ = _configured_draft_runtime(database, "summary")
        binding = counting._draft_message_counting_binding(rt.model_binding(rt.llm, rt.resolved))
        high = static_session_requirements(
            rt.agent, rt.config, rt.resolved, level=4, handler_version="1", extra_capabilities=(_tokenizer_capability(binding),)
        )
        push_fixture_input(
            wrapped, "child", InboxItem("counting", "user", {"content": "count"}, feature_level=2, requirements=high)
        )
        assert _cache_level(store, "child") == 4
        capabilities = high.capabilities
    if dependency == "parked":
        push_fixture_input(wrapped, "s", InboxItem("suspend", "control", {"action": "suspend"}))

    with open_store(database, allow_unsigned=False) as draft_store:
        draft_store.configure_input_admission(signer)
        draft_store.configure_worker(level=4, capabilities=capabilities)
        if dependency != "parked":
            draft_workspace = wrap_fixture_store(draft_store)
            with pytest.raises(UnsupportedFeatureLevel, match="cannot publish W3 inputs"), draft_workspace.atomic() as tx:
                children.child_delivery(draft_workspace, tx, "child")
            assert store.peek_inbox("s") == ()

            with wrapped.atomic() as tx:
                assert children.child_delivery(wrapped, tx, "child") > 0
            (result,) = store.peek_inbox("s")
            assert (
                result.item.kind == "child_result" and result.item.feature_level == 1 and result.item.admission_proof is not None
            )
        assert any(work.session_id == "s" for work in store.list_runnable(work_kinds=("drive",)))
        before = store.lease_status("s")
        assert _lease(draft_store, runnable=False) is None
        assert _lease(draft_store, runnable=True) is None
        assert store.lease_status("s") == before


def test_draft_worker_claims_compatible_parent_after_child_is_available(store, database, signed_workspace):
    wrapped, signer = signed_workspace
    create_fixture_session(wrapped, "s")
    push_fixture_input(wrapped, "s", InboxItem("initial", "user", {"content": "initial"}))
    parent = parent_runtime(wrapped, database)
    parent.heartbeat_store = store.heartbeat_store_factory()
    assert drive(wrapped, "s", runtime=parent)
    child = fixture_runtime(wrapped, database, "child", [LLMResponse("child finished")])
    child.heartbeat_store = store.heartbeat_store_factory()
    assert drive(wrapped, "child", runtime=child, _one_turn=True)

    with wrapped.atomic() as tx:
        assert children.child_delivery(wrapped, tx, "child") > 0
    before = store.lease_status("s")
    with open_store(database, allow_unsigned=False) as draft_store:
        draft_store.configure_input_admission(signer)
        draft_store.configure_worker(level=4)
        if store.lock_clause:
            with wrapped.atomic() as tx:
                tx.lock_session("child")
                assert _lease(draft_store, runnable=False) is None
                assert _lease(draft_store, runnable=True) is None
                assert store.lease_status("s") == before

        lease = _lease(draft_store, runnable=False)
        assert lease is not None and lease.epoch == before[1] + 1
        assert draft_store.release(lease)
        claimed = _lease(draft_store, runnable=True)
        assert claimed is not None and claimed.epoch == lease.epoch + 1
