import json
from contextlib import closing
from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jsonschema import Draft202012Validator
from support.contract import fixture_root
from test_app_server_distributed import request

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem, Record, RecordError, SessionSpec
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import SessionDriver

from .conftest import open_store


@pytest.fixture
def signed_driver(store, tmp_path):
    signer = Ed25519LedgerSigner("strict-routing", Ed25519PrivateKey.generate())
    store.configure_input_admission(signer)
    provider = LocalKeyProvider(b"r" * 32, state_path=tmp_path / "strict-keys.sqlite")
    with closing(provider), closing(SessionDriver(store=store, content_key_provider=provider, worker_level=5)) as driver:
        yield driver, signer


def test_strict_session_has_level_five_floor_with_existing_bootstrap(store, signed_driver):
    driver, _ = signed_driver
    with pytest.raises(UnsupportedFeatureLevel, match="write level 5"):
        driver.create("strict", "/workspace", strict_policy=True)
    assert store._rows("SELECT session_id FROM sk_session") == []

    store.enable_strict_policy_writes()
    store.enable_w3_writes()
    assert store.max_feature_level == 5
    lower_route = SessionRequirements(1, "1", ())
    driver.create("strict", "/workspace", strict_policy=True)
    state, records, _ = store.read_state("strict")
    (created,) = (row.record for row in records)
    assert state.strict_policy
    assert created.feature_level == 5
    assert created.payload["bootstrap"] == lower_route.to_dict()
    assert Record.parse(created.encode()).encode() == created.encode()
    schema = json.loads((fixture_root() / "session_record.schema.json").read_bytes())
    validator = Draft202012Validator(schema)
    validator.validate(created.to_dict())
    with pytest.raises(RecordError):
        replace(created, feature_level=1, payload=created.payload).encode()
    with pytest.raises(RecordError):
        replace(created, payload={key: value for key, value in created.payload.items() if key != "bootstrap"}).encode()
    with pytest.raises(RecordError, match="unsupported inbox feature level"):
        InboxItem(
            "input", "user", {"content": created.payload["workspace"]}, actor=created.payload["principal"], feature_level=5
        ).encode()

    with pytest.raises(Conflict, match="retained session activation"):
        driver.start("strict", Agent("test", "Answer."), RunConfig(), None, autostart=False)
    counting_route = SessionRequirements(4, "1", ())
    unsupported = created.payload | {"bootstrap": counting_route.to_dict()}
    assert not validator.is_valid(created.to_dict() | {"payload": unsupported})
    with pytest.raises(RecordError):
        replace(created, payload=unsupported).encode()
    with pytest.raises(UnsupportedFeatureLevel, match="separate profiles"):
        driver.push(
            "strict",
            InboxItem("counting", "user", {"content": "plain"}, feature_level=2, requirements=counting_route),
        )
    assert not store.peek_inbox("strict")


def test_worker_claims_legacy_work_but_never_reads_or_claims_a_strict_floor(store, database, signed_driver, monkeypatch):
    driver, signer = signed_driver
    store.enable_strict_policy_writes()
    bootstrap = SessionRequirements(3, "1", ())
    driver.create("strict", "/workspace", strict_policy=True, w3_bootstrap=bootstrap)
    driver.create("legacy", "/workspace")
    driver.push("strict", InboxItem("next", "user", {"content": "strict"}, feature_level=2, requirements=bootstrap))
    driver.push("legacy", InboxItem("next", "user", {"content": "legacy"}))
    pending = store.read_input("strict", "next")
    assert pending is not None
    replay = replace(pending.item, admission_proof=None)
    creation = store.read("strict", limit=1).records[0].record.payload
    spec = SessionSpec(
        "strict",
        creation["principal"],
        creation["workspace"],
        attributes=creation["attributes"],
        feature_level=5,
        bootstrap=bootstrap,
    )

    def unexpected_decode(*args, **kwargs):
        pytest.fail("an incompatible reader reached the retained record bodies")

    with open_store(database, allow_unsigned=False) as legacy:
        legacy.configure_input_admission(signer)
        legacy.configure_worker(level=3)
        legacy.configure_reader(level=4)
        (claim,) = legacy.claim_runnable(owner="legacy", ttl_ms=10_000, work_kinds=("drive",))
        assert claim.item.session_id == "legacy" and claim.lease is not None
        monkeypatch.setattr(legacy, "_verified_records", unexpected_decode)
        with pytest.raises(UnsupportedFeatureLevel, match="exceeds reader feature level 4"):
            legacy.read_state("strict")
        assert legacy.acquire("strict", owner="legacy", ttl_ms=10_000) is None
        assert legacy.claim_runnable(owner="legacy", ttl_ms=10_000, work_kinds=("drive",)) == ()
        assert legacy.release(claim.lease)
        rows = legacy._rows

        def do_not_read_retained_body(query, params=()):
            if "SELECT body" in query:
                pytest.fail("a level-four replay reached a retained record or inbox body")
            return rows(query, params)

        monkeypatch.setattr(legacy, "_rows", do_not_read_retained_body)
        for action in (
            lambda tx: tx.create(spec, consumers=("events", "app_server", "traces")),
            lambda tx: tx.push("strict", replay),
            lambda tx: tx.push_many("strict", (replay,)),
        ):
            with pytest.raises(UnsupportedFeatureLevel, match="exceeds reader feature level 4"), legacy.atomic() as tx:
                action(tx)

    with open_store(database, allow_unsigned=False) as resumed:
        resumed.configure_input_admission(signer)
        resumed.configure_worker(level=5)
        assert resumed.reader_level == 5
        state, records, _ = resumed.read_state("strict")
        assert state.strict_policy and records[0].record.payload["bootstrap"] == bootstrap.to_dict()
        pending = resumed.read_input("strict", "next")
        assert pending is not None and pending.item._requirements() == bootstrap
        row = resumed._session_row("strict")
        routing = resumed._require_routing_cache("strict", row)
        assert routing.requirements.level == 5 and routing.route_level == 3
        resumed._rows("UPDATE sk_settings SET write_level=4 WHERE singleton=1")
        assert not resumed.is_runnable("strict")
        assert "strict" not in {work.session_id for work in resumed.list_runnable(work_kinds=("drive",))}
        assert "strict" in {row[0] for row in resumed._unmatched_runnable((resumed.worker_supports,))}
        assert resumed.acquire("strict", owner="resumed", ttl_ms=10_000) is None
        resumed.enable_strict_policy_writes()
        lease = resumed.acquire("strict", owner="resumed", ttl_ms=10_000)
        assert lease is not None and lease.session_id == "strict"
        assert resumed.release(lease)


@pytest.mark.sqlite_file
def test_app_server_can_resume_a_strict_thread_from_a_fresh_store_connection(database, tmp_path):
    signer = Ed25519LedgerSigner("strict-app", Ed25519PrivateKey.generate())
    host = DefaultAppServerHost(
        agent=Agent("test", "Answer."),
        run_config=RunConfig(strict_policy=True, model_provider=ScriptedModelProvider.new("test", "m", [])),
    )
    with closing(LocalKeyProvider(b"v" * 32, state_path=tmp_path / "strict-app-keys.sqlite")) as keys:
        for connection in ("initial", "cold"):
            with open_store(database, allow_unsigned=False) as store:
                store.configure_input_admission(signer)
                if connection == "initial":
                    store.install_schema()
                    store.enable_strict_policy_writes()
                server = AppServer(
                    transport=ChannelTransport(connection_id=connection),
                    host=host,
                    store=store,
                    content_key_provider=keys,
                    worker_level=5,
                )
                with closing(server.kernel):
                    assert "result" in request(server, 0, "initialize", {"clientInfo": {"name": connection}})
                    if connection == "initial":
                        output = request(server, 1, "thread/start", {"inputId": "strict-app"})
                    else:
                        output = request(server, 1, "thread/resume", {"threadId": "strict-app"})
                    assert "result" in output, output
                    assert store.read_state("strict-app")[0].strict_policy
