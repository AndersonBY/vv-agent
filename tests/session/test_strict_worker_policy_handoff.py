"""Strict root turns route a signed input to the worker matching its handler."""

from contextlib import closing
from dataclasses import replace
from threading import Event
from typing import cast

import pytest

from vv_agent import Agent, ScriptedModelProvider
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST
from vv_agent.kernel._content import Classification, ContentRef, SourceKind
from vv_agent.kernel._sql import LedgerIntegrityError, SQLStore, stored_input_proof
from vv_agent.kernel._store import LeaseLost
from vv_agent.llm.vv_llm_client import VvLlmClient
from vv_agent.session.kernel import _Driver
from vv_agent.session.runtime import Runtime, static_worker_supports
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools.function import function_tool
from vv_agent.tools.metadata import ToolMetadata, ToolSideEffect

from .test_content_trust_acceptance import _SESSION, _call, _config, _driver, _local_model, _stored


def test_strict_root_policy_handoff_routes_signed_input_to_new_handler(database, tmp_path, monkeypatch):
    old_claim_idle = Event()
    release_old_claim = Event()
    compiled = []
    original_step = _Driver.step
    original_compile = Runtime.compile

    def hold_old_claim(driver):
        if driver.runtime.handler_version == old_handler and driver.records[-1].record.kind == "turn_ended":
            old_claim_idle.set()
            assert release_old_claim.wait(30)
        return original_step(driver)

    def compile_turn(runtime, content, tid, **kwargs):
        compiled.append((tid, runtime.handler_version))
        return original_compile(runtime, content, tid, **kwargs)

    monkeypatch.setattr(_Driver, "step", hold_old_claim)
    monkeypatch.setattr(Runtime, "compile", compile_turn)

    @function_tool(
        tool_metadata=ToolMetadata(
            side_effect=ToolSideEffect.READ, output_source=SourceKind.INTERNAL, output_classification=Classification.CONFIDENTIAL
        )
    )
    def read_fixture() -> str:
        return "Confidential synthetic receipt."

    agent = Agent("policy-handoff", "Compare the synthetic records.", tools=[read_fixture])
    with _local_model(_call("read_fixture"), {"content": "First."}) as (url, requests):
        config = _config(tmp_path, url)
        provider = cast(ScriptedModelProvider, config.model_provider)
        (target,) = cast(VvLlmClient, provider.llm).endpoint_targets
        client = VvLlmClient([replace(target, max_classification=Classification.INTERNAL)], timeout_seconds=5)
        narrowed = replace(config, model_provider=replace(provider, llm=client))
        new_handler = "narrowed/2"
        with _driver(database, tmp_path, agent, config) as old_worker:
            old_handler = old_worker.default_handler_version
            old_worker.create(_SESSION, str(tmp_path), strict_policy=True)
            assert old_worker.open_store is not None
            with (
                old_worker.open_store() as new_store,
                closing(
                    SessionDriver(
                        store=new_store,
                        open_store=old_worker.open_store,
                        content_key_provider=old_worker.content_key_provider,
                        worker_level=5,
                        handler_versions=(new_handler,),
                        capabilities=static_worker_supports(agent, narrowed),
                    )
                ) as new_worker,
            ):
                try:
                    first = old_worker.start(_SESSION, agent, config, "Read the fixture.", input_id="first")
                    assert old_claim_idle.wait(10)
                    assert len(requests) == 2
                    _, epoch, _ = old_worker.store.lease_status(_SESSION)
                    second = new_worker.start(_SESSION, agent, narrowed, "Compare another fixture.", input_id="second")
                    _, pending_epoch, remaining_ms = new_worker.store.lease_status(_SESSION)
                    assert pending_epoch == epoch and remaining_ms > 0
                    inbox = new_worker.store.read_input(_SESSION, "second")
                    assert inbox is not None and inbox.consumed_seq is None
                    assert inbox.item._requirements().handler_version == new_handler
                    proof = stored_input_proof(inbox)
                    assert proof is not None
                finally:
                    release_old_claim.set()

                second.result(timeout=30)
                assert first.result(timeout=30).final_output == "First."
                assert compiled == [(first.run_id, old_handler), (second.run_id, new_handler)]
                rows = _stored(new_worker)
                (applied,) = [
                    row
                    for row in rows
                    if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == "second"
                ]
                assert applied.writer_epoch > epoch
                assert applied.record.payload["input_proof"] == proof
                turn = [row for row in rows if row.record.turn_id == second.run_id]
                (started,) = [row for row in turn if row.record.kind == "turn_started"]
                assert started.writer_epoch >= applied.writer_epoch
                assert started.record.payload["input_ids"] == ["second"]
                assert started.record.payload["handler_version"] == new_handler
                assert started.record.payload["requirements"]["handler_version"] == new_handler

                (plan,) = [row for row in turn if row.record.kind == "op_planned"]
                assert plan.record.payload["purpose"] == "primary"
                assert ContentRef.from_dict(plan.record.payload["request"]).labels.classification is Classification.CONFIDENTIAL
                verdict = {"policy_digest": BASELINE_DIGEST, "rule_id": "W6A-06", "effect": "deny"}
                assert plan.record.payload["policy_decision"] == verdict
                (completion,) = [row for row in turn if row.record.kind == "op_completed"]
                assert completion.record.payload["policy_decision"] == verdict
                assert completion.record.payload["execution_started"] is False
                assert all(row.record.kind != "op_started" for row in turn)
                assert len(requests) == 2
                new_worker.store.verify_ledger(_SESSION)


def test_strict_idle_handler_handoff_checks_lease_and_signed_route(database, tmp_path):
    agent = Agent("policy-handoff", "Compare the synthetic records.")
    config = _config(tmp_path, "http://127.0.0.1:1")
    with _driver(database, tmp_path, agent, config) as driver:
        driver.create(_SESSION, str(tmp_path), strict_policy=True)
        store = cast(SQLStore, driver.store)
        lease = store.acquire(_SESSION, owner="holder", ttl_ms=30_000)
        assert lease is not None
        try:
            with store.atomic():
                store._rows(
                    "UPDATE sk_session SET handler_version=%s WHERE tenant_id=%s AND session_id=%s",
                    ("unverified-handler", driver.tenant_id, _SESSION),
                )
            with pytest.raises(LeaseLost):
                store.defer_idle_drive(replace(lease, owner="stale-holder"), poll_ms=250)
            with pytest.raises(LedgerIntegrityError, match="routing cache"):
                store.defer_idle_drive(lease, poll_ms=250)
        finally:
            assert store.release(lease)
