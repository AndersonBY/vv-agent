from __future__ import annotations

import multiprocessing
import os
import time
from contextlib import closing, contextmanager
from functools import partial
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig
from vv_agent.model import ScriptedModelProvider
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.kernel import drive
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.records import InboxItem
from vv_agent.session.result import project_result
from vv_agent.session.runtime import static_session_requirements, static_worker_supports
from vv_agent.session.s3_content import S3ProcessTransport
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry
from vv_agent.types import AgentStatus, LLMResponse, ToolCall
from vv_agent.workspace.local import LocalWorkspaceBackend

from .test_postgres_s3_content import _client
from .test_w3_command_producer import (
    COMMAND,
    HOST_CAPABILITIES,
    SESSION_ID,
    CommandProvider,
    _agent,
    _binding,
    _CommandEnvironment,
)

SESSION = "root"
TURN = "root/turn/initial"
REPLY = "model result retained across the worker exit"
RECEIPT_CUT = 72


def _rustfs_client(endpoint):
    return _client(endpoint, os.environ["VV_AGENT_TEST_RUSTFS_ACCESS"], os.environ["VV_AGENT_TEST_RUSTFS_SECRET"])


@pytest.fixture
def rustfs_bucket():
    port = os.environ.get("VV_AGENT_TEST_LOOPBACK_RUSTFS_PORT")
    if port is None:
        pytest.skip("a disposable loopback RustFS server is required")
    endpoint = f"http://127.0.0.1:{int(port)}"
    bucket = f"w2d-sqlite-handoff-{uuid4().hex}"
    with closing(_rustfs_client(endpoint)) as inspector:
        inspector.create_bucket(Bucket=bucket)
        try:
            yield endpoint, bucket
        finally:
            for page in inspector.get_paginator("list_objects_v2").paginate(Bucket=bucket):
                for entry in page.get("Contents", ()):
                    inspector.delete_object(Bucket=bucket, Key=entry["Key"])
            inspector.delete_bucket(Bucket=bucket)


@contextmanager
def _open_driver(path, endpoint, bucket, master_key, signing_key, *, provision=False, **driver_options):
    with (
        S3ProcessTransport(partial(_rustfs_client, endpoint), endpoint_url=endpoint) as transport,
        closing(LocalKeyProvider(master_key, state_path=path / "provider.sqlite")) as provider,
        SQLiteStore.s3_standalone(
            str(path / "primary.sqlite"),
            journal_path=path / "allocation.sqlite",
            namespace="handoff",
            bucket=bucket,
            transport=transport,
            key_provider=provider,
            provision=provision,
        ) as store,
    ):
        store.configure_input_admission(Ed25519LedgerSigner("handoff", Ed25519PrivateKey.from_private_bytes(signing_key)))
        with closing(SessionDriver(store=store, **driver_options)) as driver:
            yield driver, store


def _drive_worker(store_args, *, cut=False, expected_head=None):
    def model(_request):
        assert cut, "the successor must consume the signed receipt without repeating the model call"
        return LLMResponse(REPLY)

    def stop_after_receipt(point, record):
        if point == "after_commit" and record is not None and record.kind == "op_completed":
            os._exit(RECEIPT_CUT)

    with _open_driver(*store_args) as (driver, _store):
        agent = Agent("handoff", "Answer the user.", model="m")
        config = RunConfig(model_provider=ScriptedModelProvider.from_callback("scripted", "m", model))
        runtime = driver.runtime(agent, config, session_id=SESSION, store=driver.store)
        if cut:
            runtime.ttl_ms = 6_000
            runtime.hook = stop_after_receipt
        assert drive(driver.store, SESSION, runtime=runtime, expected_head=expected_head)
        assert not cut, "the model receipt cut was not reached"


def _run_worker(store_args, *, exitcode=0, **kwargs):
    process = multiprocessing.get_context("spawn").Process(target=_drive_worker, args=(store_args,), kwargs=kwargs)
    process.start()
    try:
        process.join(30)
        assert process.exitcode == exitcode
    finally:
        if process.is_alive():
            process.kill()
            process.join(5)
        process.close()


def test_public_w3_activation_drives_a_signed_sqlite_rustfs_session(tmp_path, rustfs_bucket):
    provider = CommandProvider()
    frozen = _binding()
    environment = _CommandEnvironment(frozen, LocalWorkspaceBackend(tmp_path / "attached"))
    agent = _agent()
    config = RunConfig(
        model_provider=ScriptedModelProvider.new(
            "scripted", "scripted", [LLMResponse("", [ToolCall("bash-1", "bash", COMMAND)]), LLMResponse("done")]
        ),
        workspace="/workspace",
        session_memory_enabled=False,
        tool_providers={"bash": provider},
        tool_registry_factory=ToolRegistry,
    )
    capabilities = static_worker_supports(agent, config, extra_capabilities=HOST_CAPABILITIES)
    requirements = static_session_requirements(agent, config, level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES)

    def runtime_factory(store, run_agent, run_config, task, sid):
        runtime = driver.runtime(run_agent, run_config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = frozen
        runtime.environment_provider = environment
        return runtime

    store_args = (tmp_path, *rustfs_bucket, os.urandom(32), Ed25519PrivateKey.generate().private_bytes_raw())
    with _open_driver(
        *store_args, provision=True, worker_level=3, capabilities=capabilities, runtime_factory=runtime_factory
    ) as (driver, store):
        assert store.max_feature_level == 1
        store.enable_w3_writes()
        driver.create(
            SESSION_ID,
            "/workspace",
            principal={"tenant_id": "default", "subject_id": "test-host", "subject_kind": "service", "attributes": {}},
            w3_bootstrap=requirements,
        )
        assert driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30).final_output == "done"
        assert len(provider.submissions) == 1
        records = store.read(SESSION_ID).records
        (prepared,) = [row for row in records if row.record.kind == "op_prepared" and row.record.feature_level == 3]
        ref = prepared.record.payload["request"]
        assert store._one(
            "SELECT ciphertext IS NULL AND object_locator IS NOT NULL FROM sk_content WHERE content_id=%s",
            (ref["content_id"],),
        ) == (1,)
        assert store.verify_ledger(SESSION_ID)[0] == records[-1].seq


def test_signed_sqlite_s3_worker_recovers_committed_model_receipt(tmp_path, rustfs_bucket):
    # Each child starts its own SQL connections, transport and key provider.
    store_args = (tmp_path, *rustfs_bucket, os.urandom(32), Ed25519PrivateKey.generate().private_bytes_raw())
    with _open_driver(*store_args, provision=True) as (driver, _store):
        driver.create(SESSION, str(tmp_path))
        initial = InboxItem("initial", "user", {"content": "original input"})
        driver.push(SESSION, initial)

        _run_worker(store_args, cut=True, exitcode=RECEIPT_CUT)

        store = driver.store
        head, first_epoch, remaining_ms = store.lease_status(SESSION)
        assert remaining_ms > 0
        assert store.acquire(SESSION, owner="contender", ttl_ms=60_000) is None
        expected_head = store.verify_ledger(SESSION)
        prefix = store.read(SESSION).records
        assert expected_head[0] == head
        (receipt,) = [row for row in prefix if row.record.kind == "op_completed"]
        assert receipt.writer_epoch == first_epoch
        assert all(row.record.kind != "turn_ended" for row in prefix)
        ref = receipt.record.payload["result"]
        assert store._one(
            "SELECT ciphertext IS NULL AND object_locator IS NOT NULL FROM sk_content WHERE content_id=%s",
            (ref["content_id"],),
        ) == (1,)
        assert driver.read_record_content(SESSION, receipt.seq, ref, slot="result")["content"] == REPLY
        stored_input = store.read_input(SESSION, "initial")
        assert stored_input is not None and stored_input.consumed_seq is not None
        assert not store.peek_inbox(SESSION)

        deadline = time.monotonic() + remaining_ms / 1_000 + 2
        while store.lease_status(SESSION)[2]:
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert store.lease_status(SESSION) == (head, first_epoch, 0)
        _run_worker(store_args, expected_head=expected_head)

        records = store.read(SESSION).records
        assert records[: len(prefix)] == prefix
        (started,) = [row for row in records if row.record.kind == "op_started"]
        assert [row for row in records if row.record.kind == "op_completed"] == [receipt]
        assert started.record.operation_id == receipt.record.operation_id
        assert started.record.attempt == receipt.record.attempt == 1
        assert not any(row.record.kind == "op_unknown" for row in records)
        (terminal,) = [row for row in records if row.record.kind == "turn_ended"]
        assert terminal.writer_epoch > first_epoch
        assert terminal.record.turn_id == TURN
        assert store.verify_ledger(SESSION)[0] == records[-1].seq
        result = project_result(store, SESSION, TURN)
        assert result.status is AgentStatus.COMPLETED
        assert result.final_output == REPLY
