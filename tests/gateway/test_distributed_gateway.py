"""P5 acceptance over real network and PostgreSQL process boundaries."""

from __future__ import annotations

import asyncio
import json
import multiprocessing
import os
import signal
import socket
import subprocess
from contextlib import ExitStack, closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from time import monotonic
from typing import Any

import psycopg
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from psycopg import sql
from psycopg.conninfo import make_conninfo
from test_s1_postgres_rls import TENANT_A, TENANT_B, _dsn
from test_s1_postgres_rls import rls_database as rls_database

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.gateway.asgi import GatewayApp
from vv_agent.gateway.bus import PostgresStreamBus, PostgresWakeBus, StreamChunk, WakeHint
from vv_agent.gateway.host import GatewayHostFactory
from vv_agent.gateway.routing import PostgresConnectionRouter
from vv_agent.kernel._content import Classification, SourceKind
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.session.content_runtime import bind_content_key_provider, wrap_session_content_store
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.replay import list_events
from vv_agent.session.result import project_result
from vv_agent.tools.function import FunctionTool
from vv_agent.tools.metadata import ToolIdempotency, ToolMetadata, ToolSideEffect
from vv_agent.types import LLMResponse, ToolCall

_THREAD = "distributed-w5"
_NAMESPACE = "w5_fault_schedule"
_MODEL = "gpt-4o-mini"
_FINAL = "接手🌊完成"
_LEASE_MS = 8_000
_CHILD_TIMEOUT = 22
_OUTSIDER_HEADERS = {"authorization": "Bearer outsider"}
_VERSION = "vv-agent.gateway.v1"


@dataclass(frozen=True)
class _Provisioned:
    admin: str = field(repr=False)
    broker: str = field(repr=False)
    worker: str = field(repr=False)
    tenants: dict[str, str] = field(repr=False)
    key_path: Path
    version: int


@pytest.fixture
def disposable_pg(postgres_admin_dsn):
    # Reuse role/database lifecycle from the RLS suite with the gate's PG17 TCP server.
    with psycopg.connect(postgres_admin_dsn, connect_timeout=3) as connection:
        result = connection.execute(
            "SELECT current_setting('server_version_num')::int, inet_client_addr() IS NOT NULL"
        ).fetchone()
    assert result is not None
    version, is_tcp = result
    assert is_tcp and 170000 <= version < 180000, (version, is_tcp)
    return postgres_admin_dsn


@pytest.fixture
def _provisioned(request, tmp_path):
    database = request.getfixturevalue("rls_database")
    migration = _dsn(database, database.migration_role, database.migration_password)
    worker = _dsn(database, database.worker_role, database.worker_password)
    with PostgresStore.schema_admin_standalone(migration) as schema:
        schema.install_schema()
        schema.enable_strict_policy_writes()
        schema.install_tenant_rls(TENANT_A, database.tenant_a_role, database.tenant_a_password)
        schema.install_tenant_rls(TENANT_B, database.tenant_b_role, database.tenant_b_password)
        schema.install_worker_rls(database.worker_role, database.worker_password)
    with psycopg.connect(migration, autocommit=True) as connection:
        connection.execute("CREATE TABLE gateway_test_effects (effect_key text PRIMARY KEY, writer text NOT NULL)")
        connection.execute("CREATE TABLE gateway_test_attempts (writer text PRIMARY KEY, effect_key text NOT NULL)")
        for table in ("gateway_test_effects", "gateway_test_attempts"):
            connection.execute(
                sql.SQL("GRANT SELECT, INSERT ON {} TO {}").format(sql.Identifier(table), sql.Identifier(database.worker_role))
            )

    admin = make_conninfo(database.admin_dsn, dbname=database.name)
    # LISTEN/NOTIFY messages are visible within a database. Keep the broker
    # separate from both tenant credentials, as in a trusted deployment.
    broker_name = f"{database.name}_broker"
    broker = make_conninfo(migration, dbname=broker_name)
    with psycopg.connect(database.admin_dsn, autocommit=True) as management:
        management.execute(
            sql.SQL("CREATE DATABASE {} OWNER {}").format(sql.Identifier(broker_name), sql.Identifier(database.migration_role))
        )
        try:
            management.execute(sql.SQL("REVOKE CONNECT ON DATABASE {} FROM PUBLIC").format(sql.Identifier(broker_name)))
            PostgresConnectionRouter(broker).install_schema()
            yield _Provisioned(
                admin,
                broker,
                worker,
                {
                    TENANT_A: _dsn(database, database.tenant_a_role, database.tenant_a_password),
                    TENANT_B: _dsn(database, database.tenant_b_role, database.tenant_b_password),
                },
                tmp_path / "key-state.sqlite3",
                management.info.server_version,
            )
        finally:
            management.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(broker_name)))


def _signer():
    return Ed25519LedgerSigner("w5-test-key", Ed25519PrivateKey.from_private_bytes(b"w" * 32))


def _keys(config):
    return LocalKeyProvider(b"k" * 32, state_path=config.key_path)


class _Model(VvLlmClient):
    def __init__(self, worker, release):
        super().__init__(
            [
                EndpointTarget(
                    "trusted-local",
                    "fixture",
                    "http://127.0.0.1:1/v1",
                    max_classification=Classification.INTERNAL,
                    region="fixture-region",
                )
            ]
        )
        self.worker = worker
        self.release = release

    def complete_with_stream(self, request, stream_callback=None):
        assert self.worker in {"worker-a", "worker-b"}
        assert self.release is not None
        assert stream_callback is not None
        for fragment in ("初",) if self.worker == "worker-a" else ("接手", "🌊"):
            stream_callback({"event": "assistant_delta", "content_delta": fragment})
        assert self.release.wait(_CHILD_TIMEOUT), f"{self.worker} preview was never acknowledged"
        if self.worker == "worker-a":
            return LLMResponse("初", [ToolCall("write-1", "effect", {})])
        return LLMResponse(_FINAL)


def _host(config, worker=None, release_model=None, effect_committed=None, release_effect=None):
    def effect(context, _args):
        key = context.idempotency_key
        assert isinstance(key, str) and key and worker is not None
        with psycopg.connect(config.worker, connect_timeout=3) as connection:
            connection.execute(
                "INSERT INTO gateway_test_effects(effect_key, writer) VALUES (%s, %s) ON CONFLICT DO NOTHING", (key, worker)
            )
            connection.execute("INSERT INTO gateway_test_attempts(writer, effect_key) VALUES (%s, %s)", (worker, key))
        if worker == "worker-a":
            assert effect_committed is not None and release_effect is not None
            effect_committed.set()
            # The active process is about to be killed. Keep the tool barrier local.
            assert release_effect.wait(4 * _CHILD_TIMEOUT), "fault injection never killed the active worker"
        return "effect receipt"

    tool = FunctionTool(
        name="effect",
        description="Persist a fixture receipt.",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke=effect,
        tool_metadata=ToolMetadata(
            side_effect=ToolSideEffect.EXTERNAL,
            idempotency=ToolIdempotency.SUPPORTED,
            output_source=SourceKind.INTERNAL,
            output_classification=Classification.INTERNAL,
        ),
    )
    provider = ScriptedModelProvider("openai", _MODEL, _Model(worker, release_model))
    return DefaultAppServerHost(
        agent=Agent("gateway-fixture", "Perform the requested receipt operation.", tools=[tool], model=_MODEL),
        run_config=RunConfig(
            workspace=config.key_path.parent,
            model_provider=provider,
            model_allowed_regions=("fixture-region",),
            session_memory_enabled=False,
            strict_policy=True,
            strict_policy_allowed_tools=("effect",),
        ),
    )


class _Authenticator:
    def authenticate(self, headers):
        token = headers.get("authorization")
        tenant = {"Bearer member": TENANT_A, "Bearer outsider": TENANT_B}.get(token)
        if tenant is None:
            return None
        subject = "member" if tenant == TENANT_A else "outsider"
        return {"tenant_id": tenant, "subject_id": subject, "subject_kind": "user", "attributes": {}}


class _FaultWakeBus(PostgresWakeBus):
    def __init__(self, config, dropped):
        super().__init__(config.broker, namespace=_NAMESPACE, trusted_broker=True)
        self._dropped = dropped

    def _send(self, hint: WakeHint) -> None:
        if self._dropped is not None and hint == (TENANT_A, _THREAD):
            self._dropped.set()
            return
        super()._send(hint)


class _FaultStreamBus(PostgresStreamBus):
    def __init__(self, config, dropped):
        super().__init__(config.broker, namespace=_NAMESPACE, trusted_broker=True)
        self._dropped = dropped

    def _send(self, message: StreamChunk) -> None:
        key, offset, delta = message
        if (
            self._dropped is not None
            and (key.tenant_id, key.session_id) == (TENANT_A, _THREAD)
            and offset == 0
            and delta == "接手".encode()
        ):
            self._dropped.set()
            return
        super()._send(message)


def _gateway_process(config, sock, stop, ready, dropped_wake):
    import uvicorn

    with ExitStack() as stack:
        keys = stack.enter_context(closing(_keys(config)))
        wake = stack.enter_context(_FaultWakeBus(config, dropped_wake))
        stream = stack.enter_context(PostgresStreamBus(config.broker, namespace=_NAMESPACE, trusted_broker=True))

        def server_factory(tenant_id, host):
            root = stack.enter_context(PostgresStore.tenant_standalone(config.tenants[tenant_id], tenant_id=tenant_id))
            root.configure_input_admission(_signer())
            return AppServer(
                host=host,
                store=root,
                content_key_provider=keys,
                transport=ChannelTransport(connection_id="gateway-bootstrap"),
                worker_level=5,
                wake_bus=wake,
            )

        host_factory = GatewayHostFactory(
            _Authenticator(),
            server_factory,
            host=_host(config),
            authorize=lambda _actor, _method, _params: True,
            output_authorizer=lambda _actor, _thread, _kind, _payload: True,
        )
        stack.callback(host_factory.close)
        app = GatewayApp(host_factory, router=PostgresConnectionRouter(config.broker), stream_bus=stream)

        class Server(uvicorn.Server):
            async def startup(self, sockets=None):
                await super().startup(sockets)
                if self.started:
                    ready.send("ready")

        server = Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=4))

        async def serve():
            async def shutdown():
                await asyncio.to_thread(stop.wait)
                server.should_exit = True

            watcher = asyncio.create_task(shutdown())
            try:
                await server.serve(sockets=[sock])
            finally:
                stop.set()
                await watcher

        asyncio.run(serve())


def _worker_process(config, name, stop, ready, activate, release_model, effect_committed, dropped_delta):
    with (
        PostgresStore.worker_standalone(config.worker) as root,
        closing(_keys(config)) as keys,
        PostgresWakeBus(config.broker, namespace=_NAMESPACE, trusted_broker=True) as wake,
        _FaultStreamBus(config, dropped_delta) as stream,
    ):
        root.configure_input_admission(_signer())
        ready.send("ready")
        assert activate.wait(85) or stop.is_set()
        if stop.is_set():
            return
        release_effect = Event()
        server = AppServer(
            host=_host(config, name, release_model, effect_committed, release_effect),
            store=root.for_tenant(TENANT_A),
            content_key_provider=keys,
            transport=ChannelTransport(connection_id=name),
            worker_level=5,
            wake_bus=wake,
            stream_bus=stream,
            authorize_stream=lambda key, labels: key.tenant_id == TENANT_A and labels.classification == Classification.INTERNAL,
        )
        with closing(server.kernel), pytest.MonkeyPatch.context() as patch:
            worker = server.kernel._worker
            worker.support = replace(worker.support, lease_ttl_ms=_LEASE_MS)
            build_runtime = server.kernel.runtime

            def runtime(*args, **kwargs):
                result = build_runtime(*args, **kwargs)
                result.ttl_ms = _LEASE_MS
                return result

            patch.setattr(server.kernel, "runtime", runtime)
            ready.send(worker._owner)
            try:
                stop.wait()
            finally:
                release_effect.set()
                release_model.set()


def _join(process, stop):
    if process.is_alive():
        stop.set()
        process.join(8)
        if process.is_alive():
            process.kill()
            process.join(5)
    assert not process.is_alive(), process.name


def _start_process(context, stack, name, target, *args, active_args=()):
    receiver, sender = context.Pipe(duplex=False)
    stop = context.Event()
    process = context.Process(target=target, name=name, args=(*args, stop, sender, *active_args))
    stack.callback(receiver.close)
    with sender:
        process.start()
    stack.callback(_join, process, stop)
    assert receiver.poll(_CHILD_TIMEOUT) and receiver.recv() == "ready", (name, process.exitcode)
    return process, receiver


def _start_gateway(context, stack, config, name, dropped_wake=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        process, _ = _start_process(context, stack, name, _gateway_process, config, sock, active_args=(dropped_wake,))
    return process, f"http://127.0.0.1:{port}"


def _start_client(stack, entry, transport, a, b):
    fixture = Path(__file__).with_name("distributed_client.mjs")
    client = subprocess.Popen(
        ["node", str(fixture), str(entry), transport, a, b, _THREAD],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
    )
    messages = Queue()
    stdout = client.stdout
    assert stdout is not None

    def collect_stdout():
        for line in stdout:
            messages.put(json.loads(line))
        messages.put(None)

    reader = Thread(target=collect_stdout, name="gateway-client-receipts", daemon=True)
    reader.start()

    def close():
        if client.poll() is None:
            client.kill()
        client.wait(timeout=5)
        reader.join(5)
        stdout.close()

    stack.callback(close)
    return client, messages


def _wait_message(messages, step, retained):
    deadline = monotonic() + _CHILD_TIMEOUT
    while step not in retained and monotonic() < deadline:
        try:
            message = messages.get(timeout=max(0, deadline - monotonic()))
        except Empty:
            break
        assert message is not None, ("Node exited", step, sorted(retained))
        retained[message["step"]] = message["payload"]
    assert step in retained, (step, sorted(retained))
    return retained[step]


def _assert_hidden_subscriptions(send, receive, old_cursor):
    send(
        {
            "schemaVersion": _VERSION,
            "kind": "rpc",
            "message": {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "outsider"}}},
        }
    )
    assert receive()["message"]["result"]["protocolVersion"] == "v5"
    send({"schemaVersion": _VERSION, "kind": "rpc", "message": {"jsonrpc": "2.0", "method": "initialized"}})
    for identity, thread_id in (("foreign", _THREAD), ("absent", "nonexistent")):
        for request_id, cursor in ((identity, None), (f"{identity}-cursor", {**old_cursor, "threadId": thread_id})):
            frame: dict[str, Any] = {
                "schemaVersion": _VERSION,
                "kind": "subscribe",
                "requestId": request_id,
                "threadId": thread_id,
            }
            if cursor is not None:
                frame["afterCursor"] = cursor
            send(frame)
            assert receive() == {
                "schemaVersion": _VERSION,
                "kind": "error",
                "requestId": request_id,
                "code": "thread_not_found",
            }


def _assert_outsider_denied(origin, transport, old_cursor):
    if transport == "websocket":
        from websockets.sync.client import connect

        url = f"{origin.replace('http://', 'ws://')}/gateway/v1/ws"
        with connect(url, additional_headers=_OUTSIDER_HEADERS) as ws:
            assert json.loads(ws.recv(timeout=5))["kind"] == "ready"
            _assert_hidden_subscriptions(
                lambda frame: ws.send(json.dumps(frame)), lambda: json.loads(ws.recv(timeout=5)), old_cursor
            )
        return

    import httpx

    with (
        httpx.Client(base_url=origin, headers=_OUTSIDER_HEADERS, timeout=5, trust_env=False) as client,
        client.stream("GET", "/gateway/v1/events", headers={"accept": "text/event-stream"}) as response,
    ):
        assert response.status_code == 200
        assert response.headers["content-type"].split(";")[0] == "text/event-stream"
        frames = (json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: "))
        ready = next(frames)
        assert ready["kind"] == "ready"
        path = f"/gateway/v1/connections/{ready['connectionId']}/messages"

        def send(frame):
            assert client.post(path, json=frame).status_code == 202

        _assert_hidden_subscriptions(send, lambda: next(frames), old_cursor)


def _current_lease(config):
    with psycopg.connect(config.admin, connect_timeout=3) as connection:
        return connection.execute(
            "SELECT lease_owner,lease_epoch FROM sk_session WHERE tenant_id=%s AND session_id=%s", (TENANT_A, _THREAD)
        ).fetchone()


def _assert_durable(config, applied, turn_id, before_epoch, after_epoch):
    with PostgresStore.tenant_standalone(config.tenants[TENANT_A], tenant_id=TENANT_A) as root, closing(_keys(config)) as keys:
        root.configure_input_admission(_signer())
        root.configure_reader(level=5)
        bind_content_key_provider(root, keys)
        store = wrap_session_content_store(root, keys)
        input_row = store.read_input(_THREAD, "prompt")
        assert input_row is not None
        actor = input_row.item.actor
        assert actor is not None and actor["subject_id"] == "member"
        state, records, _ = store.read_state(_THREAD)
        assert state.active_turn_id is None
        assert project_result(store, _THREAD, turn_id).final_output == _FINAL
        (terminal,) = (row for row in records if row.record.kind == "turn_ended" and row.record.turn_id == turn_id)
        assert terminal.record.payload["status"] == "completed" and terminal.writer_epoch == after_epoch
        attempts = [
            (row.record.kind, row.record.attempt, row.writer_epoch, row.record.operation_id)
            for row in records
            if "/tool/" in (row.record.operation_id or "") and row.record.kind in {"op_started", "op_unknown", "op_completed"}
        ]
        assert [(kind, attempt, epoch) for kind, attempt, epoch, _ in attempts] == [
            ("op_started", 1, before_epoch),
            ("op_unknown", 1, after_epoch),
            ("op_started", 2, after_epoch),
            ("op_completed", 2, after_epoch),
        ]
        assert len({op_id for _, _, _, op_id in attempts}) == 1
        assert list_events(store, _THREAD, limit=256)["events"] == applied

    with psycopg.connect(config.admin, connect_timeout=3) as connection:
        effects = connection.execute("SELECT writer,effect_key FROM gateway_test_effects").fetchall()
        invocations = connection.execute("SELECT writer,effect_key FROM gateway_test_attempts ORDER BY writer").fetchall()
    assert len(effects) == 1 and effects[0][0] == "worker-a"
    assert invocations == [effects[0], ("worker-b", effects[0][1])]


@pytest.mark.postgres
@pytest.mark.parametrize("transport", ["websocket", "sse"])
def test_distributed_gateway_reconnect_and_worker_takeover(_provisioned, transport, record_property):
    project = os.getenv("VV_AGENT_TEST_GATEWAY_NODE_PROJECT")
    if not project:
        pytest.skip("build the Node gateway client and set VV_AGENT_TEST_GATEWAY_NODE_PROJECT")
    entry = Path(project).resolve() / "dist" / "index.js"
    assert entry.is_file()
    config = _provisioned
    context = multiprocessing.get_context("spawn")
    activate_a, activate_b, release_a, release_b, effect_committed, dropped_wake, dropped_delta = (
        context.Event() for _ in range(7)
    )
    activate_a.set()
    evidence = {}
    with ExitStack() as stack:
        gateway_a, origin_a = _start_gateway(context, stack, config, "gateway-a", dropped_wake)
        gateway_b, origin_b = _start_gateway(context, stack, config, "gateway-b")
        worker_a, ready_a = _start_process(
            context,
            stack,
            "worker-a",
            _worker_process,
            config,
            "worker-a",
            active_args=(activate_a, release_a, effect_committed, None),
        )
        worker_b, ready_b = _start_process(
            context,
            stack,
            "worker-b",
            _worker_process,
            config,
            "worker-b",
            active_args=(activate_b, release_b, effect_committed, dropped_delta),
        )
        assert ready_a.poll(_CHILD_TIMEOUT), worker_a.exitcode
        owner_a = ready_a.recv()
        client, messages = _start_client(stack, entry, transport, origin_a, origin_b)
        turn_id = _wait_message(messages, "accepted", evidence)
        assert dropped_wake.wait(_CHILD_TIMEOUT)
        live_a = _wait_message(messages, "preview-a", evidence)
        release_a.set()
        assert effect_committed.wait(_CHILD_TIMEOUT)
        assert _current_lease(config) == (owner_a, live_a["writerEpoch"])
        resumed = _wait_message(messages, "resumed", evidence)
        _assert_outsider_denied(origin_b, transport, evidence["cut"])

        activate_b.set()
        assert ready_b.poll(_CHILD_TIMEOUT), worker_b.exitcode
        owner_b = ready_b.recv()
        worker_a.kill()
        worker_a.join(5)
        assert worker_a.exitcode == -signal.SIGKILL
        live_b = _wait_message(messages, "preview-b", evidence)
        assert dropped_delta.is_set() and live_b["incomplete"] is True
        assert live_b["turnId"] == turn_id == live_a["turnId"]
        assert live_b["writerEpoch"] == live_a["writerEpoch"] + 1
        assert _current_lease(config) == (owner_b, live_b["writerEpoch"])
        release_b.set()
        applied = _wait_message(messages, "finished", evidence)
        assert len(applied) == 21
        assert client.wait(timeout=5) == 0
        _assert_durable(config, applied, turn_id, live_a["writerEpoch"], live_b["writerEpoch"])

    assert (gateway_a.exitcode, gateway_b.exitcode, worker_b.exitcode) == (0, 0, 0)
    with psycopg.connect(config.broker, connect_timeout=3) as connection:
        assert connection.execute("SELECT count(*) FROM vv_gateway.connections").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM vv_gateway.mailbox").fetchone() == (0,)
    record_property(
        "gateway_topology",
        json.dumps(
            {
                "transport": transport,
                "postgres_server_version_num": config.version,
                "gateway_processes": 2,
                "worker_processes": 2,
                "client_processes": 1,
                "worker_a_signal": "SIGKILL",
                "exit_status": {
                    "gateway_a": gateway_a.exitcode,
                    "gateway_b": gateway_b.exitcode,
                    "worker_a": worker_a.exitcode,
                    "worker_b": worker_b.exitcode,
                    "client": client.returncode,
                },
                "schedule": (
                    "model-preview / durable-mid-record-disconnect / effect-commit / SIGKILL / lease-expiry / model-preview"
                ),
                "lease_ms": _LEASE_MS,
                "cut_cursor": evidence["cut"],
                "resume_cursor": resumed,
                "writer_epochs": [live_a["writerEpoch"], live_b["writerEpoch"]],
                "durable_event_count": len(applied),
                "dropped_wake": dropped_wake.is_set(),
                "worker_b_live_gap": {"omitted_utf8_bytes": len("接手".encode()), "preview": live_b["text"]},
                "cross_tenant_old_cursor_rejected": True,
                "effect_rows": 1,
            },
            sort_keys=True,
        ),
    )
