from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from contextlib import AsyncExitStack, ExitStack
from dataclasses import replace
from threading import Event
from typing import Any, cast
from uuid import uuid4

import pytest
from test_app_server_distributed import eventually, node, request, submission
from test_host import make_factory

from vv_agent import ScriptedModelProvider
from vv_agent.gateway import replay as gateway_replay
from vv_agent.gateway.asgi import GatewayApp, _Transport
from vv_agent.gateway.bus import InProcessStreamBus, StreamKey
from vv_agent.gateway.host import GatewayHostFactory
from vv_agent.gateway.limits import GatewayLimits
from vv_agent.gateway.replay import ReplaySubscription
from vv_agent.gateway.routing import ConnectionIdentity, InProcessConnectionRouter, PostgresConnectionRouter, RoutedFrame
from vv_agent.session.content_store import KeyUnavailable, LocalKeyProvider
from vv_agent.session.replay import list_events
from vv_agent.types import LLMResponse

VERSION = "vv-agent.gateway.v1"
SSE = "/gateway/v1/events"
WS = "/gateway/v1/ws"


def _wire(kind, **fields):
    return {"schemaVersion": VERSION, "kind": kind, **fields}


def _headers(tenant="team", user="person"):
    return [(b"x-test-tenant", tenant.encode()), (b"x-test-user", user.encode())]


class _Host:
    def __init__(self, principal, transport):
        self.tenant_id = principal["tenant_id"]
        self._transport = transport

    def dispatch(self, payload):
        self._transport.write_outbound({"jsonrpc": "2.0", "id": payload["id"], "result": {"tenant": self.tenant_id}})

    def authorize_thread(self, thread_id):
        assert thread_id == "thread"

    def allows_output(self, thread_id, kind, payload):
        return True

    def subscribe_approvals(self, thread_id, subscription):
        pass

    def unsubscribe_approvals(self, thread_id):
        pass

    def close(self):
        pass


class _HostFactory:
    def authenticate(self, headers):
        if "x-test-user" not in headers:
            return None
        return {
            "tenant_id": headers["x-test-tenant"],
            "subject_kind": "user",
            "subject_id": headers["x-test-user"],
            "attributes": {},
        }

    def open(self, principal, transport):
        return _Host(principal, transport)


def _app(router=None, limits=None, *, allowed_origins=()):
    return GatewayApp(cast(GatewayHostFactory, _HostFactory()), router=router, limits=limits, allowed_origins=allowed_origins)


@pytest.mark.parametrize("send_timeout", [True, False, "10", None, float("inf"), float("nan"), 0, -1])
def test_gateway_limits_reject_invalid_send_timeout(send_timeout):
    with pytest.raises(ValueError, match="gateway limits"):
        GatewayLimits(send_timeout=send_timeout)


class _Exchange:
    def __init__(self, app, path, headers, *, method="GET", websocket=False, before_send=None):
        self._incoming: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._outgoing: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._websocket = websocket

        async def send(event):
            if before_send is not None:
                await before_send(event)
            await self._outgoing.put(event)

        self._task = asyncio.create_task(
            app(
                {"type": "websocket" if websocket else "http", "path": path, "headers": headers, "method": method},
                self._incoming.get,
                send,
            )
        )

    def send(self, **event):
        self._incoming.put_nowait(event)

    async def read(self):
        return await asyncio.wait_for(self._outgoing.get(), 4)

    async def frame(self):
        event = await self.read()
        if self._websocket:
            assert event["type"] == "websocket.send"
            return json.loads(event["text"])
        body = event["body"]
        assert body.startswith(b"data: ") and body.endswith(b"\n\n")
        return json.loads(body[6:-2])

    async def close(self):
        self.send(type="websocket.disconnect" if self._websocket else "http.disconnect")
        await asyncio.wait_for(self._task, 4)


async def _post(app, connection_id, headers, frame):
    exchange = _Exchange(app, f"/gateway/v1/connections/{connection_id}/messages", headers, method="POST")
    exchange.send(type="http.request", body=json.dumps(frame).encode())
    response = await exchange.read()
    await exchange.close()
    return response["status"]


async def _sse(stack, app, headers, *, before_send=None):
    stream = _Exchange(app, SSE, headers, before_send=before_send)
    stack.push_async_callback(stream.close)
    assert (await stream.read())["status"] == 200
    ready = await stream.frame()
    assert ready["kind"] == "ready"
    return stream, ready["connectionId"]


async def _initialize(ingress, stream, connection_id, headers):
    initialize = _wire(
        "rpc",
        message={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "gateway"}}},
    )
    assert await _post(ingress, connection_id, headers, initialize) == 202
    response = await stream.frame()
    assert response["kind"] == "rpc"
    assert response["message"]["id"] == 1
    assert response["message"]["result"]["protocolVersion"] == "v5"
    assert await _post(ingress, connection_id, headers, _wire("rpc", message={"jsonrpc": "2.0", "method": "initialized"})) == 202


def test_sse_post_reauthenticates_and_routes_to_owner_without_affinity():
    async def run():
        router = InProcessConnectionRouter()
        owner, ingress = _app(router), _app(router)
        stream = _Exchange(owner, SSE, _headers())
        assert (await stream.read())["status"] == 200
        ready = await stream.frame()
        connection_id = ready["connectionId"]
        assert ready == _wire("ready", connectionId=connection_id)
        rpc = _wire("rpc", message={"jsonrpc": "2.0", "id": "call", "method": "model/list"})
        try:
            assert await _post(ingress, connection_id, [], rpc) == 401
            assert await _post(ingress, connection_id, _headers("other"), rpc) == 404
            assert await _post(ingress, connection_id, _headers(user="other"), rpc) == 404
            assert await _post(ingress, connection_id, _headers(), rpc | {"tenantId": "other"}) == 400
            assert await _post(ingress, connection_id, _headers(), rpc) == 202
            assert await stream.frame() == _wire("rpc", message={"jsonrpc": "2.0", "id": "call", "result": {"tenant": "team"}})
        finally:
            await stream.close()
        assert await _post(ingress, connection_id, _headers(), rpc) == 404

    asyncio.run(run())


def test_websocket_rejects_binary_and_honors_tenant_connection_quota():
    async def run():
        app = _app(limits=GatewayLimits(connections=1))
        socket = _Exchange(app, WS, _headers(), websocket=True)
        socket.send(type="websocket.connect")
        assert (await socket.read())["type"] == "websocket.accept"
        assert (await socket.frame())["kind"] == "ready"
        duplicate = _Exchange(app, SSE, _headers())
        assert (await duplicate.read())["status"] == 429
        await duplicate.close()
        other = _Exchange(app, SSE, _headers("other"))
        try:
            assert (await other.read())["status"] == 200
            assert (await other.frame())["kind"] == "ready"
            socket.send(
                type="websocket.receive",
                text=json.dumps(
                    _wire(
                        "rpc",
                        message={
                            "jsonrpc": "2.0",
                            "id": 1,
                            "method": "model/list",
                        },
                    )
                ),
            )
            assert (await socket.frame())["message"]["result"] == {"tenant": "team"}
            socket.send(type="websocket.receive", text=json.dumps(_wire("subscribe", requestId="bad", threadId="t", forged=True)))
            assert await socket.frame() == _wire("error", requestId="bad", code="invalid_frame")
            socket.send(type="websocket.receive", bytes=b"{}")
            assert (await socket.read())["type"] == "websocket.close"
        finally:
            await asyncio.gather(other.close(), socket.close())

    asyncio.run(run())


def test_origin_allowlist_applies_to_websocket_and_both_sse_endpoints():
    async def run():
        origin = b"https://agent.example"
        trusted = [*_headers(), (b"origin", origin)]
        untrusted = [*_headers(), (b"origin", b"https://other.example"), (b"host", b"other.example")]
        app = _app(allowed_origins=(origin.decode(),))
        default = _Exchange(_app(), SSE, trusted)
        denied = _Exchange(app, SSE, untrusted)
        duplicate = _Exchange(app, SSE, [*trusted, (b"origin", origin)])
        anonymous = _Exchange(app, SSE, [(b"origin", origin)])
        for exchange, status in [(default, 403), (denied, 403), (duplicate, 400), (anonymous, 401)]:
            assert (await exchange.read())["status"] == status
            await exchange.close()

        socket = _Exchange(app, WS, untrusted, websocket=True)
        socket.send(type="websocket.connect")
        assert await socket.read() == {"type": "websocket.close", "code": 1008}
        await socket.close()
        socket = _Exchange(app, WS, trusted, websocket=True)
        socket.send(type="websocket.connect")
        assert (await socket.read())["type"] == "websocket.accept"
        assert (await socket.frame())["kind"] == "ready"
        await socket.close()

        stream = _Exchange(app, SSE, trusted)
        try:
            assert (await stream.read())["status"] == 200
            connection_id = (await stream.frame())["connectionId"]
            rpc = _wire("rpc", message={"jsonrpc": "2.0", "id": 1, "method": "model/list"})
            assert await _post(app, connection_id, untrusted, rpc) == 403
            assert await _post(app, connection_id, trusted, rpc) == 202
            assert (await stream.frame())["message"]["id"] == 1
        finally:
            await stream.close()

    asyncio.run(run())


def test_replay_page_can_send_event_and_checkpoint_with_one_delivery_slot(monkeypatch):
    event = _wire("event", cursor={"seq": 1}, event={"event_id": "first"})
    checkpoint = _wire("checkpoint", cursor={"seq": 2})

    class Replay:
        through_cursor = checkpoint["cursor"]

        def __init__(self):
            self._pages = iter([[event, checkpoint]])

        def page(self):
            return next(self._pages, [])

    monkeypatch.setattr(ReplaySubscription, "start", lambda *args, **kwargs: Replay())

    async def run():
        app = _app(limits=GatewayLimits(pending_frames=1, output_frames=1))
        stream = _Exchange(app, SSE, _headers())
        try:
            assert (await stream.read())["status"] == 200
            connection_id = (await stream.frame())["connectionId"]
            assert await _post(app, connection_id, _headers(), _wire("subscribe", requestId="sub", threadId="thread")) == 202
            assert (await stream.frame())["kind"] == "subscribed"
            assert await stream.frame() == event
            assert await stream.frame() == checkpoint
        finally:
            await stream.close()

    asyncio.run(run())


def test_route_defers_a_frame_when_input_queue_fills_during_poll():
    async def run():
        polled = asyncio.Event()
        identity = ConnectionIdentity.from_principal(
            {"tenant_id": "team", "subject_kind": "user", "subject_id": "person", "attributes": {}}
        )
        app = _app(limits=GatewayLimits(pending_frames=1))
        transport = _Transport("a" * 32, identity.tenant_id, app._quota)
        loop = asyncio.get_running_loop()

        class Router(InProcessConnectionRouter):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def poll(self, owner, connections):
                self.calls += 1
                if self.calls == 1:
                    transport.input.put_nowait(b"local")
                    loop.call_soon_threadsafe(polled.set)
                    return {transport.connection_id}, [RoutedFrame(transport.connection_id, identity.fingerprint, b"remote")]
                return {transport.connection_id}, []

        app.router = Router()
        app._owned[transport.connection_id] = (identity, transport)
        task = asyncio.create_task(app._route())
        try:
            await asyncio.wait_for(polled.wait(), 1)
            await asyncio.sleep(0)
            assert not task.done()
            assert app._route_pending[transport.connection_id] == [(identity.fingerprint, b"remote")]
            assert transport.input.get_nowait() == b"local"
            for _ in range(20):
                if transport.connection_id not in app._route_pending:
                    break
                await asyncio.sleep(0.02)
            assert transport.connection_id not in app._route_pending
            assert transport.input.get_nowait() == b"remote"
        finally:
            transport.close()
            app._owned.pop(transport.connection_id, None)
            await asyncio.wait_for(task, 1)


def test_subscription_faults_preserve_other_replay_on_the_same_connection(tmp_path, monkeypatch):
    def read_events(store, sid, **kwargs):
        if sid == "unreadable":
            raise KeyUnavailable("private content key detail")
        return list_events(store, sid, **kwargs)

    monkeypatch.setattr(gateway_replay, "list_events", read_events)
    revoked = Event()

    def authorize(actor, method, params):
        return params.get("threadId") != "revoked" or not revoked.is_set()

    def authorize_output(actor, thread_id, kind, payload):
        if thread_id == "revoked" and kind == "event":
            revoked.set()
        return True

    async def run(app, producer, head):
        async with AsyncExitStack() as stack:
            socket = _Exchange(app, WS, [(b"authorization", b"a")], websocket=True)
            stack.push_async_callback(socket.close)
            socket.send(type="websocket.connect")
            assert (await socket.read())["type"] == "websocket.accept"
            assert (await socket.frame())["kind"] == "ready"

            def send(kind, **fields):
                socket.send(type="websocket.receive", text=json.dumps(_wire(kind, **fields)))

            send(
                "rpc",
                message={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "gateway"}}},
            )
            assert (await socket.frame())["message"]["result"]["protocolVersion"] == "v5"
            send("rpc", message={"jsonrpc": "2.0", "method": "initialized"})
            send("subscribe", requestId="good", threadId="healthy", afterCursor=head)
            assert await socket.frame() == _wire("subscribed", requestId="good", threadId="healthy", throughCursor=head)

            send("subscribe", requestId="malformed", threadId="bad\0id")
            assert await socket.frame() == _wire("error", requestId="malformed", code="invalid_frame")
            send("rpc", message={"jsonrpc": "2.0", "id": 2, "method": "thread/read", "params": {"threadId": "bad\0id"}})
            error = (await socket.frame())["message"]
            assert error["id"] == 2 and error["error"]["code"] == -32602
            send("subscribe", requestId="missing", threadId="missing", afterCursor="invalid")
            assert await socket.frame() == _wire("error", requestId="missing", code="thread_not_found")
            send("subscribe", requestId="unreadable", threadId="unreadable")
            assert await socket.frame() == _wire("error", requestId="unreadable", code="connection_unavailable")

            send("subscribe", requestId="revoked", threadId="revoked")
            assert (await socket.frame())["kind"] == "subscribed"
            while (frame := await socket.frame())["kind"] == "checkpoint":
                pass
            assert revoked.is_set()
            assert frame == _wire("error", requestId="revoked", code="thread_not_found")

            accepted = await asyncio.to_thread(request, producer, 6, "turn/start", submission("healthy"))
            assert accepted["result"]["accepted"]
            while (frame := await socket.frame())["kind"] == "checkpoint":
                pass
            assert frame["kind"] == "event" and frame["cursor"]["threadId"] == "healthy"

    path = tmp_path / "store"
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"f" * 32)
        stack.callback(keys.close)
        producer = node(
            stack,
            path,
            "worker",
            ScriptedModelProvider.new("test", "m", [LLMResponse("first"), LLMResponse("second")]),
            content_key_provider=keys,
        )
        for index, sid in enumerate(("healthy", "unreadable", "revoked"), start=2):
            assert request(producer, index, "thread/start", {"inputId": sid})["result"]["accepted"]
        turn_id = request(producer, 5, "turn/start", submission("revoked"))["result"]["turnId"]
        store = producer.kernel.store
        eventually(lambda: (turn := store.read_state("revoked")[0].turns.get(turn_id)) is not None and turn.ended)
        healthy_head = list_events(store, "healthy", limit=256)["throughCursor"]
        asyncio.run(run(GatewayApp(make_factory(stack, path, keys, authorize, authorize_output)), producer, healthy_head))


@pytest.mark.parametrize("deny_on_check", [1, 2], ids=["before-queue", "before-send"])
def test_delta_clearance_denial_preserves_durable_subscription(tmp_path, deny_on_check):
    denied = Event()
    model_ready = Event()
    finish_model = Event()
    preview_checks = []
    call_ids = []
    private = "restricted preview"
    final = "authorized final output"

    def complete(model_request):
        call_ids.append(model_request.metadata["call_id"])
        model_ready.set()
        assert finish_model.wait(15)
        return LLMResponse(final)

    def authorize_output(actor, thread_id, kind, payload):
        if kind == "delta" and payload["delta"] == private:
            preview_checks.append(payload["startOffset"])
            if len(preview_checks) >= deny_on_check:
                denied.set()
                return False
        return True

    async def run(app, producer, bus, head):
        headers = [(b"authorization", b"a")]
        store = producer.kernel.store
        async with AsyncExitStack() as stack:
            stream, connection_id = await _sse(stack, app, headers)
            await _initialize(app, stream, connection_id, headers)
            subscribe = _wire("subscribe", requestId="sub", threadId="thread", afterCursor=head)
            assert await _post(app, connection_id, headers, subscribe) == 202
            assert await stream.frame() == _wire("subscribed", requestId="sub", threadId="thread", throughCursor=head)

            accepted = await asyncio.to_thread(request, producer, 2, "turn/start", submission())
            assert accepted["result"]["accepted"]
            turn_id = accepted["result"]["turnId"]
            assert await asyncio.to_thread(model_ready.wait, 4)
            _, epoch, _ = await asyncio.to_thread(store.lease_status, "thread")
            key = StreamKey("default", "thread", turn_id, call_ids[0], epoch)
            bus.publish(key, 0, private.encode())
            assert await asyncio.to_thread(denied.wait, 4)
            bus.publish(key, len(private), b"safe preview")

            cursor = head
            events = []
            while True:
                frame = await stream.frame()
                assert private not in json.dumps(frame)
                if frame["kind"] == "delta":
                    assert not finish_model.is_set()
                    assert frame["delta"] == "safe preview"
                    assert frame["startOffset"] == len(private)
                    assert preview_checks == [0] * deny_on_check
                    finish_model.set()
                    continue
                assert frame["kind"] in {"event", "checkpoint"}
                next_cursor = frame["cursor"]
                assert next_cursor["threadId"] == "thread"
                assert (next_cursor["seq"], next_cursor["offset"]) > (cursor["seq"], cursor["offset"])
                cursor = next_cursor
                if frame["kind"] == "event":
                    events.append(frame)
                    if frame["event"]["type"] == "run_completed":
                        assert finish_model.is_set()
                        assert frame["event"]["final_output"] == final
                        break
            expected = await asyncio.to_thread(list_events, store, "thread", limit=256, after=head, through=cursor)
            assert events == [_wire("event", **item) for item in expected["events"]]

    path = tmp_path / "store"
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"d" * 32)
        stack.callback(keys.close)
        producer = node(
            stack, path, "worker", ScriptedModelProvider.from_callback("test", "m", complete), content_key_provider=keys
        )
        stack.callback(finish_model.set)
        assert request(producer, 1, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        head = list_events(producer.kernel.store, "thread", limit=256)["throughCursor"]
        bus = stack.enter_context(InProcessStreamBus())
        factory = make_factory(stack, path, keys, lambda *_: True, authorize_output)
        asyncio.run(run(GatewayApp(factory, stream_bus=bus), producer, bus, head))


def test_cancelled_handshake_releases_route_and_late_host():
    async def run():
        loop = asyncio.get_running_loop()
        opening = asyncio.Event()
        release = Event()
        closed = Event()

        class Host(_Host):
            def close(self):
                closed.set()

        class Factory(_HostFactory):
            connection_id: str

            def open(self, principal, transport):
                self.connection_id = transport.connection_id
                loop.call_soon_threadsafe(opening.set)
                assert release.wait(4)
                return Host(principal, transport)

        factory = Factory()
        router = InProcessConnectionRouter()
        app = GatewayApp(cast(GatewayHostFactory, factory), router=router)
        stream = _Exchange(app, SSE, _headers())
        try:
            await asyncio.wait_for(opening.wait(), 4)
            stream._task.cancel()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(stream._task, 4)
        assert closed.is_set()
        identity = ConnectionIdentity.from_principal(factory.authenticate({"x-test-tenant": "team", "x-test-user": "person"}))
        assert router.admit(factory.connection_id, identity, b"body", app.limits) == 404

    asyncio.run(run())


@pytest.fixture
def gateway_router_dsn(postgres_admin_dsn):
    from psycopg import connect, sql
    from psycopg.conninfo import make_conninfo

    name = f"vv_gateway_{uuid4().hex}"
    with connect(postgres_admin_dsn, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            dsn = make_conninfo(postgres_admin_dsn, dbname=name)
            PostgresConnectionRouter(dsn).install_schema()
            yield dsn
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


@pytest.mark.postgres
def test_postgres_mailbox_enforces_atomic_binding_quota_and_owner(gateway_router_dsn):
    first, second = PostgresConnectionRouter(gateway_router_dsn), PostgresConnectionRouter(gateway_router_dsn)
    principal: Mapping[str, Any] = {"tenant_id": "team", "subject_kind": "user", "subject_id": "person", "attributes": {}}
    identity = ConnectionIdentity.from_principal(principal)
    limits = GatewayLimits(connections=1, pending_frames=1)
    assert first.register("id", "owner", identity, sse=True, limits=limits)
    assert not second.register("other", "peer", identity, sse=True, limits=limits)
    assert second.admit("id", replace(identity, fingerprint="forged"), b"body", limits) == 404
    assert second.admit("id", identity, b"body", limits) == 202
    assert second.admit("id", identity, b"extra", limits) == 429
    assert second.poll("peer", {"id": 1}) == (set(), [])
    live, frames = first.poll("owner", {"id": 1})
    assert live == {"id"}
    assert [(item.connection_id, item.fingerprint, item.body) for item in frames] == [("id", identity.fingerprint, b"body")]
    assert first.poll("owner", {"id": 1}) == ({"id"}, [])
    second.remove("id", "peer")
    assert second.admit("id", identity, b"next", limits) == 202
    first.remove("id", "owner")
    assert second.admit("id", identity, b"lost", limits) == 404


@pytest.mark.postgres
def test_sse_post_across_postgres_gateways_delivers_rpc_and_rejects_retired_reply(tmp_path, gateway_router_dsn):
    async def run(first, second):
        signed_in = [(b"authorization", b"a")]
        other_tenant = [(b"authorization", b"b")]
        reply = _wire("rpc", message={"jsonrpc": "2.0", "id": "retired-approval", "result": {}})
        async with AsyncExitStack() as stack:
            original, original_id = await _sse(stack, first, signed_in)
            await _initialize(first, original, original_id, signed_in)
            assert await _post(second, original_id, other_tenant, reply) == 404
            models = _wire("rpc", message={"jsonrpc": "2.0", "id": 2, "method": "model/list"})
            assert await _post(second, original_id, signed_in, models) == 202
            response = await original.frame()
            assert response["kind"] == "rpc"
            assert response["message"]["id"] == 2
            assert isinstance(response["message"]["result"]["models"], list)
            await original.close()
            replacement, replacement_id = await _sse(stack, second, signed_in)
            assert original_id != replacement_id
            assert await _post(second, original_id, signed_in, reply) == 404
            await _initialize(first, replacement, replacement_id, signed_in)

    with ExitStack() as stack:
        keys = LocalKeyProvider(b"t" * 32)
        stack.callback(keys.close)
        path = tmp_path / "store"
        first = GatewayApp(
            make_factory(stack, path, keys, lambda *_: True, lambda *_: True),
            router=PostgresConnectionRouter(gateway_router_dsn),
        )
        second = GatewayApp(
            make_factory(stack, path, keys, lambda *_: True, lambda *_: True),
            router=PostgresConnectionRouter(gateway_router_dsn),
        )
        asyncio.run(run(first, second))


def test_slow_sse_connection_overflows_in_isolation_and_resumes_durable_prefix(tmp_path):
    async def run(first, second, store):
        signed_in = [(b"authorization", b"a")]
        other_tenant = [(b"authorization", b"b")]
        initial = list_events(store, "thread", limit=256)
        applied, blocked = initial["events"][:2]
        waiting = asyncio.Event()

        async def stall_second_event(message):
            body = message.get("body", b"")
            if body.startswith(b"data: "):
                frame = json.loads(body[6:-2])
                if frame["kind"] == "event" and frame["cursor"] == blocked["cursor"]:
                    waiting.set()
                    await asyncio.Future()

        async with AsyncExitStack() as stack:
            slow, slow_id = await _sse(stack, first, signed_in, before_send=stall_second_event)
            await _initialize(first, slow, slow_id, signed_in)
            subscribe = _wire("subscribe", requestId="sub", threadId="thread")
            assert await _post(first, slow_id, signed_in, subscribe) == 202
            assert (await slow.frame())["kind"] == "subscribed"
            while (frame := await slow.frame())["kind"] == "checkpoint":
                pass
            assert frame == _wire("event", **applied)
            await asyncio.wait_for(waiting.wait(), 4)

            other, other_id = await _sse(stack, first, other_tenant)
            await _initialize(first, other, other_id, other_tenant)
            assert not slow._task.done()

            # A real RPC response exceeds the tenant's single delivery slot while the event is in flight.
            read = _wire("rpc", message={"jsonrpc": "2.0", "id": 2, "method": "thread/read", "params": {"threadId": "thread"}})
            assert await _post(first, slow_id, signed_in, read) == 202
            assert await slow.read() == {"type": "http.response.body", "body": b""}
            await asyncio.wait_for(slow._task, 4)
            assert await _post(first, slow_id, signed_in, read) == 404
            assert await _post(first, other_id, other_tenant, subscribe) == 202
            assert await other.frame() == _wire("error", requestId="sub", code="thread_not_found")

            fresh, fresh_id = await _sse(stack, second, signed_in)
            resumed = subscribe | {"afterCursor": applied["cursor"]}
            assert fresh_id != slow_id
            assert await _post(second, fresh_id, signed_in, resumed) == 202
            assert await fresh.frame() == _wire(
                "subscribed", requestId="sub", threadId="thread", throughCursor=initial["throughCursor"]
            )
            expected = list_events(store, "thread", limit=256, after=applied["cursor"])
            cursor = applied["cursor"]
            events = []
            while cursor != expected["throughCursor"]:
                frame = await fresh.frame()
                assert frame["kind"] in {"event", "checkpoint"}
                before = cursor
                cursor = frame["cursor"]
                assert (cursor["seq"], cursor["offset"]) > (before["seq"], before["offset"])
                if frame["kind"] == "event":
                    events.append(frame)
            assert events == [_wire("event", **item) for item in expected["events"]]

    path = tmp_path / "store"
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"s" * 32)
        stack.callback(keys.close)
        producer = node(
            stack,
            path,
            "worker",
            ScriptedModelProvider.new("test", "m", [LLMResponse("durable response")]),
            content_key_provider=keys,
        )
        assert request(producer, 1, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        turn_id = request(producer, 2, "turn/start", submission())["result"]["turnId"]
        store = producer.kernel.store
        eventually(lambda: (turn := store.read_state("thread")[0].turns.get(turn_id)) is not None and turn.ended)
        first = GatewayApp(
            make_factory(stack, path, keys, lambda *_: True, lambda *_: True), limits=GatewayLimits(output_frames=1)
        )
        second = GatewayApp(make_factory(stack, path, keys, lambda *_: True, lambda *_: True))
        asyncio.run(run(first, second, store))
