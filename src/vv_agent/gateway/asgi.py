"""ASGI WebSocket and SSE delivery for authenticated gateway connections."""

from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from threading import Lock
from typing import Any
from uuid import uuid4

from vv_agent.app_server.protocol import JsonRpcMessage
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.session.surfaces import _read_snapshot

from .bus import StreamBus, StreamKey, Subscription
from .host import GatewayConnection, GatewayError, GatewayHostFactory, _thread_read_errors, _valid_thread_id
from .limits import DeliveryQuota, GatewayLimits
from .replay import ReplaySubscription
from .routing import ConnectionIdentity, ConnectionRouter, InProcessConnectionRouter

_VERSION = "vv-agent.gateway.v1"
_POST_PATH = re.compile(r"/gateway/v1/connections/([0-9a-f]{32})/messages")
_FIELDS = {
    "rpc": {"message"},
    "subscribe": {"requestId", "threadId"},
    "unsubscribe": {"requestId", "threadId"},
}

type Wire = dict[str, Any]
type Receive = Callable[[], Awaitable[Wire]]
type Send = Callable[[Wire], Awaitable[None]]


def _frame(kind: str, **fields: Any) -> Wire:
    return {"schemaVersion": _VERSION, "kind": kind, **fields}


def _unique_object(pairs: list[tuple[str, Any]]) -> Wire:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate gateway field")
    return value


def _parse(body: bytes | bytearray) -> tuple[Wire | None, str | None]:
    request_id = None
    try:
        frame = json.loads(body.decode("utf-8"), object_pairs_hook=_unique_object)
        if not isinstance(frame, dict):
            return None, None
        canonical_json_bytes(frame)
        raw_id = frame.get("requestId")
        if isinstance(raw_id, str) and raw_id:
            request_id = raw_id
        kind = frame.get("kind")
        if frame.get("schemaVersion") != _VERSION or not isinstance(kind, str) or kind not in _FIELDS:
            return None, request_id
        required = _FIELDS[kind] | {"schemaVersion", "kind"}
        optional = {"afterCursor"} if kind == "subscribe" else set()
        if not required <= frame.keys() <= required | optional:
            return None, request_id
        if kind == "rpc":
            JsonRpcMessage.from_dict(frame["message"])
        elif request_id is None or not _valid_thread_id(frame["threadId"]):
            return None, request_id
        return frame, request_id
    except (KeyError, TypeError, ValueError, RecursionError):
        return None, request_id


_SINGLE_VALUE_HEADERS = frozenset(
    {
        "authorization",
        "content-length",
        "content-type",
        "host",
        "origin",
        "proxy-authorization",
    }
)


def _bound_headers(scope: Wire) -> dict[str, str]:
    decoded = [(name.decode("ascii").lower(), value.decode("latin-1")) for name, value in scope.get("headers", ())]
    headers: dict[str, str] = {}
    for name, value in decoded:
        if name not in headers:
            headers[name] = value
            continue
        if name in _SINGLE_VALUE_HEADERS:
            raise ValueError("ambiguous request header")
        separator = "; " if name == "cookie" else ", "
        headers[name] = f"{headers[name]}{separator}{value}"
    return headers


@dataclass
class _Outbound:
    wire: Wire
    encoded: bytes
    thread_id: str | None = None
    delta_key: StreamKey | None = None
    authorization: Callable[[], bool] | None = None
    subscription: _Subscription | None = None


class _Transport:
    """Thread-safe host output and loop-owned bounded inbound delivery."""

    def __init__(self, connection_id: str, tenant_id: str, quota: DeliveryQuota) -> None:
        self.connection_id = connection_id
        self.tenant_id = tenant_id
        self._quota = quota
        self._loop = asyncio.get_running_loop()
        self.changed = asyncio.Event()
        self.closed = asyncio.Event()
        self.input: asyncio.Queue[bytes] = asyncio.Queue(maxsize=quota.limits.pending_frames)
        self._lock = Lock()
        self._closed = False
        self._sending = False
        self._output: deque[_Outbound] = deque()

    def write_outbound(self, payload: Wire) -> None:
        self.emit(_frame("rpc", message=payload))

    def write_guarded(self, payload: Wire, permits: Callable[[], bool]) -> None:
        self.emit(_frame("rpc", message=payload), authorization=permits)

    def write_approval(self, payload: Wire, permits: Callable[[], bool], subscription: _Subscription) -> None:
        self.emit(
            _frame("rpc", message=payload),
            thread_id=subscription.replay.thread_id,
            authorization=permits,
            subscription=subscription,
        )

    def emit(
        self,
        wire: Wire,
        *,
        thread_id: str | None = None,
        delta_key: StreamKey | None = None,
        authorization: Callable[[], bool] | None = None,
        subscription: _Subscription | None = None,
    ) -> None:
        with self._lock:
            if self._closed:
                return
            encoded = canonical_json_bytes(wire)
            if len(self._output) >= self._quota.limits.pending_frames or not self._quota.enqueue(self.tenant_id, len(encoded)):
                self._close_locked()
                return
            self._output.append(_Outbound(wire, encoded, thread_id, delta_key, authorization, subscription))
            self._loop.call_soon_threadsafe(self.changed.set)

    def take(self) -> _Outbound | None:
        with self._lock:
            if not self._output or self._closed:
                self.changed.clear()
                return None
            self._sending = True
            return self._output.popleft()

    def delivered(self, entry: _Outbound) -> None:
        with self._lock:
            self._quota.release(self.tenant_id, len(entry.encoded))
            self._sending = False

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def is_open(self) -> bool:
        with self._lock:
            return not self._closed

    def _close_locked(self) -> None:
        if not self._closed:
            self._closed = True
            for entry in self._output:
                self._quota.release(self.tenant_id, len(entry.encoded))
            self._output.clear()
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self.closed.set)

    def discard(self, thread_id: str) -> None:
        with self._lock:
            retained = deque()
            for entry in self._output:
                if entry.thread_id == thread_id:
                    self._quota.release(self.tenant_id, len(entry.encoded))
                else:
                    retained.append(entry)
            self._output = retained

    def is_drained(self) -> bool:
        with self._lock:
            return not self._sending and not self._output


@dataclass
class _Subscription:
    request_id: str
    replay: ReplaySubscription
    live: Subscription[tuple[StreamKey, int, bytes]] | None
    offsets: dict[StreamKey, int]
    pending: deque[Wire] = field(default_factory=deque)


class _Connection:
    def __init__(self, host: GatewayConnection, transport: _Transport, quota: DeliveryQuota, stream: StreamBus | None) -> None:
        self.host = host
        self.transport = transport
        self.quota = quota
        self.stream = stream
        self.serial = asyncio.Lock()
        self._batch_limit = min(8, quota.limits.pending_frames, quota.limits.output_frames)
        self.subscriptions: dict[str, _Subscription] = {}

    def unsubscribe(self, thread_id: str) -> None:
        subscription = self.subscriptions.pop(thread_id, None)
        if subscription is None:
            return
        try:
            self.host.unsubscribe_approvals(thread_id)
        finally:
            self.transport.discard(thread_id)
            self.quota.unsubscribe(self.host.tenant_id)
            if subscription.live is not None:
                subscription.live.close()

    def close(self) -> None:
        try:
            for thread_id in tuple(self.subscriptions):
                self.unsubscribe(thread_id)
        finally:
            self.host.close()

    def error(self, request_id: str, code: str) -> None:
        self.transport.emit(_frame("error", requestId=request_id, code=code))

    def dispatch(self, body: bytes) -> None:
        frame, request_id = _parse(body)
        if frame is None:
            if request_id is not None:
                self.error(request_id, "invalid_frame")
            return
        if frame["kind"] == "rpc":
            self.host.dispatch(frame["message"])
            return
        thread_id, request_id = frame["threadId"], frame["requestId"]
        try:
            if frame["kind"] == "unsubscribe":
                self.host.authorize_thread(thread_id)
                self.unsubscribe(thread_id)
                self.transport.emit(_frame("unsubscribed", requestId=request_id, threadId=thread_id))
                return
            after_cursor = frame.get("afterCursor")
            if "afterCursor" in frame and not isinstance(after_cursor, dict):
                self.host.authorize_thread(thread_id)
                self.error(request_id, "invalid_cursor")
                return
            # Leave room for the page's possible trailing checkpoint.
            page_limit = max(1, self._batch_limit - 1)
            replay = ReplaySubscription.start(self.host, thread_id, after_cursor, page_limit=page_limit)
            self.unsubscribe(thread_id)
            if not self.quota.subscribe(self.host.tenant_id):
                self.error(request_id, "limit_exceeded")
                return
            try:
                live = self.stream.subscribe_session(self.host.tenant_id, thread_id) if self.stream is not None else None
            except Exception:
                self.quota.unsubscribe(self.host.tenant_id)
                raise
            subscription = _Subscription(request_id, replay, live, {})
            self.subscriptions[thread_id] = subscription
            self.transport.emit(
                _frame("subscribed", requestId=request_id, threadId=thread_id, throughCursor=replay.through_cursor),
                thread_id=thread_id,
                subscription=subscription,
            )
            try:
                self.host.subscribe_approvals(thread_id, subscription)
            except Exception:
                self.unsubscribe(thread_id)
                raise
        except GatewayError as error:
            self.error(request_id, error.code)
        except PermissionError:
            self.unsubscribe(thread_id)
            self.error(request_id, "permission_denied")

    def poll(self) -> None:
        for thread_id, subscription in tuple(self.subscriptions.items()):
            if not self.transport.is_drained():
                return
            self.subscriptions.pop(thread_id)
            self.subscriptions[thread_id] = subscription
            try:
                if not subscription.pending:
                    subscription.pending.extend(subscription.replay.page())
                for _ in range(min(self._batch_limit, len(subscription.pending))):
                    self.transport.emit(subscription.pending.popleft(), thread_id=thread_id, subscription=subscription)
                if not subscription.pending and subscription.live is not None and self.transport.is_drained():
                    self._poll_deltas(thread_id, subscription)
            except GatewayError as error:
                self.unsubscribe(thread_id)
                self.error(subscription.request_id, error.code)
            except PermissionError:
                self.unsubscribe(thread_id)
                self.error(subscription.request_id, "permission_denied")

    def _poll_deltas(self, thread_id: str, subscription: _Subscription) -> None:
        assert subscription.live is not None
        self.host.authorize_thread(thread_id)
        for _ in range(self._batch_limit):
            item = subscription.live.receive(0)
            if item is None:
                break
            key, start, delta = item
            if key.tenant_id != self.host.tenant_id or key.session_id != thread_id or key.lane != "assistant":
                continue
            if not delta or start < subscription.offsets.get(key, 0) or start + len(delta) >= 2**53:
                continue
            if not _is_live_delta(self.host, key):
                continue
            try:
                text = delta.decode("utf-8")
            except UnicodeError:
                continue
            frame = _frame(
                "delta",
                threadId=thread_id,
                turnId=key.turn_id,
                callId=key.call_id,
                writerEpoch=key.writer_epoch,
                lane="assistant",
                startOffset=start,
                nextOffset=start + len(delta),
                delta=text,
            )
            if not self.host.allows_output(thread_id, "delta", frame):
                continue
            if len(subscription.offsets) >= self.quota.limits.pending_frames and key not in subscription.offsets:
                subscription.offsets.pop(next(iter(subscription.offsets)))
            subscription.offsets[key] = frame["nextOffset"]
            self.transport.emit(frame, thread_id=thread_id, delta_key=key, subscription=subscription)

    def permit(self, entry: _Outbound) -> bool:
        thread_id = entry.thread_id
        if (
            thread_id is not None
            and entry.subscription is not None
            and self.subscriptions.get(thread_id) is not entry.subscription
        ):
            return False
        if entry.authorization is not None and not entry.authorization():
            raise PermissionError
        if thread_id is None:
            return True
        self.host.authorize_thread(thread_id)
        if entry.delta_key is not None and not _is_live_delta(self.host, entry.delta_key):
            return False
        kind = entry.wire["kind"]
        if kind == "event" and not self.host.allows_output(thread_id, kind, entry.wire["event"]):
            raise PermissionError
        if kind == "delta":
            return self.host.allows_output(thread_id, kind, entry.wire)
        return True

    def fail_delivery(self, entry: _Outbound, code: str) -> None:
        thread_id, subscription = entry.thread_id, entry.subscription
        if thread_id is None or subscription is None:
            self.transport.close()
        elif self.subscriptions.get(thread_id) is subscription:
            self.unsubscribe(thread_id)
            self.error(subscription.request_id, code)


def _is_live_delta(connection: GatewayConnection, key: StreamKey) -> bool:
    operation_id, _, attempt_id = key.call_id.rpartition("/")
    if not operation_id or not attempt_id.isascii() or not attempt_id.isdecimal() or len(attempt_id) > 16:
        return False
    attempt_num = int(attempt_id)
    if str(attempt_num) != attempt_id or key.tenant_id != connection.tenant_id:
        return False
    store = connection.server.kernel.store
    try:
        with _thread_read_errors(), _read_snapshot(store):
            _, epoch, remaining = store.lease_status(key.session_id)
            if remaining <= 0 or epoch != key.writer_epoch:
                return False
            state, _, _ = store.read_state(key.session_id)
    except GatewayError as exc:
        if exc.code == "thread_not_found":
            return False
        raise
    operation = state.operations.get(operation_id)
    if state.active_turn_id != key.turn_id or operation is None or operation.turn_id != key.turn_id or operation.kind != "model":
        return False
    attempt = operation.attempts.get(attempt_num)
    return bool(
        attempt
        and attempt.state == "started"
        and attempt.dispatch is not None
        and attempt.dispatch._payload["epoch"] == key.writer_epoch
        and attempt.plan._payload["purpose"] == "primary"
    )


class GatewayApp:
    """An ASGI application exposing the Contract W5 gateway endpoints."""

    def __init__(
        self,
        host_factory: GatewayHostFactory,
        *,
        router: ConnectionRouter | None = None,
        limits: GatewayLimits | None = None,
        stream_bus: StreamBus | None = None,
        allowed_origins: Iterable[str] = (),
    ) -> None:
        self.host_factory = host_factory
        self.router = router if router is not None else InProcessConnectionRouter()
        self.limits = limits or GatewayLimits()
        self.stream = stream_bus
        self._allowed_origins = frozenset(allowed_origins)
        if any(not origin.startswith(("https://", "http://")) for origin in self._allowed_origins):
            raise ValueError("allowed_origins must contain exact HTTP or HTTPS origins")
        self._quota = DeliveryQuota(self.limits)
        self._owner = uuid4().hex
        self._owned: dict[str, tuple[ConnectionIdentity, _Transport]] = {}
        self._route_pending: dict[str, deque[tuple[str, bytes]]] = {}
        self._pump: asyncio.Task[None] | None = None

    async def __call__(self, scope: Wire, receive: Receive, send: Send) -> None:
        kind, path = scope["type"], scope.get("path")
        if kind == "lifespan":
            while (await receive())["type"] == "lifespan.startup":
                await send({"type": "lifespan.startup.complete"})
            await send({"type": "lifespan.shutdown.complete"})
            return
        ws = kind == "websocket"
        if not ws and kind != "http":
            return
        match = _POST_PATH.fullmatch(path) if isinstance(path, str) else None
        post = kind == "http" and scope["method"] == "POST" and match is not None
        supported = (
            (ws and path == "/gateway/v1/ws")
            or post
            or (kind == "http" and scope["method"] == "GET" and path == "/gateway/v1/events")
        )
        if ws and (await receive())["type"] != "websocket.connect":
            return
        if not supported:
            await self._reject(send, ws, 404)
            return
        try:
            headers = _bound_headers(scope)
        except (TypeError, ValueError):
            await self._reject(send, ws, 400)
            return
        if "origin" in headers and headers["origin"] not in self._allowed_origins:
            await self._reject(send, ws, 403)
            return
        try:
            principal = await asyncio.to_thread(self.host_factory.authenticate, headers)
            identity = ConnectionIdentity.from_principal(principal) if principal is not None else None
        except (GatewayError, KeyError, TypeError, ValueError, PermissionError):
            principal = identity = None
        if principal is None or identity is None:
            await self._reject(send, ws, 401)
            return
        if post:
            assert match is not None
            await self._post(receive, send, match.group(1), identity)
        else:
            await self._serve(receive, send, ws, principal, identity)

    @staticmethod
    async def _reject(send: Send, ws: bool, status: int) -> None:
        if ws:
            await send({"type": "websocket.close", "code": 1008 if status < 500 else 1013})
            return
        await send({"type": "http.response.start", "status": status, "headers": [(b"cache-control", b"no-store")]})
        await send({"type": "http.response.body", "body": b""})

    async def _post(self, receive: Receive, send: Send, connection_id: str, identity: ConnectionIdentity) -> None:
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            part = event.get("body", b"")
            if len(body) + len(part) > self.limits.frame_bytes:
                await self._reject(send, False, 413)
                return
            body.extend(part)
            if not event.get("more_body", False):
                break
        if _parse(body)[0] is None:
            await self._reject(send, False, 400)
            return
        try:
            status = await asyncio.to_thread(self.router.admit, connection_id, identity, bytes(body), self.limits)
        except Exception:
            status = 503
        await self._reject(send, False, status)

    async def _route(self) -> None:
        while self._owned:
            owned = self._owned.copy()
            for cid, pending in tuple(self._route_pending.items()):
                found = owned.get(cid)
                if found is None:
                    self._route_pending.pop(cid, None)
                    continue
                identity, transport = found
                if not transport.is_open():
                    pending.clear()
                    self._route_pending.pop(cid, None)
                    continue
                while pending and not transport.input.full() and transport.is_open():
                    fingerprint, body = pending[0]
                    if identity.fingerprint != fingerprint:
                        transport.close()
                        pending.clear()
                        break
                    transport.input.put_nowait(body)
                    pending.popleft()
                if not pending:
                    self._route_pending.pop(cid, None)

            limits = {
                cid: max(self.limits.pending_frames - item.input.qsize() - len(self._route_pending.get(cid, ())), 0)
                for cid, (_, item) in owned.items()
            }
            try:
                live, frames = await asyncio.to_thread(self.router.poll, self._owner, limits)
            except Exception:
                live, frames = set(), []
            for cid, (_, transport) in owned.items():
                if cid not in live:
                    transport.close()
                    self._route_pending.pop(cid, None)
            for entry in frames:
                found = self._owned.get(entry.connection_id)
                if found is not None:
                    identity, transport = found
                    if identity.fingerprint != entry.fingerprint or len(entry.body) > self.limits.frame_bytes:
                        transport.close()
                        self._route_pending.pop(entry.connection_id, None)
                    else:
                        pending = self._route_pending.get(entry.connection_id)
                        if pending is not None:
                            if len(pending) >= self.limits.pending_frames:
                                transport.close()
                                pending.clear()
                                self._route_pending.pop(entry.connection_id, None)
                            else:
                                pending.append((entry.fingerprint, entry.body))
                            continue
                        try:
                            transport.input.put_nowait(entry.body)
                        except asyncio.QueueFull:
                            pending = self._route_pending.setdefault(entry.connection_id, deque())
                            pending.append((entry.fingerprint, entry.body))
            await asyncio.sleep(0.15)

    async def _serve(
        self, receive: Receive, send: Send, ws: bool, principal: Mapping[str, Any], identity: ConnectionIdentity
    ) -> None:
        connection_id = uuid4().hex
        transport = _Transport(connection_id, identity.tenant_id, self._quota)
        opening = asyncio.create_task(self._open(transport, ws, principal, identity))
        try:
            host = await asyncio.shield(opening)
        except asyncio.CancelledError:
            transport.close()
            # Executor calls can finish opening after the ASGI task is cancelled.
            cleanup = asyncio.create_task(self._abandon_open(connection_id, opening))
            await asyncio.shield(cleanup)
            raise
        except Exception:
            transport.close()
            await self._reject(send, ws, 503)
            return
        if host is None:
            await self._reject(send, ws, 429)
            return
        state = _Connection(host, transport, self._quota, self.stream)
        self._owned[connection_id] = (identity, transport)
        if self._pump is None or self._pump.done():
            self._pump = asyncio.create_task(self._route())
        try:
            if ws:
                await self._send(send, {"type": "websocket.accept"})
            else:
                await self._send(
                    send,
                    {
                        "type": "http.response.start",
                        "status": 200,
                        "headers": [
                            (b"content-type", b"text/event-stream"),
                            (b"cache-control", b"no-cache, no-store"),
                            (b"x-accel-buffering", b"no"),
                        ],
                    },
                )
            await self._write(send, ws, canonical_json_bytes(_frame("ready", connectionId=connection_id)))
            tasks = [
                asyncio.create_task(self._receive(receive, ws, transport)),
                asyncio.create_task(self._consume(state)),
                asyncio.create_task(self._deliver(send, ws, state)),
                asyncio.create_task(transport.closed.wait()),
            ]
            try:
                await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finally:
                transport.close()
                self._owned.pop(connection_id, None)
                pending = self._route_pending.pop(connection_id, None)
                if pending is not None:
                    pending.clear()
                await self._remove(connection_id)
                # A synchronous host callback may already own an admitted inbox transaction.
                for task in (tasks[0], tasks[2], tasks[3]):
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            with suppress(OSError, RuntimeError, TimeoutError):
                event = {"type": "websocket.close", "code": 1000} if ws else {"type": "http.response.body", "body": b""}
                await self._send(send, event)
        finally:
            transport.close()
            if self._owned.pop(connection_id, None) is not None:
                await self._remove(connection_id)
            await asyncio.to_thread(state.close)

    async def _open(
        self, transport: _Transport, ws: bool, principal: Mapping[str, Any], identity: ConnectionIdentity
    ) -> GatewayConnection | None:
        connection_id = transport.connection_id
        try:
            if not await asyncio.to_thread(
                self.router.register, connection_id, self._owner, identity, sse=not ws, limits=self.limits
            ):
                return None
            return await asyncio.to_thread(self.host_factory.open, principal, transport)
        except Exception:
            await self._remove(connection_id)
            raise

    async def _abandon_open(self, connection_id: str, opening: asyncio.Task[GatewayConnection | None]) -> None:
        with suppress(Exception):
            host = await opening
            if host is not None:
                await self._remove(connection_id)
                await asyncio.to_thread(host.close)

    async def _remove(self, connection_id: str) -> None:
        with suppress(Exception):
            await asyncio.to_thread(self.router.remove, connection_id, self._owner)

    async def _receive(self, receive: Receive, ws: bool, transport: _Transport) -> None:
        while True:
            event = await receive()
            if event["type"] in {"websocket.disconnect", "http.disconnect"}:
                return
            if not ws:
                continue
            text = event.get("text")
            if not isinstance(text, str):
                return
            try:
                raw = text.encode("utf-8")
            except UnicodeError:
                return
            if len(raw) > self.limits.frame_bytes:
                return
            if not await asyncio.to_thread(self.router.charge, transport.tenant_id, self.limits):
                _, request_id = _parse(raw)
                if request_id is not None:
                    transport.emit(_frame("error", requestId=request_id, code="limit_exceeded"))
                    continue
                return
            try:
                transport.input.put_nowait(raw)
            except asyncio.QueueFull:
                return

    async def _consume(self, conn: _Connection) -> None:
        while not conn.transport.closed.is_set():
            try:
                body = await asyncio.wait_for(conn.transport.input.get(), 0.15)
            except TimeoutError:
                pass
            else:
                async with conn.serial:
                    if conn.transport.is_open():
                        await asyncio.to_thread(conn.dispatch, body)
            async with conn.serial:
                if conn.transport.is_open():
                    await asyncio.to_thread(conn.poll)

    async def _deliver(self, send: Send, ws: bool, conn: _Connection) -> None:
        while not conn.transport.closed.is_set():
            entry = conn.transport.take()
            if entry is None:
                try:
                    await asyncio.wait_for(conn.transport.changed.wait(), 15)
                except TimeoutError:
                    if not ws:
                        await self._send(send, {"type": "http.response.body", "body": b": keep-alive\n\n", "more_body": True})
                continue
            release = True
            try:
                async with conn.serial:
                    try:
                        permitted = conn.transport.is_open() and await asyncio.to_thread(conn.permit, entry)
                    except (GatewayError, PermissionError) as exc:
                        release = False
                        conn.transport.delivered(entry)
                        code = exc.code if isinstance(exc, GatewayError) else "permission_denied"
                        conn.fail_delivery(entry, code)
                        continue
                if permitted:
                    await self._write(send, ws, entry.encoded)
            finally:
                if release:
                    conn.transport.delivered(entry)

    async def _send(self, send: Send, event: Wire) -> None:
        await asyncio.wait_for(send(event), timeout=self.limits.send_timeout)

    async def _write(self, send: Send, ws: bool, payload: bytes) -> None:
        if ws:
            await self._send(send, {"type": "websocket.send", "text": payload.decode("utf-8")})
        else:
            await self._send(send, {"type": "http.response.body", "body": b"data: " + payload + b"\n\n", "more_body": True})
