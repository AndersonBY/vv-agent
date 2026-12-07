"""Volatile wake hints and authorized assistant output transport contracts."""

from __future__ import annotations

import base64
import json
import math
import re
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, closing, contextmanager, suppress
from dataclasses import dataclass
from importlib import import_module
from queue import Empty, Full, Queue
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Literal, Protocol, Self
from urllib.parse import urlsplit

from vv_agent.kernel._canonical_json import MAX_WIRE_INTEGER

MAX_STREAM_CHUNK_BYTES = 2048
_MAX_IDENTITY_BYTES = 1024
_MAX_BROKER_PAYLOAD_BYTES = 7900
_BROKER_POLL_SECONDS = 0.2


def _validate_identity(value: str) -> None:
    if type(value) is not str or not value.strip() or len(value.encode("utf-8")) > _MAX_IDENTITY_BYTES or "\x00" in value:
        raise ValueError("bus identity must be nonempty bounded UTF-8 text")


def _validate_offset(offset: int) -> None:
    if type(offset) is not int or not 0 <= offset <= MAX_WIRE_INTEGER:
        raise ValueError("stream offset must be a nonnegative JSON-safe integer")


def _validate_chunk(offset: int, delta: bytes) -> None:
    _validate_offset(offset)
    if type(delta) is not bytes or not 0 < len(delta) <= MAX_STREAM_CHUNK_BYTES:
        raise ValueError("stream delta must be nonempty bounded bytes")
    _validate_offset(offset + len(delta))
    delta.decode("utf-8")


@dataclass(frozen=True, slots=True)
class StreamKey:
    tenant_id: str
    session_id: str
    turn_id: str
    call_id: str
    writer_epoch: int
    lane: Literal["assistant"] = "assistant"

    def __post_init__(self) -> None:
        for identity in (self.tenant_id, self.session_id, self.turn_id, self.call_id):
            _validate_identity(identity)
        if type(self.writer_epoch) is not int or not 1 <= self.writer_epoch <= MAX_WIRE_INTEGER:
            raise ValueError("writer epoch must be a positive JSON-safe integer")
        if self.lane != "assistant":
            raise ValueError("the only supported stream lane is assistant")


type WakeHint = tuple[str, str]
type StreamChunk = tuple[StreamKey, int, bytes]
type StreamDelta = tuple[int, bytes]


class Subscription[T]:
    """A bounded mailbox. Overflow drops old volatile data and preserves newer offsets."""

    def __init__(self, capacity: int, discard: Callable[[Subscription[T]], None]) -> None:
        self._values: deque[T] = deque(maxlen=capacity)
        self._discard = discard
        self._condition = Condition()
        self._closed = False

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def receive(self, timeout: float | None = None) -> T | None:
        """Wait for a value and return None after timeout or closure."""
        if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
            raise ValueError("subscription timeout must be finite and nonnegative")
        with self._condition:
            self._condition.wait_for(lambda: self._closed or bool(self._values), timeout)
            return self._values.popleft() if self._values else None

    def _offer(self, value: T) -> None:
        with self._condition:
            if not self._closed:
                self._values.append(value)
                self._condition.notify()

    def _stop(self) -> None:
        with self._condition:
            self._closed = True
            self._values.clear()
            self._condition.notify_all()

    def close(self) -> None:
        self._stop()
        self._discard(self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __iter__(self) -> Self:
        return self

    def __next__(self) -> T:
        value = self.receive()
        if value is None:
            raise StopIteration
        return value


class WakeBus(Protocol):
    """Publish a hint only after the authoritative transaction commits."""

    def publish(self, tenant_id: str, session_id: str) -> None: ...
    def subscribe(self) -> Subscription[WakeHint]: ...
    def close(self) -> None: ...


class StreamBus(Protocol):
    """Best-effort assistant text for trusted, externally authorized callers."""

    def publish(self, key: StreamKey, offset: int, delta: bytes) -> None: ...
    def subscribe(self, key: StreamKey, from_offset: int = 0) -> Subscription[StreamDelta]: ...
    def subscribe_session(self, tenant_id: str, session_id: str) -> Subscription[StreamChunk]: ...
    def close(self) -> None: ...


class _MailboxGroup[Item, Message]:
    def __init__(self, capacity: int, max_subscriptions: int) -> None:
        self._capacity = capacity
        self._max_subscriptions = max_subscriptions
        self._lock = Lock()
        self._closed = False
        self._subscriptions: dict[Subscription[Item], Callable[[Message], Item | None]] = {}

    def subscribe(self, select: Callable[[Message], Item | None]) -> Subscription[Item]:
        subscription = Subscription(self._capacity, self._discard)
        with self._lock:
            if self._closed:
                raise RuntimeError("bus is closed")
            if len(self._subscriptions) >= self._max_subscriptions:
                raise RuntimeError("bus subscription capacity exceeded")
            self._subscriptions[subscription] = select
        return subscription

    def _discard(self, subscription: Subscription[Item]) -> None:
        with self._lock:
            self._subscriptions.pop(subscription, None)

    def offer(self, message: Message) -> None:
        with self._lock:
            for subscription, select in self._subscriptions.items():
                value = select(message)
                if value is not None:
                    subscription._offer(value)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for subscription in self._subscriptions:
                subscription._stop()
            self._subscriptions.clear()


def _validate_capacity(capacity: int, max_subscriptions: int) -> None:
    if any(type(value) is not int or value <= 0 for value in (capacity, max_subscriptions)):
        raise ValueError("bus capacity and maximum subscriptions must be positive integers")


class InProcessWakeBus:
    def __init__(self, *, capacity: int = 64, max_subscriptions: int = 256) -> None:
        _validate_capacity(capacity, max_subscriptions)
        self._hints = _MailboxGroup[WakeHint, WakeHint](capacity, max_subscriptions)

    def publish(self, tenant_id: str, session_id: str) -> None:
        _validate_identity(tenant_id)
        _validate_identity(session_id)
        self._send((tenant_id, session_id))

    def _send(self, hint: WakeHint) -> None:
        self._hints.offer(hint)

    def subscribe(self) -> Subscription[WakeHint]:
        return self._hints.subscribe(lambda hint: hint)

    def close(self) -> None:
        self._hints.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class InProcessStreamBus:
    """Fan out complete chunks, without retaining data for new subscriptions."""

    def __init__(self, *, capacity: int = 64, max_subscriptions: int = 256) -> None:
        _validate_capacity(capacity, max_subscriptions)
        self._deltas = _MailboxGroup[StreamDelta, StreamChunk](capacity, max_subscriptions)
        self._sessions = _MailboxGroup[StreamChunk, StreamChunk](capacity, max_subscriptions)

    def publish(self, key: StreamKey, offset: int, delta: bytes) -> None:
        if not isinstance(key, StreamKey):
            raise TypeError("stream key must be a StreamKey")
        _validate_chunk(offset, delta)
        self._send((key, offset, delta))

    def _send(self, message: StreamChunk) -> None:
        self._deliver(message)

    def _deliver(self, message: StreamChunk) -> None:
        self._deltas.offer(message)
        self._sessions.offer(message)

    def subscribe(self, key: StreamKey, from_offset: int = 0) -> Subscription[StreamDelta]:
        if not isinstance(key, StreamKey):
            raise TypeError("stream key must be a StreamKey")
        _validate_offset(from_offset)
        next_offset = from_offset

        def select(message: StreamChunk) -> StreamDelta | None:
            nonlocal next_offset
            incoming_key, offset, delta = message
            if incoming_key != key or offset < next_offset:
                return None
            next_offset = offset + len(delta)
            return offset, delta

        return self._deltas.subscribe(select)

    def subscribe_session(self, tenant_id: str, session_id: str) -> Subscription[StreamChunk]:
        _validate_identity(tenant_id)
        _validate_identity(session_id)

        def select(message: StreamChunk) -> StreamChunk | None:
            key = message[0]
            return message if (key.tenant_id, key.session_id) == (tenant_id, session_id) else None

        return self._sessions.subscribe(select)

    def close(self) -> None:
        self._deltas.close()
        self._sessions.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class _Broker(Protocol):
    @property
    def errors(self) -> tuple[type[Exception], ...]: ...

    def publisher(self) -> AbstractContextManager[Callable[[str], None]]: ...
    def listener(self, stopped: Event) -> AbstractContextManager[Iterator[str]]: ...


class _RemoteBus:
    """Own bounded outbound buffering and independent broker connections."""

    def __init__(self, broker: _Broker, deliver: Callable[[str], None], capacity: int) -> None:
        self._broker = broker
        self._deliver = deliver
        self._outbound: Queue[str] = Queue(capacity)
        self._stopped = Event()
        self._send_lock = Lock()
        self._publisher = Thread(target=self._publish, name="gateway-bus-publisher", daemon=True)
        self._listener = Thread(target=self._listen, name="gateway-bus-listener", daemon=True)
        self._publisher.start()
        try:
            self._listener.start()
        except BaseException:
            self._stopped.set()
            self._publisher.join(timeout=3)
            raise

    def send(self, values: list[object]) -> None:
        value = json.dumps(values, ensure_ascii=False, separators=(",", ":"))
        if len(value.encode("utf-8")) > _MAX_BROKER_PAYLOAD_BYTES:
            return
        with self._send_lock:
            if not self._stopped.is_set():
                with suppress(Full):
                    self._outbound.put_nowait(value)

    def _publish(self) -> None:
        while not self._stopped.is_set():
            try:
                value = self._outbound.get(timeout=_BROKER_POLL_SECONDS)
            except Empty:
                continue
            try:
                with self._broker.publisher() as send:
                    while not self._stopped.is_set():
                        send(value)
                        while not self._stopped.is_set():
                            try:
                                value = self._outbound.get(timeout=_BROKER_POLL_SECONDS)
                            except Empty:
                                continue
                            break
            except self._broker.errors:
                self._stopped.wait(_BROKER_POLL_SECONDS)

    def _listen(self) -> None:
        delay = _BROKER_POLL_SECONDS
        while not self._stopped.is_set():
            started = monotonic()
            try:
                with self._broker.listener(self._stopped) as messages:
                    for value in messages:
                        if self._stopped.is_set():
                            return
                        self._deliver(value)
            except self._broker.errors:
                if monotonic() - started >= 1:
                    delay = _BROKER_POLL_SECONDS
            self._stopped.wait(delay)
            delay = min(2, delay * 2)

    def close(self) -> None:
        with self._send_lock:
            self._stopped.set()
        deadline = monotonic() + 3
        for thread in (self._publisher, self._listener):
            thread.join(timeout=max(0, deadline - monotonic()))
        while not self._outbound.empty():
            with suppress(Empty):
                self._outbound.get_nowait()


def _broker_channel(namespace: str, trusted_broker: bool, lane: str) -> str:
    # Payloads can be read by broker administrators and by other authorized listeners.
    if trusted_broker is not True:
        raise ValueError("remote buses require a broker isolated to trusted publishers and listeners")
    if not isinstance(namespace, str) or re.fullmatch(r"[a-z][a-z0-9_]{0,39}", namespace) is None:
        raise ValueError("broker namespace must be a lowercase ASCII identifier up to 40 bytes")
    return f"vv_agent_{namespace}_{lane}"


def _wire_values(payload: str, version: str, size: int) -> list | None:
    if len(payload) > _MAX_BROKER_PAYLOAD_BYTES or len(payload.encode("utf-8")) > _MAX_BROKER_PAYLOAD_BYTES:
        return None
    values = json.loads(payload)
    return values if isinstance(values, list) and len(values) == size and values[0] == version else None


class _RemoteWakeBus(InProcessWakeBus):
    def __init__(self, broker: _Broker, *, capacity: int, max_subscriptions: int) -> None:
        super().__init__(capacity=capacity, max_subscriptions=max_subscriptions)
        self._remote = _RemoteBus(broker, self._receive, capacity)

    def _receive(self, payload: str) -> None:
        try:
            values = _wire_values(payload, "w1", 3)
            if values is None:
                return
            _, tenant_id, session_id = values
            _validate_identity(tenant_id)
            _validate_identity(session_id)
        except (ValueError, TypeError, RecursionError):
            return
        self._hints.offer((tenant_id, session_id))

    def _send(self, hint: WakeHint) -> None:
        self._remote.send(["w1", *hint])

    def close(self) -> None:
        super().close()
        self._remote.close()


class _RemoteStreamBus(InProcessStreamBus):
    def __init__(self, broker: _Broker, *, capacity: int, max_subscriptions: int) -> None:
        super().__init__(capacity=capacity, max_subscriptions=max_subscriptions)
        self._remote = _RemoteBus(broker, self._receive, capacity)

    def _receive(self, payload: str) -> None:
        try:
            values = _wire_values(payload, "s1", 8)
            if values is None:
                return
            _, tenant_id, session_id, turn_id, call_id, epoch, offset, encoded = values
            if type(encoded) is not str or len(encoded) > 4 * ((MAX_STREAM_CHUNK_BYTES + 2) // 3):
                return
            delta = base64.b64decode(encoded, validate=True)
            key = StreamKey(tenant_id, session_id, turn_id, call_id, epoch)
            _validate_chunk(offset, delta)
        except (ValueError, TypeError, RecursionError):
            return
        self._deliver((key, offset, delta))

    def _send(self, message: StreamChunk) -> None:
        key, offset, delta = message
        encoded = base64.b64encode(delta).decode("ascii")
        self._remote.send(["s1", key.tenant_id, key.session_id, key.turn_id, key.call_id, key.writer_epoch, offset, encoded])

    def close(self) -> None:
        super().close()
        self._remote.close()


class _PostgresBroker:
    def __init__(self, conninfo: str, channel: str) -> None:
        try:
            import psycopg
            from psycopg import sql
        except ImportError:
            raise ImportError("PostgreSQL buses require vv-agent[postgres]") from None

        self._connect = psycopg.connect
        self._listen_sql = sql.SQL("LISTEN {}").format(sql.Identifier(channel))
        self._conninfo = conninfo
        self.channel = channel
        self.errors: tuple[type[Exception], ...] = (psycopg.Error, OSError)

    @contextmanager
    def publisher(self) -> Iterator[Callable[[str], None]]:
        with self._connect(
            self._conninfo,
            autocommit=True,
            connect_timeout=2,
            application_name=f"{self.channel}/send",
            options="-c statement_timeout=1000",
            keepalives_idle=5,
            keepalives_interval=2,
            keepalives_count=2,
            tcp_user_timeout=3000,
        ) as connection:

            def send(payload: str) -> None:
                connection.execute("SELECT pg_notify(%s, %s)", (self.channel, payload))

            yield send

    @contextmanager
    def listener(self, stopped: Event) -> Iterator[Iterator[str]]:
        with self._connect(
            self._conninfo,
            autocommit=True,
            connect_timeout=2,
            application_name=f"{self.channel}/listen",
            options="-c statement_timeout=1000",
            keepalives_idle=5,
            keepalives_interval=2,
            keepalives_count=2,
            tcp_user_timeout=3000,
        ) as connection:
            connection.execute(self._listen_sql)

            def receive() -> Iterator[str]:
                while not stopped.is_set():
                    for notice in connection.notifies(timeout=_BROKER_POLL_SECONDS):
                        if notice.channel == self.channel:
                            yield notice.payload

            yield receive()


class PostgresWakeBus(_RemoteWakeBus):
    """PostgreSQL wake hints through a trusted notification database."""

    def __init__(
        self, conninfo: str, *, namespace: str, trusted_broker: bool, capacity: int = 64, max_subscriptions: int = 256
    ) -> None:
        channel = _broker_channel(namespace, trusted_broker, "wake")
        super().__init__(_PostgresBroker(conninfo, channel), capacity=capacity, max_subscriptions=max_subscriptions)


class PostgresStreamBus(_RemoteStreamBus):
    """Send assistant bytes through a database restricted to trusted roles.

    LISTEN/NOTIFY payloads are visible to all connected roles. The namespace
    does not provide access control. Pass credentials for the trusted broker
    database instead of reusing a tenant-facing connection.
    """

    def __init__(
        self, conninfo: str, *, namespace: str, trusted_broker: bool, capacity: int = 64, max_subscriptions: int = 256
    ) -> None:
        channel = _broker_channel(namespace, trusted_broker, "stream")
        super().__init__(_PostgresBroker(conninfo, channel), capacity=capacity, max_subscriptions=max_subscriptions)


class _RedisBroker:
    def __init__(self, url: str, channel: str) -> None:
        try:
            parsed = urlsplit(url)
            if parsed.scheme not in {"redis", "rediss"} or not parsed.hostname or parsed.query or parsed.fragment:
                raise ValueError
            _ = parsed.port
        except ValueError:
            raise ValueError("Redis bus URL must identify a server without query or fragment") from None
        try:
            self._redis = import_module("redis")
            self._retry = import_module("redis.retry").Retry(import_module("redis.backoff").NoBackoff(), 0)
        except ImportError:
            raise ImportError("Redis buses require vv-agent[gateway-redis]") from None
        self._url = url
        self._tls = parsed.scheme == "rediss"
        self.channel = channel
        self.errors: tuple[type[Exception], ...] = (self._redis.RedisError, OSError)

    def _client(self):
        tls = {"ssl_check_hostname": True, "ssl_cert_reqs": "required"} if self._tls else {}
        return self._redis.Redis.from_url(
            self._url,
            socket_connect_timeout=1,
            socket_timeout=1,
            retry=self._retry,
            health_check_interval=1,
            protocol=2,
            **tls,
        )

    @contextmanager
    def publisher(self) -> Iterator[Callable[[str], None]]:
        with closing(self._client()) as client:

            def send(payload: str) -> None:
                client.publish(self.channel, payload)

            yield send

    @contextmanager
    def listener(self, stopped: Event) -> Iterator[Iterator[str]]:
        with closing(self._client()) as client, client.pubsub(ignore_subscribe_messages=True) as subscriber:
            subscriber.subscribe(self.channel)

            def receive() -> Iterator[str]:
                while not stopped.is_set():
                    message = subscriber.get_message(timeout=_BROKER_POLL_SECONDS)
                    if message is not None and message["type"] == "message":
                        data = message["data"]
                        if isinstance(data, bytes) and len(data) <= _MAX_BROKER_PAYLOAD_BYTES:
                            with suppress(UnicodeDecodeError):
                                yield data.decode("utf-8")

            yield receive()


class RedisWakeBus(_RemoteWakeBus):
    """Redis Pub/Sub wake hints on a trusted, isolated channel namespace."""

    def __init__(
        self, url: str, *, namespace: str, trusted_broker: bool, capacity: int = 64, max_subscriptions: int = 256
    ) -> None:
        channel = _broker_channel(namespace, trusted_broker, "wake")
        super().__init__(_RedisBroker(url, channel), capacity=capacity, max_subscriptions=max_subscriptions)


class RedisStreamBus(_RemoteStreamBus):
    """Send assistant bytes through Redis Pub/Sub with tenant-facing roles excluded.

    Restrict publishers and listeners using broker ACLs. For a networked
    broker, use a rediss URL for certificate and hostname verification.
    """

    def __init__(
        self, url: str, *, namespace: str, trusted_broker: bool, capacity: int = 64, max_subscriptions: int = 256
    ) -> None:
        channel = _broker_channel(namespace, trusted_broker, "stream")
        super().__init__(_RedisBroker(url, channel), capacity=capacity, max_subscriptions=max_subscriptions)
