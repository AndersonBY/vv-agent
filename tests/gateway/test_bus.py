from __future__ import annotations

import os
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import replace
from time import monotonic
from typing import TypedDict
from uuid import uuid4

import pytest

from vv_agent.gateway.bus import (
    MAX_STREAM_CHUNK_BYTES,
    InProcessStreamBus,
    InProcessWakeBus,
    PostgresStreamBus,
    PostgresWakeBus,
    RedisStreamBus,
    RedisWakeBus,
    StreamKey,
    Subscription,
)

KEY = StreamKey("tenant-a", "session", "turn", "model/1", 1)


class _BrokerOptions(TypedDict):
    namespace: str
    trusted_broker: bool


def test_wake_is_bounded_fanout_and_close_unblocks_subscribers() -> None:
    with InProcessWakeBus(capacity=2, max_subscriptions=2) as wake, wake.subscribe() as first, wake.subscribe() as second:
        with pytest.raises(RuntimeError, match="capacity"):
            wake.subscribe()
        for session in ("one", "two", "three"):
            wake.publish("tenant", session)
        assert first.receive(0) == ("tenant", "two")
        assert second.receive(0) == ("tenant", "two")
        first.close()
        with wake.subscribe() as future:
            assert future.receive(0) is None
        assert next(second) == ("tenant", "three")
        wake.close()
        assert second.closed
        assert second.receive(0) is None
        with pytest.raises(StopIteration):
            next(second)


def test_stream_enforces_utf8_boundaries_and_isolates_whole_keys() -> None:
    other_tenant = replace(KEY, tenant_id="tenant-b")
    next_writer = replace(KEY, writer_epoch=2)
    first = "𐀀".encode()
    next_chunk = "é".encode()
    with (
        InProcessStreamBus() as stream,
        stream.subscribe(KEY, from_offset=1) as exact,
        stream.subscribe_session(KEY.tenant_id, KEY.session_id) as local,
        stream.subscribe_session(other_tenant.tenant_id, other_tenant.session_id) as foreign,
    ):
        stream.publish(KEY, 0, first)
        stream.publish(KEY, len(first), next_chunk)
        stream.publish(KEY, len(first), next_chunk)
        stream.publish(next_writer, 0, b"new")
        stream.publish(other_tenant, 0, b"separate")

        assert exact.receive(0) == (4, next_chunk)
        assert exact.receive(0) is None
        assert local.receive(0) == (KEY, 0, first)
        assert local.receive(0) == (KEY, 4, next_chunk)
        assert local.receive(0) == (KEY, 4, next_chunk)
        assert local.receive(0) == (next_writer, 0, b"new")
        assert local.receive(0) is None
        assert foreign.receive(0) == (other_tenant, 0, b"separate")
        assert foreign.receive(0) is None


@pytest.mark.parametrize(
    ("offset", "delta"),
    [
        (True, b"x"),
        (-1, b"x"),
        (2**53 - 1, b"x"),
        (0, b""),
        (0, b"x" * (MAX_STREAM_CHUNK_BYTES + 1)),
        (0, b"\xf0"),
    ],
)
def test_stream_rejects_invalid_chunks(offset: int, delta: bytes) -> None:
    with InProcessStreamBus() as stream, pytest.raises(ValueError):
        stream.publish(KEY, offset, delta)


@pytest.mark.parametrize("bus", [PostgresWakeBus, PostgresStreamBus, RedisWakeBus, RedisStreamBus])
def test_remote_bus_requires_trusted_broker(bus) -> None:
    with pytest.raises(ValueError, match="isolated"):
        bus("", namespace="valid", trusted_broker=False)
    with pytest.raises(ValueError, match="namespace"):
        bus("", namespace="invalid space", trusted_broker=True)


def _receive_after_subscription[T](subscription: Subscription[T], publish: Callable[[], None], *, expected: T) -> None:
    # Remote broker listeners may miss messages while starting or reconnecting.
    deadline = monotonic() + 8
    while monotonic() < deadline:
        publish()
        result = subscription.receive(0.2)
        if result == expected:
            return
    pytest.fail("broker listener did not receive a hint")


@pytest.mark.postgres
def test_postgres_bus_uses_real_notifications_and_reconnects(postgres_admin_dsn) -> None:
    import psycopg

    namespace = "test_" + uuid4().hex
    kwargs: _BrokerOptions = {"namespace": namespace, "trusted_broker": True}
    wake_channel = f"vv_agent_{namespace}_wake"
    with (
        psycopg.connect(postgres_admin_dsn, autocommit=True, connect_timeout=3) as admin,
        PostgresWakeBus(postgres_admin_dsn, **kwargs) as writer,
        PostgresWakeBus(postgres_admin_dsn, **kwargs) as listener,
        listener.subscribe() as hints,
        PostgresStreamBus(postgres_admin_dsn, **kwargs) as stream_writer,
        PostgresStreamBus(postgres_admin_dsn, **kwargs) as stream_listener,
        stream_listener.subscribe(KEY) as chunks,
        stream_listener.subscribe_session("tenant-b", KEY.session_id) as foreign,
    ):
        assert admin.info.server_version >= 170000
        _receive_after_subscription(hints, lambda: writer.publish("tenant-a", "before"), expected=("tenant-a", "before"))
        # Drop the already subscribed connection before requiring a later hint.
        listeners = admin.execute(
            "SELECT pid FROM pg_stat_activity WHERE application_name = %s",
            (f"{wake_channel}/listen",),
        ).fetchall()
        assert listeners
        for (pid,) in listeners:
            assert admin.execute("SELECT pg_terminate_backend(%s, 2000)", (pid,)).fetchone() == (True,)
        with listener.subscribe() as reconnected:
            _receive_after_subscription(reconnected, lambda: writer.publish("tenant-a", "after"), expected=("tenant-a", "after"))

        delta = "后续𐀀".encode()
        _receive_after_subscription(chunks, lambda: stream_writer.publish(KEY, 0, delta), expected=(0, delta))
        admin.execute("SELECT pg_notify(%s, %s)", (f"vv_agent_{namespace}_stream", '["s1","malformed"]'))
        _receive_after_subscription(chunks, lambda: stream_writer.publish(KEY, len(delta), b"x"), expected=(len(delta), b"x"))
        assert foreign.receive(0) is None

    assert admin.closed


def test_optional_redis_bus_uses_real_pubsub() -> None:
    url = os.environ.get("VV_AGENT_TEST_REDIS_URL")
    if url is None:
        pytest.skip("requires disposable Redis configured by VV_AGENT_TEST_REDIS_URL")
    kwargs: _BrokerOptions = {"namespace": "test_" + uuid4().hex, "trusted_broker": True}
    with ExitStack() as stack:
        publisher = stack.enter_context(RedisWakeBus(url, **kwargs))
        listener = stack.enter_context(RedisWakeBus(url, **kwargs))
        hints = stack.enter_context(listener.subscribe())
        _receive_after_subscription(hints, lambda: publisher.publish("tenant", "session"), expected=("tenant", "session"))

        producer = stack.enter_context(RedisStreamBus(url, **kwargs))
        consumer = stack.enter_context(RedisStreamBus(url, **kwargs))
        chunks = stack.enter_context(consumer.subscribe_session(KEY.tenant_id, KEY.session_id))
        delta = "完成".encode()
        _receive_after_subscription(chunks, lambda: producer.publish(KEY, 0, delta), expected=(KEY, 0, delta))
