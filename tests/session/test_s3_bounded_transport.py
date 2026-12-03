from __future__ import annotations

import sqlite3
from contextlib import closing, suppress
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socket import SO_RCVBUF, SOL_SOCKET
from threading import Event, Thread
from time import monotonic_ns, sleep
from typing import Any

import pytest

from vv_agent.kernel._content import ContentCleanupUnavailable
from vv_agent.session._s3_transport import _S3ProcessTransport, _S3Request, _S3TransportError, _S3TransportTimeout
from vv_agent.session._sqlite_allocation_journal import SQLiteAllocationJournal
from vv_agent.session.s3_content import CiphertextTemporarilyUnavailable, S3CiphertextStore

from .test_s3_reservation_adapter import _OWNER, _pin

_PAYLOAD = b"0123456789abcdefghijklmnopqrstuv"
_LARGE_SIZE = 65 * 1024 * 1024


def _client(endpoint_url: str, *, socket_timeout: float = 1) -> Any:
    boto3 = pytest.importorskip("boto3")
    config = pytest.importorskip("botocore.config")

    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        region_name="us-east-1",
        aws_access_key_id="fixture-access",
        aws_secret_access_key="fixture-secret",
        config=config.Config(
            connect_timeout=socket_timeout,
            read_timeout=socket_timeout,
            proxies={},
            retries={"total_max_attempts": 1, "mode": "standard"},
            s3={"addressing_style": "path"},
        ),
    )


class _Server:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.calls: list[str] = []
        self.release = Event()
        self.upload_prefix = b""
        self.upload_observed = Event()

        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self) -> None:
                if owner.mode == "stop-reading":
                    self.request.setsockopt(SOL_SOCKET, SO_RCVBUF, 4096)
                super().setup()

            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_GET(self) -> None:
                owner.calls.append("GET")
                if self.path.endswith("?versioning"):
                    metadata = b"<VersioningConfiguration/>"
                    if owner.mode == "oversized-metadata":
                        metadata += b" " * (65 * 1024)
                    with suppress(BrokenPipeError, ConnectionResetError):
                        self._reply(200, metadata)
                    return
                if owner.mode == "missing":
                    self._reply(404, b"<Error><Code>NoSuchKey</Code><Message>missing key</Message></Error>")
                    return
                if owner.mode == "large":
                    self.send_response(200)
                    self.send_header("Content-Length", str(_LARGE_SIZE))
                    self.end_headers()
                    chunk = b"x" * (1024 * 1024)
                    for _ in range(_LARGE_SIZE // len(chunk)):
                        self.wfile.write(chunk)
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(_PAYLOAD)))
                self.end_headers()
                with suppress(BrokenPipeError, ConnectionResetError):
                    if owner.mode == "trickle-get":
                        for offset in range(0, len(_PAYLOAD), 4):
                            self.wfile.write(_PAYLOAD[offset : offset + 4])
                            sleep(0.08)
                    else:
                        if owner.mode == "delayed-get":
                            owner.release.wait(2)
                        self.wfile.write(_PAYLOAD)

            def do_PUT(self) -> None:
                owner.calls.append("PUT")
                if owner.mode == "stop-reading":
                    owner.upload_prefix = self.rfile.read(1)
                    owner.upload_observed.set()
                    owner.release.wait(2)
                    self.close_connection = True
                    return
                self.rfile.read(int(self.headers["Content-Length"]))
                if owner.mode == "slow-publication":
                    with suppress(BrokenPipeError, ConnectionResetError):
                        sleep(0.12)
                        if self.headers.get("If-Match") is not None:
                            owner.release.wait(2)
                        self._reply(200, b"", headers={"ETag": '"fixture"'})
                    return
                if owner.mode == "trickle-put":
                    with suppress(BrokenPipeError, ConnectionResetError):
                        for chunk in (b"HTTP/1.1 200 OK\r\n", b'ETag: "fixture"\r\n', b"X-Test: trace\r\n"):
                            self.wfile.write(chunk)
                            sleep(0.2)
                        self.wfile.write(b"Content-Length: 0\r\n\r\n")
                    return
                self._reply(200, b"", headers={"ETag": '"fixture"'})

            def do_DELETE(self) -> None:
                owner.calls.append("DELETE")
                with suppress(BrokenPipeError, ConnectionResetError):
                    if owner.mode == "delayed-delete":
                        owner.release.wait(2)
                    self._reply(204, b"")

            def _reply(self, status: int, body: bytes, headers: dict[str, str] | None = None) -> None:
                self.send_response(status)
                for name, value in (headers or {}).items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        if mode == "stop-reading":
            self.server.daemon_threads = False
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    @property
    def endpoint_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}"

    def __enter__(self) -> _Server:
        self.thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.release.set()
        self.server.shutdown()
        self.thread.join(timeout=2)
        self.server.server_close()


def _transport(server: _Server, *, socket_timeout: float = 1) -> _S3ProcessTransport:
    pytest.importorskip("boto3")
    return _S3ProcessTransport(
        partial(_client, server.endpoint_url, socket_timeout=socket_timeout), endpoint_url=server.endpoint_url
    )


def _put(body: bytes = b"marker") -> _S3Request:
    return _S3Request("put_object", "fixture", "ciphertext", body=body, if_none_match="*")


def _get() -> _S3Request:
    return _S3Request("get_object", "fixture", "ciphertext", ciphertext_size=len(_PAYLOAD))


def _deadline(seconds: float = 0.2) -> int:
    return monotonic_ns() + int(seconds * 1_000_000_000)


def test_authorizer_rejects_before_dispatch() -> None:
    def reject() -> int:
        raise RuntimeError("fence expired")

    with _Server("normal") as server, _transport(server) as transport:
        with pytest.raises(RuntimeError, match="expired"):
            transport.execute(_put(), deadline_ns=_deadline(), authorize=reject)
        assert server.calls == []
        assert transport.execute(_get(), deadline_ns=_deadline()).body == _PAYLOAD
    assert server.calls == ["GET"]


def test_authorizer_timeout_cancels_before_dispatch_and_keeps_worker() -> None:
    error = TimeoutError("authorization budget expired")

    def expire() -> int:
        raise error

    with _Server("normal") as server, _transport(server) as transport:
        with pytest.raises(TimeoutError) as raised:
            transport.execute(_put(), deadline_ns=_deadline(), authorize=expire)
        assert raised.value is error
        assert server.calls == []
        assert transport.execute(_get(), deadline_ns=_deadline()).body == _PAYLOAD
    assert server.calls == ["GET"]


def test_authorizer_can_tighten_deadline_before_dispatch() -> None:
    with _Server("trickle-put") as server, _transport(server) as transport, pytest.raises(_S3TransportTimeout) as raised:
        transport.execute(_put(), deadline_ns=_deadline(), authorize=monotonic_ns)
    assert raised.value.may_have_dispatched is False
    assert server.calls == []


@pytest.mark.parametrize("mode,method", [("trickle-put", "PUT"), ("trickle-get", "GET"), ("delayed-get", "GET")])
def test_cumulative_deadline_rejects_stalled_or_trickled_response(mode: str, method: str) -> None:
    with _Server(mode) as server, _transport(server) as transport:
        deadline_ns = _deadline()
        with pytest.raises(_S3TransportTimeout) as raised:
            transport.execute(_put() if method == "PUT" else _get(), deadline_ns=deadline_ns)
        assert raised.value.may_have_dispatched is True
        assert monotonic_ns() < deadline_ns + 200_000_000
        assert server.calls == [method]


@pytest.mark.parametrize(
    "seconds,require_upload",
    [pytest.param(0.35, False, id="tight-budget"), pytest.param(2, True, id="blocked-write")],
)
def test_upload_deadline_rejects_server_that_never_reads_and_invalidates_slot(seconds: float, require_upload: bool) -> None:
    request = _put(b"x" * (16 * 1024 * 1024))
    with _Server("stop-reading") as server, _transport(server, socket_timeout=3) as transport:
        deadline_ns = _deadline(seconds)
        with pytest.raises(_S3TransportTimeout) as raised:
            transport.execute(request, deadline_ns=deadline_ns)
        assert deadline_ns <= monotonic_ns() < deadline_ns + 250_000_000
        with pytest.raises(_S3TransportError, match="slot is unavailable"):
            transport.execute(_put(), deadline_ns=_deadline())
        if require_upload:
            assert raised.value.may_have_dispatched is True
            assert server.upload_observed.wait(2)
            assert server.upload_prefix == b"x"
    if require_upload:
        assert server.calls == ["PUT"]
    elif raised.value.may_have_dispatched:
        assert server.calls in ([], ["PUT"])
    else:
        assert server.calls == []


def test_one_send_per_request_after_success() -> None:
    with _Server("normal") as server, _transport(server) as transport:
        deadline_ns = _deadline(1)
        versioning = transport.execute(_S3Request("get_bucket_versioning", "fixture"), deadline_ns=deadline_ns)
        assert versioning.status == 200 and versioning.versioning is None
        marker = transport.execute(_put(), deadline_ns=deadline_ns)
        assert marker.status == 200 and marker.etag == '"fixture"'
        body = transport.execute(_get(), deadline_ns=deadline_ns)
        assert body.status == 200 and body.body == _PAYLOAD
        deleted = transport.execute(_S3Request("delete_object", "fixture", "ciphertext"), deadline_ns=deadline_ns)
        assert deleted.status == 204 and not deleted.delete_marker
    assert server.calls == ["GET", "PUT", "GET", "DELETE"]


def test_transport_gets_exact_large_ciphertext_without_a_fixed_content_cap() -> None:
    with _Server("large") as server, _transport(server) as transport:
        request = _S3Request("get_object", "fixture", "ciphertext", ciphertext_size=_LARGE_SIZE)
        # Allow scheduling and IPC headroom for the full 65 MiB response.
        reply = transport.execute(request, deadline_ns=_deadline(15))
        assert reply.body is not None and len(reply.body) == _LARGE_SIZE
        assert reply.body.count(b"x") == _LARGE_SIZE
    assert server.calls == ["GET"]


def test_real_botocore_parses_bounded_xml_errors() -> None:
    with _Server("missing") as server, _transport(server) as transport:
        reply = transport.execute(_get(), deadline_ns=_deadline(1))
        assert reply.error == "missing"
    assert server.calls == ["GET"]


def test_real_botocore_rejects_oversized_response_metadata() -> None:
    with _Server("oversized-metadata") as server, _transport(server) as transport:
        reply = transport.execute(_S3Request("get_bucket_versioning", "fixture"), deadline_ns=_deadline(1))
        assert reply.error == "unavailable"
    assert server.calls == ["GET"]


def _provision_journal(path: Path) -> SQLiteAllocationJournal:
    identity = SQLiteAllocationJournal.provision(path, database_id="primary", namespace="fixture")
    return SQLiteAllocationJournal(path, identity)


def test_real_transport_timeout_leaves_bound_orphan_after_primary_rollback(tmp_path: Path) -> None:
    journal = _provision_journal(tmp_path / "allocation.sqlite")
    with (
        _Server("slow-publication") as server,
        _transport(server) as transport,
        closing(sqlite3.connect(tmp_path / "primary.sqlite")) as primary,
    ):
        store = S3CiphertextStore(transport, bucket="fixture", journal=journal)
        primary.execute("CREATE TABLE publications (object_locator BLOB)")
        with pytest.raises(CiphertextTemporarilyUnavailable) as raised, primary:
            primary.execute("INSERT INTO publications VALUES (NULL)")
            locator = store.put(_OWNER, _PAYLOAD, pin_until_ms=_pin(), check_fence=lambda: None, deadline_ns=_deadline(0.3))
            primary.execute("UPDATE publications SET object_locator=?", (locator,))
        assert raised.value.may_have_dispatched is True
        assert primary.execute("SELECT object_locator FROM publications").fetchall() == []
        reopened = SQLiteAllocationJournal(tmp_path / "allocation.sqlite", journal.identity)
        (allocation,) = reopened.scoped_allocations(_OWNER.tenant_id, (_OWNER.session_id,))
        assert allocation.state == "bound" and allocation.owner == _OWNER
    assert server.calls == ["GET", "PUT", "PUT"]


def test_real_transport_delete_timeout_keeps_unconfirmed_claim(tmp_path: Path) -> None:
    journal = _provision_journal(tmp_path / "allocation.sqlite")
    with _Server("delayed-delete") as server, _transport(server) as transport:
        store = S3CiphertextStore(transport, bucket="fixture", journal=journal)
        locator = store.put(_OWNER, _PAYLOAD, pin_until_ms=_pin(), check_fence=lambda: None)
        allocation = journal.get(locator[1:])
        assert allocation is not None
        claim = journal.claim_bound(allocation)
        assert claim is not None
        with pytest.raises(ContentCleanupUnavailable) as raised:
            store.delete_claimed(claim, check_fence=lambda: None, deadline_ns=_deadline(), clock_ns=monotonic_ns)
        cause = raised.value.__cause__
        assert isinstance(cause, _S3TransportTimeout) and cause.may_have_dispatched
        reopened = SQLiteAllocationJournal(tmp_path / "allocation.sqlite", journal.identity)
        assert reopened.get(locator[1:]) == claim and not claim.delete_confirmed
    assert server.calls == ["GET", "PUT", "PUT", "GET", "DELETE"]
