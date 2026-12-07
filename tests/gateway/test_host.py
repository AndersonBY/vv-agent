from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from threading import Event

import pytest

from vv_agent.app_server.host import DefaultAppServerHost
from vv_agent.app_server.server import AppServer
from vv_agent.app_server.transport import ChannelTransport
from vv_agent.gateway.host import GatewayError, GatewayHostFactory
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.surfaces import SessionDriver


def principal(tenant_id, subject_id="alice"):
    return {"tenant_id": tenant_id, "subject_id": subject_id, "subject_kind": "user", "attributes": {"role": "member"}}


class HeaderAuthenticator:
    def authenticate(self, headers):
        return {"a": principal("default"), "b": principal("tenant-b")}.get(headers.get("authorization"))


def make_factory(stack, path, keys, authorize, output_authorizer):
    @contextmanager
    def create_server(tenant_id, bound_host):
        with SQLiteStore.standalone(str(path)) as root:
            root.configure_input_admission(allow_unsigned=True)
            root.install_schema()
            server = AppServer(
                host=bound_host,
                store=root.for_tenant(tenant_id),
                content_key_provider=keys,
                transport=ChannelTransport(connection_id="bootstrap"),
            )
            worker = server.kernel._worker
            worker.support = replace(worker.support, drive=None, project=None, projection_consumers=())
            yield server

    factory = GatewayHostFactory(
        HeaderAuthenticator(),
        create_server,
        host=DefaultAppServerHost(),
        authorize=authorize,
        output_authorizer=output_authorizer,
    )
    stack.callback(factory.close)
    return factory


def open_connection(factory, token, connection_id):
    verified = factory.authenticate({"authorization": token})
    assert verified is not None
    transport = ChannelTransport(connection_id=connection_id)
    connection = factory.open(verified, transport)
    assert rpc(connection, transport, 1, "initialize", {"clientInfo": {"name": "gateway"}})["result"]["protocolVersion"] == "v5"
    connection.dispatch({"jsonrpc": "2.0", "method": "initialized"})
    return connection, transport


def rpc(connection, transport, request_id, method, params):
    connection.dispatch({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    while True:
        message = transport.receive_outbound(timeout=5)
        if message.get("id") == request_id:
            return message


def test_gateway_rpc_uses_trusted_actor_grants_and_same_missing_shape(tmp_path):
    grants = set()
    output_deny = set()

    def authorize(actor, method, params):
        thread_id = params.get("threadId", params.get("inputId"))
        return thread_id is None or (actor["tenant_id"], thread_id, method) in grants

    def output(actor, thread_id, kind, payload):
        return (actor["tenant_id"], thread_id, kind) not in output_deny

    with ExitStack() as stack:
        keys = LocalKeyProvider(b"g" * 32)
        stack.callback(keys.close)
        factory = make_factory(stack, tmp_path / "gateway.sqlite", keys, authorize, output)
        assert factory.authenticate({"authorization": "unknown"}) is None
        a, a_transport = open_connection(factory, "a", "a-1")
        b, b_transport = open_connection(factory, "b", "b-1")
        grants.add(("default", "thread", "thread/start"))
        assert rpc(a, a_transport, 2, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        stored = a.server.kernel.store.read("thread", limit=1).records[0].record.payload["principal"]
        assert stored["tenant_id"] == "default" and stored["subject_id"] == "alice"
        grants.update(
            {
                ("default", "thread", "thread/read"),
                ("tenant-b", "thread", "thread/read"),
                ("tenant-b", "absent", "thread/read"),
            }
        )
        foreign = rpc(b, b_transport, 2, "thread/read", {"threadId": "thread"})
        missing = rpc(b, b_transport, 2, "thread/read", {"threadId": "absent"})
        assert (
            foreign
            == missing
            == {
                "jsonrpc": "2.0",
                "id": 2,
                "error": {"code": -32020, "message": "Thread not found"},
            }
        )
        params = {
            "threadId": "thread",
            "inputId": "prompt",
            "expectedTurnId": None,
            "input": [{"type": "text", "text": "hello"}],
        }
        denied = rpc(a, a_transport, 3, "turn/start", params)
        assert denied["error"]["code"] == -32027
        assert a.server.kernel.store.read_input("thread", "prompt") is None
        grants.add(("default", "thread", "turn/start"))
        assert rpc(a, a_transport, 4, "turn/start", params)["result"]["accepted"]
        assert a.server.kernel.store.read_input("thread", "prompt").item.actor["subject_id"] == "alice"
        output_deny.add(("default", "thread", "rpc"))
        assert rpc(a, a_transport, 5, "thread/read", {"threadId": "thread"})["error"]["code"] == -32027
        a.close()
        assert not a.server.router.is_registered(a.connection_id)
        assert not a.server.state_manager.is_subscribed("thread", a.connection_id)
        with pytest.raises(GatewayError, match="connection_unavailable"):
            a.authorize_thread("thread", "thread/read")


def test_last_disconnect_releases_tenant_while_a_new_connection_opens(tmp_path, monkeypatch):
    closing, release = Event(), Event()
    retired_kernel = None
    close = SessionDriver.close

    def hold_close(kernel):
        if kernel is retired_kernel:
            closing.set()
            assert release.wait(10)
        close(kernel)

    monkeypatch.setattr(SessionDriver, "close", hold_close)
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"l" * 32)
        stack.callback(keys.close)
        factory = make_factory(stack, tmp_path / "gateway.sqlite", keys, lambda *_: True, lambda *_: True)
        first, _ = open_connection(factory, "a", "first")
        last, _ = open_connection(factory, "a", "last")
        assert first.server is last.server
        first.close()
        assert not last.server.kernel._is_closed
        retired_kernel = last.server.kernel

        with ThreadPoolExecutor(max_workers=1) as pool:
            retired = pool.submit(last.close)
            try:
                assert closing.wait(10)
                following, _ = open_connection(factory, "a", "following")
                assert following.server is not last.server
            finally:
                release.set()
            retired.result(timeout=10)
        assert last.server.kernel._is_closed
        assert not following.server.kernel._is_closed
        following.close()
        assert following.server.kernel._is_closed
