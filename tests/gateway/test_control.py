import asyncio
from contextlib import AsyncExitStack, ExitStack

from test_app_server_distributed import eventually, node, request, submission, until_method
from test_asgi_routing import _initialize, _post, _sse, _wire
from test_host import make_factory, open_connection, principal, rpc

from vv_agent import Agent, RunConfig, ScriptedModelProvider, function_tool
from vv_agent.app_server import DefaultAppServerHost, processor
from vv_agent.gateway.asgi import GatewayApp
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.types import LLMResponse, ToolCall


def test_gateway_archive_commits_before_bounded_wait_and_recovers_on_retry(tmp_path):
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"a" * 32)
        stack.callback(keys.close)
        path = tmp_path / "store"
        factory = make_factory(stack, path, keys, lambda *_: True, lambda *_: True)
        observer, transport = open_connection(factory, "a", "observer")
        assert rpc(observer, transport, 2, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        existing_runtimes = set(observer.server.kernel._runtimes)

        params = {"threadId": "thread"}
        assert rpc(observer, transport, 3, "thread/archive", params)["error"]["code"] == -32001
        store = observer.server.kernel.store
        assert store.read_input("thread", "app_server/archive") is not None
        assert set(observer.server.kernel._runtimes) == existing_runtimes
        assert "thread" not in observer.server.kernel._worker.active_wake_sessions
        assert not store.read_state("thread")[0].archived
        assert rpc(observer, transport, 4, "thread/read", params)["result"]["thread"]["archivedAt"] is None

        producer = node(stack, path, "worker", ScriptedModelProvider.new("test", "m", []), content_key_provider=keys)
        receipt = producer.kernel.control("thread", "archive", "app_server/archive", actor=principal("default"))
        assert receipt.replayed
        assert rpc(observer, transport, 5, "thread/archive", params)["result"] == {"threadId": "thread", "archived": True}
        controls = store.control_records("thread", through_seq=store.read("thread", limit=1).head_seq)
        assert len(controls) == 1


def test_disconnect_releases_gateway_waiting_for_archive(tmp_path, monkeypatch):
    async def run(app):
        headers = [(b"authorization", b"a")]
        async with AsyncExitStack() as stack:
            stream, cid = await _sse(stack, app, headers)
            await _initialize(app, stream, cid, headers)
            start = {"jsonrpc": "2.0", "id": 2, "method": "thread/start", "params": {"inputId": "thread"}}
            assert await _post(app, cid, headers, _wire("rpc", message=start)) == 202
            assert (await stream.frame())["message"]["result"]["accepted"]
            observer = app.host_factory._tenants["default"][0]
            archive = {"jsonrpc": "2.0", "id": 3, "method": "thread/archive", "params": {"threadId": "thread"}}
            assert await _post(app, cid, headers, _wire("rpc", message=archive)) == 202
            await asyncio.to_thread(
                eventually, lambda: observer.kernel.store.read_input("thread", "app_server/archive") is not None
            )
            await stream.close()
            assert observer.kernel._is_closed
            assert not app.host_factory._tenants

    monkeypatch.setattr(processor, "_GATEWAY_ARCHIVE_WAIT_SECONDS", 30)
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"d" * 32)
        stack.callback(keys.close)
        factory = make_factory(stack, tmp_path / "store", keys, lambda *_: True, lambda *_: True)
        asyncio.run(run(GatewayApp(factory)))


def test_gateway_approvals_require_current_outer_subscription(tmp_path):
    @function_tool(needs_approval=True)
    def protected() -> str:
        return "ok"

    async def run(app, producer):
        headers = [(b"authorization", b"a")]
        async with AsyncExitStack() as stack:
            stream, cid = await _sse(stack, app, headers)
            await _initialize(app, stream, cid, headers)

            async def send_rpc(identity, method, params):
                message = {"jsonrpc": "2.0", "id": identity, "method": method, "params": params}
                assert await _post(app, cid, headers, _wire("rpc", message=message)) == 202
                while (frame := await stream.frame()).get("message", {}).get("id") != identity:
                    assert frame.get("message", {}).get("method") != "approval/request"
                return frame["message"]["result"]

            assert (await send_rpc(2, "thread/start", {"inputId": "implicit"}))["accepted"]
            assert (await send_rpc(3, "turn/start", submission("implicit")))["accepted"]
            observer = app.host_factory._tenants["default"][0]
            assert not observer.state_manager.is_subscribed("implicit", cid)
            assert not observer.run_adapter._turn_connections

            async def receive_approval(subscription_id):
                frame = _wire("subscribe", requestId=subscription_id, threadId="thread")
                assert await _post(app, cid, headers, frame) == 202
                assert (await stream.frame())["kind"] == "subscribed"
                while (frame := await stream.frame()).get("message", {}).get("method") != "approval/request":
                    assert frame["kind"] in {"event", "checkpoint"}
                return frame["message"]

            approval = await receive_approval("first")
            assert observer.state_manager.is_subscribed("thread", cid)
            assert await _post(app, cid, headers, _wire("unsubscribe", requestId="off", threadId="thread")) == 202
            while (frame := await stream.frame())["kind"] != "unsubscribed":
                assert frame["kind"] in {"event", "checkpoint"}
            assert not observer.state_manager.is_subscribed("thread", cid)
            reply = _wire("rpc", message={"jsonrpc": "2.0", "id": approval["id"], "result": {"decision": "allow"}})
            assert await _post(app, cid, headers, reply) == 202
            await send_rpc(4, "thread/read", {"threadId": "thread"})
            answer_id = f"approval/{approval['id']}/answer"
            assert producer.kernel.store.read_input("thread", answer_id) is None

            assert (await receive_approval("replacement"))["id"] == approval["id"]
            assert await _post(app, cid, headers, reply) == 202
            await asyncio.to_thread(eventually, lambda: producer.kernel.store.read_input("thread", answer_id) is not None)

    with ExitStack() as stack:
        keys = LocalKeyProvider(b"p" * 32)
        stack.callback(keys.close)
        path = tmp_path / "store"
        provider = ScriptedModelProvider.new(
            "test", "m", [LLMResponse("", [ToolCall("protected", "protected", {})]), LLMResponse("done")]
        )
        producer = node(
            stack,
            path,
            "worker",
            provider,
            content_key_provider=keys,
            host=DefaultAppServerHost(
                agent=Agent("test", "Use protected.", tools=[protected]),
                run_config=RunConfig(model_provider=provider, approval_timeout_seconds=60),
            ),
        )
        assert request(producer, 1, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        assert request(producer, 2, "turn/start", submission())["result"]["accepted"]
        until_method(producer, "approval/request", timeout=15)
        observer_factory = make_factory(stack, path, keys, lambda *_: True, lambda *_: True)
        asyncio.run(run(GatewayApp(observer_factory), producer))
