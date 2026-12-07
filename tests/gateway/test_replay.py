from contextlib import ExitStack

import pytest
from test_app_server_distributed import eventually, node, request, submission
from test_host import make_factory, open_connection

from vv_agent import ScriptedModelProvider
from vv_agent.gateway.host import GatewayError
from vv_agent.gateway.replay import ReplaySubscription
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.replay import list_events
from vv_agent.types import LLMResponse


def test_gateway_catchup_and_tail_keep_cursor_order_across_nodes(tmp_path):
    path = tmp_path / "store"
    with ExitStack() as stack:
        keys = LocalKeyProvider(b"r" * 32)
        stack.callback(keys.close)
        producer = node(
            stack,
            path,
            "worker",
            ScriptedModelProvider.new("test", "m", [LLMResponse("first"), LLMResponse("second")]),
            content_key_provider=keys,
        )
        assert request(producer, 1, "thread/start", {"inputId": "thread"})["result"]["accepted"]
        first_tid = request(producer, 2, "turn/start", submission())["result"]["turnId"]
        store = producer.kernel.store
        eventually(lambda: (first := store.read_state("thread")[0].turns.get(first_tid)) is not None and first.ended)
        original = list_events(store, "thread", limit=256)
        first_event = original["events"][0]
        allowed = True

        def grant(actor, method, params):
            return params.get("threadId") is None or (allowed and params["threadId"] == "thread")

        def output(actor, thread_id, kind, payload):
            return kind != "event" or payload["event_id"] != first_event["event"]["event_id"]

        factory_a = make_factory(stack, path, keys, grant, output)
        connection_a, _ = open_connection(factory_a, "a", "gateway-a")
        subscription = ReplaySubscription.start(connection_a, "thread", page_limit=1)
        through = subscription.through_cursor
        assert through == original["throughCursor"]
        for _ in range(first_event["cursor"]["seq"]):
            (checkpoint,) = subscription.page()
            assert checkpoint["kind"] == "checkpoint"
            if checkpoint["cursor"] == first_event["cursor"]:
                break
            assert checkpoint["cursor"]["offset"] == 0
        else:
            pytest.fail("replay did not checkpoint the filtered event")
        connection_a.close()

        factory_b = make_factory(stack, path, keys, grant, output)
        connection_b, _ = open_connection(factory_b, "a", "gateway-b")
        with pytest.raises(GatewayError, match="invalid_cursor"):
            ReplaySubscription.start(connection_b, "thread", first_event["cursor"] | {"recordDigest": "0" * 64})
        subscription = ReplaySubscription.start(connection_b, "thread", first_event["cursor"], page_limit=2)
        second_tid = request(producer, 3, "turn/start", submission(identity="next", expected=first_tid))["result"]["turnId"]
        eventually(lambda: (second := store.read_state("thread")[0].turns.get(second_tid)) is not None and second.ended)
        frames = []
        while page := subscription.page():
            assert len(page) <= 3
            frames.extend(page)
        expected = list_events(store, "thread", limit=256, after=first_event["cursor"])
        assert [frame["event"] for frame in frames if frame["kind"] == "event"] == [
            entry["event"] for entry in expected["events"]
        ]
        cursors = [(frame["cursor"]["seq"], frame["cursor"]["offset"]) for frame in frames]
        assert cursors == sorted(set(cursors))
        assert frames[-1]["cursor"] == expected["throughCursor"]
        assert subscription.through_cursor == through
        allowed = False
        with pytest.raises(GatewayError, match="thread_not_found"):
            subscription.page()
