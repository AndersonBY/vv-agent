from __future__ import annotations

from vv_agent.app_server import AppServer, ChannelTransport, OutgoingRouter
from vv_agent.events import (
    AssistantDeltaEvent,
    ModelToolCallStartedEvent,
    ReasoningDeltaEvent,
    RunCancelledEvent,
    RunFailedEvent,
)


def test_reasoning_cycles_have_ordered_lifecycle_and_stable_item_ids(surface, monkeypatch) -> None:
    transport = ChannelTransport(connection_id="conn_1")
    router = OutgoingRouter()
    router.register_transport(transport)
    server = AppServer(transport=transport, router=router)
    adapter = server.run_adapter
    adapter.set_reasoning_capability("conn_1", True)
    messages: list[tuple[str, dict]] = []
    monkeypatch.setattr(adapter, "_notify_subscribers", lambda _thread, method, params, **_: messages.append((method, params)))

    adapter._publish_stream_projection(
        "thread_1",
        ReasoningDeltaEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            delta="first",
            reasoning_chars=5,
            cycle_index=1,
            event_id="reason-1",
            created_at=1,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        ModelToolCallStartedEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            tool_call_id="tool-1",
            tool_name="lookup",
            cycle_index=1,
            event_id="tool-1",
            created_at=2,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        ReasoningDeltaEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            delta="tool follow-up",
            cycle_index=2,
            event_id="reason-1b",
            created_at=3,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        AssistantDeltaEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            delta="answer",
            cycle_index=2,
            event_id="assistant-1",
            created_at=3,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        ReasoningDeltaEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            delta="second",
            cycle_index=3,
            event_id="reason-2",
            created_at=4,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        RunCancelledEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            reason="cancelled",
            event_id="cancel-1",
            created_at=5,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        ReasoningDeltaEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            delta="failure path",
            cycle_index=4,
            event_id="reason-3",
            created_at=6,
        ),
        turn_id="thread_1/turn/turn_1",
    )
    adapter._publish_stream_projection(
        "thread_1",
        RunFailedEvent(
            run_id="thread_1/turn/turn_1",
            trace_id="trace",
            error="provider failed",
            event_id="failure-1",
            created_at=7,
        ),
        turn_id="thread_1/turn/turn_1",
    )

    reasoning = [
        (method, params)
        for method, params in messages
        if method.startswith("item/reasoning") or params.get("type") == "reasoning"
    ]
    assert [method for method, _ in reasoning] == [
        "item/started",
        "item/reasoning/delta",
        "item/completed",
        "item/started",
        "item/reasoning/delta",
        "item/completed",
        "item/started",
        "item/reasoning/delta",
        "item/completed",
        "item/started",
        "item/reasoning/delta",
        "item/completed",
    ]
    assert reasoning[0][1]["itemId"] == reasoning[1][1]["itemId"] == reasoning[2][1]["itemId"]
    assert reasoning[3][1]["itemId"] == reasoning[4][1]["itemId"] == reasoning[5][1]["itemId"]
    assert reasoning[6][1]["itemId"] == reasoning[7][1]["itemId"] == reasoning[8][1]["itemId"]
    assert reasoning[9][1]["itemId"] == reasoning[10][1]["itemId"] == reasoning[11][1]["itemId"]
    assert reasoning[0][1]["itemId"] != reasoning[3][1]["itemId"] != reasoning[6][1]["itemId"] != reasoning[9][1]["itemId"]
    sequences = [params["sequence"] for _, params in reasoning]
    assert sequences == sorted(sequences) and len(set(sequences)) == len(sequences)


def test_new_cycle_completes_previous_reasoning_item_before_starting_next(surface, monkeypatch) -> None:
    server = AppServer()
    adapter = server.run_adapter
    adapter.set_reasoning_capability("conn_1", True)
    messages: list[tuple[str, dict]] = []
    monkeypatch.setattr(adapter, "_notify_subscribers", lambda _thread, method, params, **_: messages.append((method, params)))
    turn_id = "thread_1/turn/turn_1"

    for cycle, event_id in ((1, "reason-1"), (2, "reason-2")):
        adapter._publish_stream_projection(
            "thread_1",
            ReasoningDeltaEvent(
                run_id=turn_id,
                trace_id="trace",
                delta=f"cycle {cycle}",
                cycle_index=cycle,
                event_id=event_id,
                created_at=cycle,
            ),
            turn_id=turn_id,
        )

    lifecycle = [(method, params["payload"].get("cycleIndex"), params["status"]) for method, params in messages]
    assert lifecycle == [
        ("item/started", 1, "started"),
        ("item/reasoning/delta", 1, "inProgress"),
        ("item/completed", 1, "completed"),
        ("item/started", 2, "started"),
        ("item/reasoning/delta", 2, "inProgress"),
    ]
