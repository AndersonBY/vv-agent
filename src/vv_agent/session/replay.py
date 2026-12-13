"""Bounded durable event pages over existing record positions."""

from typing import Any

from .projection import hydrate_record_payload, hydration_for_session_store, project_records
from .store import SessionStore


class InvalidCursor(ValueError):
    pass


def list_events(store: SessionStore, sid: str, *, limit: int, after=None, through=None) -> dict[str, Any]:
    if type(limit) is not int or not 1 <= limit <= 256:
        raise ValueError("limit must be in 1..256")
    first = store.read(sid, limit=1)
    if not first.records:
        raise KeyError(sid)
    hydration = hydration_for_session_store(store, sid)
    if "app_server" not in hydrate_record_payload(first.records[0], hydration)["attributes"]:
        raise KeyError(sid)

    # Capture the current prefix once for this request. The projection context
    # validates the complete ledger prefix even when it receives one record, so
    # rebuilding it for every row makes a 256-record page repeatedly verify and
    # hydrate the same history. The page remains bounded by the head captured
    # above, while projection still derives only from committed records.
    captured = store.read(sid, through_seq=first.head_seq, limit=max(first.head_seq, 1)).records
    context = store.projection_context(sid, captured)
    projected_by_seq: dict[int, list[Any]] = {}
    for event in project_records(context, hydration=hydration):
        sequence = event.metadata["session_seq"]
        projected_by_seq.setdefault(sequence, []).append(event)

    def projected(row):
        return projected_by_seq.get(row.seq, [])

    def cursor(row, offset):
        # This binds the cursor to committed reference-form record bytes. It is a
        # public integrity token, while S1 content remains represented by ContentRef.
        return {"threadId": sid, "seq": row.seq, "offset": offset, "recordDigest": row.record.digest}

    def validate(value):
        if not isinstance(value, dict) or set(value) != {"threadId", "seq", "offset", "recordDigest"}:
            raise InvalidCursor()
        if (
            value["threadId"] != sid
            or type(value["seq"]) is not int
            or not 1 <= value["seq"] <= first.head_seq
            or type(value["offset"]) is not int
            or value["offset"] < 0
            or not isinstance(value["recordDigest"], str)
        ):
            raise InvalidCursor()
        rows = store.read(sid, after_seq=value["seq"] - 1, through_seq=value["seq"], limit=1).records
        if not rows or rows[0].record.digest != value["recordDigest"]:
            raise InvalidCursor()
        events = projected(rows[0])
        if value["offset"] > len(events):
            raise InvalidCursor()
        return rows[0], events

    if after is None:
        after = cursor(first.records[0], 0)
    start_row, start_events = validate(after)
    if through is None:
        head = store.read(sid, after_seq=first.head_seq - 1, through_seq=first.head_seq, limit=1).records[0]
        through = cursor(head, len(projected(head)))
    validate(through)

    def position(c):
        return c["seq"], c["offset"]

    if position(after) > position(through):
        raise InvalidCursor()
    next_cursor = after
    result = []
    after_seq = start_row.seq if after["offset"] == len(start_events) else start_row.seq - 1
    rows = store.read(sid, after_seq=after_seq, through_seq=through["seq"], limit=limit).records
    for row in rows:
        events = projected(row)
        start = after["offset"] if row.seq == after["seq"] else 0
        stop = through["offset"] if row.seq == through["seq"] else len(events)
        for index in range(start, stop):
            next_cursor = cursor(row, index + 1)
            result.append({"cursor": next_cursor, "event": events[index].to_dict()})
            if len(result) == limit:
                return {
                    "events": result,
                    "nextCursor": next_cursor,
                    "throughCursor": through,
                    "more": position(next_cursor) < position(through),
                }
        next_cursor = cursor(row, stop)
    return {
        "events": result,
        "nextCursor": next_cursor,
        "throughCursor": through,
        "more": position(next_cursor) < position(through),
    }
