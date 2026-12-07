"""Connection-scoped catch-up and tail over the existing App Server event cursor."""

from __future__ import annotations

from typing import Any

from vv_agent.gateway.host import GatewayConnection, GatewayError
from vv_agent.kernel._sql import SessionNotLive
from vv_agent.session.replay import InvalidCursor, list_events
from vv_agent.session.store import Conflict


class ReplaySubscription:
    def __init__(
        self, connection: GatewayConnection, thread_id: str, after_cursor: dict[str, Any] | None, page_limit: int
    ) -> None:
        self.connection = connection
        self.thread_id = thread_id
        self._cursor = None if after_cursor is None else after_cursor.copy()
        self._page_limit = page_limit
        self._through: dict[str, Any] | None = None
        self._initial_through: dict[str, Any] | None = None
        self._pending: dict[str, Any] | None = None

    @classmethod
    def start(
        cls, connection: GatewayConnection, thread_id: str, after_cursor: dict[str, Any] | None = None, *, page_limit: int = 256
    ) -> ReplaySubscription:
        if type(page_limit) is not int or not 1 <= page_limit <= 256:
            raise ValueError("page_limit must be in 1..256")
        subscription = cls(connection, thread_id, after_cursor, page_limit)
        subscription._pending = subscription._read_page()
        subscription._through = subscription._pending["throughCursor"]
        subscription._initial_through = subscription._through
        return subscription

    @property
    def through_cursor(self) -> dict[str, Any]:
        assert self._initial_through is not None
        return self._initial_through.copy()

    def _read_page(self) -> dict[str, Any]:
        self.connection.authorize_thread(self.thread_id)
        through = self._through if self._cursor != self._through else None
        try:
            return list_events(
                self.connection.server.kernel.store, self.thread_id, limit=self._page_limit, after=self._cursor, through=through
            )
        except InvalidCursor as exc:
            raise GatewayError("invalid_cursor") from exc
        except (KeyError, SessionNotLive) as exc:
            raise GatewayError("thread_not_found") from exc
        except Conflict as exc:
            if str(exc) != "session or cursor not found":
                raise
            raise GatewayError("thread_not_found") from exc

    def page(self) -> list[dict[str, Any]]:
        page = self._pending if self._pending is not None else self._read_page()
        self.connection.authorize_thread(self.thread_id)
        cursor = self._cursor
        frames = []
        for entry in page["events"]:
            cursor = entry["cursor"]
            if self.connection.allows_output(self.thread_id, "event", entry["event"]):
                frames.append({"schemaVersion": "vv-agent.gateway.v1", "kind": "event", **entry})
            else:
                frames.append({"schemaVersion": "vv-agent.gateway.v1", "kind": "checkpoint", "cursor": cursor})
        next_cursor = page["nextCursor"]
        if next_cursor != cursor:
            frames.append({"schemaVersion": "vv-agent.gateway.v1", "kind": "checkpoint", "cursor": next_cursor})
        self._cursor = next_cursor
        self._pending = None
        self._through = page["throughCursor"]
        return frames
