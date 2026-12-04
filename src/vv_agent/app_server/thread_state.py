from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from threading import RLock
from typing import Any


@dataclass(slots=True)
class ActiveTurn:
    thread_id: str
    turn_id: str
    handle: Any
    run_id: str | None = None


@dataclass(slots=True)
class ThreadState:
    thread_id: str
    status: str = "idle"
    active_turn: ActiveTurn | None = None
    subscribers: dict[str, object] = field(default_factory=dict)
    listener_generation: int = 0
    turn_lock: Any = field(default_factory=RLock, repr=False)


class ThreadStateManager:
    def __init__(self) -> None:
        self._states: dict[str, ThreadState] = {}
        self._implicit_parents: dict[str, dict[str, str]] = {}
        self._lock = RLock()

    def load(self, thread_id: str) -> ThreadState:
        with self._lock:
            state = self._states.get(thread_id)
            if state is None:
                state = ThreadState(thread_id=thread_id)
                self._states[thread_id] = state
            return state

    def subscribe(self, thread_id: str, connection_id: str) -> None:
        with self._lock:
            self.load(thread_id).subscribers.setdefault(connection_id, object())
            parents = self._implicit_parents.get(connection_id)
            if parents is not None:
                parents.pop(thread_id, None)
                if not parents:
                    self._implicit_parents.pop(connection_id)

    def notification_generation(self, thread_id: str) -> int:
        with self._lock:
            return self.load(thread_id).listener_generation

    def subscribe_at_snapshot(
        self,
        thread_id: str,
        connection_id: str,
        generation: int,
        attach_cursor: Callable[[], bool],
        *,
        implicit_parent: str | None = None,
    ) -> bool:
        with self._lock:
            state = self.load(thread_id)
            if generation != state.listener_generation or (
                implicit_parent is not None and not self.is_subscribed(implicit_parent, connection_id)
            ):
                return False
            if not attach_cursor():
                return False
            if implicit_parent is None:
                self.subscribe(thread_id, connection_id)
            elif connection_id not in state.subscribers:
                state.subscribers[connection_id] = object()
                self._implicit_parents.setdefault(connection_id, {})[thread_id] = implicit_parent
            return True

    def reserve_notification_batch(self, thread_id: str, advance_cursor: Callable[[], bool]) -> dict[str, object] | None:
        with self._lock:
            if not advance_cursor():
                return None
            state = self.load(thread_id)
            state.listener_generation += 1
            return state.subscribers.copy()

    def unsubscribe(
        self, thread_id: str, connection_id: str, *, on_unsubscribe: Callable[[set[str]], None] | None = None
    ) -> set[str]:
        with self._lock:
            parents = self._implicit_parents.get(connection_id, {})
            removed = set()
            pending = [thread_id]
            while pending:
                sid = pending.pop()
                state = self.load(sid)
                if state.subscribers.pop(connection_id, None) is not None:
                    state.listener_generation += 1
                    removed.add(sid)
                    parents.pop(sid, None)
                    pending.extend(child for child, parent in parents.items() if parent == sid)
            if not parents:
                self._implicit_parents.pop(connection_id, None)
            if on_unsubscribe is not None:
                on_unsubscribe(removed)
            return removed

    def unsubscribe_connection(self, connection_id: str) -> None:
        self._unsubscribe_connection(connection_id)

    def _unsubscribe_connection(self, connection_id: str, on_unsubscribe: Callable[[], None] | None = None) -> None:
        with self._lock:
            self._implicit_parents.pop(connection_id, None)
            for state in self._states.values():
                if state.subscribers.pop(connection_id, None) is not None:
                    state.listener_generation += 1
            if on_unsubscribe is not None:
                on_unsubscribe()

    def subscribers(self, thread_id: str, *, publishing: bool = False) -> set[str]:
        with self._lock:
            state = self.load(thread_id)
            if publishing:
                state.listener_generation += 1
            return set(state.subscribers)

    def is_subscribed(self, thread_id: str, connection_id: str, *, subscription: object | None = None) -> bool:
        with self._lock:
            current = self.load(thread_id).subscribers.get(connection_id)
            return current is not None and (subscription is None or current is subscription)

    def _bind_subscriber(
        self, thread_id: str, connection_id: str, bind: Callable[[], bool], *, require_subscription: bool = True
    ) -> bool:
        with self._lock:
            return (not require_subscription or connection_id in self.load(thread_id).subscribers) and bind()

    def set_status(self, thread_id: str, status: str) -> None:
        with self._lock:
            self.load(thread_id).status = status

    def discard_unsubscribed_cursor(self, thread_id: str, discard: Callable[[], None]) -> bool:
        with self._lock:
            if self.load(thread_id).subscribers:
                return False
            discard()
            return True

    def set_active_turn(
        self,
        *,
        thread_id: str,
        turn_id: str,
        handle: Any,
        run_id: str | None = None,
    ) -> None:
        with self._lock:
            if self.load(thread_id).active_turn is not None:
                raise RuntimeError("Thread already has a local handle")
            self.load(thread_id).active_turn = ActiveTurn(
                thread_id=thread_id,
                turn_id=turn_id,
                handle=handle,
                run_id=run_id,
            )

    def clear_active_turn(self, thread_id: str, turn_id: str, *, handle: Any) -> bool:
        with self._lock:
            state = self.load(thread_id)
            if state.active_turn is not None and state.active_turn.turn_id == turn_id and state.active_turn.handle is handle:
                state.active_turn = None
                return True
            return False

    def turn_lock(self, thread_id: str):
        return self.load(thread_id).turn_lock

    def active_turn(self, thread_id: str) -> ActiveTurn | None:
        with self._lock:
            return self.load(thread_id).active_turn
