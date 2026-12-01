from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from weakref import ref

from ._lease_scope import Latch, Signal


class CancelledError(Exception):
    """Raised when a cancelled CancellationToken is checked."""

    # FunctionTool and ToolOrchestrator classify this public exception identity.
    __module__ = "vv_agent.runtime.cancellation"


class Cancellation:
    """Thread-safe cancellation primitive with parent-child propagation."""

    def __init__(self, *, signal: Signal, lock: Latch, child_factory: Callable[[], Cancellation]) -> None:
        self._event = signal
        self._callbacks: list[Callable[[], None]] = []
        self._lock = lock
        self._reason: str | None = None
        self._child_factory = child_factory
        self._scope_parent: Cancellation | None = None

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    def cancel(self, reason: str = "Operation was cancelled") -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._reason = reason.strip() or "Operation was cancelled"
            self._event.set()
            callbacks = self._callbacks
            self._callbacks = []
        for cb in callbacks:
            self._invoke_callback(cb)

    def check(self) -> None:
        if self._event.is_set():
            raise CancelledError(self.reason or "Operation was cancelled")

    def on_cancel(self, cb: Callable[[], None]) -> None:
        with self._lock:
            call_immediately = self._event.is_set()
            if not call_immediately:
                if isinstance(cb, _ScopedChildCallback):
                    # Prune on registration so garbage collection never needs this lock.
                    self._callbacks = [
                        registered
                        for registered in self._callbacks
                        if not isinstance(registered, _ScopedChildCallback) or registered.token() is not None
                    ]
                self._callbacks.append(cb)
        if call_immediately:
            self._invoke_callback(cb)

    def child(self) -> Cancellation:
        child_token = self._child_factory()
        if self._scope_parent is not None:
            # A live descendant still needs a drive token's weak host link.
            child_token._scope_parent = self

        def cancel_child() -> None:
            child_token.cancel(self.reason or "Operation was cancelled")

        self.on_cancel(cancel_child)
        return child_token

    def _attach_scoped_child(self, child: Cancellation) -> None:
        child._scope_parent = self
        self.on_cancel(_ScopedChildCallback(self, child))

    @staticmethod
    def _invoke_callback(callback: Callable[[], None]) -> None:
        with suppress(BaseException):
            callback()


class _ScopedChildCallback:
    def __init__(self, parent: Cancellation, child: Cancellation) -> None:
        self.parent = parent
        self.token = ref(child)

    def __call__(self) -> None:
        token = self.token()
        if token is not None:
            token.cancel(self.parent.reason or "Operation was cancelled")
