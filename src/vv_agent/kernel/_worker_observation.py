"""Unmatched SQL work observations with host-supplied time and sinks."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any

from vv_agent.kernel._sql import _supports_worker_level
from vv_agent.kernel._store import SessionStore, WorkerSupports


class _UnmatchedWorkObserver:
    """Sample one tenant's SQL drive queue using the host's complete execution profiles."""

    def __init__(
        self,
        profiles: Callable[[], tuple[int, tuple[WorkerSupports, ...]] | None],
        publish: Callable[[int | None, float | None], None],
        *,
        interval_seconds: float,
        alert_after_seconds: float,
        monotonic: Callable[[], float],
        warn: Callable[[int, float], None],
    ) -> None:
        for name, value in (("interval_seconds", interval_seconds), ("alert_after_seconds", alert_after_seconds)):
            if isinstance(value, bool) or not isinstance(value, int | float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        self._profiles = profiles
        self._publish = publish
        self._interval = interval_seconds
        self._alert_after = alert_after_seconds
        self._monotonic = monotonic
        self._warn = warn
        self._next_sample = float("-inf")
        self._scope: tuple[str, int, frozenset[WorkerSupports]] | None = None
        self._first_seen: dict[str, tuple[tuple[Any, ...], float]] = {}
        self._alerted = False

    def __call__(self, store: SessionStore) -> None:
        now = self._monotonic()
        if now < self._next_sample:
            return
        self._next_sample = now + self._interval
        scope = None
        rows = None
        try:
            snapshot = self._profiles()
            read = getattr(store, "_unmatched_runnable", None)
            tenant_id = getattr(store, "tenant_id", None)
            if snapshot and callable(read) and isinstance(tenant_id, str):
                generation, declared = snapshot
                profiles = tuple(dict.fromkeys(declared))
                if profiles and all(_supports_worker_level(profile.max_level) for profile in profiles):
                    scope = (tenant_id, generation, frozenset(profiles))
                    rows = read(profiles)
        except Exception:
            rows = None
        if scope is None or rows is None:
            self._unknown()
            return

        if scope != self._scope:
            self._first_seen.clear()
            self._alerted = False
            self._scope = scope
        observed = {}
        for session_id, *values in rows:
            watermark = tuple(values)
            previous_watermark, since = self._first_seen.get(session_id, (watermark, now))
            observed[session_id] = (watermark, since if previous_watermark == watermark else now)
        self._first_seen = observed
        age = max((now - since for _, since in observed.values()), default=0.0)
        alerted = age >= self._alert_after
        if alerted and not self._alerted:
            self._warn(len(observed), age)
        self._alerted = alerted
        self._publish(len(observed), age)

    def _unknown(self) -> None:
        self._scope = None
        self._first_seen.clear()
        self._alerted = False
        self._publish(None, None)
