"""Unmatched SQL work observations with host-supplied time and sinks."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any, cast

from vv_agent.kernel._sql import _supports_worker_level, _WorkerObservationProfiles
from vv_agent.kernel._store import SessionStore, WorkerSupports


class _UnmatchedWorkObserver:
    """Sample shared SQL work or a host-specified set of named sessions."""

    def __init__(
        self,
        profiles: Callable[[], tuple[int, _WorkerObservationProfiles] | None],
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
        self._scope: tuple[str, int, frozenset[WorkerSupports] | None] | None = None
        self._first_seen: dict[str, tuple[tuple[Any, ...], float]] = {}
        self._alerted = False

    def __call__(self, store: SessionStore) -> None:
        now = self._monotonic()
        if now < self._next_sample:
            return
        self._next_sample = now + self._interval
        scope = None
        rows = None
        named_profiles = None
        try:
            snapshot = self._profiles()
            read = getattr(store, "_unmatched_runnable", None)
            tenant_id = getattr(store, "tenant_id", None)
            if snapshot and callable(read) and isinstance(tenant_id, str):
                generation, declared = snapshot
                if isinstance(declared, tuple):
                    profiles = tuple(dict.fromkeys(cast(tuple[WorkerSupports, ...], declared)))
                    if self._valid_profiles(profiles):
                        scope = (tenant_id, generation, frozenset(profiles))
                        rows = read(profiles)
                else:
                    named_profiles = {sid: tuple(dict.fromkeys(group)) for sid, group in declared.items()}
                    if named_profiles and all(self._valid_profiles(group) for group in named_profiles.values()):
                        scope = (tenant_id, generation, None)
                        rows = read(named_profiles)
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
            if named_profiles is not None:
                values.append(frozenset(named_profiles[session_id]))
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

    @staticmethod
    def _valid_profiles(profiles: tuple[WorkerSupports, ...]) -> bool:
        return bool(profiles) and all(_supports_worker_level(profile.max_level) for profile in profiles)

    def _unknown(self) -> None:
        self._scope = None
        self._first_seen.clear()
        self._alerted = False
        self._publish(None, None)
