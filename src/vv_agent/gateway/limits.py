"""Bounded connection, input and delivery budgets for one gateway tenant."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from threading import Lock


@dataclass(frozen=True, slots=True)
class GatewayLimits:
    connections: int = 32
    messages_per_second: int = 100
    subscriptions: int = 128
    frame_bytes: int = 65_536
    pending_frames: int = 32
    output_frames: int = 256
    output_bytes: int = 4 * 1024 * 1024
    send_timeout: float = 10.0

    def __post_init__(self) -> None:
        counts = (
            self.connections,
            self.messages_per_second,
            self.subscriptions,
            self.frame_bytes,
            self.pending_frames,
            self.output_frames,
            self.output_bytes,
        )
        if any(type(value) is not int or value <= 0 for value in counts):
            raise ValueError("gateway limits must be positive and finite")
        if type(self.send_timeout) not in (int, float) or not isfinite(self.send_timeout) or self.send_timeout <= 0:
            raise ValueError("gateway limits must be positive and finite")


class DeliveryQuota:
    def __init__(self, limits: GatewayLimits) -> None:
        self.limits = limits
        self._lock = Lock()
        self._subscriptions: dict[str, int] = {}
        self._output: dict[str, tuple[int, int]] = {}

    def subscribe(self, tenant_id: str) -> bool:
        with self._lock:
            count = self._subscriptions.get(tenant_id, 0)
            if count >= self.limits.subscriptions:
                return False
            self._subscriptions[tenant_id] = count + 1
            return True

    def unsubscribe(self, tenant_id: str) -> None:
        with self._lock:
            count = self._subscriptions[tenant_id] - 1
            if count:
                self._subscriptions[tenant_id] = count
            else:
                del self._subscriptions[tenant_id]

    def enqueue(self, tenant_id: str, size: int) -> bool:
        with self._lock:
            count, used = self._output.get(tenant_id, (0, 0))
            if count >= self.limits.output_frames or used + size > self.limits.output_bytes:
                return False
            self._output[tenant_id] = count + 1, used + size
            return True

    def release(self, tenant_id: str, size: int) -> None:
        with self._lock:
            count, used = self._output[tenant_id]
            if count == 1:
                del self._output[tenant_id]
            else:
                self._output[tenant_id] = count - 1, used - size
