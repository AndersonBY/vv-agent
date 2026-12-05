"""Bounded output from an original, already admitted execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

from vv_agent.session.environments import LookupBinding

MAX_W3_OUTPUT_BYTES = 64 << 10


class W3HostOutputTransport(Protocol):
    def __call__(
        self, *, execution_id: str, binding: dict[str, Any], offset: int, limit: int, max_output_bytes: int
    ) -> object: ...


@dataclass(frozen=True, slots=True)
class CommandOutputPage:
    binding: LookupBinding
    state: str
    output: bytes
    exit_code: int | None
    truncated: bool

    def __post_init__(self) -> None:
        if not isinstance(self.binding, LookupBinding) or type(self.output) is not bytes or type(self.truncated) is not bool:
            raise ValueError("Invalid W3 output page values")
        if len(self.output) > MAX_W3_OUTPUT_BYTES:
            raise ValueError("W3 output page exceeds the maximum budget")
        if self.state in ("RUNNING", "UNKNOWN") and self.exit_code is None:
            return
        if (
            self.state in ("SUCCEEDED", "FAILED")
            and type(self.exit_code) is int
            and 0 <= self.exit_code <= 255
            and (self.exit_code == 0) == (self.state == "SUCCEEDED")
        ):
            return
        raise ValueError("Invalid W3 output state or exit status")
