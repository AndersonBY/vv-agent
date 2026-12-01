"""A suspended compaction requests a count from its caller, without invoking it."""

from collections.abc import Callable, Generator
from dataclasses import dataclass

from vv_agent.kernel._message_values import Message


@dataclass(frozen=True, slots=True)
class TokenCount:
    messages: Message | list[Message]
    model: str = ""


class _StopIterationTransport(Exception):
    """Carry a raw synchronous StopIteration across a core generator boundary."""

    def __init__(self, original: StopIteration) -> None:
        super().__init__()
        self.original = original


def _drain_counts[T](steps: Generator[TokenCount, int, T], counter: Callable[[TokenCount], int]) -> T:
    count = None
    try:
        while True:
            try:
                request = next(steps) if count is None else steps.send(count)
            except StopIteration as done:
                return done.value
            except _StopIterationTransport as transport:
                raise transport.original from transport.original.__cause__
            count = counter(request)
    finally:
        steps.close()
