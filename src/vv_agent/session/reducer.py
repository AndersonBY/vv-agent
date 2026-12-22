"""SDK fold assembly; all state transitions and validation live in core."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import cast

from vv_agent._memory_settings import normalize_memory_settings as _normalize_memory_settings
from vv_agent.kernel._message_values import Message
from vv_agent.kernel._records import InboxItem, Record
from vv_agent.kernel._reducer import CountMessages, NormalizeMemorySettings
from vv_agent.kernel._reducer import Fold as CoreFold
from vv_agent.kernel._reducer import TransitionError as TransitionError
from vv_agent.kernel._reducer import require as require
from vv_agent.kernel._state import Attempt as Attempt
from vv_agent.kernel._state import ExecutionState as ExecutionState
from vv_agent.kernel._state import Operation as Operation
from vv_agent.kernel._state import Turn as Turn
from vv_agent.kernel._token_count import TokenCount
from vv_agent.memory._counting import _drain_counts
from vv_agent.memory.token_utils import estimate_message_pressure


class Fold(CoreFold):
    """SDK assembly resolves token counts outside suspended core transitions."""

    def __init__(
        self,
        *,
        normalize_memory_settings: NormalizeMemorySettings | None = None,
        count_messages: CountMessages | None = None,
    ) -> None:
        super().__init__(
            normalize_memory_settings=_normalize_memory_settings
            if normalize_memory_settings is None
            else normalize_memory_settings,
            count_messages=estimate_message_pressure if count_messages is None else count_messages,
        )

    def extend(
        self, records: Iterable[Record], *, consumed_inputs: Iterable[InboxItem] = (), bodies: Iterable[bytes] | None = None
    ) -> ExecutionState:
        steps = self.extend_steps(records, consumed_inputs=consumed_inputs, bodies=bodies)

        def count(request: TokenCount) -> int:
            messages = [request.messages] if isinstance(request.messages, Message) else request.messages
            return self._count_messages([m.to_openai_message() for m in messages], model=request.model)

        return _drain_counts(steps, count)


def fold(records: Iterable[Record], *, consumed_inputs: Iterable[InboxItem] = ()) -> ExecutionState:
    return Fold().extend(records, consumed_inputs=consumed_inputs)


def _fold_factory_for(store: object) -> Callable[[], CoreFold]:
    """Return a store's explicit fold factory, defaulting only when the capability is absent."""

    factory = getattr(store, "fold_factory", Fold)
    if not callable(factory):
        raise TypeError("store fold_factory must be callable")
    return cast(Callable[[], CoreFold], factory)
