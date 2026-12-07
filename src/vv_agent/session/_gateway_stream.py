"""Worker-side delivery of authorized model text."""

from collections.abc import Callable
from dataclasses import dataclass

from vv_agent.gateway.bus import MAX_STREAM_CHUNK_BYTES, StreamBus, StreamKey
from vv_agent.kernel._content import Classification, ContentLabels, SourceKind

type AuthorizeStream = Callable[[StreamKey, ContentLabels], bool]


@dataclass(frozen=True, slots=True)
class GatewayStream:
    bus: StreamBus
    authorize: AuthorizeStream

    def publish(self, key: StreamKey, labels: ContentLabels, offset: int, delta: bytes) -> None:
        if (
            len(delta) <= MAX_STREAM_CHUNK_BYTES
            and labels.classification in {Classification.PUBLIC, Classification.INTERNAL}
            and labels.source
            and SourceKind.UNTRUSTED not in labels.source
            and self.authorize(key, labels) is True
        ):
            self.bus.publish(key, offset, delta)
