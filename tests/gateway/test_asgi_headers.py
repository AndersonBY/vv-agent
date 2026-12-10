from __future__ import annotations

import pytest

from vv_agent.gateway.asgi import _bound_headers


def _scope(*headers: tuple[str, str]) -> dict[str, object]:
    return {"headers": [(name.encode("ascii"), value.encode("latin-1")) for name, value in headers]}


def test_repeated_cookie_and_list_headers_follow_http_semantics() -> None:
    headers = _bound_headers(
        _scope(
            ("Cookie", "session=one"),
            ("Cookie", "theme=dark"),
            ("Via", "1.1 proxy-a"),
            ("Via", "1.1 proxy-b"),
            ("X-Forwarded-For", "192.0.2.1"),
            ("X-Forwarded-For", "198.51.100.2"),
            ("Sec-WebSocket-Extensions", "permessage-deflate"),
            ("Sec-WebSocket-Extensions", "client_max_window_bits"),
        )
    )

    assert headers["cookie"] == "session=one; theme=dark"
    assert headers["via"] == "1.1 proxy-a, 1.1 proxy-b"
    assert headers["x-forwarded-for"] == "192.0.2.1, 198.51.100.2"
    assert headers["sec-websocket-extensions"] == "permessage-deflate, client_max_window_bits"


@pytest.mark.parametrize(
    "name",
    ["Authorization", "Content-Length", "Content-Type", "Host", "Origin", "Proxy-Authorization"],
)
def test_single_value_headers_reject_duplicates(name: str) -> None:
    with pytest.raises(ValueError, match="ambiguous request header"):
        _bound_headers(_scope((name, "first"), (name, "second")))
