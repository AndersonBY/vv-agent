"""Context sizing and model limits. No provider or vocabulary access for sizing."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any

import orjson

from vv_agent.kernel._compaction_threshold import _coerce_positive_int
from vv_agent.kernel._requirements import model_capability_tag
from vv_agent.kernel._token_count import _drain_counts as _drain_counts

logger = logging.getLogger(__name__)

_CAPACITY_POLICY = {
    "counting_method": "utf8_estimate",
    "implementation_id": "vv-agent/utf8-estimate-v1",
    "asset_identity": "none",
    "normalization_id": "openai-compact-json-v1",
}


def _draft_message_counting_binding(model_binding: Mapping[str, Any]) -> dict[str, str]:
    return {**_CAPACITY_POLICY, "model_identity": model_capability_tag(model_binding)}


def _bound_message_counter(binding: dict[str, str], model_binding: Mapping[str, Any]) -> Callable[[list[dict[str, Any]]], int]:
    if binding != _draft_message_counting_binding(model_binding):
        raise ValueError("worker cannot reproduce the frozen tokenizer binding")
    return estimate_message_pressure


def estimate_text_pressure(text: str) -> int:
    """Planning estimate only, never usage or budget evidence."""
    return (len(text.encode("utf-8")) + 2) // 3


def estimate_message_pressure(messages: list[dict[str, Any]], *, model: str = "") -> int:
    """Project the same payload for every model, including tools and image URLs."""
    if not messages:
        return 0
    # Avoid allocating a second full transcript. Include brackets and commas.
    size = 1 + len(messages) + sum(len(orjson.dumps(message)) for message in messages)
    return (size + 2) // 3


@lru_cache(maxsize=256)
def resolve_model_token_limits(model: str) -> tuple[int | None, int | None]:
    """Resolve context window and output budget from vv-llm model defaults."""
    normalized_model = str(model or "").strip()
    if not normalized_model:
        return None, None

    try:
        from vv_llm.types import defaults as vv_defaults
    except Exception:
        logger.debug("vv-llm model defaults unavailable", exc_info=True)
        return None, None

    for name in dir(vv_defaults):
        if not name.endswith("_MODELS"):
            continue
        models = getattr(vv_defaults, name, None)
        if not isinstance(models, dict):
            continue

        setting = models.get(normalized_model)
        if not isinstance(setting, dict):
            setting = next(
                (
                    candidate
                    for candidate in models.values()
                    if isinstance(candidate, dict) and candidate.get("id") == normalized_model
                ),
                None,
            )
        if isinstance(setting, dict):
            return _coerce_positive_int(setting.get("context_length")), _coerce_positive_int(setting.get("max_output_tokens"))

    return None, None
