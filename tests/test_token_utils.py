from vv_agent.memory import token_utils


def test_resolve_model_token_limits_reads_vv_llm_defaults() -> None:
    token_utils.resolve_model_token_limits.cache_clear()

    context_window, max_output_tokens = token_utils.resolve_model_token_limits("gpt-5.4")

    assert isinstance(context_window, int)
    assert context_window > 0
    assert isinstance(max_output_tokens, int)
    assert max_output_tokens > 0


def test_resolve_model_token_limits_returns_none_for_unknown_model() -> None:
    token_utils.resolve_model_token_limits.cache_clear()

    assert token_utils.resolve_model_token_limits("definitely-not-a-real-model") == (None, None)


def test_resolve_model_token_limits_returns_none_for_empty_model() -> None:
    token_utils.resolve_model_token_limits.cache_clear()

    assert token_utils.resolve_model_token_limits("") == (None, None)


def test_capacity_policy_is_model_bound_and_cannot_impersonate_an_old_counter():
    import pytest

    from vv_agent import _token_counting as policy

    model = {"backend": "qwen", "model": "qwen4-max", "context_length": 1_000_000, "max_output_tokens": 131_072}
    binding = policy._draft_message_counting_binding(model)
    assert binding["counting_method"] == "utf8_estimate" and binding["asset_identity"] == "none"
    assert policy._bound_message_counter(binding, model)([]) == 0
    with pytest.raises(ValueError, match="cannot reproduce"):
        policy._bound_message_counter(binding, model | {"model": "qwen4-35b-a3b"})
    with pytest.raises(ValueError, match="cannot reproduce"):
        policy._bound_message_counter(binding | {"counting_method": "tokenizer"}, model)
