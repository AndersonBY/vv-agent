"""Strict model endpoints bind requests to trusted route and content facts."""

from dataclasses import replace
from typing import cast

import httpx2
import pytest

from vv_agent.kernel._content import Classification, ContentLabels, SourceKind
from vv_agent.llm.base import LlmRequest
from vv_agent.llm.errors import ModelEndpointDenied
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.run_config import RunConfig, effective_run_config
from vv_agent.types import Message

from .test_model_response_completion import response_for
from .test_recovery_matrix import runtime


def test_model_regions_intersect_runner_and_run_regions_in_unicode_scalar_order():
    run = RunConfig(strict_policy=True, model_allowed_regions=("\uff21", "\U00010000", "\uff21", "extra"))
    defaults = RunConfig(strict_policy=True, model_allowed_regions=("\uff21", "\U00010000", "runner-only"))
    agent = runtime(None, []).agent
    merged = effective_run_config(agent, run, runner_defaults=defaults)
    assert merged.model_allowed_regions == ("\uff21", "\U00010000")
    assert effective_run_config(agent, RunConfig(model_allowed_regions=()), runner_defaults=defaults).model_allowed_regions == ()


@pytest.mark.parametrize("purpose", ["primary", "compaction", "session_memory"])
def test_each_governed_attempt_uses_only_its_frozen_route(purpose):
    rt = runtime(None, [])
    rt.config = replace(rt.config, strict_policy=True, model_allowed_regions=("us", "eu"))
    client = VvLlmClient(
        [
            EndpointTarget("first", "test", "https://first.invalid/v1", max_classification="restricted", region="us"),
            EndpointTarget("low", "test", "https://low.invalid/v1", max_classification="internal", region="us"),
            EndpointTarget("region", "test", "https://region.invalid/v1", max_classification="restricted", region="eu"),
            EndpointTarget("second", "test", "https://second.invalid/v1", max_classification="confidential", region="us"),
            EndpointTarget("untagged", "test", "https://untagged.invalid/v1", region="us"),
        ],
        randomize_endpoints=False,
    )
    rt.llm = client
    labels = ContentLabels((SourceKind.USER,), Classification.CONFIDENTIAL)
    candidates = rt.eligible_model_endpoints(client, "scripted", "low", labels, ["us"])
    assert list(candidates) == ["first", "second"]
    request = {
        "model": "scripted",
        "metadata": {"vv_session": {"endpoint_order": list(candidates), "endpoint_authority": candidates}},
    }
    first = cast(VvLlmClient, rt.prepare_model(request, purpose, 1, labels=labels, regions=["us"]))
    second = cast(VvLlmClient, rt.prepare_model(request, purpose, 2, labels=labels, regions=["us"]))
    assert [target.endpoint_id for target in first.endpoint_targets] == ["first"]
    assert [target.endpoint_id for target in second.endpoint_targets] == ["second"]
    with pytest.raises(ModelEndpointDenied):
        rt.prepare_model(request, purpose, 2, labels=ContentLabels(classification=Classification.RESTRICTED), regions=["us"])
    client.endpoint_targets[3].api_base = "https://changed.invalid/v1"
    with pytest.raises(ModelEndpointDenied):
        rt.prepare_model(request, purpose, 2, labels=labels, regions=["us"])


def test_opaque_output_repair_is_refused_before_route_resolution(monkeypatch):
    rt = runtime(None, [])
    rt.config = replace(rt.config, strict_policy=True)

    def forbidden(*_args):
        pytest.fail("opaque repair attempted route resolution")

    monkeypatch.setattr(rt, "model_route", forbidden)
    with pytest.raises(ModelEndpointDenied):
        rt.prepare_model({}, "output_repair", 1, labels=ContentLabels())


def test_governed_adapter_blocks_redirect_and_uses_local_usage_estimate(monkeypatch):
    client = VvLlmClient(
        [EndpointTarget("model", "test", "https://approved.invalid/v1", max_classification="restricted", region="us")],
        max_retries_per_endpoint=1,
    )
    client._frozen_endpoint_authority = client.endpoint_authority(client.endpoint_targets[0], "test")
    assert client._frozen_endpoint_authority is not None
    sent = []
    redirect = True
    original_init = httpx2.Client.__init__

    def handle(request):
        sent.append(str(request.url))
        if redirect:
            return httpx2.Response(307, headers={"Location": "https://other.invalid/v1/chat/completions"})
        response, _ = response_for("success_openai", 200)
        return response

    def init(self, **kwargs):
        assert kwargs["trust_env"] is False
        original_init(self, transport=httpx2.MockTransport(handle), **kwargs)

    def remote_count(*_args, **_kwargs):
        pytest.fail("governed usage estimate attempted remote tokenization")

    monkeypatch.setattr(httpx2.Client, "__init__", init)
    monkeypatch.setattr("vv_llm.chat_clients.utils.get_token_counts", remote_count)
    request = LlmRequest(model="test", messages=[Message(role="user", content="private context")], tools=[])
    with pytest.raises(RuntimeError):
        client.complete(request)
    assert sent == ["https://approved.invalid/v1/chat/completions"]
    redirect = False
    response = client.complete(request)
    assert response.content == "done"
    assert response.raw["usage_source"] == "accounting_missing"
    assert sent == ["https://approved.invalid/v1/chat/completions"] * 2
