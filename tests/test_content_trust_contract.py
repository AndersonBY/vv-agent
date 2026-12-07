"""Run canonical P4 allocation vectors through Python's trust producers."""

from __future__ import annotations

import json
from contextlib import closing, nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, NoReturn, cast

import pytest

from tests.support.contract import fixture_root
from vv_agent import Agent, RunConfig, ScriptedModelProvider, ToolMetadata, function_tool
from vv_agent.kernel import _baseline_policy as baseline
from vv_agent.kernel import _driver_planning as planning
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import (
    Classification,
    ContentLabels,
    InvalidContentRef,
    Principal,
    effective_content_labels,
    join_content_labels,
)
from vv_agent.kernel._content_trust import SYSTEM_LABELS, input_content_labels, record_content_labels
from vv_agent.kernel._hydration import TypedSchemaFailure, _parse_definition
from vv_agent.kernel._records import InboxItem, Record
from vv_agent.kernel._reducer import Fold, TransitionError, _input, logical_inputs
from vv_agent.kernel._state import Attempt, ExecutionState, Operation, Turn
from vv_agent.llm.base import LlmRequest
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.prompt import build_raw_system_prompt_bundle
from vv_agent.session._dispatch_model import render_model_context
from vv_agent.session.content_store import InMemoryEncryptedContentStore, LocalKeyProvider
from vv_agent.session.environments import EnvironmentCapabilities
from vv_agent.session.runtime import Runtime
from vv_agent.types import Message


def _contract_fixture(name: str) -> dict[str, Any]:
    path = fixture_root() / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Fixture missing at {path}. Set VV_AGENT_CONTRACT_SOURCE to the active Contract during development."
        )
    return json.loads(path.read_bytes())


_TRUST = _contract_fixture("content_trust.json")
_TOOL_METADATA = _contract_fixture("tool_metadata.json")["metadata_contract"]
_TOOL_NAME = "submit_notice"
_MODEL = "notice-model"


def _create_notice() -> str:
    return "Holiday office hours are available."


def test_baseline_identity_and_approval_deadline_default() -> None:
    assert {
        "version": baseline.BASELINE_VERSION,
        "rules": list(baseline.BASELINE_RULES),
        "digest": baseline.BASELINE_DIGEST,
    } == _TRUST["baseline"]
    assert _TRUST["approval"]["default_timeout_seconds"] == baseline.DEFAULT_APPROVAL_TIMEOUT_SECONDS


def test_mandatory_approval_binding_uses_the_canonical_policy_and_expiry() -> None:
    fixture = _TRUST["approval"]
    binding = fixture["binding"]
    case = next(case for case in _TRUST["decision_cases"] if case["name"] == "tainted_external_despite_host_allow")
    policy = baseline.tool_decision(
        _TOOL_NAME,
        ToolMetadata.from_dict({"side_effect": case["side_effect"]}).to_dict(),
        ContentLabels.from_dict(case["context"]),
        None,
        (_TOOL_NAME,),
    )
    deadline = binding["expires_ms"]
    actual = baseline.approval_fields(policy, deadline)
    assert actual == {field: binding[field] for field in actual}
    assert baseline.valid_approval_binding(policy, deadline, binding, decision=fixture["decision"])
    assert not baseline.valid_approval_binding(policy, None, binding, decision=fixture["decision"])


_APPROVAL_MUTATIONS = {
    "changed_operation": ("operation_id", "different-operation"),
    "changed_attempt": ("attempt", 2),
    "changed_request_id": ("request_id", "different-approval"),
    "changed_request_digest": ("request_digest", "0" * 64),
    "changed_scope": ("scope", ["review_notice"]),
    "changed_policy_digest": ("policy_digest", "0" * 64),
    "changed_rule_id": ("rule_id", "W6A-05"),
    "changed_expiry": ("expires_ms", _TRUST["approval"]["binding"]["expires_ms"] + 1),
    "allow_session": ("decision", "allow_session"),
}


@pytest.mark.parametrize(
    "case", ["exact_binding", *(name for name in _TRUST["approval"]["rejection_cases"] if name in _APPROVAL_MUTATIONS)]
)
def test_replay_reduces_only_a_matching_canonical_approval(case: str) -> None:
    fixture = _TRUST["approval"]
    binding = fixture["binding"]
    session_id, turn_id, operation_id = (binding[name] for name in ("session_id", "turn_id", "operation_id"))
    scope_fields = {field: binding[field] for field in ("request_id", "request_digest", "scope")}
    answer = {
        **scope_fields,
        **{field: binding[field] for field in ("operation_id", "attempt", "policy_digest", "rule_id", "expires_ms")},
        "decision": fixture["decision"],
    }
    if case in _APPROVAL_MUTATIONS:
        field, value = _APPROVAL_MUTATIONS[case]
        answer[field] = value
    principal = fixture["approving_principal"]
    with closing(LocalKeyProvider(b"a" * 32)) as keys:
        contents = InMemoryEncryptedContentStore(keys)
        attributes = contents.put(
            principal["tenant_id"], session_id, canonical_json_bytes(principal["attributes"]), ContentLabels()
        )
        scope = contents.put(principal["tenant_id"], session_id, canonical_json_bytes(answer["scope"]), ContentLabels())
    actor = Principal(principal["tenant_id"], principal["subject_id"], principal["subject_kind"], attributes)
    item = InboxItem("notice-answer", "approval_answer", answer | {"scope": scope.to_dict()}, turn_id, actor=actor.to_dict())
    approval = Record(
        "notice-approval",
        "input_applied",
        session_id,
        turn_id,
        None,
        None,
        {
            "input": item.to_dict(),
            "disposition": "applied",
            "target_operation_id": operation_id,
            "target_wait_id": binding["request_id"],
        },
    )
    plan = Record(
        "notice-plan",
        "op_planned",
        session_id,
        turn_id,
        operation_id,
        binding["attempt"],
        {
            "policy_decision": {
                "policy_digest": binding["policy_digest"],
                "rule_id": binding["rule_id"],
                "effect": "require_approval",
            }
        },
    )
    attempt = Attempt(
        plan, state="parked", wait={"handle": {"kind": "approval", **scope_fields}, "deadline_ms": binding["expires_ms"]}
    )
    started = Record("notice-turn-start", "turn_started", session_id, turn_id, None, None, {})
    state = ExecutionState(
        session_id=session_id,
        active_turn_id=turn_id,
        turns={turn_id: Turn(started)},
        operations={operation_id: Operation(turn_id, "tool", {binding["attempt"]: attempt})},
    )
    verdict = nullcontext() if case == "exact_binding" else pytest.raises(TransitionError, match="approval")
    with logical_inputs({approval.record_id: replace(item, payload=answer)}), verdict:
        _input(state, approval, {item.input_id: item})
    assert (attempt.approval_answer is approval) is (case == "exact_binding")


@pytest.mark.parametrize("vector", _TRUST["label_vectors"], ids=lambda vector: vector["name"])
def test_content_labels_join_contract_vectors(vector: dict[str, Any]) -> None:
    values = [ContentLabels.from_dict(value) for value in vector["values"]]
    assert [value.to_dict() for value in values] == vector["values"]
    assert join_content_labels(*values).to_dict() == vector["joined"]


def test_ingress_and_legacy_content_label_defaults() -> None:
    defaults = _TRUST["ingress_defaults"]
    user = input_content_labels(InboxItem("notice", "user", {"content": "What are the holiday office hours?"}))
    assert user is not None
    assert user.to_dict() == defaults["user_input"]
    assert SYSTEM_LABELS.to_dict() == defaults["system_prompt"]
    legacy = _TRUST["legacy_labels"]
    stored = ContentLabels.from_dict(legacy["stored"])
    assert effective_content_labels(stored).to_dict() == legacy["effective"]
    assert stored.to_dict() == legacy["stored"]


def test_tool_result_without_declaration_produces_conservative_labels() -> None:
    with closing(LocalKeyProvider(b"w" * 32)) as keys:
        store = InMemoryEncryptedContentStore(keys)
        request = store.put("tenant", "notice-session", b"Office hours", ContentLabels(classification=Classification.PUBLIC))
    plan = Record(
        "notice-plan",
        "op_planned",
        "notice-session",
        "notice-turn",
        "notice-tool",
        1,
        {"op_kind": "tool", "tool": None, "request": request.to_dict()},
    )
    result = Record("notice-result", "op_completed", "notice-session", "notice-turn", "notice-tool", 1, {})
    view = SimpleNamespace(
        state=SimpleNamespace(operations={"notice-tool": Operation("notice-turn", "tool", {1: Attempt(plan)})}),
        stored_record=lambda record: SimpleNamespace(record=record),
    )
    actual = record_content_labels(cast(planning.PlanningView, view), result, [], {})
    assert actual["result"].to_dict() == _TRUST["ingress_defaults"]["undeclared_tool_result"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"source": ["user", "user"], "classification": "internal"},
        {"source": ["untrusted", "user"], "classification": "internal"},
        {"source": ["unknown"], "classification": "internal"},
        {"source": ["user"], "classification": "secret"},
        {"source": ["user"], "classification": "internal", "trusted": True},
    ],
)
def test_content_labels_reject_unallocated_wire_values(invalid: dict[str, Any]) -> None:
    with pytest.raises(InvalidContentRef):
        ContentLabels.from_dict(invalid)


@pytest.mark.parametrize(
    ("field", "value"),
    [(field, value) for field, choices in _TOOL_METADATA["optional_output_fields"].items() for value in choices],
)
def test_typed_tool_output_declarations_are_independent(field: str, value: str) -> None:
    tool = function_tool(_create_notice, name=_TOOL_NAME, tool_metadata={field: value})
    assert tool.tool_metadata is not None
    assert tool.tool_metadata.to_dict() == _TOOL_METADATA["defaults"] | {field: value}
    assert field not in json.dumps(tool.to_openai_schema())


@pytest.mark.parametrize("declaration", [{"output_source": None}, {"output_classification": None}, {"output_source": ["user"]}])
def test_typed_tool_output_declarations_reject_explicit_invalid_values(declaration: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        function_tool(_create_notice, name=_TOOL_NAME, tool_metadata=declaration)


@pytest.mark.parametrize(
    "case", [case for case in _TRUST["decision_cases"] if case["kind"] == "tool"], ids=lambda case: case["name"]
)
def test_tool_policy_produces_the_canonical_decision(case: dict[str, Any]) -> None:
    config = RunConfig(strict_policy=True, strict_policy_allowed_tools=(_TOOL_NAME,) if case["host_allow"] else ())
    declaration = (
        ToolMetadata.from_dict({"side_effect": case["side_effect"]}).to_dict() if case["side_effect"] is not None else None
    )
    network = case["environment_network"]
    environment = None
    if network is not None:
        environment = EnvironmentCapabilities.from_dict(
            {
                "environment_id": "notice-environment",
                "generation": 1,
                "isolation": "container",
                "network": network,
                "enforces_network_policy": network != "open",
                "enforces_resource_limits": False,
                "persistent": False,
                "environment_capabilities": [],
                "network_policy_ref_digest": None,
                "isolation_policy_ref_digest": None,
                "capabilities_digest": None,
            }
        ).to_dict()
    outcome = baseline.tool_decision(
        _TOOL_NAME, declaration, ContentLabels.from_dict(case["context"]), environment, config.strict_policy_allowed_tools
    )
    expected = case["expected"]
    assert outcome == {
        "policy_digest": _TRUST["baseline"]["digest"],
        "rule_id": expected["rule_id"],
        "effect": expected["effect"],
    }
    if "error_code" in expected:
        assert baseline.tool_denial_code(outcome) == expected["error_code"]


def _no_heartbeat() -> NoReturn:
    raise AssertionError("allocation route planning cannot start a worker")


def test_policy_authority_uses_unicode_scalar_order() -> None:
    bmp, supplementary = "\uff21", "\U00010000"
    supplied = (supplementary, bmp, supplementary)
    provider = ScriptedModelProvider.new("openai", _MODEL, [])
    config = RunConfig(
        strict_policy=True,
        strict_policy_allowed_tools=supplied,
        model_allowed_regions=supplied,
        model_provider=provider,
    )
    tools = [function_tool(_create_notice, name=name) for name in (bmp, supplementary)]
    agent = Agent("notice", "Summarize office hours.", tools=tools)
    resolved = provider.resolve(provider.default_model_ref())
    runtime = Runtime(agent, config, resolved, provider.llm, _no_heartbeat)
    definition = runtime.definition(runtime.compile("Summarize office hours.", "notice-turn"))

    scalar_order = [bmp, supplementary]
    expected = {"allow_tools": scalar_order, "model_endpoints": {"allowed_regions": scalar_order}}
    assert definition["policy_authority"] == expected
    assert _parse_definition(json.loads(canonical_json_bytes(definition))).policy_authority == expected

    utf16_order = [supplementary, bmp]
    for authority in (
        expected | {"allow_tools": utf16_order},
        expected | {"model_endpoints": {"allowed_regions": utf16_order}},
    ):
        with pytest.raises(TypedSchemaFailure, match="sorted, unique trusted names"):
            _parse_definition(definition | {"policy_authority": authority})

    assert list(json.loads(canonical_json_bytes({bmp: None, supplementary: None}))) == utf16_order


@pytest.mark.parametrize(("tools", "regions"), [(("\ud800",), None), ((), ("\udfff",))], ids=["tools", "regions"])
def test_policy_authority_rejects_lone_surrogates(tools: tuple[str, ...], regions: tuple[str, ...] | None) -> None:
    with pytest.raises(UnicodeEncodeError):
        RunConfig(strict_policy=True, strict_policy_allowed_tools=tools, model_allowed_regions=regions)


@pytest.mark.parametrize(
    "case", [case for case in _TRUST["decision_cases"] if case["kind"] == "model"], ids=lambda case: case["name"]
)
def test_model_routes_produce_the_canonical_planned_decision(case: dict[str, Any]) -> None:
    target = EndpointTarget(
        "notice-endpoint",
        "fixture-only",
        "https://model.example.invalid/v1",
        max_classification=case["max_classification"],
        region=case["region"],
    )
    llm = VvLlmClient([target], randomize_endpoints=False)
    provider = ScriptedModelProvider("openai", _MODEL, llm)
    resolved = provider.resolve(provider.default_model_ref())
    regions = case["allowed_regions"]
    config = RunConfig(
        strict_policy=True, model_provider=provider, model_allowed_regions=None if regions is None else tuple(regions)
    )
    runtime = Runtime(Agent("notice", "Summarize office hours."), config, resolved, llm, _no_heartbeat)
    start = Record(
        "turn/notice-turn/started",
        "turn_started",
        "notice-session",
        "notice-turn",
        None,
        None,
        {"policy_digest": _TRUST["baseline"]["digest"]},
    )
    fold = Fold(normalize_memory_settings=lambda settings, _limit: settings, count_messages=lambda messages, *, model: 0)
    fold.state.strict_policy = True
    fold.state.active_turn_id = "notice-turn"
    fold.state.turns["notice-turn"] = Turn(start)
    frozen = SimpleNamespace(tools=[], policy_authority={"model_endpoints": runtime.model_policy_authority()})
    view = SimpleNamespace(
        state=fold.state,
        fold=fold,
        sid=start.session_id,
        records=[SimpleNamespace(seq=1, record=start)],
        hydrated_definition=lambda _record: frozen,
    )
    request = {"model": _MODEL, "messages": [], "tools": [], "metadata": {}}
    labels = ContentLabels.from_dict(case["context"])
    plan = planning.plan(cast(planning.PlanningView, view), "notice-model-op", request, "model", context_labels=labels)
    assert isinstance(next(plan), planning.ResolveModel)
    assert plan.send(None) is planning.PlanningRead.MODEL_BINDING
    route = plan.send(runtime.model_binding(llm, resolved))
    assert isinstance(route, planning.GovernedEndpoints)
    assert route.labels == labels
    candidates = runtime.eligible_model_endpoints(llm, _MODEL, route.preferred, route.labels, route.regions)
    with pytest.raises(StopIteration) as emitted:
        plan.send(candidates)
    payload = emitted.value.value._payload
    assert payload["policy_decision"] == {"policy_digest": _TRUST["baseline"]["digest"], **case["expected"]}
    session = payload["request"]["metadata"]["vv_session"]
    assert session["endpoint_order"] == list(candidates)
    assert session["endpoint_authority"] == candidates


def test_renderer_produces_the_canonical_provider_boundary() -> None:
    vector = _TRUST["prompt"]
    bundle = build_raw_system_prompt_bundle("Summarize office hours.")
    request = LlmRequest(
        _MODEL,
        [Message("system", bundle.flatten()), Message("user", vector["text"]), Message("user", vector["text"])],
        prompt_bundle=bundle,
    )
    before = [message.to_dict() for message in request.messages]
    untrusted = ContentLabels.from_dict(_TRUST["legacy_labels"]["effective"])
    rendered = render_model_context(request, [SYSTEM_LABELS, untrusted, untrusted])
    assert [message.content for message in rendered.messages[1:]] == [vector["rendered"], vector["rendered"]]
    assert rendered.prompt_bundle is not None
    sections = rendered.prompt_bundle.sections
    assert sections[:-1] == bundle.sections
    assert sections[-1].to_dict() == {"id": vector["section_id"], "text": vector["instruction"], "stable": True}
    assert rendered.messages[0].content == rendered.prompt_bundle.flatten()
    assert [message.to_dict() for message in request.messages] == before
    trusted = ContentLabels.from_dict(_TRUST["ingress_defaults"]["user_input"])
    assert render_model_context(request, [SYSTEM_LABELS, trusted, trusted]) is request
