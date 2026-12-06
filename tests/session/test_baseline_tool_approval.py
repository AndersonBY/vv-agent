"""W6a execution and approval evidence from the real session driver."""

from types import SimpleNamespace

import pytest
from support import FixedModelProvider

from vv_agent import Agent, RunConfig, Runner, ToolMetadata, ToolPolicy, function_tool
from vv_agent.approval import ApprovalBroker, ApprovalDecision
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST, tool_decision
from vv_agent.kernel._content import Classification, ContentLabels, SourceKind
from vv_agent.kernel._tool_metadata import ToolSideEffect
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.session.records import InboxItem
from vv_agent.session.store import Conflict
from vv_agent.types import AgentStatus


@pytest.mark.parametrize(
    ("side_effect", "network", "enforced", "classification", "rule"),
    [
        ("execute", "open", False, "public", "W6A-04"),
        ("execute", "allowlist", True, "public", "W6A-04"),
        ("external", "open", False, "confidential", "W6A-03"),
        ("execute", "none", False, "public", "W6A-04"),
        ("execute", "none", True, "public", "W6A-07"),
    ],
)
def test_baseline_uses_frozen_execution_network(side_effect, network, enforced, classification, rule):
    verdict = tool_decision(
        "bash",
        {"side_effect": side_effect},
        ContentLabels((SourceKind.UNTRUSTED,), Classification(classification)),
        {"network": network, "enforces_network_policy": enforced},
        ("bash",),
    )
    assert verdict["policy_digest"] == BASELINE_DIGEST
    assert verdict["rule_id"] == rule


def test_strict_tool_approval_requires_exact_durable_answer(tmp_path, monkeypatch):
    effects = []
    provider_calls = []

    class AutoAllow:
        def should_request(self, request):
            provider_calls.append(request.request_id)
            return False

        def decide(self, request):
            provider_calls.append(request.request_id)
            return ApprovalDecision.allow_session()

    @function_tool(tool_metadata=ToolMetadata(side_effect=ToolSideEffect.EXTERNAL))
    def effect() -> str:
        effects.append("ran")
        return "allowed"

    def chat(**_kwargs):
        return SimpleNamespace(
            create_completion=lambda **_payload: [
                SimpleNamespace(
                    content="",
                    tool_calls=[{"id": "effect-call", "function": {"name": "effect", "arguments": "{}"}}],
                    usage={"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                )
            ]
        )

    monkeypatch.setattr("vv_agent.llm.vv_llm_client.create_chat_client", chat)
    endpoint = EndpointConfig("test", "test", "https://example.invalid", max_classification="restricted", region="test")
    client = VvLlmClient(
        [EndpointTarget("test", "test", "https://example.invalid", model_id="m", max_classification="restricted", region="test")],
        backend="openai",
        randomize_endpoints=False,
    )
    config = RunConfig(
        workspace=tmp_path,
        strict_policy=True,
        tool_policy=ToolPolicy(approval="never"),
        approval_broker=ApprovalBroker(),
        approval_provider=AutoAllow(),
        model_provider=FixedModelProvider(client, ResolvedModelConfig("openai", "m", "m", "m", [EndpointOption(endpoint, "m")])),
    )
    agent = Agent(name="approval", instructions="Use a tool.", model="m", tools=[effect], tool_use_behavior="stop_on_first_tool")
    with Runner.start(agent, "perform the action", run_config=config) as handle:
        first = handle.result(timeout=30)
        assert first.status == AgentStatus.WAIT_USER
        (wait,) = first.metadata["session_waits"]
        assert effects == provider_calls == []
        with pytest.raises(Conflict, match="exact tool request"):
            handle.approve(wait["request_id"], "allow_session")

        old = handle.kernel.store.read(handle.session_id).records
        parked = next(row for row in old if row.record.kind == "op_parked")
        deadline = parked.record.payload["deadline_ms"]
        assert 895_000 <= deadline - parked.created_ms <= 900_000
        handle.kernel.push(
            handle.session_id,
            InboxItem(
                "wrong-approval",
                "approval_answer",
                {
                    "operation_id": wait["operation_id"],
                    "attempt": wait["attempt"],
                    "request_id": wait["request_id"],
                    "request_digest": "0" * 64,
                    "scope": wait["scope"],
                    "decision": "approve",
                    "policy_digest": BASELINE_DIGEST,
                    "rule_id": "W6A-05",
                    "expires_ms": deadline,
                },
                wait["turn_id"],
                0,
            ),
        )
        assert handle.resume().status == AgentStatus.WAIT_USER
        assert effects == provider_calls == []

        handle.kernel.approve(
            handle.session_id,
            handle.runtime,
            wait["request_id"],
            "approve",
            "approved-exact-request",
            actor={
                "tenant_id": handle.kernel.tenant_id,
                "subject_kind": "user",
                "subject_id": "test-reviewer",
                "attributes": {},
            },
        )
        assert handle.resume().status == AgentStatus.COMPLETED
        assert effects == ["ran"]
        assert provider_calls == []

        ledger = [row.record for row in handle.kernel.store.read(handle.session_id).records]
        verdict = {"policy_digest": BASELINE_DIGEST, "rule_id": "W6A-05", "effect": "require_approval"}
        tool = [record for record in ledger if record.operation_id == wait["operation_id"]]
        assert [r.payload["policy_decision"] for r in tool if r.kind in {"op_prepared", "op_completed"}] == [verdict, verdict]
        applied = {record.payload["input"]["input_id"]: record.payload for record in ledger if record.kind == "input_applied"}
        assert applied["wrong-approval"]["disposition"] == "rejected"
        approved = applied["approved-exact-request"]
        assert approved["disposition"] == "applied"
        assert approved["input"]["actor"]["subject_id"] == "test-reviewer"
        assert approved["input"]["payload"]["expires_ms"] == deadline
