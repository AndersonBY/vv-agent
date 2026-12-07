"""W6a execution and approval evidence from the real session driver."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
from support import FixedModelProvider

from vv_agent import Agent, RunConfig, Runner, ToolMetadata, ToolPolicy, function_tool
from vv_agent.approval import ApprovalBroker, ApprovalDecision
from vv_agent.config import EndpointConfig, EndpointOption, ResolvedModelConfig
from vv_agent.kernel._baseline_policy import BASELINE_DIGEST, tool_decision
from vv_agent.kernel._content import Classification, ContentLabels, SourceKind
from vv_agent.kernel._tool_metadata import ToolIdempotency, ToolSideEffect
from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient
from vv_agent.session.kernel import drive
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.runtime import Runtime, static_session_requirements
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.store import Conflict, StoredRecord
from vv_agent.session.surfaces import SessionDriver
from vv_agent.types import AgentStatus

from .test_content_trust_acceptance import _SESSION, _call, _config, _driver, _local_model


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
        actor = _reviewer(handle.kernel)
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
            actor=actor,
        )
        assert handle.resume().status == AgentStatus.WAIT_USER
        assert effects == provider_calls == []

        handle.approve(wait["request_id"], "approve", actor=actor)
        assert handle.resume().status == AgentStatus.COMPLETED
        assert effects == ["ran"]
        assert provider_calls == []

        ledger = [row.record for row in handle.kernel.store.read(handle.session_id).records]
        verdict = {"policy_digest": BASELINE_DIGEST, "rule_id": "W6A-05", "effect": "require_approval"}
        tool = [record for record in ledger if record.operation_id == wait["operation_id"]]
        assert [r.payload["policy_decision"] for r in tool if r.kind in {"op_prepared", "op_completed"}] == [verdict, verdict]
        applied = {record.payload["input"]["input_id"]: record.payload for record in ledger if record.kind == "input_applied"}
        assert applied["wrong-approval"]["disposition"] == "rejected"
        approved = applied[f"approval/{wait['request_id']}/answer"]
        assert approved["disposition"] == "applied"
        assert approved["input"]["actor"]["subject_id"] == "test-reviewer"
        assert approved["input"]["payload"]["expires_ms"] == deadline


def _reviewer(driver: SessionDriver) -> dict[str, object]:
    return {"tenant_id": driver.tenant_id, "subject_kind": "user", "subject_id": "test-reviewer", "attributes": {}}


@dataclass
class _ParkedApproval:
    driver: SessionDriver
    runtime: Callable[[], Runtime]
    effects: list[str]
    parked: StoredRecord
    jump: Callable[[int], None]

    def drive(self, hook: Callable[[str, Record | None], None] | None = None) -> None:
        worker = self.runtime()
        if hook is not None:
            worker.hook = hook
        drive(self.driver.store, _SESSION, runtime=worker)

    def records(self) -> tuple[StoredRecord, ...]:
        return self.driver.store.read(_SESSION).records

    def attempt(self) -> list[StoredRecord]:
        return [row for row in self.records() if row.record.operation_id == self.parked.record.operation_id]

    def approval(self, input_id: str) -> StoredRecord:
        return next(
            row
            for row in self.records()
            if row.record.kind == "input_applied" and row.record.payload["input"]["input_id"] == input_id
        )

    def result_field(self, row: StoredRecord, field: str, slot: str):
        return self.driver.read_record_content(_SESSION, row.seq, row.record.payload[field], slot=slot)


@pytest.fixture
def signed_parked_approval(database, tmp_path, monkeypatch):
    # Drive the public ingress and persisted records synchronously so the
    # test controls the database clock at the exact durability boundaries.
    def jump(now_ms: int) -> None:
        monkeypatch.setattr(SQLiteStore, "clock_sql", str(now_ms))

    jump(1_000_000)
    effects: list[str] = []

    @function_tool(
        tool_metadata=ToolMetadata(side_effect=ToolSideEffect.EXTERNAL, idempotency=ToolIdempotency.UNSUPPORTED),
    )
    def effect() -> str:
        effects.append("effect")
        return "observed effect"

    agent = Agent("approval", "Use the tool once.", tools=[effect])
    with _local_model(_call("effect"), {"content": "Finished."}) as (model_url, _requests):
        config = _config(tmp_path, model_url, approval_timeout_seconds=30)
        with _driver(database, tmp_path, agent, config) as driver:
            monkeypatch.setattr(driver._worker, "wake", lambda _sid: None)
            actor = _reviewer(driver)
            driver.create(_SESSION, str(tmp_path), strict_policy=True, principal=actor)
            requirements = static_session_requirements(agent, config, level=2, handler_version=driver.default_handler_version)
            driver.push(
                _SESSION,
                InboxItem("request", "user", {"content": "Perform the operation."}, feature_level=2, requirements=requirements),
                actor=actor,
            )

            def runtime() -> Runtime:
                return driver.runtime(agent, config, session_id=_SESSION, store=driver.store)

            drive(driver.store, _SESSION, runtime=runtime())
            (parked,) = [row for row in driver.store.read(_SESSION).records if row.record.kind == "op_parked"]
            assert parked.record.payload["deadline_ms"] == 1_030_000
            assert parked.record.payload["phase"] == "before_dispatch"
            assert effects == []
            yield _ParkedApproval(driver, runtime, effects, parked, jump)


@pytest.mark.sqlite_file
@pytest.mark.parametrize("ingress", ["different_tenant", "unauthenticated_actor"])
def test_strict_approval_requires_explicit_same_tenant_user(signed_parked_approval, ingress):
    case = signed_parked_approval
    driver = case.driver
    before = case.records()
    wait = driver.waits(_SESSION)[0][2]
    request_id = wait["request_id"]
    if ingress == "different_tenant":
        actor = _reviewer(driver) | {"tenant_id": "another-test-tenant"}
        with pytest.raises(ValueError, match="principal must use the session tenant"):
            driver.approve(_SESSION, case.runtime(), request_id, "approve", "invalid-approval", actor=actor)
    else:
        with pytest.raises(PermissionError, match="explicit authenticated user"):
            driver.approve(_SESSION, case.runtime(), request_id, "approve", "invalid-approval")
        answer = InboxItem(
            "raw-without-actor",
            "approval_answer",
            {key: wait[key] for key in ("operation_id", "attempt", "request_id", "request_digest", "scope")}
            | {
                "decision": "approve",
                "policy_digest": BASELINE_DIGEST,
                "rule_id": "W6A-05",
                "expires_ms": case.parked.record.payload["deadline_ms"],
            },
            wait["turn_id"],
            0,
        )
        with pytest.raises(PermissionError, match="explicit authenticated user"):
            driver.push(_SESSION, answer)
        session_principal = before[0].record.payload["principal"]
        assert session_principal["subject_kind"] == "user"
        with pytest.raises(PermissionError, match="explicit authenticated user"):
            driver.push(_SESSION, replace(answer, actor=session_principal))
        assert driver.store.read_input(_SESSION, answer.input_id) is None
    assert driver.store.read_input(_SESSION, "invalid-approval") is None
    assert case.records() == before and case.effects == []
    driver.store.verify_ledger(_SESSION)


@pytest.mark.sqlite_file
@pytest.mark.parametrize("cut", ["expired", "apply_after_expiry", "dispatch_after_expiry"])
def test_strict_approval_expiration_prevents_a_new_dispatch(signed_parked_approval, cut):
    case = signed_parked_approval
    driver = case.driver
    deadline = case.parked.record.payload["deadline_ms"]
    request_id = case.parked.record.payload["handle"]["request_id"]
    if cut == "expired":
        case.jump(deadline)
    driver.approve(_SESSION, case.runtime(), request_id, "approve", "bounded-approval", actor=_reviewer(driver))

    proposed_applies: list[Record] = []
    proposed_starts: list[Record] = []

    def expire_after_poll_before_append(point: str, record: Record | None) -> None:
        if point != "before_commit" or record is None:
            return
        if (
            cut == "apply_after_expiry"
            and record.kind == "input_applied"
            and record.payload["input"]["input_id"] == "bounded-approval"
            and record.payload["disposition"] == "applied"
        ):
            proposed_applies.append(record)
            case.jump(deadline)
        if (
            cut == "dispatch_after_expiry"
            and record.kind == "op_started"
            and record.operation_id == case.parked.record.operation_id
        ):
            proposed_starts.append(record)
            case.jump(deadline)

    case.drive(expire_after_poll_before_append)
    applied = case.approval("bounded-approval")
    if cut in {"expired", "apply_after_expiry"}:
        assert proposed_starts == []
        assert applied.record.payload["disposition"] == "rejected"
        assert case.result_field(applied, "reason", "input_reason") == "approval deadline expired"
        received_ms = applied.record.payload["input_proof"]["received_ms"]
        if cut == "expired":
            assert proposed_applies == []
            assert received_ms == deadline
        else:
            assert len(proposed_applies) == 1
            assert received_ms < deadline <= applied.created_ms
            assert proposed_applies[0].payload["input_proof"] == applied.record.payload["input_proof"]
    else:
        assert len(proposed_starts) == 1
        assert applied.record.payload["disposition"] == "applied"
        assert applied.created_ms < deadline
    attempt = case.attempt()
    assert case.effects == []
    assert all(row.record.kind != "op_started" for row in attempt)
    (completed,) = [row for row in attempt if row.record.kind == "op_completed"]
    assert completed.created_ms >= deadline and completed.record.payload["execution_started"] is False
    assert case.result_field(completed, "result", "result")["error_code"] == "tool_approval_timeout"
    driver.store.verify_ledger(_SESSION)


@pytest.mark.sqlite_file
def test_strict_approval_expiry_preserves_started_operation_on_worker_takeover(signed_parked_approval):
    case = signed_parked_approval
    driver = case.driver
    deadline = case.parked.record.payload["deadline_ms"]
    request_id = case.parked.record.payload["handle"]["request_id"]
    driver.approve(_SESSION, case.runtime(), request_id, "approve", "before-cut", actor=_reviewer(driver))

    class WorkerLost(BaseException):
        pass

    def cut_after_effect(point: str, record: Record | None) -> None:
        if point == "after_external_call" and record is not None and record.operation_id == case.parked.record.operation_id:
            raise WorkerLost

    with pytest.raises(WorkerLost):
        case.drive(cut_after_effect)
    before = case.attempt()
    assert case.effects == ["effect"]
    assert [row.record.kind for row in before] == ["op_planned", "op_prepared", "op_parked", "op_started"]
    started = before[-1]
    assert case.approval("before-cut").created_ms <= started.created_ms < deadline

    case.jump(deadline)
    case.drive()
    after = case.attempt()
    assert case.effects == ["effect"]
    assert [row.record.kind for row in after] == [*(row.record.kind for row in before), "op_unknown"]
    unknown = after[-1]
    assert started.writer_epoch < unknown.writer_epoch
    assert unknown.record.attempt == started.record.attempt == 1
    assert case.result_field(unknown, "observation", "op_unknown_observation")["code"] == "tool_outcome_unknown"
    assert case.result_field(unknown, "dispatch_evidence", "op_unknown_dispatch_evidence") == [started.record.record_id]
    assert unknown.record.payload["retry"] == "stop"
    assert case.result_field(unknown, "reason", "op_unknown_reason") == "worker lost before durable result"

    original = driver.store.read_input(_SESSION, "before-cut")
    assert original is not None and original.item.admission_proof is not None
    assert driver.push(_SESSION, original.item).replayed
    with pytest.raises(PermissionError, match="explicit authenticated user"):
        driver.push(_SESSION, replace(original.item, input_id="approval-proof-copy"))
    assert driver.store.read_input(_SESSION, "approval-proof-copy") is None
    assert case.attempt() == after and case.effects == ["effect"]
    driver.store.verify_ledger(_SESSION)
