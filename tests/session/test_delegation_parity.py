"""F2d-3 SDK producers versus durable child admission and reconstruction."""

import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event
from time import monotonic, sleep
from typing import Any, cast

import pytest
from support import FixedModelProvider, ModelMapProvider
from support.interactions import displayed_target
from test_workspace_backends import _FakeS3Client, _make_s3_backend

from vv_agent import (
    Agent,
    AgentSessionOptions,
    InteractionAnswer,
    InteractiveAgentClient,
    RunConfig,
    Runner,
    ScriptedModelProvider,
    handoff,
)
from vv_agent.budget import RunBudgetLimits
from vv_agent.config import ResolvedModelConfig
from vv_agent.event_store import RunEventReplayQuery
from vv_agent.events import HandoffCompletedEvent, HandoffStartedEvent
from vv_agent.guardrails import GuardrailResult
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._child_store import completion_input
from vv_agent.kernel._requirements import SessionRequirements, model_capability_tag, normalize_requirements
from vv_agent.kernel._sql import SQLStore, UnsupportedWorkerCapabilities
from vv_agent.llm.base import LLMClient
from vv_agent.llm.scripted import ScriptedLLM
from vv_agent.run_config import ToolPolicy
from vv_agent.runtime.cancellation import CancellationToken
from vv_agent.session import surfaces
from vv_agent.session.bindings import MissingHostBinding
from vv_agent.session.children import child_delivery, child_handles
from vv_agent.session.delegation import SubTaskStatusProvider
from vv_agent.session.events import SessionRunEventStore
from vv_agent.session.kernel import drive, read_state
from vv_agent.session.projection import SessionHydration, hydrate_records
from vv_agent.session.providers import Unknown
from vv_agent.session.records import InboxItem, Record, RecordError, copy_json, digest
from vv_agent.session.result import project_result
from vv_agent.session.runtime import _resolved_model_binding, static_worker_supports
from vv_agent.session.store import Conflict
from vv_agent.session.surfaces import (
    SessionDriver,
    _static_agent_tree,
    _static_worker_requirement_level,
    _static_worker_supports_tree,
)
from vv_agent.tools.base import ToolContext
from vv_agent.tools.function import function_tool
from vv_agent.types import (
    AgentStatus,
    CompletionReason,
    LLMResponse,
    SubAgentConfig,
    ToolCall,
    ToolDirective,
    ToolExecutionResult,
)

from .conftest import open_store
from .helpers import push_fixture_input, wrap_fixture_store
from .test_runner_parity import RESOLVED
from .test_tools_control_parity import Restart, admit
from .test_tools_control_parity import runtime as _runtime


@pytest.fixture
def store(store):
    wrapped = wrap_fixture_store(store)
    with wrapped.atomic():
        wrapped._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
    return wrapped


@contextmanager
def open_fixture_store(database):
    with open_store(database) as raw_store:
        yield wrap_fixture_store(raw_store)


def runtime(store, database, agent, config, llm, **kwargs):
    worker_store = getattr(store, "_root", store)
    static_config = config
    if static_config.model_provider is None:
        # The low-level parity helper accepts an already-built scripted client.
        # Give static support discovery the same explicit model metadata that
        # the Runtime receives without changing the exercised runtime config.
        static_config = replace(config, model_provider=FixedModelProvider(llm, RESOLVED))
    worker_store.configure_worker(
        level=_static_worker_requirement_level(
            agent,
            static_config,
            handler_version="1",
            extra_capabilities=(),
        ),
        handler_versions=("1",),
        capabilities=_static_worker_supports_tree(agent, static_config, extra_capabilities=()),
    )
    result = _runtime(store, database, agent, config, llm, **kwargs)
    return replace(result, heartbeat_store=lambda: open_fixture_store(database))


def normalize(value):
    if isinstance(value, dict):
        return {
            key: normalize(item)
            for key, item in value.items()
            if key
            not in {
                "task_id",
                "session_id",
                "child_run_id",
                "parent_run_id",
                "parent_tool_call_id",
                "updated_at",
                "recent_activity",
                "task_ids",
            }
        }
    if isinstance(value, list):
        return [normalize(item) for item in value]
    return value


def tool_values(result):
    return [
        (r.status_code, r.error_code, normalize(json.loads(r.content)) if r.content.startswith("{") else r.content)
        for cycle in result.raw_result.cycles
        for r in cycle.tool_results
    ]


def configured():
    return Agent(
        "parent", "Parent instructions.", sub_agents={"worker": SubAgentConfig(model="m", description="Worker instructions.")}
    )


def llm_for(config):
    assert isinstance(config.model_provider, FixedModelProvider)
    return config.model_provider.llm


def provider(steps):
    return FixedModelProvider(ScriptedLLM(deepcopy(steps)), RESOLVED)


def routed(parent_steps, child_steps):
    return ModelMapProvider(
        {
            name: (ScriptedLLM(list(steps)), replace(RESOLVED, requested_model=name, selected_model=name, model_id=name))
            for name, steps in (("parent", parent_steps), ("m", child_steps))
        },
        default_model="parent",
    )


def parent_llm(config):
    assert isinstance(config.model_provider, ModelMapProvider)
    return config.model_provider.routes["parent"][0]


def wait_for_sdk_child_turns(handle, *, count, ready):
    store = handle.kernel.store
    deadline = monotonic() + 30
    while True:
        ids = [sid for sid in store.list_sessions() if sid != handle.session_id]
        assert len(ids) <= count
        turns = {}
        for sid in ids:
            state, _, _ = store.read_state(sid)
            turn = next(reversed(state.turns.values()), None)
            if turn is not None and ready(turn):
                turns[sid] = turn
        if len(turns) == count:
            return turns
        assert monotonic() < deadline, f"Expected {count} ready child turns, found {len(turns)}"
        sleep(0.02)


def test_configured_sub_agent_uses_child_static_config_without_provider_client():
    class NoClientProvider(ModelMapProvider):
        def client(self, resolved: ResolvedModelConfig) -> LLMClient:
            del resolved
            raise AssertionError("static support discovery must not construct a provider client")

    provider = routed([], [])
    provider = NoClientProvider(provider.routes, default_model="parent")
    agent = configured()
    config = RunConfig(model="parent", model_provider=provider)
    supports = set(_static_worker_supports_tree(agent, config, extra_capabilities=()))
    child = provider.routes["m"][1]
    assert model_capability_tag(_resolved_model_binding(child)) in supports
    assert {"parent", "m"} <= set(provider.resolved_models)


def test_persisted_requirements_do_not_widen_configured_child_support(store, tmp_path):
    writer = SessionDriver(store=store)
    try:
        required = SessionRequirements(2, "1", ("future:worker",))
        writer._configure_static_worker(
            level=2,
            capabilities=required.capabilities,
            requirements=required,
        )
        writer.create("incompatible", str(tmp_path))
    finally:
        writer.close()

    model_calls, tool_calls, factory_calls = [], [], []

    @function_tool
    def effect() -> str:
        tool_calls.append(True)
        return "unexpected"

    def model(*args, **kwargs):
        model_calls.append((args, kwargs))
        return LLMResponse("", [ToolCall("effect", "effect", {})])

    def runtime_factory(*args, **kwargs):
        factory_calls.append((args, kwargs))
        raise AssertionError("incompatible sessions must not construct a runtime")

    driver = SessionDriver(store=store, runtime_factory=runtime_factory)
    agent = Agent(
        "parent",
        "Parent instructions.",
        model="parent",
        tools=[effect],
        sub_agents={"worker": SubAgentConfig(model="m", description="Worker instructions.")},
    )
    provider = ScriptedModelProvider.from_callback("scripted", "parent", model)
    try:
        with pytest.raises(UnsupportedWorkerCapabilities, match="future:worker"):
            driver.start(
                "incompatible",
                agent,
                RunConfig(model="parent", model_provider=provider),
                "go",
            )
        state, _, _ = driver.store.read_state("incompatible")
        assert state.phase == "idle"
        assert not state.turns
        assert (model_calls, tool_calls, factory_calls) == ([], [], [])
        _, epoch, remaining_ms = driver.store.lease_status("incompatible")
        assert epoch == remaining_ms == 0
    finally:
        driver.close()


@pytest.mark.parametrize("provider_mode", ["fixed", "routed"])
def test_configured_sub_agent_public_worker_claims_and_runs(provider_mode, tmp_path):
    child_calls = 0

    def child_step(request):
        nonlocal child_calls
        assert request.model in {"m", "routed-child"}
        child_calls += 1
        return LLMResponse("child done")

    parent_step = LLMResponse(
        "",
        [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})],
    )
    if provider_mode == "fixed":
        resolved = replace(RESOLVED, requested_model="m", selected_model="m", model_id="m")
        provider = FixedModelProvider(ScriptedLLM([parent_step, child_step, LLMResponse("parent done")]), resolved)
        agent = Agent(
            "parent",
            "Parent instructions.",
            model="m",
            sub_agents={"worker": SubAgentConfig(model="m", description="Worker instructions.")},
        )
    else:
        child_model = "routed-child"
        parent = Agent(
            "parent",
            "Parent instructions.",
            sub_agents={"worker": SubAgentConfig(model=child_model, description="Worker instructions.")},
        )
        provider = ModelMapProvider(
            {
                "parent": (
                    ScriptedLLM([parent_step, LLMResponse("parent done")]),
                    replace(RESOLVED, requested_model="parent", selected_model="parent", model_id="parent"),
                ),
                child_model: (
                    ScriptedLLM([child_step]),
                    replace(
                        RESOLVED,
                        requested_model=child_model,
                        selected_model=child_model,
                        model_id=child_model,
                    ),
                ),
            },
            default_model="parent",
        )
        agent = parent
    config = RunConfig(model_provider=provider, model="parent" if provider_mode == "routed" else None)
    driver = SessionDriver()
    try:
        driver.create("configured-parent", str(tmp_path))
        handle = driver.start("configured-parent", agent, config, "go")
        result = handle.result(10)
        assert result.final_output == "parent done"
        assert child_calls == 1
        child_ids = [sid for sid in driver.store.list_sessions() if sid != "configured-parent"]
        assert len(child_ids) == 1
        child_id = child_ids[0]
        child_state, _, _ = read_state(driver.store, child_id)
        assert child_state.active_turn_id is None
        assert child_state.turns and all(turn.ended for turn in child_state.turns.values())
        created = driver.store.read(child_id, limit=1).records[0].record
        assert created.feature_level == 2
        requirements = normalize_requirements(created._payload["bootstrap"])
        assert requirements.handler_version == "1"
        assert not set(requirements.capabilities) - set(driver._worker.support.capabilities)
        assert requirements.level <= driver._worker.support.level
        _, epoch, remaining_ms = driver.store.lease_status(child_id)
        lease_owner = driver.store._one(
            "SELECT lease_owner FROM sk_session WHERE tenant_id=%s AND session_id=%s",
            (driver.store.tenant_id, child_id),
        )[0]
        assert epoch == 1
        assert (lease_owner, remaining_ms) == (None, 0)
        assert driver.store.peek_inbox(child_id) == ()
    finally:
        driver.close()


def test_configured_child_metadata_priorities_reach_static_supports_and_claim(store, tmp_path):
    child_calls = 0

    def child_step(request):
        nonlocal child_calls
        assert request.model == "child"
        child_calls += 1
        return LLMResponse("child done")

    models = {
        "parent",
        "child",
        "parent-agent-summary",
        "parent-agent-extract",
        "parent-config-summary",
        "parent-config-extract",
        "child-summary",
        "child-extract",
    }
    provider = ModelMapProvider(
        {
            name: (
                ScriptedLLM(
                    [
                        LLMResponse(
                            "",
                            [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})],
                        ),
                        LLMResponse("parent done"),
                    ]
                    if name == "parent"
                    else [child_step]
                    if name == "child"
                    else []
                ),
                replace(RESOLVED, requested_model=name, selected_model=name, model_id=name),
            )
            for name in models
        },
        default_model="parent",
    )
    agent = Agent(
        "parent",
        "Parent instructions.",
        model="parent",
        metadata={
            "memory_summary_model": "parent-agent-summary",
            "session_memory_extraction_model": "parent-agent-extract",
        },
        sub_agents={
            "worker": SubAgentConfig(
                model="child",
                description="Worker instructions.",
                metadata={
                    "memory_summary_model": "child-summary",
                    "session_memory_extraction_model": "child-extract",
                },
            )
        },
    )
    config = RunConfig(
        model="parent",
        model_provider=provider,
        metadata={
            "memory_summary_model": "parent-config-summary",
            "session_memory_extraction_model": "parent-config-extract",
        },
    )
    child_agent, child_config = next(
        (current, current_config) for current, current_config in _static_agent_tree(agent, config) if current.name == "worker"
    )
    child_supports = set(static_worker_supports(child_agent, child_config))
    for model in {"child", "child-summary", "child-extract"}:
        assert model_capability_tag(_resolved_model_binding(provider.routes[model][1])) in child_supports
    for model in {"parent-agent-summary", "parent-agent-extract", "parent-config-summary", "parent-config-extract"}:
        assert model_capability_tag(_resolved_model_binding(provider.routes[model][1])) not in child_supports

    driver = SessionDriver(store=store)
    try:
        driver.create("configured-metadata", str(tmp_path))
        result = driver.start("configured-metadata", agent, config, "go").result(10)
        assert result.status == AgentStatus.COMPLETED
        assert result.final_output == "parent done"
        assert child_calls == 1
    finally:
        driver.close()


def drain(store, sid, rt):
    # Host scheduler: every drive releases its own lease before descendants run.
    drive(store, sid, runtime=rt)
    for stored in store.read_state(sid)[1]:
        r = stored.record
        if r.kind != "op_parked" or r._payload["handle"]["kind"] != "child":
            continue
        for h in child_handles(r._payload["handle"]):
            child_rt = rt.child_runtime(store, h["session_id"])
            drain(store, h["session_id"], child_rt)
            with store.atomic() as tx:
                child_delivery(store, tx, h["session_id"])
    drive(store, sid, runtime=rt)


def paired(store, database, agent, config, steps, *, cut=None):
    old_config = replace(config, model_provider=provider(steps))
    old = Runner.run_sync(agent, "go", run_config=old_config)
    new_config = replace(config, model_provider=provider(steps))
    admit(store, new_config)
    rt = runtime(store, database, agent, new_config, llm_for(new_config), hook=cut or (lambda *_: None))
    if cut:
        with pytest.raises(Restart):
            drive(store, "control", runtime=rt)
        store._fold_cache = None
        rt = runtime(store, database, agent, new_config, llm_for(new_config))
    drain(store, "control", rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.final_output == old.final_output
    assert new.status == old.status
    assert tool_values(new) == tool_values(old)
    return old, new, rt


@pytest.mark.capability("child-lifecycle")
@pytest.mark.capability("create-sub-task")
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("cut_at", ["before", "after", None])
def test_configured_child_atomic_sdk_restart_parity(store, database, tmp_path, batch, cut_at):
    args: dict[str, Any] = {"agent_id": "worker"}
    args.update(
        {"tasks": [{"task_description": "first"}, {"task_description": "second"}]} if batch else {"task_description": "first"}
    )
    steps = [LLMResponse("", [ToolCall("delegate", "create_sub_task", args)])]
    steps += [LLMResponse("child done")] * (2 if batch else 1) + [LLMResponse("parent done")]

    def cut(point, record):
        if point == f"{cut_at}_commit" and record.kind == "op_parked":
            raise Restart

    old, new, rt = paired(store, database, configured(), RunConfig(workspace=tmp_path), steps, cut=cut if cut_at else None)
    parks = [r.record for r in read_state(store, "control")[1] if r.record.kind == "op_parked"]
    assert len(parks) == 1
    handles = child_handles(parks[0].payload["handle"])
    assert len(handles) == (2 if batch else 1)
    rows = read_state(store, "control")[1]
    started = next(r for r in rows if r.record.kind == "op_started" and r.record.operation_id == parks[0].operation_id)
    assert started.commit_id == next(r.commit_id for r in rows if r.record == parks[0])
    for h in handles:
        child_rows = read_state(store, h["session_id"])[1]
        terminal = next(r for r in child_rows if r.record.kind == "turn_ended")
        item = completion_input(h, terminal)
        applied = store.read_state("control")[0].applied_inputs[item.input_id]
        stored = InboxItem(**applied.payload["input"])
        with store.atomic() as tx:
            assert tx.push("control", stored).replayed
        with pytest.raises(Conflict), store.atomic() as tx:
            tx.push("control", replace(stored, payload=stored.payload | {"status": "failed"}))
    drive(store, "control", runtime=rt)
    assert len([r for r in read_state(store, "control")[1] if r.record.kind == "turn_ended"]) == 1
    assert len([e for e in new.events if e.type == "sub_run_completed"]) == len(
        [e for e in old.events if e.type == "sub_run_completed"]
    )
    keys = {(parks[0].operation_id, parks[0].attempt, h["session_id"]) for h in handles}
    snapshot = store.read_state("control")[0]
    assert snapshot.child_completions is not None
    assert set(snapshot.child_completions) == keys
    snapshot.child_completions.clear()
    assert set(store.read_state("control")[0].child_completions) == keys
    store._fold_cache = None
    assert set(store.read_state("control")[0].child_completions) == keys


@pytest.mark.parametrize("entry", ["runner", "interactive"])
def test_background_status_wait_keeps_public_run_active(store, tmp_path, monkeypatch, entry):
    driver = SessionDriver(store=store)
    monkeypatch.setattr("vv_agent.session.surfaces.SessionDriver", lambda *args, **kwargs: driver)

    def status_step(_request):
        parent_sid = driver.handles[0].session_id
        children = [
            child_sid
            for child_sid in store.list_sessions()
            if store.read(child_sid, limit=1).records[0].record._payload.get("parent_session_id") == parent_sid
        ]
        assert len(children) == 1
        return LLMResponse(
            "",
            [
                ToolCall(
                    "status",
                    "sub_task_status",
                    {
                        "task_ids": children,
                        "wait_for_completion": True,
                        "max_wait_seconds": 60,
                    },
                )
            ],
        )

    agent = configured()
    agent.model = "parent"
    provider = routed(
        [
            LLMResponse(
                "",
                [
                    ToolCall(
                        "delegate",
                        "create_sub_task",
                        {
                            "agent_id": "worker",
                            "task_description": "work",
                            "wait_for_completion": False,
                        },
                    )
                ],
            ),
            status_step,
            LLMResponse("parent observed child"),
        ],
        [LLMResponse("child done")],
    )
    try:
        if entry == "runner":
            result = Runner.run_sync(
                agent,
                "go",
                run_config=RunConfig(model_provider=provider, workspace=tmp_path),
            )
        else:
            client = InteractiveAgentClient(
                options=AgentSessionOptions(model_provider=provider, workspace=tmp_path),
            )
            session = client.create_session(agent=agent, workspace=tmp_path)
            result = session.prompt("go")
        assert result.status == AgentStatus.COMPLETED
        assert result.final_output == "parent observed child"
    finally:
        driver.close()


@pytest.mark.parametrize("cut", ["child_delivery", "parent_audit", "explicit_stream_close"])
def test_sync_runner_child_delivery_and_driver_close(tmp_path, monkeypatch, cut):
    held, release, waiting, closing = Event(), Event(), Event(), Event()
    observed = []
    original_project = SessionDriver._project_worker_session
    original_wait = SessionDriver._wait_for_background_work
    original_close = SessionDriver.close

    def project(driver, store, child_sid, consumer):
        state, _, _ = store.read_state(child_sid)
        if not any(turn.ended for turn in state.turns.values()):
            # Keep the cursor pending until this cut sees the terminal. The
            # delivery transaction could see a terminal committed after our read.
            return
        deadline = monotonic() + 5
        while store.lease_status(child_sid)[2] > 0:
            assert monotonic() < deadline
            sleep(0.01)
        driver._observe_registered_handles(store)
        if cut == "parent_audit":
            original_project(driver, store, child_sid, consumer)
        held.set()
        assert release.wait(10)
        if cut != "parent_audit":
            original_project(driver, store, child_sid, consumer)

    def wait_for_background(driver, parent_sid, turn_id):
        assert held.wait(10)
        return original_wait(driver, parent_sid, turn_id)

    def wait_tick(seconds):
        waiting.set()
        sleep(seconds)

    def close(driver):
        closing.set()
        waiting.set()
        store = driver.store
        parent_sid = next(iter(driver._runtimes))
        child_sid = next(sid for sid in store.list_sessions() if sid != parent_sid)
        _, parent_records, _ = store.read_state(parent_sid)
        child_state, child_records, _ = store.read_state(child_sid)
        concrete = surfaces._tenant_bound_sql_store(store)
        assert isinstance(concrete, SQLStore)
        cursor = concrete._one(
            "SELECT last_seq FROM sk_consumer WHERE tenant_id=%s AND session_id=%s AND consumer='child_delivery'",
            (driver.tenant_id, child_sid),
        )[0]
        terminal = next(row for row in child_records if row.record.kind == "turn_ended")
        audit = tuple(
            row
            for row in parent_records
            if row.record.kind == "input_applied" and row.record._payload["input"]["kind"] == "child_result"
        )
        hydration = SessionHydration.from_store(store, tenant_id=driver.tenant_id, session_id=parent_sid)
        observed.append(
            (
                next(iter(child_state.turns.values())),
                terminal,
                child_records[-1].seq,
                cursor,
                hydrate_records(audit, hydration),
                driver,
            )
        )
        original_close(driver)

    monkeypatch.setattr(SessionDriver, "_project_worker_session", project)
    monkeypatch.setattr(SessionDriver, "_wait_for_background_work", wait_for_background)
    monkeypatch.setattr(SessionDriver, "close", close)
    monkeypatch.setattr(surfaces, "sleep", wait_tick)

    parent = configured()
    parent.model = "parent"
    delegate = LLMResponse(
        "",
        [
            ToolCall(
                "delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work", "wait_for_completion": False}
            )
        ],
    )
    token = CancellationToken()

    def cancel_parent(_request):
        token.cancel()
        return LLMResponse("cancelled")

    config = RunConfig(
        workspace=tmp_path,
        model_provider=routed([delegate, cancel_parent], []),
        cancellation_token=token,
    )
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            if cut == "explicit_stream_close":
                stream = cast(Any, Runner.stream_sync(parent, "go", run_config=config))
                assert held.wait(10)
                assert stream._handle.done()
                result = pool.submit(stream.close)
            else:
                result = pool.submit(Runner.run_sync, parent, "go", run_config=config)
            assert held.wait(10)
            assert waiting.wait(10)
            assert closing.is_set() == (cut == "explicit_stream_close")
        finally:
            release.set()
        final = result.result(timeout=10)

    [(child_turn, terminal, child_head, cursor, audit, driver)] = observed
    assert child_turn.cancelled and child_turn.ended
    assert not driver._worker.running
    assert driver.path is not None and not Path(driver.path).exists()
    if cut == "explicit_stream_close":
        return
    assert final.completion_reason == CompletionReason.CANCELLED
    assert cursor == child_head
    [applied] = audit
    assert applied.record._payload["disposition"] == "noop"
    assert applied.record._payload["reason"] == "late background completion: audit only"
    assert applied.record._payload["input"]["payload"]["terminal_seq"] == terminal.seq
    assert applied.record._payload["input"]["payload"]["terminal_digest"] == terminal.record.digest


def test_sync_runner_keeps_waiting_background_child_resumable(tmp_path):
    @function_tool
    def wait_child() -> ToolExecutionResult:
        return ToolExecutionResult("", "Which color?", directive=ToolDirective.WAIT_USER, metadata={"question": "Which color?"})

    parent = configured()
    parent.model = "parent"
    parent.tools = [wait_child]
    delegate = ToolCall(
        "delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work", "wait_for_completion": False}
    )
    ask = ToolCall("ask", "wait_child", {})
    config = RunConfig(
        workspace=tmp_path,
        model_provider=routed([LLMResponse("", [delegate]), LLMResponse("parent done")], [LLMResponse("", [ask])]),
    )

    result = Runner.run_sync(parent, "go", run_config=config)
    owner = result._session_driver
    assert owner is not None
    try:
        assert result.final_output == "parent done"
        [wait] = result.metadata["session_waits"]
        child = Runner.resume(wait["session_id"], wait["turn_id"])
        assert child.status == AgentStatus.WAIT_USER
        assert child._session_driver is owner
    finally:
        owner.close()


@pytest.mark.capability("agent-as-tool")
@pytest.mark.capability("child-inheritance")
@pytest.mark.parametrize("mode", ["as_tool", "configured"])
def test_child_hooks_policy_budget_workspace_inheritance_frozen(store, database, tmp_path, mode):
    seen = []

    @function_tool
    def inspect(ctx: ToolContext) -> str:
        seen.append((ctx.workspace, ctx.workspace_backend, ctx.task_metadata, ctx.shared_state.get("seed")))
        return "inspected"

    @function_tool
    def forbidden() -> str:
        raise AssertionError("inherited denial must win")

    child = Agent("worker", "Worker instructions.", tools=[inspect, forbidden])
    parent = configured() if mode == "configured" else Agent("parent", "Parent instructions.", tools=[child.as_tool()])
    if mode == "configured":
        parent.tools = [inspect, forbidden]
        parent.sub_agents["worker"].exclude_tools = ["forbidden"]
        parent.sub_agents["worker"].system_prompt = "Frozen configured instructions."
        parent.metadata = {
            "bash_shell": "bash",
            "windows_shell_priority": ["powershell", "cmd"],
            "bash_env": {"CHILD_VALUE": "汉字 😀"},
            "allow_outside_workspace_paths": False,
            "language": "en-US",
            "available_skills": [],
            "active_skills": [],
        }
    name = "create_sub_task" if mode == "configured" else "worker"
    args = {"task_description": "work", **({"agent_id": "worker"} if mode == "configured" else {})}
    args.update({"output_requirements": "Required output", "include_main_summary": True})
    prompts = []

    def child_call(request):
        prompts.append(next(m.content for m in request.messages if m.role == "user"))
        return LLMResponse("", [ToolCall("inspect", "inspect", {})])

    steps = [
        LLMResponse("", [ToolCall("delegate", name, args)]),
        child_call,
        LLMResponse("child done"),
        LLMResponse("parent done"),
    ]
    config = RunConfig(
        workspace=tmp_path,
        tool_policy=ToolPolicy(disallowed_tools=["forbidden"]),
        budget_limits=RunBudgetLimits(max_tool_calls=4),
        shared_state={"seed": "parent"},
    )
    old, new, rt = paired(store, database, parent, config, steps)
    assert len(seen) == 2 and seen[0][0] == seen[1][0] == tmp_path
    assert len(prompts) == 2 and prompts[0] == prompts[1]
    assert "Required output" in prompts[0] and "Main Task Summary" in prompts[0]
    child_id = child_handles(
        next(r.record.payload["handle"] for r in store.read_state("control")[1] if r.record.kind == "op_parked")
    )[0]["session_id"]
    raw_created = store.read(child_id, limit=1).records[0]
    child_hydration = SessionHydration.from_store(store, tenant_id=store.tenant_id, session_id=child_id)
    created = hydrate_records((raw_created,), child_hydration)[0].record
    admission = created.payload["attributes"]["child_admission"]
    assert admission["budget"]["max_tool_calls"] == 4
    assert "forbidden" in admission["definition"]["task"]["metadata"]["_vv_agent_disallowed_tools"]
    if mode == "configured":
        assert seen[0][3] is seen[1][3] is None
        for key, value in parent.metadata.items():
            assert seen[0][2][key] == seen[1][2][key] == value
        parent.sub_agents["worker"].system_prompt = "Changed after admission."
        parent.sub_agents["worker"].max_cycles = 1
        parent.metadata["bash_env"]["CHILD_VALUE"] = "changed"
        rebuilt = rt.child_runtime(store, child_id)
        assert rebuilt.frozen_task.prompt_bundle.flatten() == "Frozen configured instructions."
        assert rebuilt.frozen_task.max_cycles == 8
        assert rebuilt.frozen_task.metadata["bash_env"] == {"CHILD_VALUE": "汉字 😀"}
    else:
        assert seen[0][3] == seen[1][3] == "parent"
    assert new.budget_usage.tool_calls == old.budget_usage.tool_calls


@pytest.mark.capability("agent-as-tool")
@pytest.mark.parametrize("mode", ["configured", "as_tool"])
def test_sdk_children_never_recursive_runner_or_parent_lease(store, database, tmp_path, monkeypatch, mode):
    child = Agent("worker", "Worker instructions.")
    agent = configured() if mode == "configured" else Agent("parent", "Parent instructions.", tools=[child.as_tool()])
    call = ToolCall(
        "delegate",
        "create_sub_task" if mode == "configured" else "worker",
        {"task_description": "work", **({"agent_id": "worker"} if mode == "configured" else {})},
    )
    steps = [LLMResponse("", [call]), LLMResponse("child done"), LLMResponse("parent done")]
    old = Runner.run_sync(agent, "go", run_config=RunConfig(workspace=tmp_path, model_provider=provider(steps)))
    config = RunConfig(workspace=tmp_path, model_provider=provider(steps))

    def forbidden(*args, **kwargs):
        raise AssertionError("kernel must not call Runner")

    monkeypatch.setattr(Runner, "run_sync", forbidden)
    monkeypatch.setattr(Runner, "start", forbidden)
    admit(store, config)
    rt = runtime(store, database, agent, config, llm_for(config))
    drive(store, "control", runtime=rt)
    assert read_state(store, "control")[0].phase == "parked"
    lease = store.acquire("control", owner="check-parent-released", ttl_ms=15000)
    assert lease is not None
    store.release(lease)
    drain(store, "control", rt)
    assert project_result(store, "control", "control/turn/initial", runtime=rt).final_output == old.final_output


@pytest.mark.capability("create-sub-task")
@pytest.mark.parametrize(
    "invalid",
    [
        {"agent_id": "unknown", "task_description": "work"},
        {"agent_id": "worker", "tasks": []},
        {"agent_id": "worker", "task_description": "work", "tasks": [{}]},
        {"agent_id": "worker", "task_description": "work", "wait_for_completion": 1},
        {"agent_id": "worker", "task_description": "work", "exclude_files_pattern": "["},
    ],
)
def test_configured_child_argument_failure_parity(store, database, tmp_path, invalid):
    paired(
        store,
        database,
        configured(),
        RunConfig(workspace=tmp_path),
        [LLMResponse("", [ToolCall("delegate", "create_sub_task", invalid)]), LLMResponse("done")],
    )
    assert store.list_sessions() == ("control",)


@pytest.mark.capability("sub-task-status")
def test_sub_task_status_records_projection_parity(store, database, tmp_path):
    def status(request):
        child = json.loads(next(m.content for m in request.messages if m.role == "tool"))
        return LLMResponse(
            "", [ToolCall("status", "sub_task_status", {"task_ids": [child["task_id"]], "detail_level": "snapshot"})]
        )

    _old, _new, rt = paired(
        store,
        database,
        configured(),
        RunConfig(workspace=tmp_path),
        [
            LLMResponse("", [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})]),
            LLMResponse("child done"),
            status,
            LLMResponse("done"),
        ],
    )
    child_id = next(s for s in store.list_sessions() if s != "control")
    store._fold_cache = None
    rebuilt = runtime(store, database, rt.agent, rt.config, rt.llm)
    assert rebuilt.child_tasks(store, "control").get(child_id).outcome.final_answer == "child done"
    assert rebuilt.child_tasks(store, "another-parent").get(child_id) is None
    assert rebuilt.child_tasks(store, "control").get("missing") is None


@pytest.mark.capability("background-task")
@pytest.mark.parametrize("cancel", [False, True])
def test_background_handle_start_poll_wait_cancel_reconstruction(store, database, tmp_path, request, cancel):
    entered, release = Event(), Event()

    def blocking(_request):
        entered.set()
        assert release.wait(10)
        return LLMResponse("child done")

    child = Agent("worker", "Work.")
    tool = child.as_background_task()
    config = RunConfig(workspace=tmp_path, model_provider=provider([blocking]))
    old_handle = tool.start(Runner, None, {"task_description": "work"}, run_config=config)
    request.addfinalizer(old_handle._run_handle.close)
    request.addfinalizer(release.set)
    assert entered.wait(5)
    assert old_handle.poll().status == AgentStatus.RUNNING
    with pytest.raises(TimeoutError):
        old_handle.wait(0)
    if cancel:
        old_handle._run_handle.cancel()
    release.set()
    old = old_handle.wait(5)
    steps = [LLMResponse("", [ToolCall("background", tool.name, {"task_description": "work"})]), LLMResponse("parent done")]
    config = RunConfig(workspace=tmp_path, model_provider=provider(steps))
    parent = Agent("parent", "Parent.", tools=[tool])
    admit(store, config)
    rt = runtime(store, database, parent, config, llm_for(config))
    drive(store, "control", runtime=rt)
    child_id = next(s for s in store.list_sessions() if s != "control")
    store._fold_cache = None
    rt = runtime(store, database, parent, config, llm_for(config))
    handle = rt.child_tasks(store, "control").handle(child_id)
    assert handle.poll().status == AgentStatus.RUNNING
    with pytest.raises(TimeoutError):
        handle.wait(0)
    if cancel:
        handle.cancel()
        handle.cancel()
        assert len([i for i in store.peek_inbox(child_id) if i.item.kind == "control"]) == 1
    child_rt = rt.child_runtime(store, child_id)
    child_rt.llm = ScriptedLLM([] if cancel else [LLMResponse("child done")])
    drive(store, child_id, runtime=child_rt)
    actual = handle.wait(0)
    assert actual.status == old.status
    if cancel:
        assert actual.error and old.error
    else:
        assert actual.final_output == old.final_output
    assert actual.done and handle.status == actual.status
    with pytest.raises(KeyError):
        rt.child_tasks(store, "another-parent").handle(child_id)
    with store.atomic() as tx:
        child_delivery(store, tx, child_id)
    drive(store, "control", runtime=rt)
    assert len([r for r in store.read_state("control")[1] if r.record.kind == "turn_ended"]) == 1


@pytest.mark.capability("handoff")
@pytest.mark.parametrize("depth", [0, 1, 2])
def test_handoff_durable_transfer_and_maximum_parity(store, database, tmp_path, depth):
    third = Agent("third", "Third.")
    second = Agent("second", "Second.", handoffs=[handoff(agent=third)])
    first = Agent("first", "First.", handoffs=[handoff(agent=second)])
    steps = [
        LLMResponse("", [ToolCall("first-transfer", "transfer_to_second", {"input": "summary"})]),
        LLMResponse("", [ToolCall("second-transfer", "transfer_to_third", {"input": "next summary"})]),
        LLMResponse("transferred done"),
    ]
    config = RunConfig(workspace=tmp_path, max_handoffs=depth, model_provider=provider(steps))
    old = Runner.run_sync(first, "go", run_config=config)
    if depth < 2:
        assert old.raw_result.error_code == "maximum_handoffs_exceeded"
    config = replace(config, model_provider=provider(steps))
    admit(store, config)
    rt = runtime(store, database, first, config, llm_for(config))

    def cut(point, record):
        if point == "after_commit" and record.kind == "op_parked":
            raise Restart

    if depth:
        rt.hook = cut
        with pytest.raises(Restart):
            drive(store, "control", runtime=rt)
        rt = runtime(store, database, first, replace(config, max_handoffs=depth + 100), llm_for(config))
        store._fold_cache = None
    drain(store, "control", rt)
    rows = []
    for sid in store.list_sessions():
        if sid == "control":
            continue
        raw_created = store.read(sid, limit=1).records[0]
        hydration = SessionHydration.from_store(store, tenant_id=store.tenant_id, session_id=sid)
        rows.append(hydrate_records((raw_created,), hydration)[0].record)
    assert sorted(r.payload["attributes"]["child_admission"]["handoff_count"] for r in rows) == list(range(1, depth + 1))
    result = project_result(store, "control", "control/turn/initial", runtime=rt)
    if depth == 2:
        assert result.final_output == old.final_output == "transferred done"
        assert result.agent_name == old.agent_name == "third"
    else:
        assert result.status == AgentStatus.FAILED
        assert result.raw_result.error_code == "maximum_handoffs_exceeded"
    before = {s: store.read(s).head_seq for s in store.list_sessions()}
    drive(store, "control", runtime=rt)
    assert before == {s: store.read(s).head_seq for s in store.list_sessions()}


@pytest.mark.capability("shared-state")
def test_shared_state_host_binding_restart_intentional_difference(store, database, tmp_path):
    class Host:
        def __deepcopy__(self, memo):
            return self

    original = Host()
    seen = []

    @function_tool
    def bound(ctx: ToolContext) -> str:
        seen.append(ctx.shared_state["host"])
        ctx.shared_state["count"] += 1
        return str(ctx.shared_state["count"])

    agent = Agent("bound", "Bound.", tools=[bound])
    steps = [LLMResponse("", [ToolCall("a", "bound", {}), ToolCall("b", "bound", {})]), LLMResponse("done")]
    with pytest.raises(ValueError, match="unsupported JSON value type Host"):
        Runner.run_sync(
            agent,
            "go",
            run_config=RunConfig(workspace=tmp_path, shared_state={"host": original, "count": 0}, model_provider=provider(steps)),
        )
    assert seen == []
    config = RunConfig(workspace=tmp_path, shared_state={"count": 0}, model_provider=provider(steps))
    admit(store, config)

    def cut(point, record):
        if point == "after_commit" and record.kind == "op_completed" and record.operation_id.endswith("/tool/0"):
            raise Restart

    rt = runtime(store, database, agent, config, llm_for(config), host_bindings={"host": original}, hook=cut)
    with pytest.raises(Restart):
        drive(store, "control", runtime=rt)
    rows = store.read_state("control")[1]
    assert all('"host":' not in r.record.encode().decode() for r in rows)
    store._fold_cache = None
    missing = runtime(store, database, agent, config, llm_for(config))
    with pytest.raises(MissingHostBinding, match="host"):
        drive(store, "control", runtime=missing)
    assert store.read_state("control")[1] == rows
    supplied = Host()
    rt = runtime(store, database, agent, config, llm_for(config), host_bindings={"host": supplied})
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.final_output == "done"
    assert new.raw_result.shared_state["count"] == 2
    assert seen == [original, supplied]


@pytest.mark.capability("shared-state")
@pytest.mark.parametrize("change", ["replace", "delete", "arbitrary", "collision"])
def test_host_binding_json_boundary_rejects_invalid_state(store, database, tmp_path, change):
    obj = object()

    @function_tool
    def mutate(ctx: ToolContext) -> str:
        if change == "replace":
            ctx.shared_state["host"] = object()
        elif change == "delete":
            del ctx.shared_state["host"]
        else:
            ctx.shared_state["other"] = object()
        return "mutated"

    config = RunConfig(workspace=tmp_path, shared_state={"host": 1} if change == "collision" else {})
    admit(store, config)
    rt = runtime(
        store,
        database,
        Agent("bound", "Bound.", tools=[mutate]),
        config,
        ScriptedLLM([LLMResponse("", [ToolCall("mutate", "mutate", {})])]),
        host_bindings={"host": obj},
    )
    if change == "collision":
        with pytest.raises(ValueError, match="shadow"):
            drive(store, "control", runtime=rt)
    else:
        with pytest.raises((ValueError, TypeError)):
            drive(store, "control", runtime=rt)
    assert not any(
        r.record.kind == "op_completed" and "/tool/" in (r.record.operation_id or "") for r in store.read_state("control")[1]
    )


@pytest.mark.capability("workspace-backends")
@pytest.mark.parametrize("streaming", [False, True])
def test_s3_streaming_workspace_paired_producers(store, database, tmp_path, streaming):
    bodies = []

    class Body(BytesIO):
        source: bool = False

        def read(self, size=-1, /):
            if streaming and getattr(self, "source", False):
                assert 0 < size <= 65536
            return super().read(size)

    class Client(_FakeS3Client):
        def get_object(self, **kwargs):
            body = Body(self.objects[kwargs["Key"]])
            body.source = kwargs["Key"].endswith("/data.txt")
            bodies.append(body)
            return {"Body": body}

    def setup():
        backend = _make_s3_backend()
        client = Client()
        client.objects = backend._client.objects
        backend._client = client
        backend.write_text("data.txt", "中\n" * 80000)
        return backend

    def model(request):
        assert any(m.role == "tool" and "中" in m.content for m in request.messages)
        return LLMResponse("done")

    steps = [
        LLMResponse("", [ToolCall("read", "read_file", {"path": "data.txt", "end_line": 2})]),
        LLMResponse("", [ToolCall("write", "write_file", {"path": "output.txt", "content": "replacement"})]),
        model,
    ]
    old_backend = setup()
    old = Runner.run_sync(
        Agent("s3", "S3."),
        "go",
        run_config=RunConfig(workspace=tmp_path, workspace_backend=old_backend, model_provider=provider(steps)),
    )
    new_backend = setup()
    config = RunConfig(workspace=tmp_path, workspace_backend=new_backend, model_provider=provider(steps))
    admit(store, config)

    def cut(point, record):
        if point == "after_commit" and record.kind == "op_completed" and record.operation_id.endswith("/tool/0"):
            raise Restart

    rt = runtime(store, database, Agent("s3", "S3."), config, llm_for(config), hook=cut)
    with pytest.raises(Restart):
        drive(store, "control", runtime=rt)
    store._fold_cache = None
    rt = runtime(store, database, Agent("s3", "S3."), config, llm_for(config))
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.final_output == old.final_output
    assert tool_values(new) == tool_values(old)
    assert new_backend._client.objects[f"{new_backend._prefix}/output.txt"] == b"replacement"
    assert new_backend._client.objects == old_backend._client.objects
    assert bodies and all(b.closed for b in bodies if b.source)


@pytest.mark.capability("background-task")
@pytest.mark.capability("child-lifecycle")
@pytest.mark.parametrize("mode", ["configured", "batch", "async", "as_tool", "background"])
def test_sdk_parent_cancellation_cascades_after_reconstruction(store, database, tmp_path, mode):
    @function_tool
    def wait_for_input() -> ToolExecutionResult:
        return ToolExecutionResult("", "Continue?", directive=ToolDirective.WAIT_USER, metadata={"question": "Continue?"})

    child = Agent("worker", "Work.", model="m", tools=[wait_for_input])
    tool = child.as_background_task() if mode == "background" else child.as_tool()
    parent = configured() if mode in {"configured", "batch", "async"} else Agent("parent", "Parent.", tools=[tool])
    parent.model = "parent"
    parent.tools.append(wait_for_input)
    args: dict[str, Any] = {"task_description": "work"}
    if parent.sub_agents:
        args["agent_id"] = "worker"
    if mode == "batch":
        args = {"agent_id": "worker", "tasks": [{"task_description": "one"}, {"task_description": "two"}]}
    if mode == "async":
        args["wait_for_completion"] = False
    call = LLMResponse("", [ToolCall("delegate", "create_sub_task" if parent.sub_agents else tool.name, args)])
    # A retained interaction parks the drive so the sole local worker can process cancellation.
    waiting = LLMResponse("", [ToolCall("question", "wait_for_input", {})])
    child_count = 2 if mode == "batch" else 1
    old_provider = routed([call, waiting], [waiting] * child_count)
    with Runner.start(parent, "go", run_config=RunConfig(workspace=tmp_path, model_provider=old_provider)) as old_handle:
        wait_for_sdk_child_turns(old_handle, count=child_count, ready=lambda turn: turn.wait is not None)
        assert old_handle.cancel()
        old = old_handle.result(30)
        assert old.completion_reason == CompletionReason.CANCELLED
        turns = wait_for_sdk_child_turns(old_handle, count=child_count, ready=lambda turn: turn.ended)
        assert all(turn.cancelled for turn in turns.values())

    config = RunConfig(workspace=tmp_path, model_provider=routed([call], []))
    admit(store, config)

    def cut(point, record):
        if point == "after_commit" and (
            record.kind == "op_parked"
            or (mode in {"async", "background"} and record.kind == "op_completed" and "/tool/" in record.operation_id)
        ):
            raise Restart

    rt = runtime(store, database, parent, config, parent_llm(config), hook=cut)
    with pytest.raises(Restart):
        drive(store, "control", runtime=rt)
    store._fold_cache = None
    rt = runtime(store, database, parent, config, parent_llm(config))
    push_fixture_input(
        store,
        "control",
        InboxItem("cancel-parent", "control", {"action": "cancel"}, "control/turn/initial"),
    )
    drive(store, "control", runtime=rt)
    ids = [sid for sid in store.list_sessions() if sid != "control"]
    assert len(ids) == (2 if mode == "batch" else 1)
    for sid in ids:
        assert [item.item.payload for item in store.peek_inbox(sid) if item.item.kind == "control"] == [{"action": "cancel"}]
        child_rt = rt.child_runtime(store, sid)
        drive(store, sid, runtime=child_rt)
        snapshot = rt.child_tasks(store, "control").handle(sid).poll()
        assert snapshot.status == AgentStatus.FAILED
        with store.atomic() as tx:
            child_delivery(store, tx, sid)
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.status == AgentStatus.FAILED and new.completion_reason == CompletionReason.CANCELLED
    assert new.status == old.status and new.completion_reason == old.completion_reason
    assert len([r for r in store.read_state("control")[1] if r.record.kind == "turn_ended"]) == 1
    assert not any(
        r.record.payload["context"] == "normal"
        for r in store.read_state("control")[1]
        if r.record.kind == "op_completed" and r.record.operation_id.endswith("/tool/0") and mode not in {"async", "background"}
    )


@pytest.mark.capability("create-sub-task")
@pytest.mark.parametrize("batch", [False, True])
def test_configured_async_admission_status_and_late_delivery_parity(store, database, tmp_path, batch):
    args: dict[str, Any] = {"agent_id": "worker", "wait_for_completion": False}
    args.update({"tasks": [{"task_description": "one"}, {"task_description": "two"}]} if batch else {"task_description": "one"})
    call = LLMResponse("", [ToolCall("delegate", "create_sub_task", args)])
    parent = configured()
    parent.model = "parent"
    child_count = 2 if batch else 1
    parent_steps = [call, LLMResponse("parent done")]
    child_steps = [LLMResponse("child done")] * child_count
    old_config = RunConfig(workspace=tmp_path, model_provider=routed(parent_steps, child_steps))
    with Runner.start(parent, "go", run_config=old_config) as sdk_handle:
        old = sdk_handle.result(30)
        assert old.final_output == "parent done"
        for sid, turn in wait_for_sdk_child_turns(sdk_handle, count=child_count, ready=lambda turn: turn.ended).items():
            child_result = project_result(sdk_handle.kernel.store, sid, turn.start.turn_id)
            assert child_result.final_output == "child done"

    config = RunConfig(workspace=tmp_path, model_provider=routed(parent_steps, child_steps))
    admit(store, config)
    rt = runtime(store, database, parent, config, parent_llm(config))
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.final_output == old.final_output
    assert tool_values(new) == tool_values(old)
    ids = [sid for sid in store.list_sessions() if sid != "control"]
    assert len([e for e in new.events if e.type == "sub_run_started"]) == len(ids)
    for sid in ids:
        assert rt.child_tasks(store, "control").get(sid).is_running()
        drive(store, sid, runtime=rt.child_runtime(store, sid))
        with store.atomic() as tx:
            child_delivery(store, tx, sid)
    drive(store, "control", runtime=rt)
    assert all(rt.child_tasks(store, "control").get(sid).outcome.final_answer == "child done" for sid in ids)
    rows = store.read_state("control")[1]
    ended = [r.seq for r in rows if r.record.kind == "turn_ended"]
    assert len(ended) == 1
    delivered = [r for r in rows if r.record.kind == "input_applied" and r.record.payload["input"]["kind"] == "child_result"]
    assert len(delivered) == child_count
    assert all(r.seq > ended[0] and r.record.payload["disposition"] == "noop" for r in delivered)


@pytest.mark.capability("sub-task-status")
def test_sub_task_status_message_continuation_and_wait_projection_parity(store, database, tmp_path, monkeypatch):
    def status(request):
        payload = json.loads(next(m.content for m in request.messages if m.role == "tool"))
        return LLMResponse(
            "",
            [
                ToolCall(
                    "status",
                    "sub_task_status",
                    {"task_ids": [payload["task_id"]], "message": "continue", "wait_for_response": True},
                )
            ],
        )

    parent = configured()
    parent.model = "parent"
    parent_steps = [
        LLMResponse("", [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})]),
        status,
        LLMResponse("parent done"),
    ]
    child_steps = [LLMResponse("first result"), LLMResponse("second result")]
    old = Runner.run_sync(
        parent, "go", run_config=RunConfig(workspace=tmp_path, model_provider=routed(parent_steps, child_steps))
    )
    assert (old.status, old.final_output) == (AgentStatus.COMPLETED, "parent done"), "Runner.run_sync did not finish"
    config = RunConfig(workspace=tmp_path, model_provider=routed(parent_steps, child_steps))
    admit(store, config)
    rt = runtime(store, database, parent, config, parent_llm(config))
    drive(store, "control", runtime=rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    with store.atomic() as tx:
        child_delivery(store, tx, sid)
    rt = runtime(store, database, parent, config, rt.llm)
    assert drive(store, "control", runtime=rt)
    parent_turn_id = "control/turn/initial"
    state, rows, _ = store.read_state("control")
    ((wait_key, parked_wait),) = [
        (key, wait) for key, wait in state.waits.items() if wait["handle"].get("provider") == "sub_task_status"
    ]
    parked = rows[-1]
    assert parked.record.kind == "op_parked"
    waiting = project_result(store, "control", parent_turn_id, runtime=rt)
    assert (waiting.status, waiting.final_output) == (AgentStatus.WAIT_USER, "provider_pending")
    assert any(i.item.kind == "follow_up" for i in store.peek_inbox(sid))
    assert rt.child_tasks(store, "control").get(sid).is_running()
    store._fold_cache = None
    assert drive(store, sid, runtime=rt.child_runtime(store, sid))

    original_query = SubTaskStatusProvider.query
    query_count = 0

    def query_after_one_unavailable_observation(self, handle):
        nonlocal query_count
        query_count += 1
        if query_count == 1:
            return Unknown("synthetic unavailable observation")
        return original_query(self, handle)

    with open_fixture_store(database) as reopened, monkeypatch.context() as patch:
        patch.setattr(SubTaskStatusProvider, "query", query_after_one_unavailable_observation)
        resumed = runtime(reopened, database, parent, config, rt.llm)
        deadline = monotonic() + 5
        while True:
            state, rows, _ = reopened.read_state("control")
            if state.turns[parent_turn_id].ended:
                break
            assert state.waits.get(wait_key) == parked_wait
            delay = reopened.next_drive_delay_ms("control")
            assert delay is not None and monotonic() < deadline, "sub_task_status did not finish through its scheduled polls"
            if delay == 0:
                assert drive(reopened, "control", runtime=resumed)
            else:
                sleep(min(delay / 1000, 0.1))
        new = project_result(reopened, "control", parent_turn_id, runtime=resumed)
    assert query_count >= 2
    assert rows[-1].record.kind == "turn_ended" and rows[-1].writer_epoch >= parked.writer_epoch + 2
    assert (new.status, new.final_output) == (AgentStatus.COMPLETED, old.final_output)
    assert tool_values(new) == tool_values(old)
    assert rt.child_tasks(store, "control").get(sid).outcome.final_answer == "second result"
    manager = rt.child_tasks(store, "control")
    message = next(
        r.record.payload["input"]
        for r in store.read_state(sid)[1]
        if r.record.kind == "input_applied" and r.record.payload["input"]["kind"] == "follow_up"
    )
    assert manager.message(sid, message["input_id"], "continue") == "continued"
    with pytest.raises(Conflict):
        manager.message(sid, message["input_id"], "different")
    with pytest.raises(KeyError):
        rt.child_tasks(store, "foreign").message(sid, "foreign", "go")
    with store.atomic() as tx:
        child_delivery(store, tx, sid)
    assert not store.peek_inbox("control")
    assert len([r for r in store.read_state(sid)[1] if r.record.kind == "turn_ended"]) == 2


@pytest.mark.capability("agent-as-tool")
@pytest.mark.capability("create-sub-task")
@pytest.mark.parametrize("mode", ["configured", "as_tool"])
def test_blocking_child_user_wait_is_durable_intentional_difference(store, database, tmp_path, request, mode):
    @function_tool
    def wait_child() -> ToolExecutionResult:
        return ToolExecutionResult("", "Need input", directive=ToolDirective.WAIT_USER, metadata={"question": "Need input"})

    child = Agent("worker", "Work.", tools=[wait_child])
    parent = configured() if mode == "configured" else Agent("parent", "Parent.", tools=[child.as_tool()])
    if mode == "configured":
        parent.tools = [wait_child]
    call = LLMResponse(
        "",
        [
            ToolCall(
                "delegate",
                "create_sub_task" if mode == "configured" else "worker",
                {"task_description": "work", **({"agent_id": "worker"} if mode == "configured" else {})},
            )
        ],
    )
    waiting = LLMResponse("", [ToolCall("wait", "wait_child", {})])
    old = Runner.run_sync(
        parent,
        "go",
        run_config=RunConfig(workspace=tmp_path, model_provider=provider([call, waiting, LLMResponse("parent done")])),
    )
    if old._session_driver is not None:
        request.addfinalizer(old._session_driver.close)
    assert old.status == AgentStatus.WAIT_USER
    assert old.metadata["session_waits"]
    config = RunConfig(
        workspace=tmp_path, model_provider=provider([call, waiting, LLMResponse("child done"), LLMResponse("parent done")])
    )
    admit(store, config)
    rt = runtime(store, database, parent, config, llm_for(config))
    drive(store, "control", runtime=rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    assert rt.child_tasks(store, "control").get(sid).outcome.status == AgentStatus.WAIT_USER
    assert read_state(store, "control")[0].phase == "parked"
    with store.atomic() as tx:
        child_delivery(store, tx, sid)
    assert not store.peek_inbox("control")
    rt = runtime(store, database, parent, config, llm_for(config))
    store._fold_cache = None
    worker_support = store.worker_supports
    owner = SessionDriver(
        store=store,
        worker_level=worker_support.max_level,
        handler_versions=worker_support.handler_versions,
        capabilities=worker_support.capabilities,
    )
    request.addfinalizer(owner.close)
    owner.answer("control", rt, displayed_target(owner, "control"), InteractionAnswer("text", text="supplied input"), "reply")
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    with store.atomic() as tx:
        child_delivery(store, tx, sid)
    drive(store, "control", runtime=rt)
    assert project_result(store, "control", "control/turn/initial", runtime=rt).final_output == "parent done"
    assert rt.child_tasks(store, "control").get(sid).outcome.final_answer == "child done"


@pytest.mark.capability("handoff")
@pytest.mark.parametrize("blocked", [False, True])
def test_handoff_target_validation_state_and_events_parity(store, database, tmp_path, blocked):
    seen = []

    @function_tool
    def inspect(ctx: ToolContext) -> str:
        seen.append(ctx.shared_state["seed"])
        ctx.shared_state["seed"] = "target"
        return "inspected"

    source_checks = []

    def source_output(_context, value):
        assert json.loads(value)["handoff"] is True
        source_checks.append(value)
        return GuardrailResult.allow()

    def target_output(_context, value):
        seen.append("output")
        return GuardrailResult.rewrite(value + " checked")

    child = Agent(
        "worker",
        "Work.",
        tools=[inspect],
        input_guardrails=[lambda *_: GuardrailResult.block("target blocked")] if blocked else [],
        output_guardrails=[] if blocked else [target_output],
    )
    parent = Agent(
        "parent", "Parent.", handoffs=[handoff(agent=child, metadata={"route": "writing"})], output_guardrails=[source_output]
    )
    steps = [LLMResponse("", [ToolCall("transfer", "transfer_to_worker", {"input": "summary"})])]
    if not blocked:
        steps += [LLMResponse("", [ToolCall("inspect", "inspect", {})]), LLMResponse("target done")]
    config = RunConfig(workspace=tmp_path, shared_state={"seed": "source"})
    old = Runner.run_sync(parent, "go", run_config=replace(config, model_provider=provider(steps)))
    config = replace(config, model_provider=provider(steps))
    admit(store, config)
    rt = runtime(store, database, parent, config, llm_for(config))
    drain(store, "control", rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert new.status == old.status and new.final_output == old.final_output
    assert new.agent_name == old.agent_name == "worker"
    assert source_checks == []  # A handoff transfers control without validating an intermediate marker.
    if not blocked:
        assert new.raw_result.shared_state["seed"] == old.raw_result.shared_state["seed"] == "target"
        assert seen == ["source", "output", "source", "output"]
    events = list(
        SessionRunEventStore(store, "control").replay(RunEventReplayQuery(run_id="control/turn/initial", include_children=True))
    )
    transfers = [e for e in events if isinstance(e, (HandoffStartedEvent, HandoffCompletedEvent))]
    old_transfers = [e for e in old.events if isinstance(e, (HandoffStartedEvent, HandoffCompletedEvent))]
    assert [(e.type, e.source_agent, e.target_agent, e.status, e.metadata["route"]) for e in transfers] == [
        (e.type, e.source_agent, e.target_agent, e.status, e.metadata["route"]) for e in old_transfers
    ]
    assert len({e.event_id for e in events}) == len(events)
    assert [e.to_dict() for e in events] == [
        e.to_dict()
        for e in SessionRunEventStore(store, "control").replay(
            RunEventReplayQuery(run_id="control/turn/initial", include_children=True)
        )
    ]


@pytest.mark.parametrize("mutation", ["extra", "sub_config", "digest", "siblings", "marker"])
def test_child_admission_closed_fields_and_rollback(store, database, tmp_path, mutation):
    config = RunConfig(
        workspace=tmp_path,
        model_provider=provider(
            [
                LLMResponse(
                    "",
                    [
                        ToolCall(
                            "delegate",
                            "create_sub_task",
                            {"agent_id": "worker", "tasks": [{"task_description": "one"}, {"task_description": "two"}]},
                        )
                    ],
                )
            ]
        ),
    )
    admit(store, config)
    rt = runtime(store, database, configured(), config, llm_for(config))
    drive(store, "control", runtime=rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    retained = store.read(sid, limit=1).records[0].record
    assert retained.encode() == canonical_json_bytes(retained.to_dict())
    hydration = SessionHydration.from_store(store, tenant_id=store.tenant_id, session_id=sid)
    hydrated = hydrate_records((store.read(sid, limit=1).records[0],), hydration)[0].record
    created = retained.to_dict() | {"payload": copy_json(hydrated.payload)}
    admission = created["payload"]["attributes"]["child_admission"]
    if mutation in {"extra", "sub_config", "digest"}:
        if mutation == "extra":
            admission["extra"] = True
        elif mutation == "sub_config":
            admission["sub_config"]["extra"] = True
        else:
            admission["definition"]["task"]["user_prompt"] = "tampered"
        value = created
    else:
        value = next(r.record.to_dict() for r in store.read_state("control")[1] if r.record.kind == "op_parked")
        if mutation == "siblings":
            value["payload"]["handle"]["siblings"][0]["extra"] = True
        else:
            value["payload"]["delegation"]["handoff_count"] = True
    before = store.list_sessions()
    with pytest.raises(RecordError), store.atomic() as tx:
        tx.push("control", InboxItem("rolled-back", "user", {"content": "go"}))
        Record.parse(json.dumps(value).encode())
    assert store.list_sessions() == before and not store.peek_inbox("control")
    with pytest.raises(Conflict, match="handler version"):
        replace(rt, handler_version="new").child_runtime(store, sid)
    assert digest(admission["definition"]) == admission["definition_digest"] or mutation == "digest"


@pytest.mark.capability("agent-as-tool")
@pytest.mark.capability("child-inheritance")
@pytest.mark.parametrize("mode", ["configured", "as_tool"])
@pytest.mark.parametrize("budget_stop", [False, True])
def test_child_inherited_denial_and_budget_execute_real_producers(store, database, tmp_path, mode, budget_stop):
    @function_tool
    def forbidden() -> str:
        raise AssertionError("a denied child tool must never execute")

    child = Agent("worker", "Work.", tools=[forbidden])
    parent = configured() if mode == "configured" else Agent("parent", "Parent.", tools=[child.as_tool()])
    if mode == "configured":
        parent.tools = [forbidden]
        parent.sub_agents["worker"].denied_capability_tags = ["forbidden"]
    args = {"task_description": "work", **({"agent_id": "worker"} if mode == "configured" else {})}
    call = LLMResponse("", [ToolCall("delegate", "create_sub_task" if mode == "configured" else "worker", args)])
    steps = [call, LLMResponse("", [ToolCall("denied", "forbidden", {})])]
    if budget_stop:
        steps[1].tool_calls.append(ToolCall("other-denied", "forbidden", {}))
    else:
        steps.append(LLMResponse("child done"))
    steps.append(LLMResponse("parent done"))
    config = RunConfig(
        workspace=tmp_path,
        tool_policy=ToolPolicy(disallowed_tools=["forbidden"]),
        budget_limits=RunBudgetLimits(max_tool_calls=1) if budget_stop else None,
    )
    old, new, rt = paired(store, database, parent, config, steps)
    sid = next(s for s in store.list_sessions() if s != "control")
    outcome = rt.child_tasks(store, "control").get(sid).outcome
    if budget_stop:
        assert outcome.error_code == ("sub_task_failed" if mode == "configured" else "run_budget_exhausted")
    else:
        child_result = project_result(store, sid, f"{sid}/turn/start", runtime=rt.child_runtime(store, sid))
        assert child_result.raw_result.cycles[0].tool_results[0].status_code.value == "ERROR"
    assert new.status == old.status


@pytest.mark.capability("child-lifecycle")
def test_completion_projection_uses_authenticated_turn_not_later_continuation(store, database, tmp_path, monkeypatch):
    parent = configured()
    parent.model = "parent"
    call = LLMResponse("", [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})])
    old = Runner.run_sync(
        parent,
        "go",
        run_config=RunConfig(
            workspace=tmp_path, model_provider=routed([call, LLMResponse("parent done")], [LLMResponse("initial result")])
        ),
    )
    config = RunConfig(
        workspace=tmp_path,
        model_provider=routed([call, LLMResponse("parent done")], [LLMResponse("initial result"), LLMResponse("later result")]),
    )
    admit(store, config)
    rt = runtime(store, database, parent, config, parent_llm(config))
    drive(store, "control", runtime=rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    with store.atomic() as tx:
        child_delivery(store, tx, sid)
    rt.child_tasks(store, "control").message(sid, "continue", "continue")
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    assert rt.child_tasks(store, "control").get(sid).outcome.final_answer == "later result"
    store._fold_cache = None
    rt = runtime(store, database, parent, config, parent_llm(config))
    from vv_agent.session import runtime as bindings

    builds = []
    original = bindings.build_default_registry

    def registry():
        builds.append(True)
        return original()

    monkeypatch.setattr(bindings, "build_default_registry", registry)
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert tool_values(new) == tool_values(old)
    assert new.raw_result.cycles[0].tool_results[0].metadata["final_answer"] == "initial result"
    assert len(builds) == 1, "only the executing parent needs tool registration; child result projection is read-only"


@pytest.mark.capability("child-lifecycle")
@pytest.mark.parametrize("cut", ["before_parent_inbox", "after_parent_inbox", "after_child_ack"])
def test_sdk_completion_delivery_failure_cut_and_replay_parity(store, database, tmp_path, cut):
    steps = [
        LLMResponse("", [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "work"})]),
        LLMResponse("child done"),
        LLMResponse("parent done"),
    ]
    old = Runner.run_sync(configured(), "go", run_config=RunConfig(workspace=tmp_path, model_provider=provider(steps)))
    config = RunConfig(workspace=tmp_path, model_provider=provider(steps))
    admit(store, config)
    rt = runtime(store, database, configured(), config, llm_for(config))
    drive(store, "control", runtime=rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    drive(store, sid, runtime=rt.child_runtime(store, sid))

    def fail(point):
        if point == cut:
            raise Restart

    with pytest.raises(Restart), store.atomic() as tx:
        child_delivery(store, tx, sid, hook=fail)
    assert not store.peek_inbox("control")
    store._fold_cache = None
    rt = runtime(store, database, configured(), config, llm_for(config))
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    with store.atomic() as tx:
        assert child_delivery(store, tx, sid) > 0
    with store.atomic() as tx:
        assert child_delivery(store, tx, sid) == 0
    assert len(store.peek_inbox("control")) == 1
    drive(store, "control", runtime=rt)
    new = project_result(store, "control", "control/turn/initial", runtime=rt)
    assert tool_values(new) == tool_values(old) and new.final_output == old.final_output


def test_child_status_does_not_observe_old_terminal_during_follow_up_admission(store, database, tmp_path, monkeypatch):
    config = RunConfig(
        workspace=tmp_path,
        model_provider=provider(
            [
                LLMResponse("", [ToolCall("delegate", "create_sub_task", {"agent_id": "worker", "task_description": "first"})]),
                LLMResponse("child done"),
                LLMResponse("parent done"),
                LLMResponse("continued"),
            ]
        ),
    )
    admit(store, config)
    rt = runtime(store, database, configured(), config, llm_for(config))
    drain(store, "control", rt)
    sid = next(s for s in store.list_sessions() if s != "control")
    manager = rt.child_tasks(store, "control")
    manager.message(sid, "next", "continue")
    original_peek = store.peek_inbox
    transitioned = False

    def peek(session_id, **kwargs):
        nonlocal transitioned
        if session_id == sid and not transitioned:
            transitioned = True
            child_rt = rt.child_runtime(store, sid)

            def pause(point, record):
                if point == "after_commit" and record.kind == "turn_started":
                    raise Restart

            child_rt.hook = pause
            with pytest.raises(Restart):
                drive(store, sid, runtime=child_rt)
        return original_peek(session_id, **kwargs)

    monkeypatch.setattr(store, "peek_inbox", peek)
    child = manager.get(sid)
    assert transitioned and child.is_running() and child.outcome.status is AgentStatus.RUNNING
    drive(store, sid, runtime=rt.child_runtime(store, sid))
    assert manager.get(sid).outcome.final_answer == "continued"
