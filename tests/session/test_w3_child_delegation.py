"""Check the execution-environment boundary through public child admission."""

import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._boundary_hydration import SessionHydration, hydrate_session_records
from vv_agent.kernel._content import Principal
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.session.children import ChildSession, ChildTool, InvalidChildBatch
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.kernel import drive
from vv_agent.session.records import InboxItem, SessionSpec
from vv_agent.session.runtime import InvalidTrustedEnvironmentBinding, RuntimeNotReady, static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry, build_default_registry
from vv_agent.types import LLMResponse, ToolCall
from vv_agent.workspace import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    HOST_CAPABILITIES,
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    _binding,
    install_w3_store,
    open_w3_reader,
)


def _create_parent(driver: SessionDriver, workspace: Path, requirements: SessionRequirements) -> None:
    with driver.store.atomic() as tx:
        writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)
        writer.create_session(
            lambda content: SessionSpec(
                SESSION_ID,
                content.service_principal("test-parent")[0],
                content.put_json(str(workspace)).to_dict(),
                attributes=content.put_json({}).to_dict(),
                feature_level=2,
                bootstrap=requirements,
            ),
            consumers=("events",),
        )


@pytest.mark.persistent_store
@pytest.mark.parametrize("scenario", ["without-authority", "child-authorized", "not-ready"])
def test_w3_child_does_not_inherit_the_parents_workspace(database: Database, tmp_path: Path, scenario: str) -> None:
    authorized = scenario != "without-authority"
    child_files = LocalWorkspaceBackend(tmp_path / "authorized")
    child_files.write_text("child-only.txt", "child content")
    host_files = LocalWorkspaceBackend(tmp_path / "host")
    host_files.write_text("host-only.txt", "not authorized")
    child = Agent("child", "Search files.", model="scripted", tools=[build_default_registry().get_executor("find_files")])
    parent = Agent("parent", "Delegate the task.", model="scripted", tools=[child.as_tool(name="delegate")])
    initial_reply = LLMResponse("", [ToolCall("delegate-1", "delegate", {"task_description": "Do the work."})])
    child_reply = LLMResponse("", [ToolCall("find-1", "find_files", {"path": "."})])
    steps = [initial_reply, child_reply, LLMResponse("child done"), LLMResponse("parent done")]
    if not authorized:
        steps = [initial_reply, LLMResponse("done"), LLMResponse("done")]
    config = RunConfig(
        model_provider=ScriptedModelProvider.new("scripted", "scripted", steps),
        tool_registry_factory=ToolRegistry,
        workspace=str(host_files.root),
        workspace_backend=host_files,
        session_memory_enabled=False,
    )
    requirements = static_session_requirements(parent, config, level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES)
    frozen = _binding()
    attachments: list[tuple[Principal, str]] = []
    key_state = tmp_path / "keys.sqlite"

    class Provider:
        def attach(self, descriptor, *, principal, session_id):
            assert descriptor == frozen.descriptor
            assert session_id.startswith(f"{SESSION_ID}/child/")
            attachments.append((principal, session_id))
            if scenario == "not-ready" and len(attachments) <= 2:
                with open_w3_reader(database, key_state) as store:
                    assert [row.record.kind for row in store.read(session_id).records] == ["session_created"]
                if len(attachments) == 1:
                    raise RuntimeNotReady(50)
            return SimpleNamespace(
                capabilities=frozen.capabilities,
                descriptor=descriptor,
                operational_policy=frozen.operational_policy,
                principal=principal,
                files=child_files,
            )

    def runtime_factory(store, agent, run_config, task, sid):
        runtime = driver.runtime(agent, run_config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = frozen
        if authorized:
            runtime.environment_provider = Provider()
        return runtime

    install_w3_store(database)
    with open_store(database) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        driver = SessionDriver(
            store=store,
            content_key_provider=keys,
            worker_level=3,
            capabilities=HOST_CAPABILITIES,
            runtime_factory=runtime_factory,
        )
        with closing(driver):
            _create_parent(driver, host_files.root, requirements)
            result = driver.start(SESSION_ID, parent, config, "run", input_id="initial").result(timeout=30)
            records = [entry.record for entry in driver.store.read(SESSION_ID).records]
            children = [sid for sid in store.list_sessions() if sid != SESSION_ID]
            if authorized:
                (child_sid,) = children
                source = driver.store.read(child_sid).records
                hydration = SessionHydration.from_store(driver.store, tenant_id=TENANT_ID, session_id=child_sid)
                child_records = [row.record for row in hydrate_session_records(source, hydration)]
        if not authorized:
            (delegation_plan,) = [row for row in records if row.kind == "op_planned" and row.payload["op_kind"] == "tool"]
            legacy_sid = f"{SESSION_ID}/child/legacy"
            with closing(SessionDriver(store=store, content_key_provider=keys, worker_level=2)) as cold:
                store.configure_reader(level=3)
                with cold.store.atomic() as tx:
                    writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=legacy_sid)
                    writer.create_session(
                        lambda content: SessionSpec(
                            legacy_sid,
                            content.service_principal("test-child")[0],
                            content.put_json(str(host_files.root)).to_dict(),
                            attributes=content.put_json({}).to_dict(),
                            parent_session_id=SESSION_ID,
                            parent_operation_id=delegation_plan.operation_id,
                            feature_level=2,
                            bootstrap=SessionRequirements(2, "1", ()),
                        ),
                        consumers=("events",),
                        parent_session_id=SESSION_ID,
                    )
                cold.push(legacy_sid, InboxItem("start", "user", {"content": "Read files."}))
                legacy_runtime = cold.runtime(child, config, session_id=legacy_sid)
                with pytest.raises(InvalidTrustedEnvironmentBinding, match="parent turn's environment requirements"):
                    drive(cold.store, legacy_sid, runtime=legacy_runtime)
                assert [row.record.kind for row in cold.store.read(legacy_sid).records] == ["session_created"]

    (turn,) = [record for record in records if record.kind == "turn_started"]
    assert turn.feature_level == 3 and turn.payload["environment"]["network"] == "none"
    if not authorized:
        assert children == [] and attachments == []
        assert result.raw_result.cycles[0].tool_results[0].error_code == "child_environment_authorization_required"
        return

    assert child_records[0].payload["bootstrap"]["level"] == 3
    committed_child = Principal.from_dict(source[0].record.payload["principal"])
    assert committed_child != Principal.from_dict(records[0].payload["principal"])
    assert len(attachments) >= 2 and set(attachments) == {(committed_child, child_sid)}
    (child_turn,) = [record for record in child_records if record.kind == "turn_started"]
    assert child_turn.feature_level == 3 and child_turn.payload["environment"]["network"] == "none"
    (find_result,) = [
        row.payload["result"]
        for row in child_records
        if row.kind == "op_completed" and row.payload["result"].get("tool_call_id") == "find-1"
    ]
    assert json.loads(find_result["content"])["files"] == ["child-only.txt"]


@pytest.mark.persistent_store
def test_w3_parent_rolls_back_a_host_callback_admitting_a_lower_child(database: Database, tmp_path: Path) -> None:
    child = Agent("child", "Answer.", model="scripted")
    parent = Agent("parent", "Delegate the task.", model="scripted", tools=[child.as_tool(name="delegate")])
    config = RunConfig(
        model_provider=ScriptedModelProvider.new(
            "scripted",
            "scripted",
            [LLMResponse("", [ToolCall("delegate-1", "delegate", {"task_description": "Do the work."})])],
        ),
        tool_registry_factory=ToolRegistry,
        workspace=str(tmp_path),
        session_memory_enabled=False,
    )
    requirements = static_session_requirements(parent, config, level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES)
    called: list[str] = []

    def runtime_factory(drive_store, agent, run_config, task, sid):
        runtime = driver.runtime(agent, run_config, task, session_id=sid, store=drive_store)
        runtime.trusted_environment_binding = _binding()

        def admit(plan):
            called.append(plan.session_id)
            drive_store._rows("INSERT INTO child_admission_probe (parent_id) VALUES (%s)", (plan.session_id,))
            created = drive_store.read(plan.session_id, limit=1).records[0].record.payload
            return ChildSession(
                SessionSpec(
                    "unsafe-child",
                    created["principal"],
                    created["workspace"],
                    feature_level=2,
                    bootstrap=SessionRequirements(2, "1", ()),
                ),
                "Do the work.",
            )

        runtime.children["delegate"] = ChildTool(admit)
        return runtime

    install_w3_store(database)
    with open_store(database) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "keys.sqlite")) as keys:
        store._rows("CREATE TABLE child_admission_probe (parent_id TEXT NOT NULL)")
        with closing(
            SessionDriver(
                store=store,
                content_key_provider=keys,
                worker_level=3,
                capabilities=HOST_CAPABILITIES,
                runtime_factory=runtime_factory,
            )
        ) as driver:
            _create_parent(driver, tmp_path, requirements)
            handle = driver.start(SESSION_ID, parent, config, "run", input_id="initial")
            with pytest.raises(InvalidChildBatch, match="parent turn's handler and environment requirements"):
                handle.result(timeout=30)
            assert called == [SESSION_ID]
            assert store._rows("SELECT parent_id FROM child_admission_probe") == []
            assert tuple(store.list_sessions()) == (SESSION_ID,)
            assert all(row.record.kind != "op_parked" for row in driver.store.read(SESSION_ID).records)
