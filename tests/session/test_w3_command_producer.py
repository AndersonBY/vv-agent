"""Exercise the managed worker's W3 command producer against both S1 stores."""

from __future__ import annotations

import base64
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from threading import Event, local
from typing import Any, cast

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.kernel._boundary_hydration import SessionHydration, hydrate_session_records
from vv_agent.kernel._canonical_json import canonical_json_sha256
from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_planning import InvalidW3CommandProvider
from vv_agent.kernel._requirements import SessionRequirements
from vv_agent.kernel._sql import UnsupportedFeatureLevel
from vv_agent.runtime.hooks import BaseRuntimeHook, BeforeToolCallEvent
from vv_agent.session.content_runtime import bind_content_key_provider
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.environments import (
    EnvironmentCapabilities,
    IsolationMode,
    LookupBinding,
    LookupStatus,
    NetworkMode,
    ProviderLookupResult,
    execution_id_for,
    stable_operation_key,
)
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.postgres import PostgresStore
from vv_agent.session.providers import Definitive, Outcome, Provider, Unknown
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.runtime import (
    EnvironmentProvider,
    Runtime,
    RuntimeNotReady,
    TrustedEnvironmentBinding,
    static_session_requirements,
    static_worker_supports,
)
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.store import SessionStore
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.timing import SystemClock
from vv_agent.tools import ToolRegistry, ToolSpec, build_default_registry
from vv_agent.tools.metadata import ToolIdempotency, ToolMetadata
from vv_agent.types import LLMResponse, ToolCall, ToolExecutionResult
from vv_agent.workspace.base import WorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import Database, open_store

MASTER_KEY = b"w" * 32
SESSION_ID = "w3-command"
TENANT_ID = "default"
HOST_CAPABILITIES = ("env:remote",)
COMMAND = {
    "command": "printf 'hello\\n'",
    "exec_dir": "work",
    "stdin": "input",
    "timeout_seconds": 7,
    "yield_time_ms": 0,
}


def _local_bash(*_args):
    raise AssertionError("bound bash reached the local tool handler")


def _agent(*, permissive_timing_schema: bool = False) -> Agent:
    registry = ToolRegistry()
    schema = build_default_registry().get_schema("bash")
    if permissive_timing_schema:
        schema["function"]["parameters"]["properties"].update(yield_time_ms={}, timeout_seconds={})
    registry.register_schema("bash", schema)
    registry.register(
        ToolSpec(
            name="bash",
            handler=_local_bash,
            tool_metadata=ToolMetadata(idempotency=ToolIdempotency.SUPPORTED),
        )
    )
    registry._add_planner_extra_tool_name("bash")
    return Agent("w3-command", "Run the bound command.", model="scripted", tools=[registry.get_executor("bash")])


def command_run_config(provider: Provider | None, steps: list[LLMResponse]) -> RunConfig:
    return RunConfig(
        model_provider=ScriptedModelProvider.new("scripted", "scripted", steps),
        workspace="/workspace",
        session_memory_enabled=False,
        tool_providers={} if provider is None else {"bash": provider},
        tool_registry_factory=ToolRegistry,
    )


def _definitive(plan: Record) -> Definitive:
    call_id = plan.payload["request"]["id"]
    return Definitive(ToolExecutionResult(tool_call_id=call_id, content="provider-ok").to_dict(), ("test-registry",))


class CommandProvider:
    """A trusted operation-provider double that never runs the command."""

    def __init__(self, submit: Callable[[Record], Outcome] = _definitive) -> None:
        self._submit = submit
        self.submissions: list[Record] = []
        self.lookups: list[tuple[str, LookupBinding]] = []

    def __deepcopy__(self, _memo):
        return self

    def submit(self, plan, *, context):
        self.submissions.append(plan)
        return self._submit(plan)

    def query(self, handle):
        del handle
        raise AssertionError("unexpected provider query")

    def cancel(self, handle):
        del handle
        raise AssertionError("unexpected provider cancel")

    def authenticate(self, item: InboxItem, plan: Record) -> bool:
        del item, plan
        return False

    def lookup(self, execution_id, binding):
        self.lookups.append((execution_id, binding))
        return ProviderLookupResult(
            binding, LookupStatus.UNKNOWN, Unknown("registry unavailable"), ("test-registry",), feature_level=3
        )


def _binding(generation: int = 7, *, network: NetworkMode = NetworkMode.NONE) -> TrustedEnvironmentBinding:
    return TrustedEnvironmentBinding(
        capabilities=EnvironmentCapabilities.create(
            environment_id="env-command-1",
            generation=generation,
            isolation=IsolationMode.CONTAINER,
            network=network,
            enforces_network_policy=network is not NetworkMode.OPEN,
            enforces_resource_limits=True,
            persistent=True,
            environment_capabilities=("command.execute", "filesystem.workspace", "network.deny")
            if network is NetworkMode.NONE
            else ("command.execute", "filesystem.workspace"),
            network_policy_ref_digest="1" * 64,
            isolation_policy_ref_digest="2" * 64,
        ),
        descriptor={"provider": "bash", "workspace": "/workspace"},
        operational_policy={
            "network_policy_digest": canonical_json_sha256({"network": network.value}),
            "isolation_policy_digest": canonical_json_sha256({"cpu_millis": 1000}),
        },
    )


@dataclass
class _Attachment:
    capabilities: EnvironmentCapabilities
    descriptor: dict
    operational_policy: dict
    principal: Principal
    files: WorkspaceBackend


class _CommandEnvironment:
    def __init__(self, binding: TrustedEnvironmentBinding, files: WorkspaceBackend) -> None:
        self.binding = binding
        self.files = files
        self.scopes: list[tuple[Principal, str]] = []

    def attach(self, descriptor: dict, *, principal: Principal, session_id: str) -> _Attachment:
        assert descriptor == self.binding.descriptor
        assert (principal.tenant_id, principal.subject_id, session_id) == (TENANT_ID, "test-host", SESSION_ID)
        self.scopes.append((principal, session_id))
        return _Attachment(self.binding.capabilities, descriptor, self.binding.operational_policy, principal, self.files)


@contextmanager
def signed_w3_store(database: Database, *, signed: bool = False) -> Iterator[SQLiteStore | PostgresStore]:
    with open_store(database, allow_unsigned=not signed) as store:
        if signed:
            # Each spawned worker and cold reader opens with the same test-only key.
            key = Ed25519PrivateKey.from_private_bytes(sha256(b"vv-agent W3 recovery test signer").digest())
            store.configure_input_admission(Ed25519LedgerSigner("w3-recovery-test", key))
        yield store


def install_w3_store(database: Database, *, signed: bool = False) -> None:
    with signed_w3_store(database, signed=signed) as store:
        store.install_schema()
        store.enable_w3_writes()


@contextmanager
def open_w3_reader(database: Database, key_state: Path, *, signed: bool = False) -> Iterator[SessionStore]:
    with signed_w3_store(database, signed=signed) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        store.configure_reader(level=3)
        bind_content_key_provider(store, keys)
        yield store


@contextmanager
def open_w3_driver(
    database: Database,
    key_state: Path,
    provider: Provider | None,
    *,
    signed: bool = False,
    resume: bool = False,
    prepublished: bool = False,
    handler_version: str = "1",
    on_hook: Callable[[Runtime, str, Record | None], None] | None = None,
    environment: EnvironmentProvider | None = None,
    provider_factory: Callable[[SessionStore], Provider] | None = None,
    command: dict | None = None,
    permissive_timing_schema: bool = False,
) -> Iterator[tuple[SessionDriver, Agent, RunConfig]]:
    agent = _agent(permissive_timing_schema=permissive_timing_schema)
    steps = [LLMResponse("done")]
    if not resume:
        steps.insert(0, LLMResponse("", [ToolCall("bash-1", "bash", dict(COMMAND if command is None else command))]))
    config = command_run_config(provider, steps)

    def runtime_factory(drive_store, run_agent, run_config, task, sid):
        runtime = driver.runtime(run_agent, run_config, task, session_id=sid, store=drive_store, handler_version=handler_version)
        if provider_factory is not None:
            runtime.providers["bash"] = provider_factory(drive_store)
        frozen = _binding()
        runtime.trusted_environment_binding = frozen
        runtime.environment_provider = (
            environment
            if environment is not None
            else _CommandEnvironment(frozen, LocalWorkspaceBackend(key_state.parent / "attached"))
        )
        if on_hook is not None:
            runtime.hook = lambda point, record: on_hook(runtime, point, record)
        return runtime

    with signed_w3_store(database, signed=signed) as store, closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        driver = SessionDriver(
            store=store,
            content_key_provider=keys,
            runtime_factory=runtime_factory,
            worker_level=3,
            capabilities=static_worker_supports(agent, config, extra_capabilities=HOST_CAPABILITIES),
            handler_versions=(handler_version,),
        )
        with closing(driver):
            if not resume and not prepublished:
                requirements = static_session_requirements(
                    agent, config, level=3, handler_version=handler_version, extra_capabilities=HOST_CAPABILITIES
                )
                driver.create(
                    SESSION_ID,
                    "/workspace",
                    principal={
                        "tenant_id": TENANT_ID,
                        "subject_id": "test-host",
                        "subject_kind": "service",
                        "attributes": {"role": "test-host"},
                    },
                    w3_bootstrap=requirements,
                )
            yield driver, agent, config


def logical_records(store: SessionStore) -> list[Record]:
    source = store.read(SESSION_ID).records
    hydration = SessionHydration.from_store(store, tenant_id=TENANT_ID, session_id=SESSION_ID)
    return [row.record for row in hydrate_session_records(source, hydration)]


@pytest.mark.persistent_store
def test_public_w3_activation_preserves_legacy_routing(database: Database, tmp_path: Path) -> None:
    key_state = tmp_path / "keys.sqlite"
    requirements = SessionRequirements(level=3, handler_version="1", capabilities=HOST_CAPABILITIES)
    with signed_w3_store(database, signed=True) as owner, closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        owner.install_schema()
        with closing(
            SessionDriver(store=owner, content_key_provider=keys, worker_level=3, capabilities=HOST_CAPABILITIES)
        ) as driver:
            driver.create("legacy", "/workspace")
            retained = driver.store.read("legacy").records[0].record
            assert retained.feature_level == 1
            assert owner.max_feature_level == 1
            with pytest.raises(UnsupportedFeatureLevel, match="exceeds database write level 1"):
                driver.create(SESSION_ID, "/workspace", w3_bootstrap=requirements)
            assert driver.store.list_sessions() == ("legacy",)

            with pytest.raises(ValueError, match="database owner store"):
                cast(Any, owner.for_tenant("other")).enable_w3_writes()
            owner.enable_w3_writes()
            owner.enable_w3_writes()
            assert owner.max_feature_level == 3
            driver.create(SESSION_ID, "/workspace", w3_bootstrap=requirements)
            driver.create(SESSION_ID, "/workspace", w3_bootstrap=requirements)
            created = driver.store.read(SESSION_ID).records[0].record
            assert created.feature_level == 2
            assert created.payload["bootstrap"] == requirements.to_dict()
            assert driver.store.read("legacy").records[0].record.encode() == retained.encode()

        with signed_w3_store(database, signed=True) as older:
            bind_content_key_provider(older, keys)
            older.configure_worker(level=2, capabilities=HOST_CAPABILITIES)
            assert older.max_feature_level == 3
            assert older.acquire(SESSION_ID, owner="old-worker", ttl_ms=10_000) is None
            legacy_lease = older.acquire("legacy", owner="old-worker", ttl_ms=10_000)
            assert legacy_lease is not None
            older.release(legacy_lease)
        owner.verify_ledger("legacy")
        owner.verify_ledger(SESSION_ID)


@pytest.mark.persistent_store
def test_public_worker_dispatches_bound_command_after_s1_prepare(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    key_state = tmp_path / "keys.sqlite"
    observed: list[Record] = []
    environment = _CommandEnvironment(_binding(), LocalWorkspaceBackend(tmp_path / "attached"))

    def submit(plan: Record) -> Definitive:
        ((principal, session_id),) = environment.scopes
        assert (principal.tenant_id, principal.subject_id, session_id) == (TENANT_ID, "test-host", SESSION_ID)
        with open_w3_reader(database, key_state) as observer:
            observed.extend(logical_records(observer))
        return _definitive(plan)

    provider = CommandProvider(submit)
    with open_w3_driver(database, key_state, provider, environment=environment) as (driver, agent, config):
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        source = driver.store.read(SESSION_ID).records

    assert result.final_output == "done"
    assert result.raw_result.cycles[0].tool_results[0].content == "provider-ok"
    (submitted,) = provider.submissions
    assert not provider.lookups

    (turn,) = [record for record in observed if record.kind == "turn_started"]
    (plan, prepared, started) = [record for record in observed if record.operation_id == submitted.operation_id]
    assert [plan.kind, prepared.kind, started.kind] == ["op_planned", "op_prepared", "op_started"]
    assert [turn.feature_level, plan.feature_level, prepared.feature_level] == [3, 3, 3]
    assert plan.attempt == prepared.attempt == started.attempt == submitted.attempt == 1
    assert plan.payload["tool"]["idempotency"] == "supported"
    assert submitted.payload["provider_binding"] == "bash"

    binding = _binding()
    assert turn.payload["environment"] == binding.capabilities.to_dict() | {
        "descriptor": binding.descriptor,
        "operational_policy": binding.operational_policy,
    }
    retained_turn = next(row.record for row in source if row.record.record_id == turn.record_id)
    assert retained_turn.payload["environment"]["descriptor"]["content_id"]
    assert retained_turn.payload["environment"]["operational_policy"]["content_id"]

    request = submitted.payload["request"]
    envelope = request["_vv_command_binding"]
    assert ToolCall.from_dict(request).to_dict() == {"id": "bash-1", "name": "bash", "arguments": COMMAND}
    assert envelope["command_spec"] == {
        "command_text": COMMAND["command"],
        "argv": [],
        "cwd": "/workspace/work",
        "stdin_base64": base64.b64encode(b"input").decode("ascii"),
        "stdin_mode": "provided",
        "secret_ref_names": [],
        "limits": {"wall_time_ms": 7000, "output_bytes": 65536},
    }
    assert envelope["descriptor"] == binding.descriptor
    assert envelope["environment"] == binding.capabilities.to_dict()
    assert envelope["operational_policy"] == binding.operational_policy
    operation_id = plan.operation_id
    assert operation_id is not None
    operation_key = stable_operation_key(SESSION_ID, operation_id)
    assert submitted.payload["idempotency_key"] == operation_key
    assert envelope["execution_identity"]["execution_id"] == execution_id_for(
        TENANT_ID, binding.capabilities.environment_id, operation_key
    )
    assert envelope["execution_identity"] == plan.payload["execution_identity"] == submitted.payload["execution_identity"]
    assert envelope["command_digest"] == plan.payload["command_digest"] == submitted.payload["command_digest"]
    assert submitted.payload["request"] == prepared.payload["request"]
    assert submitted.payload["request_digest"] == prepared.payload["request_digest"]


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    ("field", "value", "patched"),
    [
        pytest.param("yield_time_ms", None, False, id="null-yield"),
        pytest.param("yield_time_ms", -1, False, id="negative-yield"),
        pytest.param("yield_time_ms", 10001, True, id="hook-excess-yield"),
        pytest.param("timeout_seconds", None, True, id="hook-null-timeout"),
    ],
)
def test_public_w3_worker_rejects_invalid_command_timing_before_submit(
    database: Database, tmp_path: Path, field: str, value: int | None, patched: bool
) -> None:
    install_w3_store(database)
    provider = CommandProvider()
    environment = _CommandEnvironment(_binding(), LocalWorkspaceBackend(tmp_path / "attached"))

    class TimingHook(BaseRuntimeHook):
        def before_tool_call(self, event: BeforeToolCallEvent) -> ToolCall:
            call = event.call
            return ToolCall(call.id, call.name, call.arguments | {field: value})

    command = COMMAND if patched else COMMAND | {field: value}
    with open_w3_driver(
        database,
        tmp_path / "keys.sqlite",
        provider,
        environment=environment,
        command=command,
        permissive_timing_schema=True,
    ) as (driver, agent, config):
        if patched:
            agent.hooks.append(TimingHook())
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)

    assert result.raw_result.cycles[0].tool_results[0].error_code == "invalid_tool_arguments"
    assert not provider.submissions and not provider.lookups and not environment.scopes
    (prepared,) = [record for record in records if record.kind == "op_prepared"]
    operation = [record for record in records if record.operation_id == prepared.operation_id]
    assert [record.kind for record in operation] == ["op_planned", "op_prepared", "op_completed"]
    assert operation[0].payload["request"]["arguments"] == command
    assert prepared.payload["request"]["arguments"] == command | {field: value}


@pytest.mark.persistent_store
def test_public_worker_rejects_changed_host_binding_before_submit(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    provider = CommandProvider()

    def change_generation(runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "before_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            runtime.trusted_environment_binding = _binding(generation=8)

    with open_w3_driver(database, tmp_path / "keys.sqlite", provider, on_hook=change_generation) as (driver, agent, config):
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)

    assert not provider.submissions
    assert result.raw_result.cycles[0].tool_results[0].error_code == "binding_mismatch"
    turn = next(record for record in records if record.kind == "turn_started")
    assert turn.payload["environment"]["generation"] == 7
    (prepared,) = [record for record in records if record.kind == "op_prepared"]
    assert prepared.payload["request"]["_vv_command_binding"]["environment"]["generation"] == 7
    (rejected,) = [record for record in records if record.operation_id == prepared.operation_id and record.kind == "op_completed"]
    assert rejected.payload["evidence"] == ["host:environment-binding-mismatch"]


@pytest.mark.persistent_store
@pytest.mark.parametrize("scenario", ["missing", "weaker", "network_policy"])
def test_public_worker_rejects_untrusted_live_command_environment(database: Database, tmp_path: Path, scenario: str) -> None:
    install_w3_store(database)
    provider = CommandProvider()
    binding = _binding(network=NetworkMode.OPEN) if scenario == "weaker" else _binding()
    if scenario == "network_policy":
        binding = replace(binding, operational_policy=dict(binding.operational_policy, network_policy_digest="3" * 64))
    environment = _CommandEnvironment(binding, LocalWorkspaceBackend(tmp_path / "attached"))

    def remove_attachment(runtime: Runtime, point: str, plan: Record | None) -> None:
        if (
            scenario == "missing"
            and point == "before_external_call"
            and plan is not None
            and plan.payload.get("op_kind") == "tool"
        ):
            runtime.environment_provider = None

    with open_w3_driver(database, tmp_path / "keys.sqlite", provider, on_hook=remove_attachment, environment=environment) as (
        driver,
        agent,
        config,
    ):
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)

    assert len(environment.scopes) == 1
    assert not provider.submissions and not provider.lookups
    assert result.raw_result.cycles[0].tool_results[0].error_code == "invalid_trusted_environment_binding"
    (prepared,) = [record for record in records if record.kind == "op_prepared"]
    (rejected,) = [record for record in records if record.operation_id == prepared.operation_id and record.kind == "op_completed"]
    assert rejected.payload["evidence"] == ["host:environment-attachment-rejected"]


@pytest.mark.persistent_store
def test_public_attach_readiness_defers_original_command_before_dispatch(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    provider = CommandProvider()
    key_state = tmp_path / "keys.sqlite"

    class DelayedEnvironment(_CommandEnvironment):
        def attach(self, descriptor: dict, *, principal: Principal, session_id: str) -> _Attachment:
            attachment = super().attach(descriptor, principal=principal, session_id=session_id)
            assert not provider.submissions and not provider.lookups
            with open_w3_reader(database, key_state) as store:
                records = logical_records(store)
            (plan,) = [record for record in records if record.kind == "op_planned" and record.payload["op_kind"] == "tool"]
            assert not any(record.kind == "op_started" and record.operation_id == plan.operation_id for record in records)
            if len(self.scopes) == 1:
                raise RuntimeNotReady(50)
            return attachment

    environment = DelayedEnvironment(_binding(), LocalWorkspaceBackend(tmp_path / "attached"))
    with open_w3_driver(database, key_state, provider, environment=environment) as (driver, agent, config):
        result = driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
    assert result.raw_result.cycles[0].tool_results[0].content == "provider-ok"
    assert len(environment.scopes) == 2 and not provider.lookups
    (submitted,) = provider.submissions
    assert submitted.attempt == 1


@pytest.mark.persistent_store
@pytest.mark.parametrize("unavailable", [False, True], ids=["ready", "unavailable"])
def test_public_worker_never_submits_a_command_after_attachment_deadline(
    database: Database, tmp_path: Path, unavailable: bool
) -> None:
    install_w3_store(database, signed=True)
    provider = CommandProvider()

    class AttachClock(SystemClock):
        def __init__(self) -> None:
            self._attach = local()

        def expire_attachment(self) -> None:
            # Expire the attachment's authority while letting the invoker receive its result.
            self._attach.offset = 60

        def monotonic(self) -> float:
            return super().monotonic() + getattr(self._attach, "offset", 0)

    clock = AttachClock()

    class LateEnvironment(_CommandEnvironment):
        def _attach_w3_command(self, descriptor: dict, *, principal: Principal, session_id: str) -> _Attachment:
            result = self.attach(descriptor, principal=principal, session_id=session_id)
            clock.expire_attachment()
            if unavailable:
                raise RuntimeNotReady(100)
            return result

    def set_attach_deadline(runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "before_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            runtime.clock = clock
            runtime.tool_timeout = 30

    environment = LateEnvironment(_binding(), LocalWorkspaceBackend(tmp_path / "attached"))
    with open_w3_driver(
        database, tmp_path / "keys.sqlite", provider, signed=True, on_hook=set_attach_deadline, environment=environment
    ) as (
        driver,
        agent,
        config,
    ):
        driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
        records = logical_records(driver.store)
        driver.store.verify_ledger(SESSION_ID)

    assert len(environment.scopes) == 1
    assert not provider.submissions and not provider.lookups
    (prepared,) = [record for record in records if record.kind == "op_prepared"]
    command = [record for record in records if record.operation_id == prepared.operation_id]
    assert [record.kind for record in command] == ["op_planned", "op_prepared", "op_started", "op_unknown"]
    assert {record.attempt for record in command} == {1}
    assert command[-1].payload["reason"] == "command authorization expired before dispatch"
    assert command[-1].payload["retry"] == "stop"
    assert command[-1].payload["retry_at_ms"] is None and not command[-1].payload["observation"]["retryable"]


@pytest.mark.persistent_store
def test_public_worker_looks_up_command_when_invoker_times_out_during_submit(database: Database, tmp_path: Path) -> None:
    install_w3_store(database, signed=True)
    submitted = Event()
    release = Event()

    def slow_submit(plan: Record) -> Definitive:
        submitted.set()
        assert release.wait(20), "test did not release the original submission"
        return _definitive(plan)

    class TimedOutProvider(CommandProvider):
        def lookup(self, execution_id: str, binding: LookupBinding) -> ProviderLookupResult:
            assert submitted.is_set() and not release.is_set()
            result = super().lookup(execution_id, binding)
            release.set()
            return result

    def bound_invoker_timeout(runtime: Runtime, point: str, plan: Record | None) -> None:
        if point == "before_external_call" and plan is not None and plan.payload.get("op_kind") == "tool":
            runtime.tool_timeout = 3

    provider = TimedOutProvider(slow_submit)
    try:
        with open_w3_driver(database, tmp_path / "keys.sqlite", provider, signed=True, on_hook=bound_invoker_timeout) as (
            driver,
            agent,
            config,
        ):
            driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)
            records = logical_records(driver.store)
            driver.store.verify_ledger(SESSION_ID)
    finally:
        release.set()

    (original,) = provider.submissions
    ((execution_id, binding),) = provider.lookups
    assert execution_id == binding.execution_id == original.payload["execution_identity"]["execution_id"]
    assert binding.operation_id == original.operation_id and binding.attempt == original.attempt == 1
    assert binding.request_digest == original.payload["request_digest"]
    command = [record for record in records if record.operation_id == original.operation_id]
    assert [record.kind for record in command] == ["op_planned", "op_prepared", "op_started", "op_unknown"]
    assert command[-1].payload["observation"]["lookup_status"] == "unknown"
    assert command[-1].payload["retry"] == "stop"


@pytest.mark.persistent_store
def test_public_network_none_worker_refuses_local_command_fallback(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    with open_w3_driver(database, tmp_path / "keys.sqlite", None) as (driver, agent, config):
        handle = driver.start(SESSION_ID, agent, config, "run", input_id="initial")
        with pytest.raises(InvalidW3CommandProvider, match="requires a registered trusted command provider"):
            handle.result(timeout=30)
        records = logical_records(driver.store)

    (turn,) = [record for record in records if record.kind == "turn_started"]
    assert turn.payload["environment"]["network"] == "none"
    assert not any(record.kind == "op_planned" and record.payload["op_kind"] == "tool" for record in records)
