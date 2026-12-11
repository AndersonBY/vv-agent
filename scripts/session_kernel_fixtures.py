"""Author current S1 vectors from the private kernel; never modify the vendored snapshot."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

from vv_agent import Agent, AppServerUserInteraction, InteractionAnswer, RunConfig, handoff, input_guardrail
from vv_agent.app_server import AppServer, ChannelTransport, DefaultAppServerHost
from vv_agent.app_server.schema import export_schema_bundles
from vv_agent.budget import BudgetEvaluator, RunBudgetLimits, UnavailableMetricPolicy
from vv_agent.events import ModelCallCompletedEvent, event_from_dict
from vv_agent.guardrails import GuardrailResult
from vv_agent.interaction import HostInteractionOutcome, HostInteractionRequest
from vv_agent.kernel._boundary_hydration import _retain_record_payload, hydrate_and_fold_records
from vv_agent.kernel._content_publication import declare_input_content, link_declared_input_content
from vv_agent.kernel._content_runtime import SessionContentWriter
from vv_agent.llm.scripted import ScriptedLLM
from vv_agent.memory import MemoryManager
from vv_agent.microcompaction import MicrocompactionPolicy
from vv_agent.model import ScriptedModelProvider
from vv_agent.output_validation import OutputValidationResult
from vv_agent.runtime.hooks import BaseRuntimeHook
from vv_agent.session.children import ChildSession, child_delivery, child_handles
from vv_agent.session.context import project_context
from vv_agent.session.events import SessionRunEventStore
from vv_agent.session.kernel import drive
from vv_agent.session.projection import (
    fold_hydrated_records,
    hydrate_record_payload,
    hydrate_records,
    hydration_for_session_store,
    project_records,
)
from vv_agent.session.providers import Accepted, Unknown
from vv_agent.session.records import (
    BOUNDARY_DATA,
    INPUT_PAYLOADS,
    PAYLOADS,
    REQUEST_SESSION_METADATA,
    TASK_SESSION_METADATA,
    InboxItem,
    Record,
    RecordError,
    SessionSpec,
    make_record,
)
from vv_agent.session.reducer import Fold, TransitionError, fold
from vv_agent.session.result import project_result
from vv_agent.session.runtime import Runtime, static_session_requirements, static_worker_supports
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.session.store import Conflict, LeaseLost
from vv_agent.session.surfaces import SessionDriver
from vv_agent.session.tracing import project_spans
from vv_agent.tools.builtins import build_default_registry
from vv_agent.tools.function import function_tool
from vv_agent.tools.outputs import ToolOutputText
from vv_agent.tools.registry import ToolRegistry
from vv_agent.types import LLMResponse, Message, SubAgentConfig, ToolCall, ToolDirective, ToolExecutionResult
from vv_agent.workspace.memory import MemoryWorkspaceBackend

# ECMAScript supplies RFC8785's number/string encoding and UTF-16 key ordering;
# this path neither imports nor calls the producer's canonical JSON implementation.
JCS_JS = r"""
const fs = require('fs');
function jcs(x) {
  if (typeof x === 'number' && !Number.isFinite(x)) throw new Error('Nonfinite JCS number');
  if (typeof x === 'string' && /[\uD800-\uDFFF]/u.test(x)) throw new Error('Unpaired JCS surrogate');
  if (x === null || typeof x !== 'object') return JSON.stringify(x);
  if (Array.isArray(x)) return '[' + x.map(jcs).join(',') + ']';
  return '{' + Object.keys(x).sort().map(k => jcs(k) + ':' + jcs(x[k])).join(',') + '}';
}
for (const x of JSON.parse(fs.readFileSync(0, 'utf8'))) {
  process.stdout.write(Buffer.from(jcs(x), 'utf8').toString('base64') + '\n');
}
"""


def _load_s1_fixture_values():
    spec = importlib.util.spec_from_file_location(
        "_session_kernel_s1_fixture_values",
        Path(__file__).with_name("s1_fixture_values.py"),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


S1_FIXTURE_VALUES = _load_s1_fixture_values()
deterministic_content_secrets = S1_FIXTURE_VALUES.deterministic_content_secrets
fixture_key_provider_for_store = S1_FIXTURE_VALUES.fixture_key_provider_for_store
NOW = 1_001_000
USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
APPROVED_EFFECTS = []
SUMMARY = json.dumps({"original_user_messages": ["request"], "current_work_state": "Continue the task"})


class FixedDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return datetime.fromtimestamp(NOW / 1000, tz=tz or UTC)


class _FixtureClock:
    """Give every S1 connection the fixture's deterministic wall and monotonic time."""

    def __init__(self, fixtures: Fixtures):
        self.fixtures = fixtures
        self._monotonic_origin_ns = time.perf_counter_ns()

    def now_ms(self) -> int:
        return self.fixtures.clock

    def monotonic(self) -> float:
        # Heartbeats wait in real time, so their local clock must advance without changing deterministic DB time.
        return self.fixtures.clock / 1000 + (time.perf_counter_ns() - self._monotonic_origin_ns) / 1_000_000_000

    def monotonic_ns(self) -> int:
        return self.fixtures.clock * 1_000_000

    def sleep(self, seconds: float) -> None:
        self.fixtures.clock += int(seconds * 1000)


def independent_bytes(values: list[Any]) -> list[bytes]:
    result = subprocess.run(
        ["node", "-e", JCS_JS],
        input=json.dumps(values, ensure_ascii=True, allow_nan=False),
        text=True,
        capture_output=True,
        check=True,
    )
    return [base64.b64decode(line, validate=True) for line in result.stdout.splitlines()]


def expected_id(value: dict[str, Any]) -> str:
    kind, sid, tid, oid, number, p = (value[k] for k in ("kind", "session_id", "turn_id", "operation_id", "attempt", "payload"))
    if kind == "session_created":
        return f"session/{sid}/created"
    if kind in {"turn_started", "turn_ended"}:
        return f"turn/{tid}/{kind[5:]}"
    if kind == "turn_parked":
        return f"turn/{tid}/wait/{p['interaction_id']}"
    if kind == "input_applied":
        return f"input/{p['input']['input_id']}/applied"
    if kind.startswith("op_"):
        suffix = "result" if kind == "op_completed" else kind[3:]
        if kind == "op_parked":
            suffix += "/" + p["phase"]
        return f"op/{oid}/{number}/{suffix}"
    if kind == "boundary_recorded":
        return f"turn/{tid}/boundary/{p['stage']}/{p['boundary_id']}"
    if kind == "context_compacted":
        suffix = "" if p["summary_operation_id"] is None else "/" + p["summary_operation_id"]
        return f"compact/{p['source_digest']}/{p['mode']}{suffix}"
    assert kind == "usage_observed"
    return f"usage/{p['meter_id']}/{p['observation']}"


def facts(raw: bytes, *, record_id: str | None = None) -> dict[str, Any]:
    return {"bytes_base64": base64.b64encode(raw).decode(), "sha256": sha256(raw).hexdigest(), "record_id": record_id}


def order_child_wait_notifications(notices: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Place the parent tool's live arguments just before its durable start item."""
    # The drive thread and record observer publish independently, with no fixed
    # placement between the channels. This capture keeps both channel orders.
    deltas = [index for index, notice in enumerate(notices) if notice["method"] == "item/toolCall/delta"]
    parent, child = deltas
    parent_item_started = next(
        index
        for index, notice in enumerate(notices)
        if notice["method"] == "item/started" and notice["params"]["itemId"] == notices[parent]["params"]["itemId"]
    )
    assert parent_item_started < child, "parent tool start must precede the child's live arguments"
    ordered = notices.copy()
    ordered.pop(parent)
    ordered.insert(parent_item_started - (parent < parent_item_started), notices[parent])
    return ordered


class Cut(BaseException):
    pass


class Hooks(BaseRuntimeHook):
    def before_tool_call(self, event):
        event.context.shared_state["prepared"] = True
        return None


class AfterCycle:
    def after_cycle(self, snapshot):
        return None


class PendingApproval:
    def should_request(self, request):
        return True

    def decide(self, request):
        return None


class Provider:
    """Independent trusted provider truth with one stable accepted job."""

    def __init__(self, *, unknown=False, usage=None, yield_on_steer=False):
        self.yield_on_steer = yield_on_steer
        self.unknown = unknown
        self.handle = None
        self.result = None
        self.effects = 0
        self.usage = usage or {}

    def submit(self, plan, *, context):
        self.effects += 1
        self.result = ToolExecutionResult(tool_call_id=plan.payload["request"]["id"], content="provider done").to_dict()
        self.handle = {
            "kind": "provider",
            "provider": plan.payload["provider_binding"],
            "job_id": "job",
            "operation_id": plan.operation_id,
            "attempt": plan.attempt,
            "request_digest": plan.payload["request_digest"],
            "evidence": "trusted/job",
            "query_ref": "query/job",
            "cancel_ref": "cancel/job",
        }
        return Unknown("response lost") if self.unknown else Accepted(self.handle, yield_on_steer=self.yield_on_steer)

    def query(self, handle):
        assert handle == self.handle
        return Accepted(handle, yield_on_steer=self.yield_on_steer)

    def cancel(self, handle):
        return Unknown("stop unconfirmed")

    def authenticate(self, item, plan):
        if self.handle is None:
            return False
        if item.kind == "provider_evidence":
            expected = self.callback("provider_evidence", item.target_turn_id, item.input_id)
            return (
                item.payload == expected.payload
                and item.target_turn_id == expected.target_turn_id
                and item.generation == expected.generation
            )
        return (
            item.payload["result"] == self.result
            and item.payload["usage"] == self.usage
            and item.payload["evidence"] == ["trusted/job"]
        )

    def callback(self, kind, tid, input_id):
        h = self.handle
        assert h is not None
        p = {k: h[k] for k in ("operation_id", "attempt", "request_digest")}
        if kind == "provider_evidence":
            p["handle"] = h
            if self.yield_on_steer:
                p["yield_on_steer"] = True
        else:
            p.update(provider_binding=h["provider"], result=self.result, usage=self.usage, evidence=[h["evidence"]])
        return InboxItem(input_id, kind, p, tid, 0)


@function_tool
def echo(text: str) -> str:
    return text


@function_tool(needs_approval=True)
def approved() -> str:
    APPROVED_EFFECTS.append("approved")
    return "approved effect"


@function_tool
def wait_turn() -> ToolExecutionResult:
    return ToolExecutionResult(
        tool_call_id="", content="Choose", directive=ToolDirective.WAIT_USER, metadata={"question": "Choose"}
    )


class Fixtures:
    def __init__(self):
        self.clock = NOW
        self._clock = _FixtureClock(self)
        self._state_directory = TemporaryDirectory(prefix="vva-s1-fixture-state-")
        self._raw_store = SQLiteStore(
            str(Path(self._state_directory.name) / "sessions.sqlite3"),
            clock=self._clock,
        )
        self._raw_store.configure_input_admission(allow_unsigned=True)
        self.content_key_provider = fixture_key_provider_for_store(self._raw_store)
        self._deterministic_secrets = deterministic_content_secrets()
        self._deterministic_secrets.__enter__()
        self.runtimes: dict[str, Any] = {}

        def runtime_factory(store, agent, config, task, session_id):
            retained = self.runtimes.get(session_id)
            if (
                isinstance(retained, Runtime)
                and retained.agent is agent
                and retained.config is config
                and retained.frozen_task is task
            ):
                return retained
            return self.kernel.runtime(agent, config, task, session_id=session_id, store=store)

        self.kernel = SessionDriver(
            store=self._raw_store,
            content_key_provider=self.content_key_provider,
            runtime_factory=runtime_factory,
        )

        def close_fixture_store():
            self.content_key_provider.close()
            self._raw_store.connection.close()
            self._deterministic_secrets.__exit__(None, None, None)
            self._state_directory.cleanup()

        self.kernel._on_close(close_fixture_store)
        self.inbox: dict[tuple[str, str], InboxItem] = {}
        self.semantics = []
        self.recovery = []
        self.invalid = []

    @staticmethod
    def registry(names=()):
        registry = ToolRegistry()
        if names:
            builtins = build_default_registry()
            for name in names:
                if builtins.has_executor(name):
                    registry.register_executor(builtins.get_executor(name))
        return registry

    @classmethod
    def config(cls, config=None, steps=()):
        config = config or RunConfig()
        names = tuple(sorted({call.name for step in steps if isinstance(step, LLMResponse) for call in step.tool_calls}))
        return replace(config, tool_registry_factory=config.tool_registry_factory or partial(cls.registry, names))

    def push(self, sid, item):
        """Push through SQL admission and retain the exact published inbox item."""

        receipt = self.kernel.push(sid, item)
        stored = self.kernel.store.read_input(sid, item.input_id)
        if stored is None:
            raise AssertionError("published inbox input is missing")
        self.inbox[(sid, item.input_id)] = stored.item
        return receipt

    def push_provider_evidence(self, sid, item):
        """Publish provider recovery evidence through the trusted fixture ingress."""

        assert item.kind == "provider_evidence"
        with self.kernel.store.atomic() as tx:
            writer = SessionContentWriter.bind(tx, tenant_id=self.kernel.tenant_id, session_id=sid)
            actor, actor_ref = writer.service_principal("provider-recovery")
            publication = declare_input_content(writer, replace(item, actor=actor))
            tx.push(sid, publication.item)
            link_declared_input_content(writer, publication.item)
            writer.link_input_actor(publication.item.input_id, actor_ref)
        stored = self.kernel.store.read_input(sid, item.input_id)
        if stored is None:
            raise AssertionError("published provider evidence is missing")
        self.inbox[(sid, item.input_id)] = stored.item

    def admit(
        self,
        sid,
        steps,
        *,
        agent=None,
        config=None,
        attributes=None,
        memory=None,
        content="go",
        session_level=1,
        **kwargs,
    ):
        """Create one S1 session and bind its real SDK runtime and content reader."""

        agent = agent or Agent("fixture", "Be precise.", model="m", tools=[echo])
        provider = ScriptedModelProvider("scripted", "m", ScriptedLLM(steps), context_length=None, max_output_tokens=None)
        config = replace(self.config(config, steps), model_provider=provider, workspace="/fixture")
        if config.initial_messages and attributes is None:
            # Retain the imported-history fixtures' original creation policy.
            attributes = {"seed": {"unseen_input_protection": False}}
        bootstrap = None
        if session_level >= 2:
            self._raw_store._rows(
                "UPDATE sk_settings SET write_level=? WHERE singleton=1",
                (session_level,),
            )
            bootstrap = static_session_requirements(
                agent,
                config,
                level=session_level,
                handler_version=self.kernel.default_handler_version,
                extra_capabilities=self.kernel.capabilities,
            )
            self.kernel._configure_static_worker(
                level=bootstrap.level,
                capabilities=static_worker_supports(
                    agent,
                    config,
                    extra_capabilities=self.kernel.capabilities,
                ),
                requirements=bootstrap,
            )
        self.kernel.create(
            sid,
            "/fixture",
            attributes,
            strict_policy=config.strict_policy,
            policy_digest=config.policy_document.digest if config.policy_document is not None else None,
        )
        rt = self.kernel.runtime(agent, config, session_id=sid)
        if bootstrap is not None:
            rt._requirements_bound = bootstrap
        requirements = rt.requirements_bound()
        self.kernel._ensure_static_worker_support(level=requirements.level, capabilities=requirements.capabilities)
        rt.__dict__.update(kwargs)
        rt.clock = kwargs.get("clock", self._clock)
        if memory is not None:
            rt.memory_manager = memory
        self.runtimes[sid] = rt
        self.push(sid, InboxItem("initial", "user", {"content": content}))
        return rt

    def run(self, sid):
        """Drive one real turn without synthesizing terminal or usage records."""

        drive(self.kernel.store, sid, runtime=self.runtimes[sid], _one_turn=True)

    def prepare_store_semantics(self, *, stop_worker=True):
        """Quiesce scheduler wakes and make the direct-store fixture session due."""

        if stop_worker:
            self.quiesce_worker()
        else:
            self.suspend_worker_execution()
        store = self._raw_store
        with store.atomic():
            store._rows(
                "UPDATE sk_session SET next_drive_ms=%s WHERE tenant_id=%s AND session_id=%s",
                (self.clock, store.tenant_id, "tools"),
            )

    def quiesce_worker(self):
        """Stop the single-use fixture worker before another worker owns the store."""

        worker = self.kernel._worker
        worker.stop()
        if worker.started and not worker.join(5):
            raise AssertionError("store semantics fixture worker did not stop")

    def suspend_worker_execution(self):
        """Temporarily remove fixture worker callbacks while another worker owns the store."""

        worker = self.kernel._worker
        if hasattr(self, "_suspended_worker_support"):
            return
        self._suspended_worker_support = worker.support
        worker.support = replace(
            worker.support,
            drive=None,
            project=None,
            observe=None,
            projection_consumers=(),
        )
        if worker.running:
            # A coordinator pass can already hold the previous support without a live drive yet.
            previous = worker.coordinate_pass
            assert worker.wait_for_coordinate_pass(previous, timeout=5)
            worker.wait_idle(5)

    def resume_worker_execution(self):
        """Restore the fixture worker callbacks after the competing owner exits."""

        support = getattr(self, "_suspended_worker_support", None)
        if support is None:
            return
        self.kernel._worker.support = support
        del self._suspended_worker_support

    def state(self, sid):
        """Return the hydrated typed state from the SDK snapshot reader."""

        return self.kernel._read_state(sid)[0]

    def result(self, sid):
        """Project a typed result from one hydrated ledger snapshot."""

        snapshot = self.kernel._read_state(sid)
        state = snapshot[0]
        return project_result(
            self.kernel.store,
            sid,
            next(reversed(state.turns)),
            runtime=self.runtimes[sid],
            snapshot=snapshot,
        )

    def drain_children(self, sid, rt):
        drive(self.kernel.store, sid, runtime=rt, _one_turn=True)
        for stored in self.kernel.store.read_state(sid)[1]:
            r = stored.record
            if r.kind == "op_parked" and r.payload["handle"]["kind"] == "child":
                for handle in child_handles(r.payload["handle"]):
                    child = handle["session_id"]
                    child_rt = rt.child_runtime(self.kernel.store, child)
                    self.runtimes[child] = child_rt
                    self.drain_children(child, child_rt)
                    with self.kernel.store.atomic() as tx:
                        child_delivery(self.kernel.store, tx, child)
        drive(self.kernel.store, sid, runtime=rt, _one_turn=True)

    def model_selection(self):
        from vv_agent.events import ModelCallCompletedEvent, ModelCallFailedEvent

        sid = "model_selection"
        selection = {
            "model": "B",
            "model_settings": {"reasoning": {"effort": "high"}, "max_tokens": 1024},
            "route": {"backend_type": "anthropic"},
        }
        selected = InboxItem("select-B", "model_selection", {"selection": selection})
        calls = []

        def lost(request):
            calls.append(request.model)
            self.push(sid, selected)
            raise TimeoutError("lost A result")

        def retry(request):
            calls.append(request.model)
            return LLMResponse("", [ToolCall("echo", "echo", {"text": "ok"})], raw={"usage": USAGE})

        def done(request):
            calls.append(request.model)
            return LLMResponse("B done", raw={"usage": USAGE})

        rt = self.admit(sid, [lost, retry], session_level=2)
        other = ScriptedLLM([done])

        def resolve(request):
            if request["model"] == "m" and request.get("route", {}) == {}:
                return rt.llm, rt.resolved
            if request["model"] != "B" or request["route"] != selection["route"]:
                raise ValueError("route rejected")
            return other, replace(
                rt.resolved,
                backend="anthropic",
                requested_model="B",
                selected_model="B",
                model_id="B",
                context_length=128000,
                max_output_tokens=4096,
            )

        rt.model_resolver = resolve
        selection_requirements = rt.model_selection_requirements(selection)
        self.kernel._ensure_static_worker_support(
            level=selection_requirements.level,
            capabilities=selection_requirements.capabilities,
        )
        previous_model_resolver = self.kernel.model_resolver
        self.kernel.model_resolver = resolve

        class StopAfterUnknown(BaseException):
            pass

        def stop_after_unknown(point, record):
            if point == "after_commit" and record is not None and record.kind == "op_unknown":
                raise StopAfterUnknown

        rt.hook = stop_after_unknown
        self.kernel._register_runtime(sid, rt)
        try:
            self.run(sid)
        except StopAfterUnknown:
            rt.hook = lambda _point, _record: None
            self.run(sid)
        else:
            rt.hook = lambda _point, _record: None
        assert calls == ["m", "m", "B"], calls
        snapshot = self.kernel._read_state(sid)
        state, source_records, _ = snapshot
        hydration = hydration_for_session_store(self.kernel.store, sid)
        records = [(row.record, hydrate_record_payload(row, hydration)) for row in source_records]
        plans = [
            (record, payload) for record, payload in records if record.kind == "op_planned" and payload["purpose"] == "primary"
        ]
        assert plans[0][1]["request"] == plans[1][1]["request"]
        assert plans[2][1]["request"]["route"] == selection["route"]
        model_events = [
            event
            for event in project_records(source_records, hydration=hydration)
            if isinstance(event, (ModelCallCompletedEvent, ModelCallFailedEvent))
        ]
        assert [(event.model, event.backend) for event in model_events] == [
            ("m", rt.resolved.backend),
            ("m", rt.resolved.backend),
            ("B", "anthropic"),
        ]
        model_calls = project_result(
            self.kernel.store,
            sid,
            next(reversed(state.turns)),
            runtime=rt,
            snapshot=snapshot,
        ).token_usage.model_calls
        selection_record = next(
            record
            for record in source_records
            if record.record.kind == "input_applied" and record.record.payload["input"]["input_id"] == "select-B"
        )
        assert self.push(sid, selected).replayed
        stored_selected = self.inbox[(sid, selected.input_id)]
        try:
            self.kernel.push(sid, replace(stored_selected, payload={"selection": None}))
        except Conflict:
            pass
        else:
            raise AssertionError("conflicting model selection accepted")
        self.invalid.append(
            {
                "rejection_class": "model_selection_input_id_conflict",
                "session_id": sid,
                "layer": "input_conflict",
                "reason": "input_id bytes conflict",
                "audit_record_id": "input/select-B/applied",
                **facts(replace(stored_selected, payload={"selection": None}).encode()),
            }
        )
        self.semantics.append(
            {
                "case": "model_selection_mid_session_retry",
                "session_id": sid,
                "models": calls,
                "plan_ids": [record.record_id for record, _ in plans],
                "plans": [record.to_dict() for record, _ in plans],
                "selection_record": selection_record.record.to_dict(),
                "calls": [call.to_dict() for call in model_calls],
                "retry_request_unchanged": True,
                "route": selection["route"],
                "billable_models": [call.model for call in model_calls],
            }
        )
        self.kernel.model_resolver = previous_model_resolver

    def endpoint_routing(self):
        from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient

        sid = "endpoint-routing"
        routes = {"m": ["B"], "selected": ["A", "B"]}
        selection = {"model": "selected", "route": {}}
        calls, preferences, dispatched_metadata = [], [], []

        class HostOrder(VvLlmClient):
            def ordered_targets(self, preferred_endpoint_id=None):
                preferences.append(preferred_endpoint_id)
                return list(self.endpoint_targets)

        def client(model):
            return HostOrder([EndpointTarget(e, "unused", "https://example.invalid") for e in routes[model]])

        rt = self.admit(sid, [], session_level=2)
        rt.llm = client("m")
        rt.model_resolver = lambda request: (client(request["model"]), replace(rt.resolved, model_id=request["model"]))
        selection_requirements = rt.model_selection_requirements(selection)
        self.kernel._ensure_static_worker_support(
            level=selection_requirements.level,
            capabilities=selection_requirements.capabilities,
        )
        previous_model_resolver = self.kernel.model_resolver
        self.kernel.model_resolver = rt.model_resolver

        def remove(point, record):
            if (
                point == "after_commit"
                and record.kind == "op_planned"
                and record.payload["op_kind"] == "model"
                and record.payload["purpose"] == "primary"
                and record.turn_id == f"{sid}/turn/followup"
                and routes["selected"] == ["A", "B"]
            ):
                routes["selected"] = ["C", "B"]

        rt.hook = remove
        self.kernel._register_runtime(sid, rt)

        def complete(current, request):
            endpoint_id = current.endpoint_targets[0].endpoint_id
            calls.append(endpoint_id)
            dispatched_metadata.append(deepcopy(request.metadata))
            return LLMResponse("done" if request.model == "selected" else "first", raw={"usage": USAGE})

        with patch.object(VvLlmClient, "complete", complete):
            self.run(sid)
            self.push(sid, InboxItem("select", "model_selection", {"selection": selection}))
            self.push(sid, InboxItem("followup", "user", {"content": "continue"}))
            self.run(sid)
        _, source_records, _ = self.kernel._read_state(sid)
        hydration = hydration_for_session_store(self.kernel.store, sid)
        records = [(row.record, hydrate_record_payload(row, hydration)) for row in source_records]
        plans = [payload for record, payload in records if record.kind == "op_planned" and payload["op_kind"] == "model"]
        selected_plans = [payload for payload in plans if payload["request"]["model"] == "selected"]
        missing_record, missing = next(
            (record, payload)
            for record, payload in records
            if record.kind == "op_completed" and payload["result"].get("error_code") == "endpoint_unavailable"
        )
        terminal = next(
            payload for record, payload in records if record.kind == "turn_ended" and record.turn_id == f"{sid}/turn/followup"
        )
        assert calls == ["B", "C"] and preferences == [None, "B", "B"], (calls, preferences)
        assert [metadata["vv_session"]["endpoint_id"] for metadata in dispatched_metadata] == calls
        assert selected_plans[0]["request"]["metadata"]["vv_session"]["endpoint_order"] == ["A", "B"]
        assert not missing["execution_started"] and missing["usage"] == {} and missing["evidence"] == []
        assert not any(
            record.kind == "op_unknown"
            and record.operation_id == missing_record.operation_id
            and record.attempt == missing_record.attempt
            for record, _ in records
        )
        assert terminal["status"] == "completed" and terminal["result"] == "done"
        self.semantics.append(
            {
                "case": "endpoint_routing",
                "session_id": sid,
                "calls": calls,
                "preferences": preferences,
                "dispatched_metadata": dispatched_metadata,
                "missing": missing_record.to_dict(),
            }
        )
        self.kernel.model_resolver = previous_model_resolver

    def children(self):
        self._raw_store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        self.admit(
            "children",
            [
                LLMResponse(
                    "",
                    [
                        ToolCall(
                            "children",
                            "create_sub_task",
                            {"agent_id": "worker", "tasks": [{"task_description": "first"}, {"task_description": "second"}]},
                        )
                    ],
                ),
                LLMResponse("first done"),
                LLMResponse("second done"),
                LLMResponse("parent done"),
            ],
            agent=Agent("parent", "Be precise.", sub_agents={"worker": SubAgentConfig(model="m", description="Work.")}),
        )
        self.drain_children("children", self.runtimes["children"])
        assert self.result("children").final_output == "parent done"

    def controls(self):
        self.admit("controls", [LLMResponse("first"), LLMResponse("followed")])
        rt = self.runtimes["controls"]

        def queue(point, record):
            if point == "after_commit" and record.kind == "op_planned":
                rt.hook = lambda *_: None
                self.push("controls", InboxItem("steer", "steer", {"content": "steer"}, "controls/turn/initial", 0))
                self.push("controls", InboxItem("follow", "follow_up", {"content": "follow"}))

        rt.hook = queue
        self.run("controls")
        self.run("controls")
        self.kernel.control("controls", "archive", "archive", runtime=rt)
        self.kernel.control("seed", "close", "close", runtime=self.runtimes["seed"])

    def approval_answer_optionals(self):
        sid = "approval_optional"
        self.admit(
            sid,
            [LLMResponse("", [ToolCall("approval-call", "approved", {})]), LLMResponse("done")],
            agent=Agent("fixture", "Be precise.", tools=[approved]),
            config=RunConfig(hooks=[Hooks()], approval_provider=PendingApproval(), approval_timeout_seconds=1),
        )
        self.run(sid)
        wait = self.kernel.waits(sid, self.runtimes[sid])[0][2]
        state, _, _ = self.kernel.store.read_state(sid)
        # Exercise nullable policy audit keys through the legal inbox wire.
        self.push(
            sid,
            InboxItem(
                "answer",
                "approval_answer",
                {
                    "operation_id": wait["operation_id"],
                    "attempt": wait["attempt"],
                    "request_id": wait["request_id"],
                    "request_digest": wait["request_digest"],
                    "scope": wait["scope"],
                    "decision": "allow_session",
                    "policy_digest": None,
                    "rule_id": None,
                    "expires_ms": None,
                },
                wait["turn_id"],
                state.turns[wait["turn_id"]].start._payload["generation"],
            ),
        )
        self.run(sid)
        assert self.state(sid).applied_inputs["answer"].payload["disposition"] == "applied"
        assert self.state(sid).active_turn_id is None

        # Retain the Contract 45 level-six vote vector in the producer inventory.
        # It is a wire-only vector here because this fixture session exercises the
        # legacy level-one answer path above.
        answer = self.inbox[(sid, "answer")]
        self.inbox[(sid, "vote-level6")] = InboxItem(
            input_id="vote-level6",
            kind="approval_vote",
            payload={
                "attempt": wait["attempt"],
                "decision": "allow_session",
                "expires_ms": 100,
                "operation_id": wait["operation_id"],
                "policy_digest": "b" * 64,
                "request_digest": wait["request_digest"],
                "request_id": wait["request_id"],
                "rule_id": "r2",
                "scope": {
                    "arguments_digest": "c" * 64,
                    "attempt": wait["attempt"],
                    "expires_ms": 100,
                    "operation_id": wait["operation_id"],
                    "policy_digest": "b" * 64,
                    "request_digest": wait["request_digest"],
                    "rule_id": "r2",
                    "session_id": sid,
                    "tool": "approved",
                    "turn_id": wait["turn_id"],
                },
                "quorum": 2,
                "approved_ms": 50,
            },
            target_turn_id=wait["turn_id"],
            generation=answer.generation,
            actor=answer.actor,
            feature_level=6,
        )

    def produce(self):
        self.yieldable_wait()
        self.yieldable_provider_recovery()
        self.endpoint_routing()
        self.model_selection()
        self.provider_usage()
        opaque = {"😀": 1e-7, "\ue000": -0.0, "null": None, "bool": True, "integer": 1, "float": 1.5}
        self.admit(
            "seed",
            [LLMResponse("done", raw={"usage": USAGE})],
            attributes={"seed": {"messages": [Message("user", "history").to_dict()], "shared_state": opaque}, "opaque": opaque},
        )
        self.run("seed")
        assert self.result("seed").raw_result.shared_state == opaque
        assert [m.content for m in self.result("seed").raw_result.messages if m.role == "user"] == ["history", "go"]
        self.semantics.append({"case": "creation_seed", "session_id": "seed", "expected_shared_state": opaque})

        self.admit(
            "tools",
            [LLMResponse("", [ToolCall("echo", "echo", {"text": "ok"})]), LLMResponse("done")],
            config=RunConfig(
                hooks=[Hooks()], after_cycle_hooks=[AfterCycle()], budget_limits=RunBudgetLimits(max_total_tokens=100)
            ),
        )
        self.run("tools")

        @input_guardrail
        def block(context, text):
            return GuardrailResult.block("blocked")

        self.admit("blocked", [], agent=Agent("blocked", "Be precise.", input_guardrails=[block]))
        self.run("blocked")
        self.admit(
            "multimodal",
            [LLMResponse("done")],
            content={"text": "go", "messages": [Message("user", "multimodal input").to_dict()]},
        )
        self.run("multimodal")
        self.admit("bindings", [LLMResponse("done")], host_bindings={"host": object()})
        self.run("bindings")
        target = Agent("target", "Finish.", model="m")
        self.admit(
            "handoff",
            [LLMResponse("", [ToolCall("transfer", "transfer_to_target", {})]), LLMResponse("transferred")],
            agent=Agent("source", "Delegate.", model="m", handoffs=[handoff(agent=target)]),
        )
        self.drain_children("handoff", self.runtimes["handoff"])
        self.admit(
            "budget",
            [LLMResponse("", [ToolCall("never", "echo", {"text": "never"})], raw={"usage": USAGE})],
            config=RunConfig(budget_limits=RunBudgetLimits(max_total_tokens=1)),
        )
        self.run("budget")
        assert self.result("budget").raw_result.budget_exhaustion is not None

        for name, tool_name in (("user_wait", "ask_user"), ("turn_wait", "wait_turn")):
            calls = [ToolCall("ask", tool_name, {"question": "Choose"} if tool_name == "ask_user" else {})]
            self.admit(
                name, [LLMResponse("", calls), LLMResponse("answered")], agent=Agent("fixture", "Be precise.", tools=[wait_turn])
            )
            self.run(name)
            wait = self.kernel.waits(name, self.runtimes[name])[0][2]
            self.kernel.answer(
                name,
                self.runtimes[name],
                AppServerUserInteraction.from_dict(wait["interaction"]).target,
                InteractionAnswer("text", text="blue"),
                "reply",
            )
            self.run(name)
            assert self.result(name).final_output == "answered"
            self.semantics.append({"case": name, "interaction_id": wait["interaction_id"], "same_turn": True})

        for sid, decision in (("approval", "allow_session"), ("deadline", "timeout")):
            self.admit(
                sid,
                [LLMResponse("", [ToolCall("approved", "approved", {})]), LLMResponse("done")],
                agent=Agent("fixture", "Be precise.", tools=[approved]),
                config=RunConfig(hooks=[Hooks()], approval_provider=PendingApproval(), approval_timeout_seconds=1),
            )
            self.run(sid)
            wait = self.kernel.waits(sid, self.runtimes[sid])[0][2]
            if decision == "timeout":
                self.clock += 1001
            else:
                self.kernel.approve(sid, self.runtimes[sid], wait["request_id"], decision, "answer")
            self.run(sid)
            assert self.state(sid).active_turn_id is None
        for sid, unknown in (("accepted", False), ("unknown", True)):
            provider = Provider(unknown=unknown)
            self.admit(
                sid,
                [LLMResponse("", [ToolCall("effect", "echo", {"text": "effect"})]), LLMResponse("done")],
                providers={"echo": provider},
            )
            self.run(sid)
            tid = f"{sid}/turn/initial"
            self.push_provider_evidence(sid, provider.callback("provider_evidence", tid, "evidence"))
            self.push(sid, provider.callback("provider_result", tid, "result"))
            self.run(sid)
            assert provider.effects == 1
            self.semantics.append({"case": sid, "effects": 1, "terminal": self.state(sid).active_turn_id is None})

        self.children()

        history = [Message("user", "request"), Message("assistant", "old " * 1200)]
        for sid, summary in (("summary", SUMMARY), ("rejected_summary", "bad")):
            self.admit(
                sid,
                [LLMResponse(summary), LLMResponse("done")],
                config=RunConfig(initial_messages=history),
                memory=MemoryManager(compact_threshold=1000, keep_recent_messages=1),
            )
            self.run(sid)
        backend = MemoryWorkspaceBackend()
        tool_history = [
            Message("user", "request"),
            Message(
                "assistant",
                "",
                tool_calls=[
                    {"id": "old", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"old.txt"}'}}
                ],
            ),
            Message("tool", "old " * 600, tool_call_id="old"),
            Message("assistant", "recent reply"),
        ]
        manager = MemoryManager(
            compact_threshold=500, keep_recent_messages=1, microcompaction_policy=MicrocompactionPolicy(keep_recent_cycles=1)
        )
        self.admit(
            "micro",
            [LLMResponse("done")],
            config=RunConfig(
                initial_messages=tool_history,
                workspace_backend=backend,
                tool_registry_factory=partial(self.registry, ("read_file",)),
            ),
            memory=manager,
        )
        self.run("micro")
        self.compaction_cases(history, backend)

        self.admit(
            "memory",
            [LLMResponse('[{"category":"user_intent","content":"retain goal","importance":8}]'), LLMResponse("done")],
            config=RunConfig(
                initial_messages=history,
                session_memory_enabled=True,
                workspace_backend=backend,
                metadata={
                    "session_id": "memory",
                    "session_memory_min_tokens": 1,
                    "session_memory_min_text_messages": 1,
                    "session_memory_storage_dir": "",
                },
            ),
        )
        # No host file projection: the memory callback still logs a real structured receipt.
        self.runtimes["memory"].config = replace(self.runtimes["memory"].config, workspace=None)
        self.run("memory")

        agent = Agent(
            "fixture",
            "Be precise.",
            output_type=list,
            output_validation_enabled=True,
            output_validator=lambda *_: OutputValidationResult.accept(),
            output_repair=lambda _: LLMResponse("[1,2]", raw={"usage": USAGE}),
        )
        self.admit("repair", [LLMResponse("bad", raw={"usage": USAGE})], agent=agent)
        self.run("repair")
        assert self.result("repair").token_usage.model_calls[-1].operation.value == "output_repair"

        # Direct-drive recovery cuts must not compete with a worker that was
        # started by a control operation for the same store.
        self.recovery_cuts()

        self.controls()
        self.suspend_worker_execution()
        from types import SimpleNamespace

        from vv_agent.llm.vv_llm_client import EndpointTarget, VvLlmClient

        rt = self.admit("endpoint", [])
        rt.llm = VvLlmClient(
            [EndpointTarget("endpoint", "unused", "https://example.invalid")], backend="openai", randomize_endpoints=False
        )
        rt.model_resolver = lambda request: (rt.llm, rt.resolved)
        complete = rt.complete
        dispatched_metadata = []

        def dispatched(request, attempt, stream_callback=None, *, planned_request=None, prepared_client=None):
            dispatched_metadata.append(deepcopy(request.metadata))
            return complete(request, attempt, stream_callback, planned_request=planned_request, prepared_client=prepared_client)

        rt.complete = dispatched
        with (
            patch("vv_agent.llm.vv_llm_client.create_chat_client", return_value=SimpleNamespace()),
            patch.object(VvLlmClient, "_non_stream_completion", return_value=LLMResponse("done", raw={"usage": USAGE})),
            patch.object(VvLlmClient, "_should_use_stream", return_value=False),
        ):
            self.run("endpoint")
        assert len(dispatched_metadata) == 1 and self.result("endpoint").final_output == "done"
        self.semantics.append({"case": "dispatch_request", "metadata": dispatched_metadata[0]})
        self.admission_negatives()

    def compaction_cases(self, history, backend):
        @function_tool
        def more() -> ToolOutputText:
            return ToolOutputText("new " * 1200)

        rt = self.admit(
            "second_summary",
            [LLMResponse(SUMMARY), LLMResponse("", [ToolCall("new", "more", {})]), LLMResponse(SUMMARY), LLMResponse("done")],
            agent=Agent("fixture", "Be precise.", tools=[more]),
            config=RunConfig(initial_messages=history),
            memory=MemoryManager(
                compact_threshold=1000,
                keep_recent_messages=1,
                microcompaction_policy=MicrocompactionPolicy(min_result_chars=999999),
            ),
        )

        def steer(point, record):
            if point == "after_commit" and record.kind == "op_completed" and "/tool/" in (record.operation_id or ""):
                self.push("second_summary", InboxItem("continue", "steer", {"content": "continue"}, record.turn_id))

        rt.hook = steer
        self.run("second_summary")
        assert len(self.state("second_summary").compactions) == 2

        def too_long(_):
            raise RuntimeError("maximum context length exceeded")

        self.admit(
            "emergency",
            [too_long, LLMResponse("bad"), too_long, LLMResponse(SUMMARY), LLMResponse("done")],
            config=RunConfig(initial_messages=history),
            memory=MemoryManager(compact_threshold=1_000_000, keep_recent_messages=1),
        )
        self.run("emergency")
        assert self.state("emergency").compactions[-1].payload["mode"] == "emergency"
        for sid, summary in (("summary_receipt", SUMMARY), ("rejected_receipt", "bad")):
            rt = self.admit(
                sid,
                [LLMResponse(summary), LLMResponse("done")],
                config=RunConfig(initial_messages=history),
                memory=MemoryManager(compact_threshold=1000, keep_recent_messages=1),
            )

            def cut(point, record):
                if point == "after_commit" and record.kind == "op_completed":
                    raise Cut

            rt.hook = cut
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError("missing summary receipt cut")
            receipt = next(
                r.record.record_id for r in reversed(self.kernel.store.read_state(sid)[1]) if r.record.kind == "op_completed"
            )
            rt.hook = lambda *_: None
            self.clock += 10_000
            self.run(sid)
            plans = [op for op in self.state(sid).operations.values() if op.attempts[1].plan.payload["purpose"] == "compaction"]
            assert len(plans) == 1 and not rt.llm.steps
            self.recovery.append(
                {
                    "case": sid,
                    "session_id": sid,
                    "receipt_id": receipt,
                    "summary_dispatches": 1,
                    "lost_wall_ms": 10_000,
                    "expected_terminal": True,
                }
            )
        # Verify every retained micro artifact through the actual workspace backend.
        for compact in self.state("micro").compactions:
            for message in compact.payload["replacement"]:
                if ref := message.get("artifact_ref"):
                    raw = backend.read_bytes(ref["path"])
                    assert sha256(raw).hexdigest() == ref["sha256"]
                    self.semantics.append({"case": "micro_artifact", "path": ref["path"], "artifact": facts(raw)})

    def admission_negatives(self):
        def reject(sid, item, label):
            state = self.state(sid)
            selected = {oid: op.selected_attempt for oid, op in state.operations.items()}
            self.push(sid, item)
            self.run(sid)
            after = self.state(sid)
            audit = after.applied_inputs[item.input_id]
            assert audit.payload["disposition"] == "rejected", (label, audit.payload)
            assert {oid: op.selected_attempt for oid, op in after.operations.items()} == selected
            published = self.inbox[(sid, item.input_id)]
            self.invalid.append(
                {
                    "rejection_class": label,
                    "layer": "admission",
                    "session_id": sid,
                    "audit_record_id": audit.record_id,
                    "reason": audit.payload["reason"],
                    **facts(published.encode()),
                }
            )

        original = self.inbox[("accepted", "result")]
        reject(
            "accepted",
            replace(original, input_id="forged-provider", payload=original.payload | {"evidence": ["forged"]}),
            "provider_authentication",
        )
        reject(
            "accepted",
            replace(original, input_id="binding-drift", payload=original.payload | {"provider_binding": "other"}),
            "provider_binding_drift",
        )
        reject("accepted", replace(original, input_id="stale-generation", generation=99), "stale_generation")
        child = next(
            InboxItem(**r.payload["input"])
            for r in self.state("children").applied_inputs.values()
            if r.payload["input"]["kind"] == "child_result"
        )
        reject(
            "children",
            replace(child, input_id="forged-child", payload=child.payload | {"terminal_digest": "0" * 64}, actor=None),
            "child_authentication",
        )
        self.admit(
            "authorization",
            [LLMResponse("", [ToolCall("approved", "approved", {})])],
            agent=Agent("fixture", "Be precise.", tools=[approved]),
            config=RunConfig(approval_provider=PendingApproval(), approval_timeout_seconds=60),
        )
        self.run("authorization")
        wait = self.kernel.waits("authorization", self.runtimes["authorization"])[0][2]
        answer = InboxItem(
            "wrong-scope",
            "approval_answer",
            {
                "operation_id": wait["operation_id"],
                "attempt": wait["attempt"],
                "request_id": wait["request_id"],
                "request_digest": wait["request_digest"],
                "scope": ["forged"],
                "decision": "approve",
            },
            "authorization/turn/initial",
            0,
        )
        reject("authorization", answer, "authorization")

    def recovery_cuts(self):
        assert not self.kernel._worker.running, "recovery cuts require a quiescent direct-drive worker"
        for policy in UnavailableMetricPolicy:
            sid = "lost_wall_" + policy.value
            rt = self.admit(
                sid,
                [LLMResponse("done", raw={"usage": USAGE})],
                config=RunConfig(budget_limits=RunBudgetLimits(max_wall_time_ms=100000, unavailable_metric_policy=policy)),
            )

            def cut(point, record):
                if point == "after_commit" and record.kind == "op_started":
                    raise Cut

            rt.hook = cut
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError("missing wall interval cut")
            prefix = [r.record.record_id for r in self.kernel.store.read_state(sid)[1]]
            rt.hook = lambda *_: None
            self.clock += 10_000
            self.run(sid)
            result = self.result(sid)
            assert result.budget_usage.unavailable_dimensions
            unknown = next(op.attempts[1].unknown for op in self.state(sid).operations.values() if op.attempts[1].unknown)
            assert unknown.payload["observation"]["active_interval_missing"]
            assert result.status.value == ("failed" if policy == UnavailableMetricPolicy.STOP else "completed")
            self.recovery.append(
                {
                    "case": sid,
                    "session_id": sid,
                    "prefix_ids": prefix,
                    "lost_wall_ms": 10000,
                    "expected_terminal": True,
                    "budget_usage": result.budget_usage.to_dict(),
                    "status": result.status.value,
                }
            )
        for kind in ("op_planned", "op_prepared", "op_started", "op_completed", "boundary_recorded"):
            sid = "cut_" + kind
            rt = self.admit(
                sid,
                [
                    LLMResponse("", [ToolCall("a", "echo", {"text": "a"}), ToolCall("b", "echo", {"text": "b"})]),
                    LLMResponse("done"),
                ],
                config=RunConfig(hooks=[Hooks()]),
            )

            def cut(point, record, kind=kind):
                if point == "after_commit" and record.kind == kind:
                    raise Cut

            rt.hook = cut
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError(f"missing cut: {kind}")
            prefix = [r.record.record_id for r in self.kernel.store.read_state(sid)[1]]
            rt.hook = lambda *_: None
            self.run(sid)
            assert self.state(sid).active_turn_id is None
            self.recovery.append(
                {
                    "case": kind,
                    "session_id": sid,
                    "cut_after": prefix[-1],
                    "prefix_ids": prefix,
                    "expected_terminal": True,
                    "remaining_model_steps": len(rt.llm.steps),
                }
            )
        for kind in ("accepted", "parked"):
            sid = "cut_" + kind
            provider = Provider()
            rt = self.admit(
                sid,
                [LLMResponse("", [ToolCall("effect", "echo", {"text": "effect"})]), LLMResponse("done")],
                providers={"echo": provider},
            )

            def cut(point, record, kind=kind):
                if point == ("before_commit" if kind == "accepted" else "after_commit") and record.kind == "op_parked":
                    raise Cut

            rt.hook = cut
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError("missing provider cut")
            prefix = [r.record.record_id for r in self.kernel.store.read_state(sid)[1]]
            rt.hook = lambda *_: None
            self.push_provider_evidence(sid, provider.callback("provider_evidence", f"{sid}/turn/initial", "evidence"))
            self.push(sid, provider.callback("provider_result", f"{sid}/turn/initial", "result"))
            self.run(sid)
            assert provider.effects == 1 and self.state(sid).active_turn_id is None
            self.recovery.append({"case": kind, "session_id": sid, "prefix_ids": prefix, "effects": 1, "expected_terminal": True})
        sid = "cut_tool_a"
        effects = []

        @function_tool
        def counted(text: str) -> str:
            effects.append(text)
            return text

        rt = self.admit(
            sid,
            [
                LLMResponse("", [ToolCall("a", "counted", {"text": "a"}), ToolCall("b", "counted", {"text": "b"})]),
                LLMResponse("done"),
            ],
            agent=Agent("fixture", "Be precise.", tools=[counted]),
        )

        def cut(point, record):
            if point == "after_commit" and record.kind == "op_completed" and (record.operation_id or "").endswith("/tool/0"):
                raise Cut

        rt.hook = cut
        try:
            self.run(sid)
        except Cut:
            pass
        else:
            raise AssertionError("missing tool A cut")
        assert effects == ["a"]
        prefix = [r.record.record_id for r in self.kernel.store.read_state(sid)[1]]
        rt.hook = lambda *_: None
        self.run(sid)
        assert effects == ["a", "b"]
        self.recovery.append(
            {
                "case": "tool_a_done_b_pending",
                "session_id": sid,
                "prefix_ids": prefix,
                "effects": effects,
                "expected_terminal": True,
            }
        )
        for point in ("before_commit", "after_commit"):
            sid = "boundary_" + point

            class Callback:
                calls = 0

                def after_cycle(self, snapshot):
                    self.calls += 1
                    return None

            callback = Callback()
            rt = self.admit(
                sid,
                [LLMResponse("", [ToolCall("echo", "echo", {"text": "ok"})]), LLMResponse("done")],
                config=RunConfig(after_cycle_hooks=[callback]),
            )

            def cut(actual, record, point=point):
                if actual == point and record.kind == "boundary_recorded" and record.payload["stage"] == "after_cycle":
                    raise Cut

            rt.hook = cut
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError("missing callback cut")
            prefix = [r.record.record_id for r in self.kernel.store.read_state(sid)[1]]
            rt.hook = lambda *_: None
            self.run(sid)
            assert callback.calls == (3 if point == "before_commit" else 2), (point, callback.calls)
            self.recovery.append(
                {
                    "case": sid,
                    "session_id": sid,
                    "prefix_ids": prefix,
                    "callback_calls": callback.calls,
                    "expected_terminal": True,
                }
            )

    def store_semantics(self):
        store = self.kernel.store
        self.prepare_store_semantics(stop_worker=False)
        original = InboxItem("replay", "follow_up", {"content": "same"})
        first = self.push("tools", original)
        head = store.read("tools").head_seq
        repeated = self.push("tools", original)
        assert repeated.replayed and repeated.input_seq == first.input_seq
        try:
            self.kernel.push("tools", replace(original, payload={"content": "different"}))
        except Conflict:
            pass
        else:
            raise AssertionError("input conflict accepted")
        assert store.read("tools").head_seq == head
        lease = store.acquire("tools", owner="owner", ttl_ms=100)
        assert lease is not None
        self.clock += 101
        replacement = store.acquire("tools", owner="replacement", ttl_ms=100)
        assert replacement is not None
        try:
            with store.atomic() as tx:
                tx.append("tools", lease=lease, expected_seq=head, commit_id="stale", records=())
        except LeaseLost:
            pass
        else:
            raise AssertionError("stale lease accepted")
        store.release(replacement)
        bridge = SessionRunEventStore(store, "tools")
        delivered = []
        try:
            with store.atomic() as tx:
                result = bridge.batch(tx)
                assert result is not None
                batch, events = result
                delivered.extend(e.event_id for e in events)
                tx.ack(batch)
                raise Cut
        except Cut:
            pass
        redelivered = []
        bridge.consume(lambda event: redelivered.append(event.event_id))
        assert delivered == redelivered
        with store.atomic() as tx:
            batch = tx.consumer_batch("seed", "traces", limit=1)
            assert batch is not None
            # A one-record page still returns the complete transaction.
            ids = [r.record.record_id for r in batch.records]
            assert all(r.commit_id == batch.records[0].commit_id for r in batch.records)
            tx.ack(batch)
        from vv_agent.session.tracing import deliver_spans

        class LostTrace:
            def on_span_start(self, span):
                raise RuntimeError("sink lost")

            def on_span_end(self, span):
                raise RuntimeError("sink lost")

        deliver_spans(store, "seed", [LostTrace()])
        assert deliver_spans(store, "seed", [LostTrace()]) == 0
        self.admit("prefix", [LLMResponse("first"), LLMResponse("second")])
        self.run("prefix")
        self.push("prefix", InboxItem("next", "follow_up", {"content": "next"}))
        self.run("prefix")
        first = self.result("prefix")
        state = self.state("prefix")
        first_tid = next(iter(state.turns))
        isolated = project_result(store, "prefix", first_tid)
        assert isolated.final_output == "first" and first.final_output == "second"
        self.semantics.append(
            {
                "case": "whole_commit_ack_first_trace_terminal_prefix",
                "commit_record_ids": ids,
                "trace_redelivery": 0,
                "first_output": isolated.final_output,
                "latest_output": first.final_output,
            }
        )
        self.semantics.append(
            {
                "case": "replay_conflict_fence_ack_rollback",
                "head": head,
                "new_log_writes": 0,
                "same_input_receipt": True,
                "stale_writer_rejected": True,
                "redelivered_ids": redelivered,
            }
        )
        self.resume_worker_execution()

    def app_server(self):
        self.suspend_worker_execution()
        transport = ChannelTransport(connection_id="owner")
        provider = ScriptedModelProvider.new("scripted", "m", [LLMResponse("app done", raw={"usage": USAGE})])
        agent = Agent("app", "Be precise.", model="m")
        config = RunConfig(model_provider=provider, workspace="/fixture", tool_registry_factory=ToolRegistry)
        server = AppServer(
            transport=transport,
            store=self.kernel.store,
            content_key_provider=self.content_key_provider,
            host=DefaultAppServerHost(agent=agent, run_config=config),
        )
        self._raw_store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")
        bootstrap = static_session_requirements(
            agent,
            config,
            level=2,
            handler_version=server.kernel.default_handler_version,
            extra_capabilities=server.kernel.capabilities,
        )
        supports = static_worker_supports(
            agent,
            config,
            extra_capabilities=server.kernel.capabilities,
        )
        server.kernel._ensure_static_worker_support(level=bootstrap.level, capabilities=supports)
        self.kernel._ensure_static_worker_support(level=bootstrap.level, capabilities=supports)
        transcript = []
        notices = []

        def request(identity, method, params=None):
            wire = {
                "jsonrpc": "2.0",
                "method": method,
                **({"id": identity} if identity is not None else {}),
                **({"params": params} if params is not None else {}),
            }
            server.processor.process_message(transport.connection_id, wire)
            messages = []
            if identity is not None:
                while True:
                    response = transport.receive_outbound(timeout=5)
                    if response.get("id") == identity:
                        messages.append(response)
                        break
                    notices.append(response)
            transcript.append({"connection_id": transport.connection_id, "request": wire, "responses": messages})
            return messages[-1] if messages else None

        def drain():
            while not transport._outbound.empty():
                notices.append(transport.receive_outbound(timeout=0))
            result = list(notices)
            transcript.append({"connection_id": transport.connection_id, "notifications": result})
            notices.clear()
            return result

        assert request(0, "initialize", {"clientInfo": {"name": "fixture"}})["result"]["protocolVersion"] == "v5"
        request(None, "initialized")
        start = request(1, "thread/start", {"inputId": "thread_1", "agentKey": "default", "cwd": "/fixture"})
        assert start["result"]["replayed"] is False, start
        selection_params = {"threadId": "thread_1", "inputId": "select-app", "selection": {"model": "m", "route": {}}}
        # Queue the model selection before the turn without racing a worker claim for the idle thread.
        worker = server.kernel._worker
        with patch.object(worker, "_periodic_scan", return_value=None):
            if worker.started:
                previous_pass = worker.coordinate_pass
                worker.wake("thread_1")
                assert worker.wait_for_coordinate_pass(previous_pass, timeout=5)
            selection = request(16, "thread/model/select", selection_params)
            assert selection.get("result") == {
                "threadId": "thread_1",
                "inputId": "select-app",
                "accepted": True,
            }, selection
            assert request(17, "thread/model/select", selection_params)["result"]["accepted"] is True
            assert request(18, "thread/model/select", selection_params | {"selection": None})["error"]["code"] == -32024
            assert request(19, "thread/model/select", selection_params | {"extra": True})["error"]["code"] == -32602
            request(
                2,
                "turn/start",
                {"inputId": "turn_1", "expectedTurnId": None, "threadId": "thread_1", "input": [{"type": "text", "text": "go"}]},
            )

        server.wake("thread_1")
        server.run_adapter.join()
        drain()
        thread_read = request(3, "thread/read", {"threadId": "thread_1"})
        assert thread_read.get("result", {}).get("thread", {}).get("status") == "terminal", thread_read
        assert request(4, "thread/status", {"threadId": "thread_1"})["result"]["status"] == "terminal"
        original_transport = transport
        transport = ChannelTransport(connection_id="reconnected")
        server.router.register_transport(transport)
        request(40, "initialize", {"clientInfo": {"name": "reconnected"}})
        original_submission = {
            "threadId": "thread_1",
            "inputId": "turn_1",
            "expectedTurnId": None,
            "input": [{"type": "text", "text": "go"}],
        }
        assert request(41, "thread/start", {"inputId": "thread_1", "agentKey": "default", "cwd": "/fixture"})["result"][
            "replayed"
        ]
        assert request(42, "turn/start", original_submission)["result"]["replayed"]
        # Replay may run an empty recovery pump; settle its notices before closing.
        server.run_adapter.join()
        assert request(43, "turn/start", original_submission | {"input": []})["error"]["code"] == -32024
        assert (
            request(44, "turn/start", original_submission | {"inputId": "stale", "expectedTurnId": "wrong"})["error"]["code"]
            == -32025
        )
        # Invalid client IDs are producer rejections and canonical wire negatives.
        for index, bad_id in enumerate(
            (
                "thread_1/child/digest",
                "approval/rid/answer",
                "app_server/archive",
                "controller/hash",
                " leading",
                "trailing ",
                "x" * 129,
            ),
            50,
        ):
            assert request(index, "thread/start", {"inputId": bad_id})["error"]["code"] == -32602
        drain()
        transport = original_transport
        rejected = request(5, "turn/resume", {"threadId": "thread_1", "turnId": "thread_1/turn/turn_1", "checkpointKey": "old"})
        assert rejected["error"] == {"code": -32602, "message": "turn/resume requires exactly threadId and turnId"}
        request(6, "thread/unsubscribe", {"threadId": "thread_1"})
        close_runtime = self.kernel.runtime(agent, config, session_id="thread_1")
        close_runtime._requirements_bound = bootstrap
        self.resume_worker_execution()
        self.kernel.control("thread_1", "close", "host/close", runtime=close_runtime)
        request(13, "thread/archive", {"threadId": "thread_1"})
        assert request(14, "thread/status", {"threadId": "thread_1"})["result"]["status"] == "closed"
        for i, method, params in (
            (7, "turn/resume", {"threadId": "thread_1", "turnId": "thread_1/turn/turn_1"}),
            (
                8,
                "turn/start",
                {"inputId": "turn_2", "expectedTurnId": "thread_1/turn/turn_1", "threadId": "thread_1", "input": []},
            ),
            (9, "thread/resume", {"threadId": "thread_1", "subscribe": True}),
            (15, "thread/resume", {"threadId": "thread_1"}),
        ):
            error = request(i, method, params)["error"]
            assert error == {"code": -32602, "message": "Thread is closed"}
        closed_selection = selection_params | {"inputId": "select-closed"}
        assert request(46, "thread/model/select", closed_selection)["error"] == {
            "code": -32024,
            "message": "submission_conflict",
        }
        request(10, "thread/resume", {"threadId": "thread_1", "subscribe": False})
        request(11, "thread/list")
        exported = request(12, "schema/export")["result"]
        assert exported == export_schema_bundles()
        # Schema text is retained once, rather than duplicated in the transcript.
        transcript[-1]["responses"][-1]["result"] = {"bundle_names": list(exported["jsonSchema"])}
        drain()
        server.kernel.close()
        self.suspend_worker_execution()
        self._raw_store._rows("UPDATE sk_settings SET write_level=2 WHERE singleton=1")

        transport = ChannelTransport(connection_id="child-owner")
        provider = ScriptedModelProvider.new(
            "scripted",
            "m",
            [
                LLMResponse("", [ToolCall("child", "create_sub_task", {"agent_id": "worker", "task_description": "work"})]),
                LLMResponse("", [ToolCall("ask", "wait_turn", {})]),
                LLMResponse("child done"),
                LLMResponse("parent done"),
            ],
        )
        server = AppServer(
            transport=transport,
            store=self.kernel.store,
            content_key_provider=self.content_key_provider,
            host=DefaultAppServerHost(
                agent=Agent(
                    "app",
                    "Delegate.",
                    model="m",
                    tools=[wait_turn],
                    sub_agents={"worker": SubAgentConfig(model="m", description="Work.")},
                ),
                run_config=RunConfig(
                    model_provider=provider,
                    workspace="/fixture",
                    tool_registry_factory=partial(self.registry, ("create_sub_task",)),
                ),
            ),
        )
        request(20, "initialize", {"clientInfo": {"name": "child-owner"}})
        request(None, "initialized")
        sid = request(21, "thread/start", {"inputId": "thread_2"})["result"]["threadId"]
        request(
            22,
            "turn/start",
            {"inputId": "turn_1", "expectedTurnId": None, "threadId": sid, "input": [{"type": "text", "text": "delegate"}]},
        )
        server.run_adapter.join()
        server.run_adapter.wake(sid)
        server.run_adapter.join()
        child_wait_notices = drain()
        transcript[-1]["notifications"] = order_child_wait_notifications(child_wait_notices)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            state = self.state(sid)
            if any(
                attempt.child_handle is not None
                for operation in state.operations.values()
                for attempt in operation.attempts.values()
            ):
                break
            server.run_adapter.wake(sid)
            server.run_adapter.join()
            time.sleep(0.05)
        status = request(23, "thread/status", {"threadId": sid})["result"]
        snapshot = request(24, "thread/read", {"threadId": sid})["result"]
        assert status["status"] == snapshot["thread"]["status"] == "child_running"
        child_sid = status["pendingInteraction"]["sessionId"]
        assert child_sid != sid
        tid = self.state(sid).active_turn_id
        action = {
            "threadId": sid,
            "turnId": tid,
            "actionId": "reply-child",
            "action": {
                "kind": "respond",
                "target": AppServerUserInteraction.from_dict(status["pendingInteraction"]).target.to_dict(),
                "answer": {"kind": "text", "text": "answer"},
            },
        }
        request(25, "turn/action", action)
        server.run_adapter.join()
        if any(item.item.kind == "child_result" for item in server.kernel.store.peek_inbox(sid)):
            server.run_adapter.recover("child-owner", sid)
            server.run_adapter.join()
        drain()
        snapshot = request(26, "thread/read", {"threadId": sid})["result"]
        assert snapshot["turns"][-1]["result"]["finalOutput"] == "parent done", snapshot["turns"][-1]
        body = independent_bytes(
            [
                {
                    "action_id": "reply-child",
                    "schema_version": "vv-agent.controller-command-id.v1",
                    "thread_id": sid,
                    "turn_id": tid,
                }
            ]
        )[0]
        command_id = (
            "controller/" + sha256(b"vv-agent.controller-command-id.v1\0" + len(body).to_bytes(8, "big") + body).hexdigest()
        )
        assert self.state(child_sid).applied_inputs[command_id].payload["input"]["payload"]["content"]["text"] == "answer"
        head = self.kernel.store.read(sid).head_seq
        request(27, "turn/action", action)
        assert self.kernel.store.read(sid).head_seq == head
        assert "error" in request(28, "turn/action", action | {"action": {"kind": "cancel"}})
        assert request(45, "thread/events/list", {"threadId": sid, "limit": 1, "afterCursor": {}})["error"]["code"] == -32026
        page = request(38, "thread/events/list", {"threadId": sid, "limit": 256})["result"]
        assert not page["more"]
        assert (
            request(
                29,
                "thread/events/list",
                {"threadId": sid, "limit": 1, "afterCursor": page["nextCursor"], "throughCursor": page["throughCursor"]},
            )["result"]["events"]
            == []
        )
        drain()
        server.kernel.close()

        transport = ChannelTransport(connection_id="approval-owner")
        effects_before = len(APPROVED_EFFECTS)
        approval_host = DefaultAppServerHost(
            agent=Agent("app", "Approve.", model="m", tools=[approved]),
            run_config=RunConfig(
                model_provider=ScriptedModelProvider.new(
                    "scripted",
                    "m",
                    [
                        LLMResponse("", [ToolCall("approved", "approved", {})]),
                        LLMResponse("denied safely"),
                        LLMResponse("", [ToolCall("approved-again", "approved", {})]),
                        LLMResponse("timed out safely"),
                    ],
                ),
                workspace="/fixture",
                approval_timeout_seconds=60,
                tool_registry_factory=ToolRegistry,
            ),
        )
        server = AppServer(
            transport=transport,
            store=self.kernel.store,
            content_key_provider=self.content_key_provider,
            host=approval_host,
        )
        request(30, "initialize", {"clientInfo": {"name": "approval-owner"}})
        request(None, "initialized")
        sid = request(31, "thread/start", {"inputId": "thread_3"})["result"]["threadId"]
        request(
            32,
            "turn/start",
            {"inputId": "turn_1", "expectedTurnId": None, "threadId": sid, "input": [{"type": "text", "text": "approve"}]},
        )
        server.run_adapter.join()
        server.run_adapter.wake(sid)
        server.run_adapter.join()
        server.run_adapter._observe_with_driver(server.kernel.store)
        while True:
            message = transport.receive_outbound(timeout=5)
            notices.append(message)
            if message.get("method") == "approval/request":
                approval = message["params"]
                break
        drain()
        owner = transport
        observer = ChannelTransport(connection_id="observer")
        server.router.register_transport(observer)
        transport = observer
        request(33, "initialize", {"clientInfo": {"name": "observer"}})
        request(None, "initialized")
        resolved_by_observer = request(
            34,
            "approval/resolve",
            {"threadId": sid, "turnId": approval["turnId"], "requestId": approval["requestId"], "decision": "deny"},
        )
        assert resolved_by_observer["result"] == {}
        server.run_adapter.join()
        assert not server.state_manager.is_subscribed(sid, observer.connection_id)
        assert not drain()
        transport = owner
        denied = drain()
        assert any(message.get("method") == "approval/resolved" and message["params"]["decision"] == "deny" for message in denied)
        assert any(
            message.get("method") == "turn/completed"
            and message["params"]["turnId"] == approval["turnId"]
            and message["params"]["status"] == "completed"
            for message in denied
        )
        transport = observer
        assert len(APPROVED_EFFECTS) == effects_before
        request(
            37,
            "turn/start",
            {
                "threadId": sid,
                "inputId": "turn_2",
                "expectedTurnId": approval["turnId"],
                "input": [{"type": "text", "text": "timeout"}],
            },
        )
        server.run_adapter.join()
        server.run_adapter.wake(sid)
        server.run_adapter.join()
        server.run_adapter._observe_with_driver(server.kernel.store)
        while (message := transport.receive_outbound(timeout=5)).get("method") != "approval/request":
            notices.append(message)
        notices.append(message)
        server.router.unregister_transport(owner.connection_id)
        server.router.unregister_transport(transport.connection_id)
        server.run_adapter.join()
        drain()
        # A fresh App Server has no process-local owner state; only the log supplies it.
        server.kernel.close()
        server = AppServer(
            transport=observer,
            store=self.kernel.store,
            content_key_provider=self.content_key_provider,
            host=approval_host,
        )
        request(35, "initialize", {"clientInfo": {"name": "observer-restart"}})
        request(None, "initialized")
        request(36, "thread/resume", {"threadId": sid, "subscribe": False})
        drain()
        state = self.state(sid)
        deadline = next(iter(state.waits.values()))["deadline_ms"]
        self.clock = deadline - 1
        server.router.unregister_transport("observer")
        server.run_adapter.recover("observer", sid)
        server.run_adapter.join()
        assert self.state(sid).active_turn_id is not None
        server.router.register_transport(observer)
        request(39, "initialize", {"clientInfo": {"name": "observer-again"}})
        request(None, "initialized")
        assert request(40, "thread/resume", {"threadId": sid, "subscribe": True})["result"]["thread"]["status"] == "approval_wait"
        server.run_adapter.join()
        drain()
        self.clock = deadline
        server.run_adapter.recover("observer", sid)
        server.run_adapter.join()
        resolved = drain()
        assert not any(m.get("method") == "approval/request" for m in resolved)
        assert any(m.get("method") == "approval/resolved" and m["params"]["decision"] == "timeout" for m in resolved)
        assert self.state(sid).active_turn_id is None
        assert len(APPROVED_EFFECTS) == effects_before
        host_request = HostInteractionRequest("interaction", 1, "operation", "tool", "Choose.")
        request_value = host_request.to_dict()
        outcome_value = HostInteractionOutcome(
            interaction_id=host_request.interaction_id,
            logical_cycle=host_request.logical_cycle,
            checkpoint_revision=0,
            status="admitted",
            outbox_state="pending",
            record_id="interaction-record",
            notification_id="interaction-notification",
            notification_payload_digest=sha256(independent_bytes([request_value])[0]).hexdigest(),
            notification_outbox_action="host_interaction_notification",
            notification_outbox_destination="host_interaction_observer",
        ).to_dict()
        assert HostInteractionRequest.from_dict(request_value).to_dict() == request_value
        assert HostInteractionOutcome.from_dict(outcome_value).to_dict() == outcome_value
        server.kernel.close()
        self.resume_worker_execution()
        return {
            "protocol_version": "v5",
            "host_interaction_values": {"request": request_value, "outcome": outcome_value},
            "transcripts": transcript,
            "schemas": exported,
            "facts": {
                "child_reply_command_id": command_id,
                "approval_authority": "authenticated_connection",
                "deadline_ms": deadline,
                "observer_can_approve": True,
                "timeout_at_absolute_deadline": True,
            },
        }

    def provider_usage(self):
        class Cut(BaseException):
            pass

        usage = USAGE
        for retry_started in (False, True):
            sid = "late_usage_audit" if retry_started else "late_usage_normal"
            provider = Provider(usage=usage)
            response = LLMResponse("first", raw={"usage": usage})

            def lose(point, plan, provider=provider, response=response):
                if point == "after_external_call":
                    provider.handle = {
                        "kind": "provider",
                        "provider": "model",
                        "job_id": "job",
                        "operation_id": plan.operation_id,
                        "attempt": plan.attempt,
                        "request_digest": plan.payload["request_digest"],
                        "evidence": "trusted/job",
                        "query_ref": "query/job",
                        "cancel_ref": None,
                    }
                    provider.result = {"content": response.content, "tool_calls": [], "raw": response.raw}
                    raise Cut

            rt = self.admit(sid, [response, LLMResponse("second")], providers={"model": provider}, hook=lose)
            try:
                self.run(sid)
            except Cut:
                pass
            else:
                raise AssertionError("missing late usage cut")
            pushed = False

            def deliver(point, record, retry_started=retry_started, sid=sid, provider=provider):
                nonlocal pushed
                if not pushed and point == ("before_external_call" if retry_started else "after_commit") and record.attempt == 2:
                    pushed = True
                    self.push(sid, provider.callback("provider_result", f"{sid}/turn/initial", "receipt"))

            rt.hook = deliver
            self.run(sid)
            result = self.result(sid)
            assert result.final_output == ("second" if retry_started else "first")
            first = result.token_usage.model_calls[0]
            assert first.usage.input_tokens == usage["prompt_tokens"] and first.usage.output_tokens == usage["completion_tokens"]
            assert first.usage.usage_source.value == "provider_reported"
            self.push(sid, provider.callback("provider_result", f"{sid}/turn/initial", "replay"))
            rt.hook = lambda *_: None
            self.run(sid)
            state, rows, _ = self.kernel._read_state(sid)
            assert state.applied_inputs["replay"].payload["disposition"] == "noop"
            completions = [r.record for r in rows if r.record.kind == "op_completed" and r.record.attempt == 1]
            assert len(completions) == 1
            hydration = hydration_for_session_store(self.kernel.store, sid)
            completion = next(
                hydrate_record_payload(row, hydration)
                for row in rows
                if row.record.kind == "op_completed" and row.record.attempt == 1
            )
            assert independent_bytes([completion["usage"]])[0] == independent_bytes([usage])[0]
            events = [
                event
                for event in project_records(rows, hydration=hydration)
                if isinstance(event, ModelCallCompletedEvent) and event.attempt == 1
            ]
            assert len(events) == 1 and events[0].usage == first.usage
            assert self.result(sid).token_usage == result.token_usage
            self.semantics.append(
                {
                    "case": sid,
                    "context": completion["context"],
                    "usage": usage,
                    "projected_usage": first.usage.to_dict(),
                    "billable_call_id": first.call_id,
                    "replay_disposition": "noop",
                    "completion_count": len(completions),
                }
            )

    def yieldable_wait(self):
        sid = "yieldable_wait"

        def child_session(_plan):
            created = self.kernel.store.read(sid, limit=1).records[0].record
            return ChildSession(
                SessionSpec("yieldable_child", created.payload["principal"], created.payload["workspace"]),
                "work",
                yield_on_steer=True,
            )

        rt = self.admit(
            sid,
            [LLMResponse("", [ToolCall("observe", "echo", {"text": "work"})]), LLMResponse("new direction")],
            children={"echo": child_session},
        )
        drive(self.kernel.store, sid, runtime=rt)
        self.push(sid, InboxItem("new-input", "steer", {"content": "new direction"}, f"{sid}/turn/initial", 0))
        drive(self.kernel.store, sid, runtime=rt)
        state, records, _ = self.kernel.store.read_state(sid)
        receipt = next(r for r in records if r.record._payload.get("yielded_by") == "new-input")
        applied = next(
            r for r in records if r.record.kind == "input_applied" and r.record._payload["input"]["input_id"] == "new-input"
        )
        assert receipt.commit_id == applied.commit_id
        assert self.result(sid).final_output == "new direction"
        assert not self.state("yieldable_child").turns
        assert not rt.llm.steps
        assert state.active_turn_id is None
        hydration = hydration_for_session_store(self.kernel.store, sid)
        self.semantics.append(
            {
                "case": "yieldable_wait_atomic_steer",
                "session_id": sid,
                "input_id": "new-input",
                "same_commit": True,
                "child_stopped": False,
                "result": hydrate_record_payload(receipt, hydration)["result"],
            }
        )

    def yieldable_provider_recovery(self):
        sid = "yieldable_provider_recovery"
        provider = Provider(yield_on_steer=True)
        rt = self.admit(
            sid,
            [LLMResponse("", [ToolCall("observe", "echo", {"text": "work"})]), LLMResponse("new direction")],
            providers={"echo": provider},
        )

        class Cut(BaseException):
            pass

        def cut(point, record):
            if point == "before_commit" and record and record.kind == "op_parked":
                raise Cut()

        rt.hook = cut
        try:
            drive(self.kernel.store, sid, runtime=rt)
        except Cut:
            pass
        else:
            raise AssertionError("acceptance cut was not reached")
        rt.hook = lambda *_: None
        self.push_provider_evidence(sid, provider.callback("provider_evidence", f"{sid}/turn/initial", "acceptance-recovery"))
        drive(self.kernel.store, sid, runtime=rt)
        self.push(sid, InboxItem("new-input", "steer", {"content": "new direction"}, f"{sid}/turn/initial", 0))
        drive(self.kernel.store, sid, runtime=rt)
        state, records, _ = self.kernel.store.read_state(sid)
        assert state.active_turn_id is None
        park = next(r.record for r in records if r.record.kind == "op_parked")
        assert park.payload["yield_on_steer"] is True
        self.semantics.append(
            {
                "case": "yieldable_provider_recovery",
                "acceptance_preserved": True,
                "yielded": any("yielded_by" in r.record.payload for r in records),
            }
        )

    def collect(self):
        streams = []
        for sid in self.kernel.store.list_sessions(limit=1_000_000):
            state, stored, _ = self.kernel.store.read_state(sid)
            logical = [r.record for r in stored]
            consumed = [InboxItem(**r.payload["input"]) for r in logical if r.kind == "input_applied"]
            checked = fold(logical, consumed_inputs=consumed)
            assert checked.phase == state.phase and checked.active_turn_id == state.active_turn_id
            for item in consumed:
                self.inbox[(sid, item.input_id)] = item
            streams.append((sid, stored))
        return streams


def fold_negatives(vectors):
    invalid = []
    by_session = {}
    for v in vectors:
        if v["type"] == "record":
            by_session.setdefault(v["session_id"], []).append(v["wire"])

    def add(label, sid, index, replacement, *, prefix=None):
        log = by_session[sid]
        prior = log[:index] if prefix is None else prefix
        trial = [Record(**r) for r in prior] + [replacement]
        consumed = [InboxItem(**r.payload["input"]) for r in trial if r.kind == "input_applied"]
        try:
            fold(trial, consumed_inputs=consumed)
        except TransitionError as exc:
            reason = str(exc)
        else:
            raise AssertionError(f"accepted fold mutation: {label}")
        raw = independent_bytes([replacement.to_dict()])[0]
        assert raw == replacement.encode()
        invalid.append(
            {
                "rejection_class": label,
                "layer": "fold",
                "session_id": sid,
                "prefix_ids": [r["record_id"] for r in prior],
                "reason": reason,
                **facts(raw, record_id=expected_id(replacement.to_dict())),
            }
        )

    def changed(wire, **changes):
        return make_record(
            wire["kind"],
            session_id=wire["session_id"],
            turn_id=wire["turn_id"],
            operation_id=wire["operation_id"],
            attempt=wire["attempt"],
            payload=wire["payload"] | changes,
        )

    log = by_session["tools"]
    plan_index = next(i for i, r in enumerate(log) if r["kind"] == "op_planned")
    add("dependencies", "tools", plan_index, changed(log[plan_index], dependencies=["missing"]))
    started_index = next(i for i, r in enumerate(log) if r["kind"] == "op_started")
    add("cross_record_order", "tools", started_index, Record(**log[started_index]), prefix=log[:plan_index])
    completed_index = next(i for i, r in enumerate(log) if r["kind"] == "op_completed")
    add("request_drift", "tools", completed_index, changed(log[completed_index], request_digest="0" * 64))
    plan = log[plan_index]
    add(
        "terminal_revival",
        "tools",
        len(log),
        make_record(
            "op_planned",
            session_id="tools",
            turn_id=plan["turn_id"],
            operation_id=plan["operation_id"] + "/revival",
            attempt=1,
            payload=plan["payload"],
        ),
    )
    for sid in ("summary", "micro"):
        log = by_session[sid]
        index = next(i for i, r in enumerate(log) if r["kind"] == "context_compacted")
        # S1 raw replay retains ContentRefs and validates the compaction receipt
        # through the adopted operation, not against hydrated source text.
        if sid == "summary":
            add(
                "summary_compaction_summary_operation_id",
                sid,
                index,
                changed(log[index], summary_operation_id=None),
            )
        else:
            add("micro_compaction_replacement", sid, index, changed(log[index], replacement=[]))
    return invalid


def logical_compaction_negatives(streams, store):
    by_session = dict(streams)
    cases = []

    def extend(prefix_fold, source, payload):
        body = source.encode()
        candidate = replace(source)
        _retain_record_payload(candidate, body, payload)
        return prefix_fold.fork().extend([candidate], bodies=[body])

    for sid in ("summary", "micro"):
        log = by_session[sid]
        index = next(i for i, row in enumerate(log) if row.record.kind == "context_compacted")
        prefix, source = log[:index], log[index]
        hydration = hydration_for_session_store(store, sid)
        validated = hydrate_and_fold_records(prefix, Fold, hydration)
        payload = hydrate_record_payload(source, hydration)

        assert extend(validated.fold, source.record, payload).compactions[-1].record_id == source.record.record_id
        for field, value, reason in (
            ("source_digest", "0" * 64, "compaction source mismatch"),
            ("prefix_ids", ["forged"], "compaction identities mismatch"),
            ("tail_ids", ["forged"], "compaction identities mismatch"),
            (
                "replacement",
                [],
                "replacement differs from accepted receipt" if sid == "summary" else "invalid micro replacement",
            ),
            ("evidence_manifest", {"artifacts": [], "cursors": [], "forged": True}, "compaction evidence mismatch"),
        ):
            label = f"{sid}_compaction_{field}"
            try:
                extend(validated.fold, source.record, payload | {field: value})
            except TransitionError as exc:
                assert str(exc) == reason, (label, str(exc))
            else:
                raise AssertionError(f"accepted logical compaction mutation: {label}")
            cases.append(
                {
                    "rejection_class": label,
                    "layer": "logical_fold",
                    "session_id": sid,
                    "prefix_ids": [row.record.record_id for row in prefix],
                    "source_record_id": source.record.record_id,
                    "mutation": {"field": field, "value": value},
                    "reason": reason,
                }
            )
    return cases


def valid_vectors(streams, inbox):
    vectors, values, bodies = [], [], []
    for sid, stored in streams:
        for row in stored:
            values.append(row.record.to_dict())
            bodies.append(row.record.encode())
            vectors.append(
                {
                    "type": "record",
                    "session_id": sid,
                    "seq": row.seq,
                    "commit_id": row.commit_id,
                    "created_ms": row.created_ms,
                    "writer_epoch": row.writer_epoch,
                    "wire": values[-1],
                }
            )
    for (sid, _), item in sorted(inbox.items()):
        values.append(item.to_dict())
        bodies.append(item.encode())
        vectors.append({"type": "inbox", "session_id": sid, "wire": values[-1]})
    independent = independent_bytes(values)
    nested, hashes = [], []
    for vector, raw, expected in zip(vectors, bodies, independent, strict=True):
        assert raw == expected, vector["wire"]
        identity = expected_id(vector["wire"]) if vector["type"] == "record" else None
        if identity:
            assert identity == vector["wire"]["record_id"]
        vector.update(facts(expected, record_id=identity))
        if vector["type"] == "record":
            p = vector["wire"]["payload"]
            for field in ("definition", "request", "result", "input"):
                if field + "_digest" in p and field in p:
                    nested.append(p[field])
                    hashes.append(p[field + "_digest"])
            if admission := p.get("attributes", {}).get("child_admission"):
                nested.append(admission["definition"])
                hashes.append(admission["definition_digest"])
    for raw, expected in zip(independent_bytes(nested), hashes, strict=True):
        assert sha256(raw).hexdigest() == expected
    return vectors


def coverage(vectors, semantics, logical_records):
    records = [v["wire"] for v in vectors if v["type"] == "record"]
    incoming = [v["wire"] for v in vectors if v["type"] == "inbox"]
    kinds = Counter(r["kind"] for r in records)
    inbox_kinds = Counter(i["kind"] for i in incoming)
    stages = Counter(r["payload"]["stage"] for r in records if r["kind"] == "boundary_recorded")
    handles = Counter(r["payload"]["handle"]["kind"] for r in records if r["kind"] == "op_parked")
    assert set(kinds) == set(PAYLOADS), set(PAYLOADS) - set(kinds)
    expected_input_kinds = set(INPUT_PAYLOADS)
    if "approval_vote" in inbox_kinds:
        expected_input_kinds.add("approval_vote")
    assert set(inbox_kinds) == expected_input_kinds, expected_input_kinds - set(inbox_kinds)
    assert set(stages) == set(BOUNDARY_DATA), set(BOUNDARY_DATA) - set(stages)
    assert set(handles) == {"provider", "approval", "user", "child"}
    raw_by_key = {(r["session_id"], r["record_id"]): r for r in records}
    logical_by_key = {(r["session_id"], r["record_id"]): r for r in logical_records}
    assert len(raw_by_key) == len(records)
    assert len(logical_by_key) == len(logical_records)
    assert set(logical_by_key) == set(raw_by_key), "hydrated records must cover raw vectors"

    content_backed_payload_fields = {
        ("input_applied", "model_binding"),
        ("op_parked", "delegation"),
        ("op_parked", "interaction_result"),
        ("op_completed", "usage_counts"),
    }

    def has_logical_optional(record, field):
        payload = record["payload"]
        if record["kind"] == "op_completed" and field == "usage_counts":
            return field in payload or isinstance(payload.get("usage"), dict)
        return field in payload

    optional = {}
    for kind, schema in PAYLOADS.items():
        for field in set(schema["properties"]) - set(schema["required"]):
            use_logical = (kind, field) in content_backed_payload_fields
            source = logical_by_key.values() if use_logical else records
            optional[kind + "." + field] = sum(
                has_logical_optional(r, field) if use_logical else field in r["payload"] for r in source if r["kind"] == kind
            )
    for kind, schema in INPUT_PAYLOADS.items():
        for field in set(schema["properties"]) - set(schema["required"]):
            optional["inbox." + kind + "." + field] = sum(field in r["payload"] for r in incoming if r["kind"] == kind)
    for stage, schema in BOUNDARY_DATA.items():
        for field in set(schema["properties"]) - set(schema["required"]):
            optional["boundary." + stage + "." + field] = sum(
                field in r["payload"]["data"]
                for r in logical_by_key.values()
                if r["kind"] == "boundary_recorded" and r["payload"]["stage"] == stage
            )
    optional["handle.child.siblings"] = sum("siblings" in r["payload"]["handle"] for r in records if r["kind"] == "op_parked")
    for key in TASK_SESSION_METADATA["properties"]:
        optional["task.metadata.vv_session." + key] = sum(
            key in r["payload"]["definition"]["task"].get("metadata", {}).get("vv_session", {})
            for r in logical_by_key.values()
            if r["kind"] == "turn_started"
        )
    metadata = [
        r["payload"]["request"].get("metadata", {}).get("vv_session", {})
        for r in logical_by_key.values()
        if r["kind"] == "op_planned"
    ]
    metadata += [case["metadata"]["vv_session"] for case in semantics if case["case"] == "dispatch_request"]
    metadata += [
        request_metadata["vv_session"]
        for case in semantics
        if case["case"] == "endpoint_routing"
        for request_metadata in case.get("dispatched_metadata", [])
    ]
    for key in REQUEST_SESSION_METADATA["properties"]:
        optional["request.metadata.vv_session." + key] = sum(key in m for m in metadata)
    assert all(optional.values()), optional
    return {
        "record_kinds": dict(kinds),
        "inbox_kinds": dict(inbox_kinds),
        "boundary_stages": dict(stages),
        "handle_variants": dict(handles),
        "optional_fields": optional,
    }


def invalid_vectors(vectors, historical_vectors):
    sample = next(v["wire"] for v in vectors if v["type"] == "record" and v["wire"]["kind"] == "op_planned")
    invalid = []

    def add(label, value=None, raw=None, *, category="codec"):
        if raw is None:
            raw = json.dumps(value, ensure_ascii=True, allow_nan=True, separators=(",", ":")).encode()
        if category == "codec":
            try:
                Record.parse(raw)
            except (RecordError, ValueError, TypeError):
                pass
            else:
                raise AssertionError(f"accepted invalid vector: {label}")
        invalid.append({"rejection_class": label, "layer": category, **facts(raw)})

    # Inline metadata cases were frozen before S1 moved these payloads behind ContentRefs.
    for label in ("closed_reserved_metadata", "closed_task_metadata", "closed_child_task_metadata"):
        prior = next(vector for vector in historical_vectors if vector["rejection_class"] == label)
        assert prior["layer"] == "codec"
        raw = base64.b64decode(prior["bytes_base64"], validate=True)
        add(label, raw=raw)
        invalid[-1]["record_id"] = expected_id(json.loads(raw))
        assert invalid[-1] == prior, label

    for kind, field, invalid_values in (
        ("op_parked", "yield_on_steer", (False, 1, "true", None)),
        ("op_parked", "yieldable_children", ("invalid", [1], None)),
        ("op_completed", "yielded_by", ("", 1, None)),
    ):
        source = next(
            v["wire"] for v in vectors if v["type"] == "record" and v["wire"]["kind"] == kind and field in v["wire"]["payload"]
        )
        for index, value in enumerate(invalid_values):
            wire = deepcopy(source)
            wire["payload"][field] = value
            add(f"{kind}_{field}_{index}", wire)
    stopped = next(
        v["wire"]
        for v in vectors
        if v["type"] == "record"
        and v["wire"]["kind"] == "boundary_recorded"
        and v["wire"]["payload"]["stage"] == "after_cycle"
        and v["wire"]["payload"]["data"]["action"] == "stop_non_success"
    )
    Record.parse(independent_bytes([stopped])[0])
    for suffix, code in (
        ("unknown", "host.private_reason"),
        ("whitespace", "host policy stop"),
        ("newline", "host\npolicy_stop"),
        ("overlong", "a" * 129),
    ):
        wire = deepcopy(stopped)
        wire["payload"]["data"]["stop"]["code"] = code
        add(f"after_cycle_stop_code_{suffix}", wire)
    acceptance = next(
        v["wire"]
        for v in vectors
        if v["type"] == "inbox" and v["wire"]["kind"] == "provider_evidence" and "yield_on_steer" in v["wire"]["payload"]
    )
    for index, value in enumerate((False, 1, "true", None)):
        wire = deepcopy(acceptance)
        wire["payload"]["yield_on_steer"] = value
        raw = json.dumps(wire, ensure_ascii=True, separators=(",", ":")).encode()
        try:
            InboxItem.parse(raw)
        except (RecordError, ValueError, TypeError):
            pass
        else:
            raise AssertionError("accepted invalid provider yield declaration")
        invalid.append({"rejection_class": f"provider_evidence_yield_on_steer_{index}", "layer": "inbox_codec", **facts(raw)})

    for label, value in (
        ("missing_version", None),
        ("stale_version", 0),
        ("unknown_version", 2),
        ("malformed_version", "1"),
        ("boolean_integer", True),
        ("float_integer", 1.0),
    ):
        wire = deepcopy(sample)
        if value is None:
            del wire["schema_version"]
        else:
            wire["schema_version"] = value
        add(label, wire)
    for label, key, value in (
        ("unknown_kind", "kind", "old"),
        ("wrong_identity", "record_id", "wrong"),
        ("incorrect_nullability", "attempt", None),
        ("unsafe_integer", "attempt", 2**53),
        ("unknown_field", "old_field", True),
    ):
        add(label, sample | {key: value})
    for label, key, value in (
        ("unknown_enum", "op_kind", "old"),
        ("embedded_digest", "request_digest", "0" * 64),
        ("trailing_newline_hash", "request_digest", sample["payload"]["request_digest"] + "\n"),
        ("uppercase_hash", "request_digest", "A" * 64),
        ("required_field", "purpose", None),
    ):
        wire = deepcopy(sample)
        wire["payload"][key] = value
        add(label, wire)
    for label, value in (("lone_surrogate", "\ud800"), ("nonfinite_number", float("nan"))):
        wire = deepcopy(sample)
        wire["payload"]["request"]["content"] = value
        add(label, wire)
    duplicate = json.dumps(sample, ensure_ascii=True, separators=(",", ":")).encode()
    member = b'"schema_version":' + json.dumps(sample["schema_version"], ensure_ascii=True).encode()
    assert duplicate.count(member) == 1
    add("duplicate_member", raw=duplicate.replace(member, member + b"," + member))
    add("nonobject_envelope", raw=b"[]")
    add("malformed_json", raw=b"{")
    # JSON cannot encode these host values. Retain the exact valid source bytes plus
    # a typed constructor mutation, rather than pretend JSON bytes contain an object.
    for label in ("non_string_key", "non_json_host_object"):
        raw = independent_bytes([sample])[0]
        wire = deepcopy(sample)
        wire["payload"]["request"][1 if label == "non_string_key" else "host"] = (
            "value" if label == "non_string_key" else object()
        )
        try:
            Record(**wire).encode()
        except (RecordError, ValueError, TypeError):
            pass
        else:
            raise AssertionError(label)
        invalid.append({"rejection_class": label, "layer": "constructor", "mutation": label, **facts(raw)})
    # S1 stores request/definition/attributes as closed ContentRefs. Mutating
    # inline metadata would be invisible to the codec and leave the valid bytes
    # unchanged, so reject an unknown ContentRef member instead.
    wire = deepcopy(sample)
    wire["payload"]["request"]["unexpected"] = {"vv_session": {"extra": True}}
    add("request_content_ref_unknown_field", wire)
    turn = deepcopy(next(v["wire"] for v in vectors if v["type"] == "record" and v["wire"]["kind"] == "turn_started"))
    turn["payload"]["definition"]["unexpected"] = {"vv_session": {"extra": True}}
    add("definition_content_ref_unknown_field", turn)
    child = deepcopy(next(v["wire"] for v in vectors if v["type"] == "record" and v["wire"]["kind"] == "session_created"))
    child["payload"]["attributes"]["unexpected"] = {"vv_session": {"extra": True}}
    add("attributes_content_ref_unknown_field", child)
    compacted = deepcopy(next(v["wire"] for v in vectors if v["type"] == "record" and v["wire"]["kind"] == "context_compacted"))
    compacted["payload"]["evidence_manifest"] = {"forged": True}
    add("compaction_evidence_manifest", compacted)
    inbox = next(v["wire"] for v in vectors if v["type"] == "inbox" and v["wire"]["kind"] == "provider_result")
    for label, value in (
        ("retired_inbox_kind", inbox | {"kind": "deferred_result"}),
        ("stale_inbox_version", inbox | {"schema_version": 1}),
        ("missing_provider_usage", inbox | {"payload": {k: v for k, v in inbox["payload"].items() if k != "usage"}}),
        ("extra_provider_field", inbox | {"payload": inbox["payload"] | {"extra": True}}),
        ("null_provider_usage", inbox | {"payload": inbox["payload"] | {"usage": None}}),
        ("nonobject_provider_usage", inbox | {"payload": inbox["payload"] | {"usage": []}}),
        (
            "inbox_trailing_newline_hash",
            inbox | {"payload": inbox["payload"] | {"request_digest": inbox["payload"]["request_digest"] + "\n"}},
        ),
    ):
        raw = json.dumps(value).encode()
        try:
            InboxItem.parse(raw)
        except RecordError:
            pass
        else:
            raise AssertionError(label)
        invalid.append({"rejection_class": label, "layer": "inbox_codec", **facts(raw)})
    selected = next(v["wire"] for v in vectors if v["type"] == "inbox" and v["wire"]["kind"] == "model_selection")
    base = {"model": "B", "route": {}}
    bad_selections = [
        ({}, "missing_model"),
        ({"model": "B"}, "missing_route"),
        (base | {"model": ""}, "empty_model"),
        (base | {"route": []}, "bad_route"),
        (base | {"extra": True}, "extra_field"),
        (base | {"model_settings": {"unknown": 1}}, "extra_setting"),
        (base | {"model_settings": {"max_tokens": False}}, "bad_setting"),
        (base | {"model_settings": {"timeout_seconds": 0}}, "bad_timeout"),
        (base | {"model_settings": {"extra_headers": {"x": 1}}}, "bad_header"),
    ]
    bad_selections.extend(
        (base | {"model_settings": {key: None}}, "null_" + key) for key in ("extra_headers", "extra_body", "extra_args")
    )
    bad = [("selection_" + label, selected | {"payload": {"selection": value}}) for value, label in bad_selections]
    bad.extend(
        [
            ("selection_missing_payload", selected | {"payload": {}}),
            ("selection_extra_payload", selected | {"payload": {"selection": None, "extra": 1}}),
            ("selection_target_turn", selected | {"target_turn_id": "t"}),
            ("selection_generation", selected | {"generation": 1}),
            ("previous_inbox_version", selected | {"schema_version": 2}),
        ]
    )
    for label, wire in bad:
        raw = json.dumps(wire).encode()
        try:
            InboxItem.parse(raw)
        except RecordError:
            pass
        else:
            raise AssertionError(label)
        invalid.append({"rejection_class": label, "layer": "inbox_codec", **facts(raw)})
    return invalid


def write_json(output, name, value):
    (output / name).write_text(json.dumps(value, ensure_ascii=True, sort_keys=True, indent=2) + "\n")


def _hydrated_prefix_projection(stored, hydration):
    hydrated_prefix = hydrate_records(stored, hydration)
    state = fold_hydrated_records(hydrated_prefix, stored, Fold, hydration)
    return state, [message.to_dict() for message in project_context(hydrated_prefix, state)]


def generate(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        # Fixed elapsed-time observations do not affect deadlines, which use store time.
        stack.enter_context(patch("vv_agent.session.timing.time.monotonic_ns", return_value=100_000_000))
        # The evaluator's default captured the real clock when budget.py was imported.
        stack.enter_context(
            patch("vv_agent.session.kernel.BudgetEvaluator", partial(BudgetEvaluator, clock_ns=lambda: 100_000_000))
        )
        stack.enter_context(patch("vv_agent.prompt.builder.datetime", FixedDatetime))
        with TemporaryDirectory(prefix="c1b-producer-") as workspace:
            stack.enter_context(
                patch(
                    "vv_agent.memory.session_memory.SessionMemory.storage_path",
                    return_value=Path(workspace) / "session_memory.json",
                )
            )
            fixtures = Fixtures()
            try:
                fixtures.produce()
                fixtures.approval_answer_optionals()
                app = fixtures.app_server()
                # Direct store assertions quiesce the shared worker. Run them
                # after app-server capture because LocalWorker is single-use.
                fixtures.store_semantics()
                spec = importlib.util.spec_from_file_location(
                    "_session_kernel_replacements", Path(__file__).with_name("_session_kernel_replacements.py")
                )
                assert spec is not None and spec.loader is not None
                replacements = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(replacements)
                spec = importlib.util.spec_from_file_location(
                    "_session_kernel_checks", Path(__file__).with_name("_session_kernel_checks.py")
                )
                assert spec is not None and spec.loader is not None
                checks = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(checks)
                validators = checks.session_schema_validators(replacements.load)
                replacement_report = replacements.generate_replacements(
                    fixtures, app, output, independent_bytes, facts, write_json
                )
                streams = fixtures.collect()
                vectors = valid_vectors(streams, fixtures.inbox)
                for vector in vectors:
                    validators[vector["type"]].validate(vector["wire"])
                logical_records = []
                for sid, stored in streams:
                    shallow_nested_record_ids = {
                        r.record.record_id
                        for r in stored
                        if r.record.kind in {"op_planned", "op_prepared", "op_completed", "boundary_recorded"}
                    }
                    logical_records.extend(
                        r.record.to_dict()
                        for r in hydrate_records(
                            stored,
                            hydration_for_session_store(fixtures.kernel.store, sid),
                            shallow_nested_record_ids=shallow_nested_record_ids,
                        )
                    )
                inventory = coverage(vectors, fixtures.semantics, logical_records)
                invalid = (
                    invalid_vectors(vectors, replacements.load("session_invalid.json")["vectors"])
                    + fold_negatives(vectors)
                    + fixtures.invalid
                )
                for kind, name in (("record", "session_records.jsonl"), ("inbox", "session_inbox.jsonl")):
                    (output / name).write_bytes(
                        b"".join(base64.b64decode(v["bytes_base64"]) + b"\n" for v in vectors if v["type"] == kind)
                    )
                write_json(output, "session_codec_vectors.json", {"coverage": inventory, "vectors": vectors})
                write_json(
                    output,
                    "session_invalid.json",
                    {"vectors": invalid, "logical_vectors": logical_compaction_negatives(streams, fixtures.kernel.store)},
                )
                for cases in (fixtures.semantics, fixtures.recovery):
                    for case, raw in zip(cases, independent_bytes(cases), strict=True):
                        case.update(facts(raw))
                write_json(output, "session_semantics.json", {"cases": fixtures.semantics})
                write_json(output, "session_recovery.json", {"cases": fixtures.recovery})
                projections, compactions = [], []
                for sid, stored in streams:
                    hydration = hydration_for_session_store(fixtures.kernel.store, sid)
                    events = project_records(stored, hydration=hydration)
                    for event in events:
                        assert event_from_dict(event.to_dict()).to_dict() == event.to_dict(), (
                            sid,
                            event.to_dict(),
                            event_from_dict(event.to_dict()).to_dict(),
                        )
                    projections.append(
                        {
                            "session_id": sid,
                            "events": [e.to_dict() for e in events],
                            "spans": [
                                {"seq": seq, "method": method, "span": span.to_dict()}
                                for seq, method, span in project_spans(stored)
                            ],
                        }
                    )
                    compactions.extend(
                        {"session_id": sid, "wire": r.record.to_dict(), **facts(r.record.encode(), record_id=r.record.record_id)}
                        for r in stored
                        if r.record.kind == "context_compacted"
                    )
                    for turn_id in fixtures.state(sid).turns:
                        result = project_result(fixtures.kernel.store, sid, turn_id, runtime=fixtures.runtimes.get(sid))
                        assert result.token_usage.to_dict()["schema_version"] == "vv-agent.task-token-usage.v3"
                    projections[-1]["prefix_states"] = []
                    for through in range(1, len(stored) + 1):
                        prefix = [r.record for r in stored[:through]]
                        consumed = [InboxItem(**r.payload["input"]) for r in prefix if r.kind == "input_applied"]
                        state = fold(prefix, consumed_inputs=consumed)
                        if through < len(stored):
                            next_record = stored[through].record
                            if (
                                next_record.kind in {"context_compacted", "boundary_recorded"}
                                and next_record.payload["source_digest"] is not None
                            ):
                                _, context = _hydrated_prefix_projection(stored[:through], hydration)
                                assert sha256(independent_bytes([context])[0]).hexdigest() == next_record.payload["source_digest"]
                        projections[-1]["prefix_states"].append(
                            {
                                "seq": through,
                                "phase": state.phase,
                                "active_turn_id": state.active_turn_id,
                                "closed": state.closed,
                                "terminal_seq": state.terminal_seq,
                            }
                        )
                for projection, raw in zip(projections, independent_bytes(projections), strict=True):
                    projection.update(facts(raw))
                for entry, raw in zip(app["transcripts"], independent_bytes(app["transcripts"]), strict=True):
                    entry.update(facts(raw))
                write_json(output, "session_projection_s1.json", {"sessions": projections})
                write_json(output, "session_compaction.json", {"vectors": compactions})
                write_json(output, "app_server_protocol.json", app)
                spec = importlib.util.spec_from_file_location(
                    "_session_kernel_curation", Path(__file__).with_name("_session_kernel_curation.py")
                )
                assert spec is not None and spec.loader is not None
                curation = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(curation)
                values, curated_coverage = curation.curate(
                    output,
                    streams,
                    fixtures.semantics,
                    independent_bytes,
                    facts,
                    logical_records,
                )
                replacements.validate_replacements({name: values[name] for name in replacements.REPLACE}, independent_bytes)
                self_checks = checks.validate_outputs(values, replacements.BASE, replacements.KEEP, replacements.REPLACE)
                spec = importlib.util.spec_from_file_location(
                    "_session_kernel_catalog", Path(__file__).with_name("_session_kernel_catalog.py")
                )
                assert spec is not None and spec.loader is not None
                catalog = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(catalog)
                catalog_payload = catalog.capture_content_catalog(
                    fixtures._raw_store,
                    fixtures.content_key_provider,
                    output,
                    replacements.load("session_content_catalog.json"),
                    independent_bytes=independent_bytes,
                    fixture_values=S1_FIXTURE_VALUES,
                )
                catalog_name = "session_content_capture_s1.json"
                catalog.write_captured_content(output / catalog_name, catalog_payload, independent_bytes=independent_bytes)
                content_coverage = sorted(curation.coverage_keys(catalog_name, catalog_payload))
                curated_coverage[catalog_name] = {"before": content_coverage, "after": content_coverage}
                replacement_report["replaced"] = {
                    name: replacements.classify(replacements.load(name), values[name]) for name in replacements.REPLACE
                }
                report_path = output.with_name(f"{output.name}-diff.md")
                replacements.write_report(replacement_report, report_path)
                with report_path.open("a") as report:
                    report.write("\n## Coverage counts (full producer = curated)\n\n")
                    report.write("| File | Full | Curated |\n| --- | ---: | ---: |\n")
                    for name, keys in curated_coverage.items():
                        report.write(f"| {name} | {len(keys['before'])} | {len(keys['after'])} |\n")
                    report.write("\n## New-file coverage keys\n")
                    for name, keys in curated_coverage.items():
                        if name in replacements.REPLACE:
                            continue
                        report.write(f"\n### {name} ({len(keys['before'])} = {len(keys['after'])})\n\n")
                        report.write("; ".join(keys["after"]) + "\n")
            finally:
                fixtures.kernel.close()
    return {"inventory": inventory, "coverage": curated_coverage, "self_checks": self_checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    print(json.dumps(generate(arguments.output), sort_keys=True))
