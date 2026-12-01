"""Real SDK producers and SDK-free replay of the output phase's decision cuts."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import pytest
from session.helpers import create_fixture_session, fixture_content_reader, push_fixture_input, wrap_fixture_store

from vv_agent import Agent, GuardrailResult, OutputValidationResult, RunConfig
from vv_agent.config import ResolvedModelConfig
from vv_agent.kernel._boundary_hydration import SessionHydration, hydrate_session_records
from vv_agent.kernel._content import ContentRef
from vv_agent.llm import ScriptedLLM
from vv_agent.session.kernel import drive
from vv_agent.session.records import InboxItem, Record
from vv_agent.session.result import project_result
from vv_agent.session.runtime import Runtime
from vv_agent.session.sqlite import SQLiteStore
from vv_agent.types import LLMResponse

CASES = (
    "disabled",
    "guardrail_rewrite",
    "guardrail_block",
    "type_invalid",
    "type_repair",
    "validation_repair",
    "receipt_error",
    "validator_error",
    "validator_contract",
    "invalid_repair",
    "guardrail_mutates_settings",
    "validator_mutates_settings",
    "repairs_disabled",
)


def is_output_record(record: Record) -> bool:
    return (record.kind == "boundary_recorded" and record.payload["stage"] == "output_checked") or (
        record.kind == "op_planned" and record.payload["purpose"] == "output_repair"
    )


def produce(case: str, database, *, guardrail_error: Exception | None = None) -> dict[str, Any]:
    trace = []

    def validate(value, context):
        trace.append(["validate", value, context.agent_name, context.output_type is dict])
        if case == "validator_error":
            raise RuntimeError("validator unavailable")
        if case == "validator_contract":
            return True
        if case == "validator_mutates_settings":
            agent.output_repair = repair
            agent.output_repair_model = "late-repair-model"
            agent.output_repair_model_settings = {"temperature": 0.25}
        if value == "valid" or value == {"answer": "valid"}:
            return OutputValidationResult.accept()
        return OutputValidationResult.reject("invalid", "repair needed")

    def repair(request):
        trace.append(["repair", request.invalid_output, request.validation_code, request.model, list(request.tools)])
        if case == "validator_mutates_settings":
            assert request.model_settings == {"temperature": 0.25}
        if case == "receipt_error":
            raise RuntimeError("repair unavailable")
        if case == "invalid_repair":
            return "still invalid"
        return '{"answer":"valid"}' if case == "type_repair" else "valid"

    def guardrail(context, value):
        trace.append(["guardrail", value])
        if guardrail_error is not None:
            raise guardrail_error
        if case == "guardrail_block":
            return GuardrailResult.block("blocked")
        if case == "guardrail_mutates_settings":
            agent.output_type = dict
            agent.output_validation_enabled = True
            agent.output_validator = validate
            return GuardrailResult.rewrite('{"answer":"valid"}')
        return GuardrailResult.rewrite("redacted")

    agent = Agent("output-agent", "Answer.", model="m")
    if case.startswith("guardrail"):
        agent.output_guardrails = [guardrail]
    if case in {"type_invalid", "type_repair"}:
        agent.output_type = dict
    if case not in {"disabled", "guardrail_rewrite", "guardrail_block", "type_invalid", "guardrail_mutates_settings"}:
        agent.output_validation_enabled = True
        agent.output_validator = validate
        agent.output_repair = None if case == "validator_mutates_settings" else repair
    if case == "repairs_disabled":
        agent.output_validation_max_repairs = 0

    settings = {
        "has_guardrails": bool(agent.output_guardrails),
        "has_output_type": agent.output_type is not None,
        "validation_enabled": agent.output_validation_enabled,
        "has_validator": agent.output_validator is not None,
        "has_repair": agent.output_repair is not None,
        "max_repairs": agent.output_validation_max_repairs,
        "repair_model": agent.output_repair_model,
    }

    def respond(request):
        trace.append(["model", request.metadata["purpose"]])
        return LLMResponse("invalid")

    def hook(point, record):
        if point == "after_commit" and record is not None and (is_output_record(record) or record.kind == "turn_ended"):
            trace.append(["committed", record.record_id])

    with SQLiteStore.standalone(str(database)) as raw_store:
        raw_store.install_schema()
        raw_store.configure_input_admission(allow_unsigned=True)
        store = wrap_fixture_store(raw_store)
        create_fixture_session(store, "s", consumers=("events",))
        push_fixture_input(store, "s", InboxItem("initial", "user", {"content": "go"}))
        runtime = Runtime(
            agent,
            RunConfig(no_tool_policy="finish", max_cycles=1),
            ResolvedModelConfig("scripted", "m", "m", "m", []),
            ScriptedLLM([respond]),
            lambda: nullcontext(store),
            hook=hook,
        )
        drive(store, "s", runtime=runtime)
        _, rows, inbox_seq = store.read_state("s")
        reader = fixture_content_reader(store, "s")
        content = []

        class CaptureReads:
            def read(self, tenant_id: str, session_id: str, owner: str, slot: str, ref: ContentRef) -> bytes:
                body = reader.read(tenant_id, session_id, owner, slot, ref)
                content.append([tenant_id, session_id, owner, slot, ref.to_dict(), body.decode()])
                return body

        hydration = SessionHydration(CaptureReads(), tenant_id=store.tenant_id, session_id="s")
        logical = {row.record.record_id: row.record for row in hydrate_session_records(rows, hydration)}
        result = project_result(store, "s", "s/turn/initial", runtime=runtime)
        before_replay = list(trace)
        drive(store, "s", runtime=runtime)
        project_result(store, "s", "s/turn/initial", runtime=runtime)
        assert trace == before_replay
        for index, entry in enumerate(trace):
            if entry[0] != "committed":
                continue
            record = logical[entry[1]]
            payload = record.payload
            if record.kind == "boundary_recorded":
                trace[index] = ["boundary", payload["boundary_id"], payload["data"]]
            elif record.kind == "op_planned":
                request = payload["request"]
                trace[index] = ["plan_repair", request["model"], request["tools"]]
            else:
                trace[index] = ["terminal", payload["status"], payload["reason"], payload["result"]]
        return {
            "trace": trace,
            "settings": settings,
            "output_records": [record.to_dict() for record in logical.values() if is_output_record(record)],
            "result": {
                "status": result.status.value,
                "output": result.final_output,
                "error": result.raw_result.error,
                "partial": result.partial_output,
            },
            "rows": [[row.seq, row.commit_id, row.writer_epoch, row.created_ms, row.record.encode().decode()] for row in rows],
            "content": content,
            "tenant_id": store.tenant_id,
            "inbox_seq": inbox_seq,
        }


@pytest.mark.parametrize("case", CASES)
def test_output_producers_and_terminal_replay(case, tmp_path):
    observed = produce(case, tmp_path / "output.sqlite")
    callbacks = [item[0] for item in observed["trace"] if item[0] in {"model", "guardrail", "validate", "repair"}]
    assert callbacks.count("model") == 1
    assert callbacks.count("repair") <= 1
    assert len([item for item in observed["trace"] if item[0] == "terminal"]) == 1
    if case == "guardrail_mutates_settings":
        assert callbacks == ["model", "guardrail", "validate"]
        assert observed["result"]["output"] == {"answer": "valid"}
    if case == "validator_mutates_settings":
        assert callbacks == ["model", "validate", "repair", "validate"]
        assert [item for item in observed["trace"] if item[0] == "plan_repair"] == [["plan_repair", "late-repair-model", []]]
    if case == "type_repair":
        assert callbacks == ["model", "repair", "validate"]
        assert observed["result"]["output"] == {"answer": "valid"}
    if case in {"validator_error", "validator_contract", "repairs_disabled"}:
        assert callbacks == ["model", "validate"]
    if case in {
        "guardrail_block",
        "type_invalid",
        "receipt_error",
        "validator_error",
        "validator_contract",
        "invalid_repair",
        "repairs_disabled",
    }:
        assert observed["result"]["status"] == "failed"
    else:
        assert observed["result"]["status"] == "completed"


CORE_SCRIPT = r"""
import encodings.utf_16_be
import importlib.abc
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(sys.argv[1]) / 'src'))
data = json.loads(Path(sys.argv[2]).read_text())
class OnlyCore(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        assert (fullname in {'vv_agent', 'vv_agent.kernel'} or fullname.startswith('vv_agent.kernel.')
                or fullname.split('.')[0] in sys.stdlib_module_names), fullname
sys.meta_path.insert(0, OnlyCore())
from vv_agent.kernel import _output_phase as phase, _event_validation, _message_codec
from vv_agent.kernel._boundary_hydration import hydrate_record
from vv_agent.kernel._content import ContentRef
from vv_agent.kernel._driver import CoreDriver
from vv_agent.kernel._driver_requests import CommitRecords, CreateBoundary, PlanModel
from vv_agent.kernel._records import Record, InboxItem
from vv_agent.kernel._reducer import Fold
from vv_agent.kernel._store import StoredRecord
def retained_row(seq, commit, epoch, ms, body):
    wire = body.encode()
    record = Record.parse(wire)
    assert record.encode() == wire
    return StoredRecord(record, seq, commit, epoch, ms)
rows = tuple(retained_row(*fields) for fields in data['rows'])
records = [row.record for row in rows]
content = {(tenant, sid, owner, slot, ContentRef.from_dict(ref)): body.encode()
           for tenant, sid, owner, slot, ref, body in data['content']}
observations = iter(data['observations'])
def forbidden(*args, **kwargs): raise AssertionError('unexpected core effect')
time.monotonic = time.monotonic_ns = time.time = time.sleep = forbidden
def audit(event, args):
    if event in {'open', 'os.listdir', 'os.scandir', 'socket.connect', 'socket.getaddrinfo', 'subprocess.Popen'}:
        forbidden()
sys.addaudithook(audit)
def new_fold():
    return Fold(normalize_memory_settings=forbidden, count_messages=forbidden)
def at_cut(cut):
    prefix = rows[:cut]
    fold = new_fold()
    fold.extend((row.record for row in prefix), consumed_inputs=[
        InboxItem(**row.record._payload['input']) for row in prefix if row.record.kind == 'input_applied'])
    def read_state(sid, *, expected_head):
        assert sid == 's' and expected_head is None
        return fold.state, prefix, data['inbox_seq']
    def read(tenant, sid, owner, slot, ref):
        return content[tenant, sid, owner, slot, ref]
    store = SimpleNamespace(read_state=read_state, tenant_id=data['tenant_id'])
    reader = SimpleNamespace(read=read, binding=(data['tenant_id'], 's'))
    return CoreDriver(store, 's', None, fold_factory=new_fold, clock=SimpleNamespace(monotonic_ns=lambda: 0),
        observe_cost=forbidden, hook=forbidden, emit_phase=forbidden, content_reader=reader)

durable = at_cut(len(rows))
boundaries = [r for r in records if r.kind == 'boundary_recorded' and r._payload['stage'] == 'output_checked']
terminal = next(r for r in records if r.kind == 'turn_ended')
for target in boundaries or [terminal]:
    cut = records.index(target)
    observed_boundary = hydrate_record(durable, target)._payload['data'] if target is not terminal else None
    steps = phase.prepare_output(at_cut(cut), 'invalid')
    expected = [target] if target is not terminal else []
    repairing = target is not terminal and target._payload['boundary_id'] == 'initial'
    if repairing:
        expected.append(next(r for r in records if r.kind == 'op_planned' and r._payload['purpose'] == 'output_repair'))
        assert durable.stored_record(target).commit_id == durable.stored_record(expected[1]).commit_id
    response, proposed, trace = None, [], []
    while True:
        try: request = steps.send(response)
        except StopIteration as done:
            expected_outcome = (None if repairing else ['completed', None, 'invalid'] if target is terminal else
                                [observed_boundary[key] for key in ('status', 'reason', 'value')])
            assert (list(done.value) if done.value else None) == expected_outcome
            break
        response = None
        trace.append(request.value if isinstance(request, phase.OutputSetting) else type(request).__name__)
        if isinstance(request, phase.OutputSetting):
            response = data['settings'][request.value]
        elif isinstance(request, phase.PostprocessOutput):
            observation = next(observations)
            assert observation['kind'] == 'postprocess' and request.turn_id == 's/turn/initial'
            response = phase.PostprocessedOutput(observation['value'],
                ValueError(observation['error']) if observation['error'] is not None else None, observation['failed'])
        elif isinstance(request, phase.ValidateOutput):
            observation = next(observations)
            assert observation['kind'] == 'validate'
            actual_input = [request.value, str(request.coercion_error) if request.coercion_error else None, request.coerce]
            assert actual_input == observation['input']
            response = (observation['value'], SimpleNamespace(**observation['validation']), observation['repairable'])
        elif isinstance(request, phase.ValidationError):
            observation = next(observations)
            assert observation['kind'] == 'validation_error'
            assert vars(request.validation) == observation['validation']
            response = observation['error']
        elif isinstance(request, phase.SerializeOutput):
            response = phase.serializable_output(request.value)
        elif isinstance(request, CreateBoundary):
            assert request.stage == target._payload['stage'] and request.identity == target._payload['boundary_id']
            assert request.data == observed_boundary
            assert target._payload['source_operation_id'] is None and target._payload['source_digest'] is None
            assert target.session_id == 's' and target.turn_id == 's/turn/initial'
            response = target
            proposed.append(response)
        elif isinstance(request, PlanModel):
            saved = expected[1]
            assert request.oid == saved.operation_id and request.purpose == 'output_repair'
            expected_request = hydrate_record(durable, saved)._payload['request']
            metadata = {k: v for k, v in expected_request['metadata'].items() if k != 'vv_session'}
            expected_request = expected_request | {'metadata': metadata}
            assert request.request == expected_request and request.request['tools'] == []
            response = saved
            proposed.append(saved)
        elif isinstance(request, CommitRecords):
            assert [r.encode() for r in request.records] == [r.encode() for r in expected]
        else:
            raise AssertionError(type(request).__name__)
    assert [r.encode() for r in proposed] == [r.encode() for r in expected]
    if target is terminal:
        assert trace == ['has_guardrails', 'has_output_type', 'validation_enabled']
    else:
        assert trace[-2:] == (['PlanModel', 'CommitRecords'] if repairing else ['CreateBoundary', 'CommitRecords'])
    if target is not terminal and target._payload['boundary_id'] == 'final':
        # A durable final boundary wins before any SDK setting or callback is requested.
        replay = phase.prepare_output(at_cut(cut + 1), 'different')
        try: next(replay)
        except StopIteration as done:
            assert list(done.value) == [observed_boundary[key] for key in ('status', 'reason', 'value')]
        else: raise AssertionError('replayed final output requested SDK work')
assert next(observations, None) is None
if data['settings']['has_output_type'] and len(boundaries) == 2:
    initial = boundaries[0]
    plan = next(r for r in records if r.kind == 'op_planned' and r._payload['purpose'] == 'output_repair')
    for target in (initial, plan):
        steps = phase.prepare_output(at_cut(records.index(target) + 1), 'invalid')
        assert next(steps) is phase.OutputSetting.HAS_GUARDRAILS
        assert steps.send(False) is phase.OutputSetting.HAS_OUTPUT_TYPE
        if target is initial:
            try: steps.send(True)
            except ValueError as exc: assert str(exc) == 'output repair boundary has no logged operation'
            else: raise AssertionError('orphan output repair boundary accepted')
        else:
            request = steps.send(True)
            assert isinstance(request, CreateBoundary) and request.identity == 'final'
            assert request.data == {'status': 'failed', 'reason': 'output_validation_failed',
                'value': 'output_validation_failed: repair_provider_error', 'partial_output': 'invalid'}
            assert isinstance(steps.send(boundaries[1]), CommitRecords)
            try: steps.send(None)
            except StopIteration as done:
                assert done.value == ('failed', 'output_validation_failed', 'output_validation_failed: repair_provider_error')
            else: raise AssertionError('missing receipt did not finish')
assert all(n in {'vv_agent', 'vv_agent.kernel'} or n.startswith('vv_agent.kernel.')
           for n in sys.modules if n.startswith('vv_agent'))
"""


@pytest.mark.parametrize(
    "case",
    [
        "disabled",
        "guardrail_rewrite",
        "guardrail_block",
        "type_invalid",
        "type_repair",
        "validation_repair",
        "receipt_error",
        "validator_error",
        "validator_contract",
        "invalid_repair",
        "repairs_disabled",
    ],
)
@pytest.mark.parametrize("site_flags", [[], ["-S"]], ids=["normal", "no-site"])
def test_core_decisions_replay_real_producer_observations_without_sdk(case, site_flags, monkeypatch, tmp_path):
    import json
    import subprocess
    import sys
    from dataclasses import asdict
    from pathlib import Path

    from test_token_count_suspension import assert_core_suspended

    from vv_agent.session import output

    observations = []
    postprocess = output.postprocess_output
    validate = output.run_output_validator
    validation_error = output.output_validation_error

    def observed_postprocess(**kwargs):
        assert "prepare_output" in assert_core_suspended()
        value, error = postprocess(**kwargs)
        observations.append(
            {
                "kind": "postprocess",
                "value": value,
                "error": str(error) if error else None,
                "failed": kwargs["raw_result"].status.value == "failed",
            }
        )
        return value, error

    def observed_validate(**kwargs):
        assert "prepare_output" in assert_core_suspended()
        value, validation, repairable = validate(**kwargs)
        observations.append(
            {
                "kind": "validate",
                "value": value,
                "validation": asdict(validation),
                "repairable": repairable,
                "input": [
                    kwargs["candidate"],
                    str(kwargs["output_coercion_error"]) if kwargs["output_coercion_error"] else None,
                    kwargs["coerce"],
                ],
            }
        )
        return value, validation, repairable

    def observed_error(validation):
        assert "prepare_output" in assert_core_suspended()
        error = validation_error(validation)
        observations.append({"kind": "validation_error", "validation": asdict(validation), "error": error})
        return error

    monkeypatch.setattr(output, "postprocess_output", observed_postprocess)
    monkeypatch.setattr(output, "run_output_validator", observed_validate)
    monkeypatch.setattr(output, "output_validation_error", observed_error)
    data = produce(case, tmp_path / "output.sqlite")
    data["observations"] = observations
    history = tmp_path / "current-producer.json"
    history.write_text(json.dumps(data))
    result = subprocess.run(
        [sys.executable, "-I", *site_flags, "-B", "-c", CORE_SCRIPT, str(Path(__file__).parents[1]), str(history)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


# The 4f5b2bb producer was verified against the original wire hashes from c038a82.
# These hashes retain its callback trace, result and logical output records, excluding storage version and request digest.
PRE_S1_SEMANTICS_SHA256 = {
    "guardrail_rewrite": "ce2e74df5948a19262335fe91313a1af3cd0068a08fb66e060570c6a96fa97be",
    "guardrail_block": "af1b138a6b03ca2c15b363eb8b2cf7fe9f0c924092e1079c32caab445f8bd741",
    "type_invalid": "52004cdef85a885a19602fce43a666d8614823ba8160604c3da84fb4d8023fa4",
    "type_repair": "2c6058e203a85a9e1556f629ef48889bc3642a5a8ef4d8c1cf192e52d0550cf0",
    "validation_repair": "730f018ed9a53ac71275f7d4953600116e5de2876318549986f340535d901303",
    "receipt_error": "e779bdfd54eb93abbae266e8eb4d53fd13fcb0ea22dff2a88df75a610c51c694",
}


@pytest.mark.parametrize("case", PRE_S1_SEMANTICS_SHA256)
def test_s1_output_preserves_pre_s1_trace_and_logical_records(case, tmp_path):
    import hashlib
    import json

    observed = produce(case, tmp_path / "output.sqlite")
    projection = {key: observed[key] for key in ("trace", "result", "output_records")}
    for record in projection["output_records"]:
        assert record.pop("schema_version") == "S1"
        assert record.pop("feature_level") == 1
        if record["kind"] == "op_planned":
            assert record["payload"].pop("policy_decision") is None
            # S1 binds the request digest to its retained ContentRef.
            del record["payload"]["request_digest"]
    body = json.dumps(projection, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(body).hexdigest() == PRE_S1_SEMANTICS_SHA256[case], projection


def test_sdk_and_session_share_the_actual_serializer():
    from dataclasses import dataclass

    from pydantic import BaseModel

    from vv_agent.kernel import _output_phase as phase
    from vv_agent.result import RunResult
    from vv_agent.session import output

    @dataclass
    class Answer:
        value: str

    class ModelAnswer(BaseModel):
        value: str

    assert output.serializable_output is RunResult._serializable_output is phase.serializable_output
    for serialize in (output.serializable_output, RunResult._serializable_output):
        assert serialize(Answer("答复")) == {"value": "答复"}
        assert serialize(ModelAnswer(value="答复")) == {"value": "答复"}
        assert serialize(Answer) is Answer
        for value in (None, "text", [1], {"nested": Answer("value")}):
            assert serialize(value) is value


@pytest.mark.parametrize("error_type", [LookupError, StopIteration])
def test_real_sdk_guardrail_exceptions_keep_their_identity_and_cause(error_type, tmp_path):
    error = error_type("guardrail failed")
    cause = ValueError("guardrail cause")
    error.__cause__ = cause
    with pytest.raises(error_type) as caught:
        produce("guardrail_rewrite", tmp_path / "output.sqlite", guardrail_error=error)
    assert caught.value is error and caught.value.__cause__ is cause
