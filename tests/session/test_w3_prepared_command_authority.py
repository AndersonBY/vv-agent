"""The W3 command prepared before worker loss owns the recovered submission."""

from __future__ import annotations

import hmac
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.sim.world import FaultyStore, WorkerDeath
from vv_agent.kernel._canonical_json import canonical_json_bytes
from vv_agent.kernel._content import WrappedDataKey
from vv_agent.runtime.hooks import BaseRuntimeHook, BeforeToolCallEvent
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.types import ToolCall

from .conftest import Database, open_store
from .test_w3_command_producer import (
    COMMAND,
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    CommandProvider,
    install_w3_store,
    logical_records,
    open_w3_driver,
    open_w3_reader,
)


class _CommandPatch(BaseRuntimeHook):
    def __init__(self, replacement: str) -> None:
        self.replacement = replacement
        self.calls: list[str] = []

    def before_tool_call(self, event: BeforeToolCallEvent) -> ToolCall:
        self.calls.append(event.call.arguments["command"])
        return ToolCall(event.call.id, event.call.name, event.call.arguments | {"command": self.replacement})


@pytest.mark.persistent_store
def test_w3_recovery_dispatches_the_hook_prepared_command_only(database: Database, tmp_path: Path) -> None:
    install_w3_store(database)
    key_state = tmp_path / "keys.sqlite"
    first = CommandProvider()
    patch = _CommandPatch("printf 'prepared'")
    cut = SimpleNamespace(events=[])

    with open_w3_driver(database, key_state, first) as (driver, agent, config):
        agent.hooks.append(patch)
        runtime_factory = driver.runtime_factory
        assert runtime_factory is not None

        def cut_after_prepare(store, *args):
            runtime = runtime_factory(store, *args)
            fault = FaultyStore(store, cut, "first-worker")
            fault.fault = ("postcommit", "op_prepared", "tool")
            return runtime

        driver.runtime_factory = cut_after_prepare
        with pytest.raises(WorkerDeath, match="after SQL commit"):
            driver.start(SESSION_ID, agent, config, "run", input_id="initial").result(timeout=30)

    assert cut.events == [{"fault": "postcommit", "participant": "first-worker"}]
    assert patch.calls == [COMMAND["command"]]
    assert not first.submissions

    with open_w3_reader(database, key_state) as observer:
        observer.verify_ledger(SESSION_ID)
        retained_prefix = observer.read(SESSION_ID).records
        _, old_epoch, remaining_ms = observer.lease_status(SESSION_ID)
        assert remaining_ms > 0
        records = logical_records(observer)
        (turn,) = [record for record in records if record.kind == "turn_started"]
        (proposal, prepared) = [record for record in records if "/tool/" in (record.operation_id or "")]
    assert (proposal.kind, prepared.kind) == ("op_planned", "op_prepared")
    proposed_request = proposal.payload["request"]
    prepared_request = prepared.payload["request"]
    proposed_binding = proposed_request["_vv_command_binding"]
    prepared_binding = prepared_request["_vv_command_binding"]
    assert proposed_request["arguments"] == COMMAND
    assert prepared_request["arguments"] == COMMAND | {"command": patch.replacement}
    assert proposed_binding["command_spec"]["command_text"] == COMMAND["command"]
    assert prepared_binding["command_spec"] == proposed_binding["command_spec"] | {"command_text": patch.replacement}
    assert prepared_binding["execution_identity"] == proposed_binding["execution_identity"]
    assert prepared.payload["idempotency_key"] == proposal.payload["idempotency_key"]

    with open_store(database) as store:
        key_id, wrapped_key = store._one(
            "SELECT key_id,wrapped_key FROM sk_session_key WHERE tenant_id=%s AND session_id=%s",
            (TENANT_ID, SESSION_ID),
        )
    with closing(LocalKeyProvider(MASTER_KEY, state_path=key_state)) as keys:
        data_key = keys.unwrap(TENANT_ID, SESSION_ID, WrappedDataKey(TENANT_ID, SESSION_ID, key_id, bytes(wrapped_key)))
    frozen_environment = dict(turn.payload["environment"])
    operational_policy = frozen_environment.pop("operational_policy")
    del frozen_environment["descriptor"]
    for record, binding in ((proposal, proposed_binding), (prepared, prepared_binding)):
        assert binding["environment"] == frozen_environment
        assert binding["operational_policy"] == operational_policy
        preimage = canonical_json_bytes(
            {
                "domain": "vv-agent/S1/command-digest",
                "framing_version": 1,
                "purpose": "stable-command",
                "tenant_id": TENANT_ID,
                "session_id": SESSION_ID,
                "command_spec": binding["command_spec"],
                "environment": frozen_environment,
                "operational_policy": operational_policy,
            }
        )
        assert hmac.digest(data_key, preimage, "sha256").hex() == binding["command_digest"] == record.payload["command_digest"]
    assert proposed_binding["command_digest"] != prepared_binding["command_digest"]
    assert proposal.payload["request_digest"] != prepared.payload["request_digest"]

    with open_store(database) as store, store.atomic():
        store._rows("UPDATE sk_session SET lease_until_ms=0 WHERE tenant_id=%s AND session_id=%s", (TENANT_ID, SESSION_ID))

    second = CommandProvider()
    late_hook = _CommandPatch("printf 'must not execute'")
    with open_w3_driver(database, key_state, second, resume=True) as (driver, agent, config):
        agent.hooks.append(late_hook)
        result = driver.start(SESSION_ID, agent, config, None).result(timeout=30)
        assert result.final_output == "done"

    assert late_hook.calls == []
    assert not second.lookups
    (submitted,) = second.submissions
    assert submitted.attempt == 1
    assert submitted.payload["request"] == prepared_request
    for field in ("command_digest", "request_digest", "idempotency_key"):
        assert submitted.payload[field] == prepared.payload[field]
    with open_w3_reader(database, key_state) as observer:
        observer.verify_ledger(SESSION_ID)
        retained = observer.read(SESSION_ID).records
    assert retained[: len(retained_prefix)] == retained_prefix
    tool_rows = [row for row in retained if row.record.operation_id == proposal.operation_id]
    assert [row.record.kind for row in tool_rows] == ["op_planned", "op_prepared", "op_started", "op_completed"]
    assert all(row.record.attempt == 1 for row in tool_rows)
    assert tool_rows[2].writer_epoch == tool_rows[3].writer_epoch > old_epoch
