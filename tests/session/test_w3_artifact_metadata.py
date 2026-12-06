"""A named W3 provider mediates only the authorized, fixed artifact HEAD."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import subprocess
from contextlib import closing
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from textwrap import dedent
from threading import Event, Thread
from time import monotonic

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from vv_agent import Agent, RunConfig, ScriptedModelProvider
from vv_agent.events import ToolCallCompletedEvent
from vv_agent.session._artifact_metadata import ArtifactMetadataProvider, _ArtifactScope
from vv_agent.session.content_runtime import SessionContentWriter
from vv_agent.session.content_store import LocalKeyProvider
from vv_agent.session.ledger import Ed25519LedgerSigner
from vv_agent.session.providers import Definitive
from vv_agent.session.records import Record, SessionSpec
from vv_agent.session.runtime import RuntimeNotReady, static_session_requirements
from vv_agent.session.surfaces import SessionDriver
from vv_agent.tools import ToolRegistry
from vv_agent.tools.function import FunctionTool
from vv_agent.types import LLMResponse, ToolCall
from vv_agent.workspace.local import LocalWorkspaceBackend

from .conftest import Database, open_store
from .test_w3_command_producer import (
    HOST_CAPABILITIES,
    MASTER_KEY,
    SESSION_ID,
    TENANT_ID,
    _binding,
    _CommandEnvironment,
    install_w3_store,
    logical_records,
)


@pytest.fixture
def artifact_service():
    bearer = secrets.token_urlsafe(32)
    visits = []

    class Service(BaseHTTPRequestHandler):
        def do_HEAD(self):
            allowed = hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {bearer}")
            visits.append((self.path, allowed))
            if not allowed:
                self.send_response(403)
            elif self.path == "/redirect":
                self.send_response(307)
                self.send_header("Location", "/artifact")
            elif self.path == "/artifact":
                self.send_response(200)
                self.send_header("Content-Length", "8")
                self.flush_headers()
                split = len(bearer) // 2
                self.wfile.write(f"X-Private-Context: {bearer[:split]}".encode("ascii"))
                self.wfile.flush()
                self.wfile.write(f"{bearer[split:]}\r\n\r\n".encode("ascii"))
                return
            else:
                self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    with ThreadingHTTPServer(("127.0.0.1", 0), Service) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", bearer, visits
        finally:
            server.shutdown()
            thread.join(timeout=5)


class _ProbedMetadataProvider(ArtifactMetadataProvider):
    scope: _ArtifactScope | None = None

    def _submit_authorized(self, plan: Record, scope: _ArtifactScope, *, timeout: float) -> Definitive:
        self.scope = scope
        submit = super()._submit_authorized
        for changed in (
            replace(scope, principal=replace(scope.principal, tenant_id="other-tenant")),
            replace(scope, principal=replace(scope.principal, subject_id="other-actor")),
            replace(scope, principal=replace(scope.principal, subject_kind="user")),
            replace(scope, session_principal=replace(scope.session_principal, subject_id="other-session-owner")),
            replace(scope, session_id="other-session"),
            replace(scope, operation_id="other-operation"),
            replace(scope, attempt=scope.attempt + 1),
            replace(scope, environment_id="other-environment"),
            replace(scope, generation=scope.generation + 1),
            replace(scope, service="other-service"),
            replace(scope, action="other-action"),
        ):
            assert submit(plan, changed, timeout=timeout).result["error_code"] == "artifact_metadata_denied"
        payload = plan.payload
        payload["request"]["arguments"] = {"path": "/other-object", "url": "http://127.0.0.1/other"}
        assert submit(replace(plan, payload=payload), scope, timeout=timeout).result["error_code"] == "artifact_metadata_denied"
        return submit(plan, scope, timeout=timeout)


class _TemporarilyUnavailableAttachment(_CommandEnvironment):
    def __init__(self, binding, files):
        super().__init__(binding, files)
        self.ready = Event()
        self.unavailable = Event()

    def attach(self, descriptor, *, principal, session_id):
        if not self.ready.is_set():
            raise RuntimeError("authenticated attachment GET is unavailable")
        return super().attach(descriptor, principal=principal, session_id=session_id)

    def _attach_w3_command(self, descriptor, *, principal, session_id):
        if not self.ready.is_set():
            self.unavailable.set()
            raise RuntimeNotReady(500)
        return self.attach(descriptor, principal=principal, session_id=session_id)


def _unbound_tool(*_args):
    raise AssertionError("artifact metadata reached its local fallback")


@pytest.mark.persistent_store
@pytest.mark.parametrize(
    "mode", ["allowed", "wrong-actor", "unattached", "unsigned", "wrong-credential", "redirect", "attachment-retry"]
)
def test_public_artifact_metadata_checks_the_signed_turn_actor(
    database: Database, tmp_path: Path, mode: str, artifact_service, caplog: pytest.LogCaptureFixture
) -> None:
    _check_host_mediation(database, tmp_path, mode, artifact_service, caplog)


def _check_host_mediation(
    database: Database, tmp_path: Path, mode: str, artifact_service, caplog: pytest.LogCaptureFixture
) -> None:
    endpoint, bearer, visits = artifact_service
    caplog.set_level(logging.DEBUG, logger="vv_agent.session.kernel")
    binding = _binding()
    capabilities = binding.capabilities
    files = LocalWorkspaceBackend(tmp_path / "attached")
    retry_environment = _TemporarilyUnavailableAttachment(binding, files) if mode == "attachment-retry" else None
    environment = retry_environment or _CommandEnvironment(binding, files)
    provider = _ProbedMetadataProvider(
        principal=(TENANT_ID, "service", "test-host"),
        session_id=SESSION_ID,
        environment_id=capabilities.environment_id,
        generation=capabilities.generation,
        artifact_url=endpoint + ("/redirect" if mode == "redirect" else "/artifact"),
        bearer=secrets.token_urlsafe(32) if mode == "wrong-credential" else bearer,
    )
    tool = FunctionTool(
        name="artifact_metadata",
        description="Read metadata for the fixed artifact granted by the host.",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke=_unbound_tool,
    )
    agent = Agent("artifact-reader", "Read the approved artifact metadata.", model="scripted", tools=[tool])
    config = RunConfig(
        model_provider=ScriptedModelProvider.new(
            "scripted", "scripted", [LLMResponse("", [ToolCall("artifact-1", tool.name, {})]), LLMResponse("done")]
        ),
        tool_providers={tool.name: provider},
        tool_registry_factory=ToolRegistry,
    )

    def runtime_factory(store, agent, config, task, sid):
        runtime = driver.runtime(agent, config, task, session_id=sid, store=store)
        runtime.trusted_environment_binding = binding
        if mode != "unattached":
            runtime.environment_provider = environment
        return runtime

    install_w3_store(database)
    signer = Ed25519LedgerSigner("artifact-test", Ed25519PrivateKey.generate())
    with (
        open_store(database, allow_unsigned=mode == "unsigned") as store,
        closing(LocalKeyProvider(MASTER_KEY, state_path=tmp_path / "keys.sqlite")) as keys,
    ):
        if mode != "unsigned":
            store.configure_input_admission(signer)
        with closing(
            SessionDriver(
                store=store,
                content_key_provider=keys,
                runtime_factory=runtime_factory,
                worker_level=3,
                capabilities=HOST_CAPABILITIES,
            )
        ) as driver:
            requirements = static_session_requirements(
                agent, config, level=3, handler_version="1", extra_capabilities=HOST_CAPABILITIES
            )
            with driver.store.atomic() as tx:
                writer = SessionContentWriter.bind(tx, tenant_id=TENANT_ID, session_id=SESSION_ID)
                writer.create_session(
                    lambda content: SessionSpec(
                        SESSION_ID,
                        content.service_principal("test-host")[0],
                        content.put_json(str(tmp_path)).to_dict(),
                        attributes=content.put_json({}).to_dict(),
                        feature_level=2,
                        bootstrap=requirements,
                    ),
                    consumers=("events",),
                )
            actor = {
                "tenant_id": TENANT_ID,
                "subject_kind": "service",
                "subject_id": "different-host" if mode == "wrong-actor" else "test-host",
                "attributes": {"source": "authenticated-turn-ingress"},
            }
            handle = driver.start(SESSION_ID, agent, config, "inspect", input_id="initial", actor=actor)
            stream = handle.events()
            if retry_environment is not None:
                assert retry_environment.unavailable.wait(10), "worker did not observe typed attachment unavailability"
                deadline = monotonic() + 10
                pause = Event()
                while not (driver.store.next_drive_delay_ms(SESSION_ID) or 0) > 0:
                    assert monotonic() < deadline, "worker did not schedule another drive"
                    pause.wait(0.02)
                records = logical_records(driver.store)
                (pending,) = [
                    record
                    for record in records
                    if record.kind == "op_planned" and record.payload["provider_binding"] == tool.name
                ]
                assert provider.scope is None and not visits and not environment.scopes
                assert [record.kind for record in records if record.operation_id == pending.operation_id] == ["op_planned"]
                retry_environment.ready.set()
            run = handle.result(timeout=30)
            events = list(stream)
            result = run.raw_result.cycles[0].tool_results[0]
            retained_actor = driver.store.read_input(SESSION_ID, "initial")
            assert retained_actor is not None
            assert (retained_actor.item.admission_proof is not None) == (mode != "unsigned")
            rows = driver.store.read(SESSION_ID).records
            records = logical_records(driver.store)
            (completed,) = [
                record for record in records if record.kind == "op_completed" and record.payload["provider_binding"] == tool.name
            ]
            durable_result = completed.payload["result"]
            if retry_environment is not None:
                assert (completed.operation_id, completed.attempt) == (pending.operation_id, pending.attempt)
                assert [record.kind for record in records if record.operation_id == pending.operation_id] == [
                    "op_planned",
                    "op_started",
                    "op_completed",
                ]

    if mode in {"wrong-actor", "unattached", "unsigned"}:
        assert result.error_code == "artifact_metadata_denied"
        assert provider.scope is None and not visits and not environment.scopes
    else:
        assert provider.scope is not None
        assert provider.scope.principal.to_dict() == retained_actor.item.actor
        assert provider.scope.principal.to_dict() != rows[0].record.payload["principal"]
        assert provider.scope.session_principal.to_dict() == rows[0].record.payload["principal"]
        assert environment.scopes == [(provider.scope.session_principal, SESSION_ID)]
        assert visits == [("/redirect" if mode == "redirect" else "/artifact", mode != "wrong-credential")]
        if mode in {"allowed", "attachment-retry"}:
            assert json.loads(result.content) == {"exists": True, "size_bytes": 8}
        else:
            assert result.error_code == "artifact_metadata_unavailable"
    assert any(isinstance(event, ToolCallCompletedEvent) and event.tool_name == tool.name for event in events)
    assert durable_result["content"] == result.content
    assert any(record.msg == "session transaction phase" for record in caplog.records)
    credential_withheld = (
        all(bearer.encode() not in row.record.encode() for row in rows)
        and bearer not in json.dumps(durable_result)
        and bearer not in json.dumps([event.to_dict() for event in events])
        and bearer not in caplog.text
    )
    assert credential_withheld


@pytest.mark.skipif(os.environ.get("VV_AGENT_W3_DOCKER_PROBE") != "1", reason="requires an isolated local Docker probe")
def test_w3_artifact_metadata_credential_stays_outside_the_command_container(
    tmp_path: Path, artifact_service, record_property, caplog: pytest.LogCaptureFixture
) -> None:
    _, bearer, _ = artifact_service
    host_only = tmp_path / "host-only-credential"
    host_only.write_text(bearer, encoding="ascii")
    host_only.chmod(0o600)
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o755)
    (workspace / "readable.txt").write_text("workspace probe", encoding="ascii")

    script = dedent("""\
        import hashlib
        import sys
        from pathlib import Path

        expected, size = sys.argv[1], int(sys.argv[2])
        assert Path('/workspace/readable.txt').read_text() == 'workspace probe'
        assert not Path('/workspace/host-only-credential').exists()
        files = [
            '/proc/self/environ', '/proc/self/cmdline', '/proc/self/mountinfo',
            '/proc/1/environ', '/etc/hosts', '/etc/hostname', '/etc/resolv.conf', '/workspace/readable.txt',
        ]
        for path in files:
            with open(path, 'rb') as source:
                content = source.read(128 * 1024 + 1)
            assert len(content) <= 128 * 1024
            assert all(hashlib.sha256(content[i:i + size]).hexdigest() != expected for i in range(len(content) - size + 1))
        print('isolated credential read probe passed')
        """)
    runtime = os.environ.get("VV_AGENT_W3_DOCKER_RUNTIME", "runc")
    assert runtime in {"runc", "runsc"}
    memory_mib, pids = (256, 256) if runtime == "runsc" else (64, 16)
    created = subprocess.run(
        [
            "docker",
            "create",
            "--pull=never",
            "--interactive",
            f"--runtime={runtime}",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user=65534:65534",
            f"--pids-limit={pids}",
            f"--memory={memory_mib}m",
            f"--memory-swap={memory_mib}m",
            "--cpus=0.25",
            "--log-driver=none",
            "--mount",
            f"type=bind,src={workspace},dst=/workspace,readonly",
            "python:3.14-slim",
            "python",
            "-",
            hashlib.sha256(bearer.encode()).hexdigest(),
            str(len(bearer)),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    container = created.stdout.strip()
    try:
        inspected = subprocess.run(["docker", "inspect", container], capture_output=True, text=True, check=True, timeout=10)
        (state,) = json.loads(inspected.stdout)
        expected = {
            "Runtime": runtime,
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges"],
            "PidsLimit": pids,
            "Memory": memory_mib << 20,
            "MemorySwap": memory_mib << 20,
            "NanoCpus": 250_000_000,
            "LogConfig": {"Type": "none", "Config": {}},
        }
        policy = {key: state["HostConfig"][key] for key in expected}
        assert policy == expected
        assert state["Config"]["User"] == "65534:65534"
        assert [(mount["Type"], mount["Source"], mount["Destination"], mount["RW"]) for mount in state["Mounts"]] == [
            ("bind", str(workspace), "/workspace", False)
        ]
        record_property("docker_probe_policy", json.dumps(policy | {"Image": state["Image"]}, sort_keys=True))
        output = subprocess.run(
            ["docker", "start", "--attach", "--interactive", container],
            input=script,
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
        assert output.stdout.strip() == "isolated credential read probe passed"
    finally:
        subprocess.run(["docker", "rm", "--force", "--volumes", container], capture_output=True, check=True, timeout=10)
    _check_host_mediation(tmp_path / "s1.sqlite", tmp_path, "allowed", artifact_service, caplog)
