"""Exercise a Docker attachment against an HTTP service on a disposable internal network."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import cast
from uuid import uuid4

from vv_agent.kernel._content import ContentLabels, ContentRef, Principal
from vv_agent.runtime.container_environment import ContainerEnvironment, ContainerEnvironmentError
from vv_agent.runtime.local_environment._processes import ProcessOutputLimitExceeded
from vv_agent.session.environments import CommandSpec, IsolationMode, NetworkMode, StdinMode
from vv_agent.session.runtime import EnvironmentProvider, InvalidTrustedEnvironmentBinding, Runtime

_SERVER = """
from http.server import BaseHTTPRequestHandler, HTTPServer

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == "/health"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"vv-agent-docker-control")

HTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
"""

_PROBE = """
import http.client, json, os, sys
from pathlib import Path

connection = http.client.HTTPConnection(sys.argv[1], 8080, timeout=1)
try:
    connection.request("GET", "/health")
    response = connection.getresponse()
    assert response.status == 200 and response.read() == b"vv-agent-docker-control"
    outcome = "reachable"
except OSError as error:
    outcome = f"blocked:{type(error).__name__}:{error.errno}"
finally:
    connection.close()

receipt = {"outcome": outcome, "interfaces": sorted(os.listdir("/sys/class/net"))}
if len(sys.argv) > 2:
    cgroup = Path("/sys/fs/cgroup")
    receipt["cgroup"] = {
        name: (cgroup / name).read_text().strip() for name in ("cpu.max", "memory.max", "memory.swap.max", "pids.max")
    }
print(json.dumps(receipt), flush=True)
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--image-id", required=True)
    args = parser.parse_args()
    principal = Principal("ew-a9", "probe", "user", ContentRef("probe", "0" * 64, 0, "fixture", ContentLabels()))
    suffix = uuid4().hex[:12]
    network = f"vv-agent-probe-network-{suffix}"
    service = f"vv-agent-probe-service-{suffix}"
    control_name = f"vv-agent-probe-client-{suffix}"
    with TemporaryDirectory(prefix="vv-agent-ew-a9-") as tmp:
        workspace = Path(tmp) / "workspace"
        workspace.mkdir()
        config = Path(tmp) / "config"
        config.mkdir()
        client = [str(args.docker), "--host", f"unix://{args.socket}", "--config", str(config)]

        def docker(*arguments: str, check: bool = True) -> str:
            result = subprocess.run([*client, *arguments], env={}, capture_output=True, text=True, timeout=20, check=check)
            return result.stdout.strip()

        environment = ContainerEnvironment(
            docker=args.docker,
            socket=args.socket,
            image_id=args.image_id,
            workspace=workspace,
            principal=principal,
            session_id="probe",
            environment_id="ew-a9-probe",
            generation=1,
            network=NetworkMode.NONE,
        )
        binding = environment.turn_binding()
        provider: EnvironmentProvider = environment
        runtime = cast(Runtime, SimpleNamespace(environment_provider=provider))
        assert Runtime.attach_turn_environment(runtime, binding, principal=principal, session_id="probe") is environment
        assert binding.capabilities.isolation is IsolationMode.CONTAINER
        assert binding.capabilities.network is NetworkMode.NONE and binding.capabilities.enforces_network_policy
        assert not binding.capabilities.enforces_resource_limits and not binding.capabilities.persistent
        stale = replace(binding, operational_policy={**binding.operational_policy, "network_policy_digest": "0" * 64})
        for candidate, session in ((stale, "probe"), (binding, "other-session")):
            try:
                Runtime.attach_turn_environment(runtime, candidate, principal=principal, session_id=session)
            except InvalidTrustedEnvironmentBinding:
                pass
            else:
                raise AssertionError("runtime attached outside the frozen policy or session")
            try:
                environment.run(
                    CommandSpec("python -V", ("python", "-V"), "/workspace", None, StdinMode.NONE, (), 5000, 128),
                    binding=candidate,
                    principal=principal,
                    session_id=session,
                )
            except ContainerEnvironmentError:
                pass
            else:
                raise AssertionError("environment started outside the frozen policy or session")
        try:
            replace(environment, network=NetworkMode.ALLOWLIST)
        except ContainerEnvironmentError as exc:
            assert "allowlist" in str(exc)
        else:
            raise AssertionError("adapter accepted an unenforceable allowlist")

        docker("network", "create", "--internal", network)
        try:
            docker(
                "run",
                "--detach",
                "--rm",
                "--pull=never",
                "--name",
                service,
                "--network",
                network,
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--user=65534:65534",
                "--entrypoint=python",
                args.image_id,
                "-u",
                "-c",
                _SERVER,
            )
            service_info = json.loads(docker("inspect", service))[0]
            target = service_info["NetworkSettings"]["Networks"][network]["IPAddress"]
            assert target
            for _ in range(5):
                control = json.loads(
                    docker(
                        "run",
                        "--rm",
                        "--pull=never",
                        "--name",
                        control_name,
                        "--network",
                        network,
                        "--cap-drop=ALL",
                        "--security-opt=no-new-privileges",
                        "--user=65534:65534",
                        "--entrypoint=python",
                        args.image_id,
                        "-c",
                        _PROBE,
                        target,
                    )
                )
                if control["outcome"] == "reachable":
                    break
                time.sleep(0.1)
            else:
                raise AssertionError("the control container could not reach the fixed test service")

            def run(*command: str, wall_time_ms: int = 5000, output_bytes: int = 2048):
                return environment.run(
                    CommandSpec(command[0], command, "/workspace", None, StdinMode.NONE, (), wall_time_ms, output_bytes),
                    binding=binding,
                    principal=principal,
                    session_id="probe",
                )

            result = run("python", "-c", _PROBE, target, "inspect")
            assert result.exit_code == 0, result.output
            isolated = json.loads(result.output)
            assert isolated["interfaces"] == ["lo"] and isolated["outcome"].startswith("blocked:")
            limits = isolated["cgroup"]
            quota, period = map(int, limits["cpu.max"].split())
            assert quota * 2 == period
            assert limits["memory.max"] == "268435456" and limits["memory.swap.max"] == "0" and limits["pids.max"] == "32"
            result = run("python", "-c", "import sys; sys.stdout.buffer.write(b'x' * 16); sys.exit(7)", output_bytes=16)
            assert (result.exit_code, result.output) == (7, b"x" * 16)
            try:
                run("python", "-c", "import sys; sys.stdout.buffer.write(b'x' * 1048576)", output_bytes=16)
            except ProcessOutputLimitExceeded:
                pass
            else:
                raise AssertionError("oversize output was accepted")
            try:
                run(
                    "python",
                    "-c",
                    "import pathlib, time; pathlib.Path('wall-started').touch(); time.sleep(30)",
                    wall_time_ms=1000,
                )
            except TimeoutError:
                pass
            else:
                raise AssertionError("command survived its wall-time budget")
            assert (workspace / "wall-started").is_file()
            candidates = docker("container", "ls", "--all", "--filter", "name=^/vv-agent-", "--quiet").splitlines()
            if candidates:
                containers = json.loads(docker("inspect", *candidates))
                assert not any(mount["Source"] == str(workspace) for container in containers for mount in container["Mounts"])
        finally:
            docker("container", "rm", "--force", service, control_name, check=False)
            docker("network", "rm", network)
        print(
            json.dumps(
                {
                    "image_id": args.image_id,
                    "control": control,
                    "isolated": isolated,
                    "cleaned": True,
                    "exact_output_and_exit": {"bytes": 16, "exit_code": 7},
                    "overflow_rejected": True,
                    "running_command_timed_out": True,
                },
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
