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
from vv_agent.session.environments import IsolationMode, NetworkMode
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
import http.client, json, os, sys, time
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

print(json.dumps({"outcome": outcome, "interfaces": sorted(os.listdir("/sys/class/net"))}), flush=True)
if len(sys.argv) > 2:
    Path("ready").touch()
    for _ in range(100):
        if Path("release").exists():
            break
        time.sleep(0.1)
    else:
        raise SystemExit("waiting for host inspection timed out")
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
                with environment.start_process(("python", "-V"), binding=candidate, principal=principal, session_id=session):
                    raise AssertionError("environment started outside the frozen policy or session")
            except ContainerEnvironmentError:
                pass
        try:
            replace(environment, network=NetworkMode.ALLOWLIST)
        except ContainerEnvironmentError as exc:
            assert "allowlist" in str(exc)
        else:
            raise AssertionError("adapter accepted an unenforceable allowlist")

        docker("network", "create", "--internal", network)
        isolated_name = ""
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

            with environment.start_process(
                ("python", "-c", _PROBE, target, "inspect"), binding=binding, principal=principal, session_id="probe"
            ) as captured:
                deadline = time.monotonic() + 8
                while not (workspace / "ready").is_file():
                    assert captured.process.poll() is None, captured.output_path.read_text()
                    assert time.monotonic() < deadline, "isolated container did not reach inspection cut"
                    time.sleep(0.02)
                candidates = docker("container", "ls", "--filter", "name=^/vv-agent-", "--quiet").splitlines()
                containers = json.loads(docker("inspect", *candidates))
                (actual,) = (
                    container
                    for container in containers
                    if any(mount["Source"] == str(workspace) for mount in container["Mounts"])
                )
                isolated_name = actual["Name"].lstrip("/")
                settings = actual["HostConfig"]
                assert settings["NetworkMode"] == binding.capabilities.network.value
                assert settings["Privileged"] is False
                assert settings["CapDrop"] == ["ALL"] and settings["SecurityOpt"] == ["no-new-privileges"]
                assert actual["Image"] == args.image_id
                (mount,) = actual["Mounts"]
                assert (mount["Type"], mount["Source"], mount["Destination"]) == ("bind", str(workspace), "/workspace")
                (workspace / "release").touch()
                assert captured.process.wait(timeout=8) == 0, captured.output_path.read_text()
                isolated = json.loads(captured.output_path.read_text())
                assert isolated["interfaces"] == ["lo"] and isolated["outcome"].startswith("blocked:")
            assert docker("container", "ls", "--all", "--filter", f"name=^/{isolated_name}$", "--quiet") == ""
        finally:
            docker("container", "rm", "--force", service, control_name, check=False)
            docker("network", "rm", network)
        print(json.dumps({"image_id": args.image_id, "control": control, "isolated": isolated, "cleaned": True}, sort_keys=True))


if __name__ == "__main__":
    main()
