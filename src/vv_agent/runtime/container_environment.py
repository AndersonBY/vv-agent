"""Host-authorized Docker execution for one network-isolated workspace."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

from vv_agent.kernel._canonical_json import canonical_json_sha256
from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_planning import W3_DEFAULT_OUTPUT_BYTES
from vv_agent.runtime.local_environment._processes import run_bounded_process
from vv_agent.session.environments import CommandSpec, EnvironmentCapabilities, IsolationMode, NetworkMode, StdinMode
from vv_agent.session.runtime import TrustedEnvironmentBinding
from vv_agent.workspace.base import WorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend

_WORKSPACE = PurePosixPath("/workspace")
_ISOLATION_ARGS = (
    "--privileged=false",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--read-only",
    "--pids-limit=32",
    "--cpus=0.5",
    "--memory=256m",
    "--memory-swap=256m",
    "--log-driver=none",
)
_EXPECTED_ISOLATION = {
    "Privileged": False,
    "CapDrop": ["ALL"],
    "SecurityOpt": ["no-new-privileges"],
    "ReadonlyRootfs": True,
    "PidsLimit": 32,
    "NanoCpus": 500_000_000,
    "Memory": 268_435_456,
    "MemorySwap": 268_435_456,
    "LogConfig": {"Type": "none", "Config": {}},
}
_ENGINE_LIMITS = "{{.MemoryLimit}} {{.SwapLimit}} {{.CPUCfsPeriod}} {{.CPUCfsQuota}} {{.PidsLimit}}"
_ENGINE_TIMEOUT = 10
_ENGINE_OUTPUT_BYTES = 16_384


class ContainerEnvironmentError(ValueError):
    """The configured container cannot satisfy the authorized execution binding."""


@dataclass(frozen=True, slots=True)
class ContainerCommandResult:
    exit_code: int
    output: bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class ContainerEnvironment:
    """An explicitly selected Docker attachment. It owns no durable executor."""

    docker: Path
    socket: Path
    image_id: str
    workspace: Path
    principal: Principal
    session_id: str
    environment_id: str
    generation: int
    network: NetworkMode
    network_policy_ref_digest: str | None = None
    isolation_policy_ref_digest: str | None = None
    capabilities: EnvironmentCapabilities = field(init=False)
    files: WorkspaceBackend = field(init=False)

    def __post_init__(self) -> None:
        if self.network is not NetworkMode.NONE:
            raise ContainerEnvironmentError("this Docker adapter only enforces network=none; allowlist is unsupported")
        if not self.docker.is_absolute() or not self.docker.is_file() or not os.access(self.docker, os.X_OK):
            raise ContainerEnvironmentError("configure an absolute Docker executable")
        if not self.socket.is_absolute() or not self.socket.is_socket():
            raise ContainerEnvironmentError("configure an available local Docker UNIX socket")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", self.image_id) is None:
            raise ContainerEnvironmentError("configure a full local Docker image ID")
        workspace = self.workspace.resolve()
        if not workspace.is_dir() or workspace == Path(workspace.anchor) or any(char in str(workspace) for char in ',"\r\n'):
            raise ContainerEnvironmentError("configure a workspace directory suitable for a single Docker bind mount")
        if type(self.principal) is not Principal or not self.session_id:
            raise ContainerEnvironmentError("configure the workspace principal and session")
        object.__setattr__(self, "workspace", workspace)
        object.__setattr__(self, "files", LocalWorkspaceBackend(workspace))
        object.__setattr__(
            self,
            "capabilities",
            EnvironmentCapabilities.create(
                environment_id=self.environment_id,
                generation=self.generation,
                isolation=IsolationMode.CONTAINER,
                network=self.network,
                enforces_network_policy=True,
                enforces_resource_limits=False,
                persistent=False,
                environment_capabilities=("command.execute", "filesystem.workspace", "network.deny"),
                network_policy_ref_digest=self.network_policy_ref_digest,
                isolation_policy_ref_digest=self.isolation_policy_ref_digest,
            ),
        )

    @property
    def descriptor(self) -> dict[str, str]:
        return {
            "engine": "docker",
            "environment_id": self.environment_id,
            "image_id": self.image_id,
            "workspace": str(_WORKSPACE),
        }

    @property
    def operational_policy(self) -> dict[str, str]:
        return {
            "network_policy_digest": canonical_json_sha256({"network": self.network.value}),
            "isolation_policy_digest": canonical_json_sha256({"isolation": "container", "flags": _ISOLATION_ARGS}),
        }

    def turn_binding(self) -> TrustedEnvironmentBinding:
        return TrustedEnvironmentBinding(self.capabilities, self.descriptor, self.operational_policy)

    def attach(self, descriptor: dict, *, principal: Principal, session_id: str) -> ContainerEnvironment:
        if principal != self.principal or session_id != self.session_id or descriptor != self.descriptor:
            raise ContainerEnvironmentError("the caller is not authorized for this container workspace")
        return self

    def run(
        self,
        command: CommandSpec,
        *,
        binding: TrustedEnvironmentBinding,
        principal: Principal,
        session_id: str,
    ) -> ContainerCommandResult:
        self.attach(binding.descriptor, principal=principal, session_id=session_id)
        if binding != self.turn_binding():
            raise ContainerEnvironmentError("the container differs from the frozen turn binding")
        if command.stdin_mode is not StdinMode.NONE or command.secret_ref_names:
            raise ContainerEnvironmentError("this Docker adapter does not supply stdin or secret references")
        if command.output_bytes > W3_DEFAULT_OUTPUT_BYTES or command.wall_time_ms > 86_400_000:
            raise ContainerEnvironmentError("command requests limits beyond this Docker adapter's supported bounds")
        directory = PurePosixPath(command.cwd)
        if not directory.is_relative_to(_WORKSPACE) or ".." in directory.parts:
            raise ContainerEnvironmentError("command directory is outside the mounted workspace")
        command_argv = command.argv or ("/bin/sh", "-c", command.command_text)

        # Avoid applying the host user's Docker proxy, credential or context configuration to this command.
        with TemporaryDirectory(prefix="vv-agent-docker-") as config:
            client = [str(self.docker), "--host", f"unix://{self.socket}", "--config", config]
            if self._engine(client, "info", "--format", _ENGINE_LIMITS).split() != [b"true"] * 5:
                raise ContainerEnvironmentError("Docker cannot enforce the configured CPU, memory, swap and PID limits")
            name = f"vv-agent-{uuid4().hex}"
            create = (
                "create",
                "--pull=never",
                "--name",
                name,
                "--network",
                self.network.value,
                *_ISOLATION_ARGS,
                "--mount",
                f"type=bind,source={self.workspace},target={_WORKSPACE}",
                "--workdir",
                str(directory),
                f"--user={os.getuid()}:{os.getgid()}",
                f"--entrypoint={command_argv[0]}",
                self.image_id,
                *command_argv[1:],
            )
            try:
                container_id = self._engine(client, *create).decode("ascii").strip()
                if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
                    raise ContainerEnvironmentError("Docker did not confirm the new container identity")
                environment = self._engine(
                    client,
                    "inspect",
                    "--format",
                    "{{json .HostConfig}}\n{{json .Mounts}}\n{{json .Image}}",
                    container_id,
                )
                host, mounts, image = (json.loads(value) for value in environment.splitlines())
                if (
                    host["NetworkMode"] != self.network.value
                    or any(host.get(key) != value for key, value in _EXPECTED_ISOLATION.items())
                    or image != self.image_id
                    or len(mounts) != 1
                    or (mounts[0]["Type"], mounts[0]["Source"], mounts[0]["Destination"])
                    != ("bind", str(self.workspace), str(_WORKSPACE))
                ):
                    raise ContainerEnvironmentError("Docker did not install the frozen container policy")
                exit_code, output = run_bounded_process(
                    [*client, "start", "--attach", container_id],
                    cwd=self.workspace,
                    timeout_seconds=command.wall_time_ms / 1000,
                    output_bytes=command.output_bytes,
                )
                state = json.loads(self._engine(client, "inspect", "--format", "{{json .State}}", container_id))
                if state["Status"] != "exited" or state["ExitCode"] != exit_code or state["Error"]:
                    raise ContainerEnvironmentError("Docker did not confirm the command's terminal outcome")
                return ContainerCommandResult(exit_code, output)
            finally:
                self._remove_container(client, name)

    def _engine(self, client: list[str], *arguments: str) -> bytes:
        code, output = run_bounded_process(
            [*client, *arguments], cwd=self.workspace, timeout_seconds=_ENGINE_TIMEOUT, output_bytes=_ENGINE_OUTPUT_BYTES
        )
        if code:
            raise ContainerEnvironmentError(f"Docker {arguments[0]} did not complete")
        return output

    def _remove_container(self, client: list[str], name: str) -> None:
        code, _ = run_bounded_process(
            [*client, "rm", "--force", "--volumes", name],
            cwd=self.workspace,
            timeout_seconds=_ENGINE_TIMEOUT,
            output_bytes=_ENGINE_OUTPUT_BYTES,
        )
        if code and self._engine(client, "container", "ls", "--all", "--filter", f"name=^/{name}$", "--quiet").strip():
            raise ContainerEnvironmentError("Docker did not confirm container removal")
