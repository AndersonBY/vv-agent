"""Host-authorized Docker execution for one network-isolated workspace."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from uuid import uuid4

from vv_agent.kernel._canonical_json import canonical_json_sha256
from vv_agent.kernel._content import Principal
from vv_agent.runtime.local_environment._processes import (
    CapturedProcess,
    kill_process_tree,
    read_captured_output,
    remove_captured_output,
    start_captured_process,
)
from vv_agent.session.environments import EnvironmentCapabilities, IsolationMode, NetworkMode
from vv_agent.session.runtime import TrustedEnvironmentBinding
from vv_agent.workspace.base import WorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend

_WORKSPACE = PurePosixPath("/workspace")
_ISOLATION_ARGS = ("--privileged=false", "--cap-drop=ALL", "--security-opt=no-new-privileges")
_ENGINE_TIMEOUT = 10


class ContainerEnvironmentError(ValueError):
    """The configured container cannot satisfy the authorized execution binding."""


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

    @contextmanager
    def start_process(
        self,
        command: Sequence[str],
        *,
        binding: TrustedEnvironmentBinding,
        principal: Principal,
        session_id: str,
        cwd: str = "/workspace",
    ) -> Iterator[CapturedProcess]:
        self.attach(binding.descriptor, principal=principal, session_id=session_id)
        if binding != self.turn_binding():
            raise ContainerEnvironmentError("the container differs from the frozen turn binding")
        if isinstance(command, str) or not command or any(not isinstance(arg, str) or "\x00" in arg for arg in command):
            raise ContainerEnvironmentError("command must be an argv vector")
        if not command[0]:
            raise ContainerEnvironmentError("command requires a non-empty executable")
        directory = PurePosixPath(cwd)
        if not directory.is_relative_to(_WORKSPACE) or ".." in directory.parts:
            raise ContainerEnvironmentError("command directory is outside the mounted workspace")

        # Avoid applying the host user's Docker proxy, credential or context configuration to this command.
        with TemporaryDirectory(prefix="vv-agent-docker-") as config:
            client = [str(self.docker), "--host", f"unix://{self.socket}", "--config", config]
            name = f"vv-agent-{uuid4().hex}"
            argv = [
                *client,
                "run",
                "--rm",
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
                f"--entrypoint={command[0]}",
                self.image_id,
                *command[1:],
            ]
            capture = start_captured_process(argv, cwd=self.workspace, env={})
            try:
                yield capture
            finally:
                try:
                    if capture.process.poll() is None and not kill_process_tree(capture.process):
                        raise ContainerEnvironmentError("the Docker client did not confirm termination")
                finally:
                    try:
                        self._remove_container(client, name)
                    finally:
                        remove_captured_output(capture.output_path)

    def _remove_container(self, client: list[str], name: str) -> None:
        cleanup = start_captured_process([*client, "rm", "--force", name], cwd=self.workspace, env={})
        try:
            if cleanup.process.wait(timeout=_ENGINE_TIMEOUT) != 0:
                response = read_captured_output(cleanup.output_path, limit_chars=1024)
                if response.strip() != f"Error response from daemon: No such container: {name}":
                    raise ContainerEnvironmentError("Docker did not confirm container removal")
        finally:
            if cleanup.process.poll() is None:
                kill_process_tree(cleanup.process)
            remove_captured_output(cleanup.output_path)
