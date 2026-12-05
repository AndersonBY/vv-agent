"""Host-authorized Docker execution for one network-isolated workspace."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

from vv_agent.kernel._canonical_json import canonical_json_sha256
from vv_agent.kernel._content import Principal
from vv_agent.kernel._driver_planning import W3_DEFAULT_OUTPUT_BYTES
from vv_agent.runtime.container_network_policy import ContainerNetworkPolicy, ContainerNetworkPolicyError
from vv_agent.runtime.local_environment._processes import run_bounded_process
from vv_agent.session.environments import CommandSpec, EnvironmentCapabilities, IsolationMode, NetworkMode, StdinMode
from vv_agent.session.runtime import TrustedEnvironmentBinding
from vv_agent.workspace.base import WorkspaceBackend
from vv_agent.workspace.local import LocalWorkspaceBackend

_WORKSPACE = PurePosixPath("/workspace")
_CONTAINER_SECURITY_ARGS = (
    "--privileged=false",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges",
    "--read-only",
)
_ISOLATION_ARGS = (
    *_CONTAINER_SECURITY_ARGS,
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
_ALLOCATION_LABEL = "vv-agent.w3-network-allocation"
_ANCHOR_ENV = "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
_ANCHOR_ENTRYPOINT = "/bin/sleep"
_ANCHOR_ARG = "2147483647"
_ANCHOR_LIMITS = ("--pids-limit=8", "--cpus=0.25", "--memory=64m", "--memory-swap=64m")
_ANCHOR_ISOLATION = {
    **_EXPECTED_ISOLATION,
    "PidsLimit": 8,
    "NanoCpus": 250_000_000,
    "Memory": 67_108_864,
    "MemorySwap": 67_108_864,
}
_NFT = "/usr/sbin/nft"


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
    allowlist: ContainerNetworkPolicy | None = None
    network_policy_ref_digest: str | None = None
    isolation_policy_ref_digest: str | None = None
    capabilities: EnvironmentCapabilities = field(init=False)
    files: WorkspaceBackend = field(init=False)

    def __post_init__(self) -> None:
        if self.network is NetworkMode.ALLOWLIST:
            if type(self.allowlist) is not ContainerNetworkPolicy:
                raise ContainerEnvironmentError("configure a trusted Docker allowlist policy")
        elif self.network is not NetworkMode.NONE or self.allowlist is not None:
            raise ContainerEnvironmentError("configure either Docker network=none or an enforced allowlist")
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
                environment_capabilities=(
                    "command.execute",
                    "filesystem.workspace",
                    "network.allowlist" if self.allowlist else "network.deny",
                ),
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
        network_document = self.allowlist.document() if self.allowlist else {"network": self.network.value}
        return {
            "network_policy_digest": canonical_json_sha256(network_document),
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
            allocation = uuid4().hex
            name = f"vv-agent-{allocation}"
            if self.allowlist is not None:
                return self._run_on_allowlist(client, command, directory, command_argv, name, allocation, self.allowlist)
            return self._run_container(client, command, directory, command_argv, name, network=self.network.value)

    def _run_on_allowlist(
        self,
        client: list[str],
        command: CommandSpec,
        directory: PurePosixPath,
        command_argv: tuple[str, ...],
        name: str,
        allocation: str,
        policy: ContainerNetworkPolicy,
    ) -> ContainerCommandResult:
        anchor_name = f"vv-agent-network-{allocation}"
        allocation_label = f"{_ALLOCATION_LABEL}={allocation}"
        try:
            self._verify_bridge(client, policy)
            anchor_id = self._container_id(
                self._engine(
                    client,
                    "create",
                    "--pull=never",
                    "--name",
                    anchor_name,
                    "--label",
                    allocation_label,
                    "--runtime=runc",
                    "--network",
                    policy.bridge_id,
                    "--dns",
                    "127.0.0.1",
                    "--ipc=private",
                    "--restart=no",
                    "--no-healthcheck",
                    "--user=0:0",
                    *_CONTAINER_SECURITY_ARGS,
                    *_ANCHOR_LIMITS,
                    "--log-driver=none",
                    "--cap-add=NET_ADMIN",
                    f"--entrypoint={_ANCHOR_ENTRYPOINT}",
                    policy.anchor_image_id,
                    _ANCHOR_ARG,
                )
            )
            self._verify_anchor(client, anchor_id, policy, running=False)
            self._engine(client, "start", anchor_id)
            identity = self._verify_anchor(client, anchor_id, policy, running=True)
            self._engine(client, "exec", anchor_id, _NFT, policy.nft_transaction())
            self._verify_allowlist(client, anchor_id, policy, identity)
            return self._run_container(
                client,
                command,
                directory,
                command_argv,
                name,
                network=f"container:{anchor_id}",
                allowlist_attachment=(policy, anchor_id, identity, allocation_label),
            )
        finally:
            self._remove_owned_container(client, anchor_name, allocation_label)

    def _run_container(
        self,
        client: list[str],
        command: CommandSpec,
        directory: PurePosixPath,
        command_argv: tuple[str, ...],
        name: str,
        *,
        network: str,
        allowlist_attachment: tuple[ContainerNetworkPolicy, str, tuple[Any, ...], str] | None = None,
    ) -> ContainerCommandResult:
        extra_args = (
            ("--runtime=runc", "--ipc=private", "--no-healthcheck", "--label", allowlist_attachment[3])
            if allowlist_attachment is not None
            else ()
        )
        try:
            create = (
                "create",
                "--pull=never",
                "--name",
                name,
                "--network",
                network,
                *extra_args,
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
            container_id = self._container_id(self._engine(client, *create))
            environment = self._engine(
                client,
                "inspect",
                "--format",
                "{{json .HostConfig}}\n{{json .Mounts}}\n{{json .Image}}\n{{json .State}}",
                container_id,
            )
            host, mounts, image, state = (json.loads(value) for value in environment.splitlines())
            if (
                state.get("Status") != "created"
                or host["NetworkMode"] != network
                or any(host.get(key) != value for key, value in _EXPECTED_ISOLATION.items())
                or image != self.image_id
                or len(mounts) != 1
                or (mounts[0]["Type"], mounts[0]["Source"], mounts[0]["Destination"])
                != ("bind", str(self.workspace), str(_WORKSPACE))
            ):
                raise ContainerEnvironmentError("Docker did not install the frozen container policy")
            if allowlist_attachment is not None:
                if (
                    host.get("Runtime") != "runc"
                    or host.get("IpcMode") != "private"
                    or any(host.get(key) for key in ("CapAdd", "Devices", "DeviceRequests", "DeviceCgroupRules", "PidMode"))
                ):
                    raise ContainerEnvironmentError("Docker did not enforce the allowlist workload isolation")
                policy, anchor_id, identity, _ = allowlist_attachment
                self._verify_allowlist(client, anchor_id, policy, identity)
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
            if allowlist_attachment is None:
                self._remove_container(client, name)
            else:
                self._remove_owned_container(client, name, allowlist_attachment[3])

    @staticmethod
    def _container_id(result: bytes) -> str:
        container_id = result.decode("ascii").strip()
        if re.fullmatch(r"[0-9a-f]{64}", container_id) is None:
            raise ContainerEnvironmentError("Docker did not confirm the new container identity")
        return container_id

    def _verify_bridge(self, client: list[str], policy: ContainerNetworkPolicy) -> None:
        inspected = self._engine(client, "network", "inspect", "--format", "{{json .}}", policy.bridge_id)
        try:
            policy.check_bridge(json.loads(inspected))
        except ContainerNetworkPolicyError as exc:
            raise ContainerEnvironmentError(str(exc)) from exc

    def _verify_anchor(
        self,
        client: list[str],
        anchor_id: str,
        policy: ContainerNetworkPolicy,
        *,
        running: bool,
    ) -> tuple[Any, ...]:
        details = json.loads(self._engine(client, "inspect", "--format", "{{json .}}", anchor_id))
        host, config, state = details["HostConfig"], details["Config"], details["State"]
        if (
            details.get("Id") != anchor_id
            or details.get("Image") != policy.anchor_image_id
            or details.get("Mounts") != []
            or state.get("Status") != ("running" if running else "created")
            or host.get("NetworkMode") not in {policy.bridge_id, "bridge"}
            or host.get("Runtime") != "runc"
            or host.get("IpcMode") != "private"
            or host.get("CapAdd") not in (["NET_ADMIN"], ["CAP_NET_ADMIN"])
            or host.get("Dns") != ["127.0.0.1"]
            or host.get("RestartPolicy", {}).get("Name") != "no"
            or any(host.get(key) for key in ("Devices", "DeviceRequests", "DeviceCgroupRules", "PidMode", "PortBindings"))
            or any(host.get(key) != value for key, value in _ANCHOR_ISOLATION.items())
            or config.get("Entrypoint") != [_ANCHOR_ENTRYPOINT]
            or config.get("Cmd") != [_ANCHOR_ARG]
            or config.get("User") != "0:0"
            or config.get("Healthcheck", {}).get("Test") != ["NONE"]
            or any(value != _ANCHOR_ENV for value in config.get("Env") or ())
        ):
            raise ContainerEnvironmentError("Docker did not confirm the trusted allowlist anchor configuration")
        if not running:
            return ()
        network = details["NetworkSettings"]
        bridges = network.get("Networks") or {}
        if (
            set(bridges) != {"bridge"}
            or bridges["bridge"].get("NetworkID") != policy.bridge_id
            or bridges["bridge"].get("GlobalIPv6Address")
            or not bridges["bridge"].get("IPAddress")
            or not network.get("SandboxKey")
            or type(state.get("Pid")) is not int
            or state["Pid"] <= 0
            or not state.get("StartedAt")
        ):
            raise ContainerEnvironmentError("Docker did not confirm the allowlist anchor network namespace")
        namespace = self._engine(client, "exec", anchor_id, "/usr/bin/readlink", "/proc/self/ns/net").strip()
        if re.fullmatch(rb"net:\[\d+\]", namespace) is None or namespace == os.fsencode(os.readlink("/proc/self/ns/net")):
            raise ContainerEnvironmentError("Docker did not confirm the Linux anchor namespace inode")
        return (state["Pid"], state["StartedAt"], network["SandboxKey"], namespace, bridges["bridge"])

    def _verify_allowlist(
        self,
        client: list[str],
        anchor_id: str,
        policy: ContainerNetworkPolicy,
        identity: tuple[Any, ...],
    ) -> None:
        self._verify_bridge(client, policy)
        if self._verify_anchor(client, anchor_id, policy, running=True) != identity:
            raise ContainerEnvironmentError("the original Docker allowlist network attachment changed")
        try:
            policy.verify_ruleset(
                self._engine(
                    client,
                    "exec",
                    anchor_id,
                    _NFT,
                    "--json",
                    "--numeric",
                    "list",
                    "ruleset",
                )
            )
        except ContainerNetworkPolicyError as exc:
            raise ContainerEnvironmentError(str(exc)) from exc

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

    def _remove_owned_container(self, client: list[str], name: str, label: str) -> None:
        lookup = (
            "container",
            "ls",
            "--all",
            "--no-trunc",
            "--quiet",
            "--filter",
            f"name=^/{name}$",
            "--filter",
            f"label={label}",
        )
        result = self._engine(client, *lookup)
        if result.strip():
            self._engine(client, "rm", "--force", "--volumes", self._container_id(result))
            if self._engine(client, *lookup).strip():
                raise ContainerEnvironmentError("Docker did not confirm owned allowlist container removal")
