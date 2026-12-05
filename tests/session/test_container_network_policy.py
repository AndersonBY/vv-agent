from __future__ import annotations

import json
import socket
from dataclasses import replace
from pathlib import Path

import pytest

from vv_agent.kernel._content import ContentLabels, ContentRef, Principal
from vv_agent.runtime import container_environment
from vv_agent.runtime.container_environment import ContainerEnvironment, ContainerEnvironmentError
from vv_agent.runtime.container_network_policy import ContainerNetworkPolicy, ContainerNetworkPolicyError
from vv_agent.session.environments import CommandSpec, NetworkMode, StdinMode

BRIDGE = "b" * 64
ANCHOR = "a" * 64
WORKLOAD = "c" * 64
ANCHOR_IMAGE = f"sha256:{'d' * 64}"
WORKLOAD_IMAGE = f"sha256:{'e' * 64}"
TARGET = "198.18.41.1"
PORT = 18111


def _policy() -> ContainerNetworkPolicy:
    return ContainerNetworkPolicy(
        bridge_id=BRIDGE,
        anchor_image_id=ANCHOR_IMAGE,
        allow=((TARGET, PORT),),
        control_networks=("198.18.42.0/24",),
    )


def _bytes(value) -> bytes:
    return json.dumps(value).encode()


def _kernel_ruleset() -> dict:
    table = {"family": "inet", "table": "vv_agent_egress"}
    matches = [
        {"match": {"op": "==", "left": {"meta": {"key": "oifname"}}, "right": "eth0"}},
        {"match": {"op": "==", "left": {"payload": {"protocol": "ip", "field": "daddr"}}, "right": TARGET}},
        {"match": {"op": "==", "left": {"payload": {"protocol": "tcp", "field": "dport"}}, "right": PORT}},
    ]
    return {
        "nftables": [
            {"metainfo": {"json_schema_version": 1}},
            {"table": {"family": "inet", "name": "vv_agent_egress", "handle": 20}},
            {
                "chain": dict(table, name="output", handle=21, type="filter", hook="output", prio=-150, policy="drop"),
            },
            {
                "rule": dict(
                    table,
                    chain="output",
                    handle=22,
                    expr=[
                        *matches,
                        {"counter": {"packets": 7, "bytes": 343}},
                        {"accept": None},
                    ],
                )
            },
            {
                "rule": dict(
                    table,
                    chain="output",
                    handle=23,
                    expr=[
                        {"counter": {"packets": 3, "bytes": 165}},
                        {"drop": None},
                    ],
                )
            },
        ],
    }


_ISOLATION = {
    "Privileged": False,
    "CapDrop": ["ALL"],
    "SecurityOpt": ["no-new-privileges"],
    "ReadonlyRootfs": True,
    "PidsLimit": 32,
    "NanoCpus": 500_000_000,
    "Memory": 268_435_456,
    "MemorySwap": 268_435_456,
    "LogConfig": {"Type": "none", "Config": {}},
    "Runtime": "runc",
    "IpcMode": "private",
}


class Engine:
    def __init__(self, workspace: Path, failure: str | None = None) -> None:
        self.workspace = workspace
        self.failure = failure
        self.calls: list[list[str]] = []
        self.created: dict[str, str] = {}
        self.running = False
        self.rules_reads = 0
        self.owned_label = ""

    def __call__(self, command: list[str], **_kwargs) -> tuple[int, bytes]:
        args = command[5:]
        self.calls.append(args)
        if args[0] == "info":
            return 0, b"true true true true true"
        if args[:2] == ["network", "inspect"]:
            return 0, _bytes(
                {
                    "Id": BRIDGE,
                    "Name": "bridge",
                    "Driver": "bridge",
                    "Scope": "local",
                    "EnableIPv6": False,
                    "Options": {"com.docker.network.bridge.default_bridge": "true"},
                    "IPAM": {"Config": [{"Gateway": TARGET if self.failure == "gateway" else "172.17.0.1"}]},
                }
            )
        if args[0] == "create":
            name = args[args.index("--name") + 1]
            if "--label" in args:
                self.owned_label = args[args.index("--label") + 1]
            container_id = ANCHOR if name.startswith("vv-agent-network-") else WORKLOAD
            self.created[name] = container_id
            return 0, container_id.encode()
        if args == ["start", ANCHOR]:
            self.running = True
            return 0, b""
        if args == ["start", "--attach", WORKLOAD]:
            return 0, b"tenant output"
        if args[0] == "inspect":
            return 0, self.inspect(args[-1], args[2])
        if args[:2] == ["exec", ANCHOR]:
            if args[2] == "/usr/bin/readlink":
                inode = 321 if self.rules_reads and self.failure == "anchor_replaced" else 123
                return 0, f"net:[{inode}]".encode()
            if args[3].startswith("add table"):
                return (1 if self.failure == "install" else 0), b""
            self.rules_reads += 1
            ruleset = _kernel_ruleset()
            if self.rules_reads == 2 and self.failure == "rules_changed":
                ruleset["nftables"][2]["chain"]["policy"] = "accept"
            return 0, _bytes(ruleset)
        if args[:2] == ["container", "ls"]:
            assert args[-1].startswith("label=vv-agent.w3-network-allocation=")
            if self.owned_label:
                assert args[-1] == f"label={self.owned_label}"
            name = args[-3].removeprefix("name=^/").removesuffix("$")
            return 0, self.created.get(name, "").encode()
        if args[0] == "rm":
            name = next(name for name, container_id in self.created.items() if args[-1] in (name, container_id))
            del self.created[name]
            return 0, b""
        raise AssertionError(args)

    def inspect(self, container_id: str, output: str) -> bytes:
        if container_id == ANCHOR:
            status = "running" if self.running else "created"
            return _bytes(
                {
                    "Id": ANCHOR,
                    "Image": ANCHOR_IMAGE,
                    "Mounts": [],
                    "State": {"Status": status, "StartedAt": "2026-12-05T00:01:01Z", "Pid": 123},
                    "HostConfig": dict(
                        _ISOLATION,
                        NetworkMode=BRIDGE,
                        CapAdd=["NET_ADMIN"],
                        Dns=["127.0.0.1"],
                        RestartPolicy={"Name": "no"},
                        PidsLimit=8,
                        NanoCpus=250_000_000,
                        Memory=67_108_864,
                        MemorySwap=67_108_864,
                    ),
                    "Config": {
                        "Entrypoint": ["/bin/sleep"],
                        "Cmd": ["2147483647"],
                        "User": "0:0",
                        "Healthcheck": {"Test": ["NONE"]},
                        "Env": ["AWS_SECRET_ACCESS_KEY=test-only"] if self.failure == "anchor_env" else [],
                    },
                    "NetworkSettings": {
                        "SandboxKey": "/run/docker/netns/test",
                        "Networks": {"bridge": {"NetworkID": BRIDGE, "IPAddress": "172.17.0.3"}},
                    },
                }
            )
        if output == "{{json .State}}":
            return _bytes({"Status": "exited", "ExitCode": 0, "Error": ""})
        mode = f"container:{ANCHOR}" if ANCHOR in self.created.values() else "none"
        if self.failure == "wrong_workload_network":
            mode = "bridge"
        return b"\n".join(
            _bytes(value)
            for value in (
                dict(_ISOLATION, NetworkMode=mode),
                [{"Type": "bind", "Source": str(self.workspace), "Destination": "/workspace"}],
                WORKLOAD_IMAGE,
                {"Status": "created"},
            )
        )


@pytest.fixture
def environment(tmp_path: Path):
    workspace = tmp_path / "work"
    workspace.mkdir()
    docker = tmp_path / "docker"
    docker.touch(mode=0o700)
    engine_socket = tmp_path / "docker.sock"
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(engine_socket))
        yield ContainerEnvironment(
            docker=docker,
            socket=engine_socket,
            image_id=WORKLOAD_IMAGE,
            workspace=workspace,
            principal=Principal("tenant", "user", "user", ContentRef("test", "0" * 64, 0, "fixture", ContentLabels())),
            session_id="session",
            environment_id="environment",
            generation=1,
            network=NetworkMode.ALLOWLIST,
            allowlist=_policy(),
        )


def _run(environment: ContainerEnvironment):
    return environment.run(
        CommandSpec("true", ("/bin/true",), "/workspace", None, StdinMode.NONE, (), 5000, 256),
        binding=environment.turn_binding(),
        principal=environment.principal,
        session_id=environment.session_id,
    )


@pytest.mark.parametrize(
    "address,port",
    [
        ("example.org", PORT),
        ("198.18.42.9", PORT),
        ("169.254.169.254", PORT),
        ("100.100.100.200", PORT),
        ("127.0.0.11", PORT),
        (TARGET, 53),
        (TARGET, True),
    ],
)
def test_rejects_non_numeric_and_protected_destinations(address, port):
    with pytest.raises(ContainerNetworkPolicyError):
        replace(_policy(), allow=((address, port),))


def test_allowlist_is_installed_and_verified_before_any_tenant_execution(environment, monkeypatch):
    engine = Engine(environment.workspace)
    monkeypatch.setattr(container_environment, "run_bounded_process", engine)

    result = _run(environment)

    assert result.output == b"tenant output"
    anchor, tenant = [call for call in engine.calls if call[0] == "create"]
    assert "--mount" not in anchor and "--env" not in anchor and "--cap-add=NET_ADMIN" in anchor
    assert (
        "--runtime=runc" in tenant and f"container:{ANCHOR}" in tenant and not any(arg.startswith("--cap-add") for arg in tenant)
    )
    transaction = next(i for i, call in enumerate(engine.calls) if len(call) == 4 and call[-1].startswith("add table"))
    checks = [i for i, call in enumerate(engine.calls) if call[-2:] == ["list", "ruleset"]]
    assert transaction < checks[0] < engine.calls.index(tenant)
    assert engine.calls.index(tenant) < checks[1] < engine.calls.index(["start", "--attach", WORKLOAD])
    assert [call[-1] for call in engine.calls if call[0] == "rm"] == [WORKLOAD, ANCHOR]
    assert not engine.created


@pytest.mark.parametrize(
    "failure",
    ["gateway", "anchor_env", "install", "anchor_replaced", "rules_changed", "wrong_workload_network"],
)
def test_drift_or_unavailable_enforcement_never_starts_the_tenant(environment, monkeypatch, failure):
    engine = Engine(environment.workspace, failure)
    monkeypatch.setattr(container_environment, "run_bounded_process", engine)

    with pytest.raises(ContainerEnvironmentError):
        _run(environment)

    assert ["start", "--attach", WORKLOAD] not in engine.calls
    assert not engine.created


def test_rejects_stale_bound_policy_before_docker_io(environment, monkeypatch):
    newer = replace(environment, allowlist=replace(_policy(), allow=((TARGET, PORT + 1),)))
    engine = Engine(environment.workspace)
    monkeypatch.setattr(container_environment, "run_bounded_process", engine)
    command = CommandSpec("true", ("/bin/true",), "/workspace", None, StdinMode.NONE, (), 5000, 256)

    with pytest.raises(ContainerEnvironmentError, match="frozen"):
        newer.run(command, binding=environment.turn_binding(), principal=environment.principal, session_id=environment.session_id)

    assert not engine.calls


def test_network_none_does_not_provision_an_anchor(environment, monkeypatch):
    isolated = replace(environment, allowlist=None, network=NetworkMode.NONE)
    engine = Engine(environment.workspace)
    monkeypatch.setattr(container_environment, "run_bounded_process", engine)

    assert _run(isolated).output == b"tenant output"

    assert [call[0] for call in engine.calls] == ["info", "create", "inspect", "start", "inspect", "rm"]
    assert not engine.created
