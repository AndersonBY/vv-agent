"""Host-owned IPv4/TCP egress policy for the local Docker runc adapter."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from ipaddress import IPv4Address, IPv4Network
from typing import Any

_TABLE = "vv_agent_egress"
_CHAIN = "output"
_FAMILY = "inet"
_PRIORITY = -150
_MAX_ENDPOINTS = 16
_PROTECTED = (
    "0.0.0.0/8",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "100.100.100.200/32",
    "168.63.129.16/32",
    "224.0.0.0/3",
)


class ContainerNetworkPolicyError(ValueError):
    """The local Docker network cannot satisfy a frozen allowlist."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ContainerNetworkPolicy:
    """A fixed router and allowlist selected by the trusted local host."""

    bridge_id: str
    anchor_image_id: str
    allow: tuple[tuple[str, int], ...]
    control_networks: tuple[str, ...]

    def __post_init__(self) -> None:
        if re.fullmatch(r"[0-9a-f]{64}", self.bridge_id) is None:
            raise ContainerNetworkPolicyError("configure the full Docker bridge ID")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", self.anchor_image_id) is None:
            raise ContainerNetworkPolicyError("configure the full trusted network anchor image ID")
        if not self.control_networks or not 0 < len(self.allow) <= _MAX_ENDPOINTS:
            raise ContainerNetworkPolicyError("configure protected IPv4 networks and a bounded, nonempty allowlist")
        try:
            protected = tuple(sorted({str(IPv4Network(value)) for value in (*self.control_networks, *_PROTECTED)}))
            allow = set()
            for address, port in self.allow:
                if type(address) is not str or type(port) is not int or not 1 <= port <= 65535 or port in {53, 853}:
                    raise ValueError
                ip = IPv4Address(address)
                if any(ip in IPv4Network(network) for network in protected):
                    raise ValueError
                allow.add((str(ip), port))
        except (TypeError, ValueError):
            raise ContainerNetworkPolicyError("allow only numeric IPv4/TCP destinations outside protected networks") from None
        object.__setattr__(self, "allow", tuple(sorted(allow)))
        object.__setattr__(self, "control_networks", protected)

    def document(self) -> dict[str, Any]:
        return {
            "network": "allowlist",
            "engine": "docker_runc_nft_output",
            "bridge_id": self.bridge_id,
            "anchor_image_id": self.anchor_image_id,
            "protected_ipv4_networks": list(self.control_networks),
            "allow_ipv4_tcp": [[address, port] for address, port in self.allow],
        }

    def check_bridge(self, inspected: dict[str, Any]) -> None:
        if (
            inspected.get("Id") != self.bridge_id
            or inspected.get("Name") != "bridge"
            or inspected.get("Driver") != "bridge"
            or inspected.get("Scope") != "local"
            or inspected.get("EnableIPv6") is not False
            or (inspected.get("Options") or {}).get("com.docker.network.bridge.default_bridge") != "true"
        ):
            raise ContainerNetworkPolicyError("allowlist requires the approved IPv4 default Docker bridge")
        try:
            gateways = [IPv4Address(config["Gateway"]) for config in inspected["IPAM"]["Config"]]
        except (KeyError, TypeError, ValueError):
            raise ContainerNetworkPolicyError("Docker did not confirm the approved bridge gateway") from None
        if not gateways or any(IPv4Address(address) in gateways for address, _ in self.allow):
            raise ContainerNetworkPolicyError("Docker bridge gateway cannot appear in the allowlist")

    def nft_transaction(self) -> str:
        return "; ".join(
            [
                f"add table {_FAMILY} {_TABLE}",
                f"add chain {_FAMILY} {_TABLE} {_CHAIN} {{ type filter hook output priority {_PRIORITY}; policy drop; }}",
                *[
                    f'add rule {_FAMILY} {_TABLE} {_CHAIN} oifname "eth0" ip daddr {address} tcp dport {port} counter accept'
                    for address, port in self.allow
                ],
                f"add rule {_FAMILY} {_TABLE} {_CHAIN} counter drop",
            ]
        )

    def verify_ruleset(self, raw: bytes) -> None:
        # The only expected differences in kernel readback are allocated handles and counters.
        try:
            observed = json.loads(raw)["nftables"]
            if observed[0]["metainfo"]["json_schema_version"] != 1:
                raise ValueError
            entries = []
            for item in observed[1:]:
                ((kind, record),) = item.items()
                if kind == "rule":
                    for expression in record["expr"]:
                        counter = expression.get("counter")
                        if isinstance(counter, dict) and set(counter) == {"bytes", "packets"}:
                            expression["counter"] = None
                entries.append({kind: {key: value for key, value in record.items() if key != "handle"}})
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            raise ContainerNetworkPolicyError("could not verify the kernel allowlist ruleset") from None
        if entries != self._ruleset():
            raise ContainerNetworkPolicyError("kernel ruleset does not match the frozen Docker allowlist")

    def _ruleset(self) -> list[dict[str, Any]]:
        def match(left: dict[str, Any], right: str | int) -> dict[str, Any]:
            return {"match": {"op": "==", "left": left, "right": right}}

        chain = {"family": _FAMILY, "table": _TABLE}
        rule = {**chain, "chain": _CHAIN}
        return [
            {"table": {"family": _FAMILY, "name": _TABLE}},
            {"chain": {**chain, "name": _CHAIN, "type": "filter", "hook": "output", "prio": _PRIORITY, "policy": "drop"}},
            *[
                {
                    "rule": {
                        **rule,
                        "expr": [
                            match({"meta": {"key": "oifname"}}, "eth0"),
                            match({"payload": {"protocol": "ip", "field": "daddr"}}, address),
                            match({"payload": {"protocol": "tcp", "field": "dport"}}, port),
                            {"counter": None},
                            {"accept": None},
                        ],
                    },
                }
                for address, port in self.allow
            ],
            {"rule": {**rule, "expr": [{"counter": None}, {"drop": None}]}},
        ]
