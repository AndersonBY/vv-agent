"""Deterministic W6a policy over the facts bound by the session ledger."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from ._canonical_json import canonical_json_sha256
from ._content import ContentLabels
from ._tool_metadata import ToolSideEffect

BASELINE_VERSION = "w6a-v1"
DEFAULT_APPROVAL_TIMEOUT_SECONDS = 900
BASELINE_RULES = (
    "W6A-01",
    "W6A-02",
    "W6A-03",
    "W6A-04",
    "W6A-05",
    "W6A-06",
    "W6A-07",
)
BASELINE_DIGEST = canonical_json_sha256({"version": BASELINE_VERSION, "rules": list(BASELINE_RULES)})


def decision(rule_id: str, effect: str) -> dict[str, str]:
    return {"policy_digest": BASELINE_DIGEST, "rule_id": rule_id, "effect": effect}


def tool_decision(
    name: str,
    metadata: Mapping[str, Any] | None,
    labels: ContentLabels,
    environment: Mapping[str, Any] | None,
    allowed_tools: Collection[str],
) -> dict[str, str]:
    if metadata is None:
        return decision("W6A-01", "deny")
    effect = ToolSideEffect(metadata["side_effect"])
    if effect is ToolSideEffect.UNKNOWN:
        return decision("W6A-02", "deny")
    execute = effect is ToolSideEffect.EXECUTE
    network = environment.get("network") if environment is not None else None
    verified_network = network == "open" or (
        network in {"none", "allowlist"} and environment is not None and environment.get("enforces_network_policy") is True
    )
    if network == "open" and labels.classification in {"confidential", "restricted"}:
        return decision("W6A-03", "deny")
    external = effect in {ToolSideEffect.EXTERNAL, ToolSideEffect.NETWORK}
    if (execute and not verified_network) or ("untrusted" in labels.source and (external or (execute and network != "none"))):
        return decision("W6A-04", "require_approval")
    if (external or execute) and name not in allowed_tools:
        return decision("W6A-05", "require_approval")
    return decision("W6A-07", "allow")


def tool_denial_code(policy_decision: Mapping[str, str]) -> str:
    return "tool_metadata_required" if policy_decision["rule_id"] == "W6A-01" else "tool_baseline_policy_denied"


def valid_tool_decision(value: Any) -> bool:
    return (
        value is not None
        and value["policy_digest"] == BASELINE_DIGEST
        and (value["rule_id"], value["effect"])
        in {
            ("W6A-01", "deny"),
            ("W6A-02", "deny"),
            ("W6A-03", "deny"),
            ("W6A-04", "require_approval"),
            ("W6A-05", "require_approval"),
            ("W6A-07", "allow"),
        }
    )


def requires_approval(policy_decision: Any) -> bool:
    return policy_decision is not None and policy_decision["effect"] == "require_approval"


def approval_fields(policy_decision: dict[str, str], deadline_ms: int | None) -> dict[str, Any]:
    return {
        "policy_digest": policy_decision["policy_digest"],
        "rule_id": policy_decision["rule_id"],
        "expires_ms": deadline_ms,
    }


def valid_approval_binding(
    policy_decision: dict[str, str], deadline_ms: int | None, answer: Mapping[str, Any], *, decision: str
) -> bool:
    return (
        deadline_ms is not None
        and decision != "allow_session"
        and all(answer.get(key) == expected for key, expected in approval_fields(policy_decision, deadline_ms).items())
    )


def valid_session_approval_binding(
    policy_decision: dict[str, str], deadline_ms: int | None, answer: Mapping[str, Any]
) -> bool:
    """Validate the Contract 45 policy fields retained on a quorum vote."""

    return deadline_ms is not None and all(
        answer.get(key) == expected for key, expected in approval_fields(policy_decision, deadline_ms).items()
    )
