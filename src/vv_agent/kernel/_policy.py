"""Pure declarative policy evaluation for the W6b preparation track.

The session contract currently only carries the W6a policy decision shape.  This
module therefore has no storage or reducer hooks.  It normalizes a policy
document, evaluates facts supplied by trusted host code, and returns the same
small decision object that S1 already records.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from ._canonical_json import canonical_json_sha256

if TYPE_CHECKING:
    from ._tool_policy import ToolPolicy

PolicyEffect = Literal["allow", "deny", "require_approval"]
_EFFECTS = frozenset({"allow", "deny", "require_approval"})
_MATCH_FIELDS = frozenset(
    {
        "tool",
        "side_effect",
        "capability_tags",
        "cost_dimensions",
        "environment_isolation",
        "environment_network",
        "context_contains",
        "classification",
        "principal_attributes",
        "terminal",
    }
)


def _require_text(value: Any, field: str) -> str:
    if type(value) is not str or not value.strip() or any(char.isspace() for char in value):
        raise ValueError(f"{field} must be a non-empty name without whitespace")
    return value


def _normalize_text_list(value: Any, field: str) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, bytes | bytearray):
        raise TypeError(f"{field} must be a string or sequence of strings")
    values = {_require_text(item, field) for item in value}
    return sorted(values, key=lambda item: item.encode("utf-16-be"))


def _copy_json(value: Any, field: str) -> Any:
    """Validate and detach JSON-shaped host metadata without another package."""
    if value is None or type(value) in (bool, int, float, str):
        return value
    if isinstance(value, Mapping):
        return {_require_text(key, field): _copy_json(item, field) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_json(item, field) for item in value]
    raise TypeError(f"{field} must contain JSON values")


def _normalize_match(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError("policy rule match must be an object")
    unknown = set(value) - _MATCH_FIELDS
    if unknown:
        raise ValueError(f"policy rule match contains unknown fields: {', '.join(sorted(map(str, unknown)))}")
    result: dict[str, Any] = {}
    for field, item in value.items():
        if field in {"tool", "environment_isolation", "environment_network", "context_contains"}:
            result[field] = _require_text(item, f"match.{field}")
        elif field in {"side_effect", "capability_tags", "cost_dimensions", "classification"}:
            result[field] = _normalize_text_list(item, f"match.{field}")
        elif field == "principal_attributes":
            if not isinstance(item, Mapping):
                raise TypeError("match.principal_attributes must be an object")
            result[field] = _copy_json(item, "match.principal_attributes")
        elif field == "terminal":
            if type(item) is not bool:
                raise TypeError("match.terminal must be a boolean")
            result[field] = item
    return result


@dataclass(frozen=True, slots=True)
class PolicyRule:
    id: str
    effect: PolicyEffect
    match: Mapping[str, Any]
    approvers: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _require_text(self.id, "rule.id"))
        if self.effect not in _EFFECTS:
            raise ValueError(f"rule.effect must be one of: {', '.join(sorted(_EFFECTS))}")
        object.__setattr__(self, "match", _normalize_match(self.match))
        if self.approvers is not None:
            if not isinstance(self.approvers, Mapping):
                raise TypeError("rule.approvers must be an object")
            object.__setattr__(self, "approvers", _copy_json(self.approvers, "rule.approvers"))

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PolicyRule:
        if not isinstance(value, Mapping):
            raise TypeError("policy rule must be an object")
        unknown = set(value) - {"id", "effect", "match", "approvers"}
        if unknown:
            raise ValueError(f"policy rule contains unknown fields: {', '.join(sorted(map(str, unknown)))}")
        if "id" not in value or "effect" not in value:
            raise ValueError("policy rule requires id and effect")
        return cls(
            id=value["id"],
            effect=value["effect"],
            match=value.get("match", {}),
            approvers=value.get("approvers"),
        )

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {"id": self.id, "effect": self.effect, "match": dict(self.match)}
        if self.approvers is not None:
            result["approvers"] = dict(self.approvers)
        return result


@dataclass(frozen=True, slots=True)
class PolicyDocument:
    version: str
    default: PolicyEffect = "deny"
    rules: tuple[PolicyRule, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _require_text(self.version, "policy.version"))
        if self.default not in _EFFECTS:
            raise ValueError(f"policy.default must be one of: {', '.join(sorted(_EFFECTS))}")
        rules = tuple(rule if isinstance(rule, PolicyRule) else PolicyRule.from_dict(rule) for rule in self.rules)
        ids = [rule.id for rule in rules]
        if len(ids) != len(set(ids)):
            raise ValueError("policy rules must have unique ids")
        object.__setattr__(self, "rules", rules)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PolicyDocument:
        if not isinstance(value, Mapping):
            raise TypeError("policy document must be an object")
        unknown = set(value) - {"version", "default", "rules"}
        if unknown:
            raise ValueError(f"policy document contains unknown fields: {', '.join(sorted(map(str, unknown)))}")
        if "version" not in value or "rules" not in value:
            raise ValueError("policy document requires version and rules")
        rules = value["rules"]
        if not isinstance(rules, Sequence) or isinstance(rules, str | bytes | bytearray):
            raise TypeError("policy.rules must be a sequence")
        return cls(value["version"], value.get("default", "deny"), tuple(PolicyRule.from_dict(rule) for rule in rules))

    def to_dict(self) -> dict[str, Any]:
        return {"version": self.version, "default": self.default, "rules": [rule.to_dict() for rule in self.rules]}

    @property
    def digest(self) -> str:
        return canonical_json_sha256(self.to_dict(), "policy document")

    @property
    def policy_digest(self) -> str:
        return self.digest


def normalize_policy_document(value: PolicyDocument | Mapping[str, Any]) -> PolicyDocument:
    return value if isinstance(value, PolicyDocument) else PolicyDocument.from_dict(value)


def policy_document_digest(value: PolicyDocument | Mapping[str, Any]) -> str:
    return normalize_policy_document(value).digest


def _fact(facts: Mapping[str, Any], name: str) -> Any:
    if name in facts:
        return facts[name]
    metadata = facts.get("metadata")
    if isinstance(metadata, Mapping) and name in metadata:
        return metadata[name]
    if name == "tool":
        return facts.get("tool_name")
    if name == "environment_network":
        value = facts.get("network")
        if value is not None:
            return value
    if name == "environment_isolation":
        value = facts.get("isolation")
        if value is not None:
            return value
    environment = facts.get("environment")
    if isinstance(environment, Mapping):
        aliases = {
            "environment_network": ("network", "network_mode"),
            "environment_isolation": ("isolation", "isolation_level"),
        }
        for alias in aliases.get(name, ()):
            if alias in environment:
                return environment[alias]
    context = facts.get("context")
    if isinstance(context, Mapping):
        if name == "context_contains":
            return context.get("contains") or context.get("sources")
        if name == "classification":
            return context.get("classification")
    return None


def _subset(expected: Mapping[str, Any], actual: Any) -> bool:
    if not isinstance(actual, Mapping):
        return False
    return all(key in actual and (value == actual[key] or _subset(value, actual[key])) for key, value in expected.items())


def _matches(rule_match: Mapping[str, Any], facts: Mapping[str, Any]) -> bool:
    for field, expected in rule_match.items():
        actual = _fact(facts, field)
        if field == "principal_attributes":
            principal = facts.get("principal")
            actual = principal.get("attributes") if isinstance(principal, Mapping) else None
            if not _subset(expected, actual):
                return False
        elif field in {"capability_tags", "cost_dimensions"}:
            if not isinstance(actual, Sequence) or isinstance(actual, str | bytes | bytearray):
                return False
            if not set(expected).issubset(actual):
                return False
        elif isinstance(actual, Sequence) and isinstance(expected, str) and not isinstance(actual, str | bytes | bytearray):
            if expected not in actual:
                return False
        elif field in {"side_effect", "classification"} or isinstance(expected, list):
            if actual not in expected:
                return False
        elif actual != expected:
            return False
    return True


def _decision(document: PolicyDocument, rule_id: str, effect: PolicyEffect) -> dict[str, str]:
    return {"policy_digest": document.digest, "rule_id": rule_id, "effect": effect}


class PolicyDecisionPoint(Protocol):
    """External or local policy evaluator boundary.

    Implementations receive trusted, already normalized facts.  They return the
    S1 decision shape.  The caller validates the digest and effect before using
    the answer as authority.
    """

    def decide(self, policy: PolicyDocument, facts: Mapping[str, Any]) -> Mapping[str, str]: ...


class DeclarativePolicyDecisionPoint:
    def decide(self, policy: PolicyDocument, facts: Mapping[str, Any]) -> Mapping[str, str]:
        document = normalize_policy_document(policy)
        for rule in document.rules:
            if _matches(rule.match, facts):
                return _decision(document, rule.id, rule.effect)
        return _decision(document, "default", document.default)


def match_policy(
    policy: PolicyDocument | Mapping[str, Any], facts: Mapping[str, Any]
) -> dict[str, str]:
    """Match a normalized document without invoking an external decision point."""
    return dict(DeclarativePolicyDecisionPoint().decide(normalize_policy_document(policy), facts))


def evaluate_policy(
    policy: PolicyDocument | Mapping[str, Any],
    facts: Mapping[str, Any],
    *,
    decision_point: PolicyDecisionPoint | None = None,
    can_use_tool: Any = None,
) -> dict[str, str]:
    """Evaluate one policy decision, with ``can_use_tool`` as a tightening layer."""
    document = normalize_policy_document(policy)
    raw = (decision_point or DeclarativePolicyDecisionPoint()).decide(document, facts)
    if not isinstance(raw, Mapping):
        raise TypeError("policy decision point must return an object")
    digest = raw.get("policy_digest")
    rule_id = raw.get("rule_id")
    effect = raw.get("effect")
    if digest != document.digest or not isinstance(rule_id, str) or effect not in _EFFECTS:
        raise ValueError("policy decision point returned an invalid decision")
    result = {"policy_digest": digest, "rule_id": rule_id, "effect": cast(PolicyEffect, effect)}
    if callable(can_use_tool) and result["effect"] == "allow":
        tool_name = str(facts.get("tool") or facts.get("tool_name") or "")
        arguments = facts.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        if not bool(can_use_tool(tool_name, dict(arguments))):
            return _decision(document, "can_use_tool", "deny")
    return result


def tool_policy_to_document(policy: ToolPolicy, *, version: str = "tool-policy-v1") -> PolicyDocument:
    """Convert existing ``ToolPolicy`` fields into ordered declarative rules."""
    def rule_id(prefix: str, value: str) -> str:
        safe = "".join(char if not char.isspace() else "_" for char in value)
        return f"{prefix}-{safe}"

    rules: list[PolicyRule] = []
    for name in policy.disallowed_tools:
        rules.append(PolicyRule(rule_id("tool-policy-disallowed", name), "deny", {"tool": name}))
    for effect_name in policy.denied_side_effects:
        rules.append(
            PolicyRule(rule_id("tool-policy-side-effect", effect_name.value), "deny", {"side_effect": effect_name.value})
        )
    for tag in policy.denied_capability_tags:
        rules.append(PolicyRule(rule_id("tool-policy-capability", tag), "deny", {"capability_tags": [tag]}))
    for dimension in policy.denied_cost_dimensions:
        rules.append(PolicyRule(rule_id("tool-policy-cost", dimension), "deny", {"cost_dimensions": [dimension]}))
    if policy.deny_terminal_tools:
        rules.append(PolicyRule("tool-policy-terminal", "deny", {"terminal": True}))
    if policy.allowed_tools is not None:
        for name in policy.allowed_tools:
            effect: PolicyEffect = "require_approval" if policy.approval == "always" else "allow"
            rules.append(PolicyRule(rule_id("tool-policy-allowed", name), effect, {"tool": name}))
        default: PolicyEffect = "deny"
    else:
        default = "allow"
    if policy.approval == "always" and policy.allowed_tools is None:
        rules.append(PolicyRule("tool-policy-approval-always", "require_approval", {}))
    return PolicyDocument(version=version, default=default, rules=tuple(rules))


def explain_operation_policy(
    operation: Mapping[str, Any],
    *,
    approval: Mapping[str, Any] | None = None,
) -> str:
    """Explain a recorded operation using ledger fields only.

    No policy is re-evaluated and no plaintext request or result is required.
    """
    payload = operation.get("payload") if isinstance(operation.get("payload"), Mapping) else operation
    decision = payload.get("policy_decision") if isinstance(payload, Mapping) else None
    session_id = operation.get("session_id") or payload.get("session_id") or "unknown"
    if approval is None:
        candidate = operation.get("approval") or payload.get("approval")
        if isinstance(candidate, Mapping):
            approval = candidate
    if not isinstance(decision, Mapping):
        return f"Session {session_id} has no recorded policy decision for this operation."
    text = (
        f"Session {session_id} used policy {decision.get('policy_digest', 'unknown')} and matched rule "
        f"{decision.get('rule_id', 'unknown')}, resulting in {decision.get('effect', 'unknown')}."
    )
    if approval is not None:
        actor = approval.get("actor") or approval.get("principal") or approval.get("subject_id") or "unknown approver"
        when = approval.get("received_ms") or approval.get("created_ms") or approval.get("approved_at_ms") or "unknown time"
        text += f" Approved by {actor} at {when}."
    return text


explain_policy_decision = explain_operation_policy
policy_explanation = explain_operation_policy
explain_operation = explain_operation_policy
normalize_policy = normalize_policy_document
policy_digest = policy_document_digest


__all__ = [
    "DeclarativePolicyDecisionPoint",
    "PolicyDecisionPoint",
    "PolicyDocument",
    "PolicyEffect",
    "PolicyRule",
    "evaluate_policy",
    "explain_operation",
    "explain_operation_policy",
    "explain_policy_decision",
    "match_policy",
    "normalize_policy",
    "normalize_policy_document",
    "policy_digest",
    "policy_document_digest",
    "policy_explanation",
    "tool_policy_to_document",
]
