"""Pure declarative policy evaluation and durable W6b admission seam.

The policy document and decision remain compact S1 values. The admission helper
freezes them into the existing turn and operation slots at feature level 6.
Recovery consumes those slots without consulting the decision point again.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast

from ._canonical_json import canonical_json_sha256

if TYPE_CHECKING:
    from ._tool_policy import ToolPolicy

PolicyEffect = Literal["allow", "deny", "require_approval"]
_EFFECTS = frozenset({"allow", "deny", "require_approval"})
_NETWORK_MATCH_VALUES = frozenset({"none", "allowlist", "open", "unknown"})
_MATCH_FIELDS = frozenset(
    {
        "tool",
        "side_effect",
        "capability_tags",
        "cost_dimensions",
        "network",
        "environment_isolation",
        "environment_network",
        "context_contains",
        "classification",
        "classification_at_least",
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
        if field == "network":
            network = _require_text(item, "match.network")
            if network not in _NETWORK_MATCH_VALUES:
                supported = ", ".join(sorted(_NETWORK_MATCH_VALUES))
                raise ValueError(f"match.network must be one of: {supported}")
            result[field] = network
        elif field in {"tool", "environment_isolation", "environment_network", "context_contains"}:
            result[field] = _require_text(item, f"match.{field}")
        elif field in {"side_effect", "capability_tags", "classification"}:
            result[field] = _normalize_text_list(item, f"match.{field}")
        elif field == "cost_dimensions":
            result[field] = _copy_json(item, "match.cost_dimensions")
        elif field == "classification_at_least":
            result[field] = _require_text(item, "match.classification_at_least")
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
        if self.effect == "require_approval":
            approvers = self.approvers
            if approvers is not None:
                attribute = approvers.get("attribute")
                if not isinstance(attribute, Mapping) or not _require_text(attribute.get("name"), "approvers.attribute.name"):
                    raise ValueError("approvers.attribute requires a name")
                if "value" not in attribute:
                    raise ValueError("approvers.attribute requires a value")
                if type(approvers.get("count")) is not int or approvers["count"] < 1:
                    raise ValueError("approvers.count must be positive")
                if type(approvers.get("distinct_from_requester")) is not bool:
                    raise ValueError("approvers.distinct_from_requester must be boolean")
        elif self.approvers is not None:
            raise ValueError("approvers are only valid for require_approval rules")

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
    schema_version: str = "vv-agent.policy.v1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _require_text(self.version, "policy.version"))
        object.__setattr__(self, "schema_version", _require_text(self.schema_version, "policy.schema_version"))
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
        unknown = set(value) - {"schema_version", "version", "default", "rules", "digest"}
        if unknown:
            raise ValueError(f"policy document contains unknown fields: {', '.join(sorted(map(str, unknown)))}")
        if "version" not in value or "rules" not in value:
            raise ValueError("policy document requires version and rules")
        rules = value["rules"]
        if not isinstance(rules, Sequence) or isinstance(rules, str | bytes | bytearray):
            raise TypeError("policy.rules must be a sequence")
        document = cls(
            value["version"],
            value.get("default", "deny"),
            tuple(PolicyRule.from_dict(rule) for rule in rules),
            value.get("schema_version", "vv-agent.policy.v1"),
        )
        declared = value.get("digest")
        if declared is not None and (type(declared) is not str or declared != document.digest):
            raise ValueError("policy.digest does not match the canonical policy document")
        return document

    def to_dict(self) -> dict[str, Any]:
        body = {
            "schema_version": self.schema_version,
            "version": self.version,
            "default": self.default,
            "rules": [rule.to_dict() for rule in self.rules],
        }
        body["digest"] = self.digest
        return body

    @property
    def digest(self) -> str:
        body = {
            "schema_version": self.schema_version,
            "version": self.version,
            "default": self.default,
            "rules": [rule.to_dict() for rule in self.rules],
        }
        return canonical_json_sha256(body, "policy document")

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
            return context.get("contains") or context.get("source") or context.get("sources")
        if name == "classification":
            return context.get("classification")
        if name == "classification_at_least":
            return context.get("classification")
    if name == "network":
        return _fact(facts, "environment_network")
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
        elif field == "cost_dimensions" and isinstance(expected, Mapping):
            if not _subset(expected, actual):
                return False
        elif field == "capability_tags":
            if not isinstance(actual, Sequence) or isinstance(actual, str | bytes | bytearray):
                return False
            if not set(expected).issubset(actual):
                return False
        elif isinstance(actual, Sequence) and isinstance(expected, str) and not isinstance(actual, str | bytes | bytearray):
            if expected not in actual:
                return False
        elif field == "classification_at_least":
            levels = ("public", "internal", "confidential", "restricted")
            if actual not in levels or expected not in levels or levels.index(actual) < levels.index(expected):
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


@dataclass(frozen=True, slots=True)
class PolicyAdmission:
    """Freeze W6b decisions at the record boundary.

    The admission call may use an external :class:`PolicyDecisionPoint`.  The
    replay path accepts only a previously persisted decision and never calls
    that point, which keeps recovery deterministic when the policy service is
    unavailable or has changed.
    """

    policy: PolicyDocument
    decision_point: PolicyDecisionPoint | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy", normalize_policy_document(self.policy))

    @property
    def policy_digest(self) -> str:
        return self.policy.digest

    def turn_fields(self, *, feature_level: int) -> dict[str, str]:
        """Return the durable turn fields, gated to level 6."""

        if type(feature_level) is not int or feature_level < 1:
            raise ValueError("feature_level must be a positive integer")
        return {"policy_digest": self.policy.digest} if feature_level >= 6 else {}

    def decide(self, facts: Mapping[str, Any]) -> dict[str, str]:
        return evaluate_policy(self.policy, facts, decision_point=self.decision_point)

    def operation_fields(
        self,
        facts: Mapping[str, Any],
        *,
        feature_level: int,
        persisted: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a persisted operation decision without widening old levels."""

        if type(feature_level) is not int or feature_level < 1:
            raise ValueError("feature_level must be a positive integer")
        if feature_level < 6:
            return {}
        if persisted is not None:
            return {"policy_decision": self.replay_decision(persisted)}
        return {"policy_decision": self.decide(facts)}

    def replay_decision(self, persisted: Mapping[str, Any]) -> dict[str, str]:
        """Validate and return the frozen decision without consulting a PDP."""

        if not isinstance(persisted, Mapping):
            raise ValueError("persisted policy decision must be an object")
        expected = {"policy_digest", "rule_id", "effect"}
        if set(persisted) != expected or persisted.get("policy_digest") != self.policy.digest:
            raise ValueError("persisted policy decision does not match the admitted policy")
        effect = persisted.get("effect")
        rule_id = persisted.get("rule_id")
        if effect not in _EFFECTS or type(rule_id) is not str or not rule_id:
            raise ValueError("persisted policy decision is invalid")
        return {key: cast(str, persisted[key]) for key in ("policy_digest", "rule_id", "effect")}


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


def _ledger_record_view(record: Any) -> dict[str, Any] | None:
    """Read the identity and payload fields shared by ledger record wrappers."""
    candidate = getattr(record, "record", record)
    if isinstance(candidate, Mapping):
        payload = candidate.get("payload")
        return {
            "kind": candidate.get("kind"),
            "session_id": candidate.get("session_id"),
            "operation_id": candidate.get("operation_id"),
            "payload": payload if isinstance(payload, Mapping) else {},
        }
    kind = getattr(candidate, "kind", None)
    payload = getattr(candidate, "_payload", None)
    if payload is None:
        payload = getattr(candidate, "payload", None)
    return {
        "kind": kind,
        "session_id": getattr(candidate, "session_id", None),
        "operation_id": getattr(candidate, "operation_id", None),
        "payload": payload if isinstance(payload, Mapping) else {},
    }


def _approval_actor(approval: Mapping[str, Any]) -> Any:
    actor = approval.get("actor") or approval.get("principal") or approval.get("subject_id")
    if isinstance(actor, Mapping):
        return actor.get("subject_id") or actor.get("principal") or "unknown approver"
    return actor or "unknown approver"


def _approval_time(approval: Mapping[str, Any]) -> Any:
    for field in ("approved_ms", "received_ms", "created_ms", "approved_at_ms"):
        if field in approval and approval[field] is not None:
            return approval[field]
    return "unknown time"


def _approvals_from_session_log(operation: Mapping[str, Any], session_log: Iterable[Any]) -> tuple[Mapping[str, Any], ...]:
    operation_id = operation.get("operation_id")
    operation_payload = operation.get("payload") if isinstance(operation.get("payload"), Mapping) else operation
    request_digest = operation_payload.get("request_digest")
    decision = operation_payload.get("policy_decision")
    policy_digest = decision.get("policy_digest") if isinstance(decision, Mapping) else None
    rule_id = decision.get("rule_id") if isinstance(decision, Mapping) else None
    session_id = operation.get("session_id")
    approvals: list[Mapping[str, Any]] = []
    seen_actors: set[str] = set()
    quorum: int | None = None
    for raw_record in session_log:
        record = _ledger_record_view(raw_record)
        if record is None or record["kind"] not in {"approval_vote", "input_applied"}:
            continue
        record_payload = record["payload"]
        if record["kind"] == "approval_vote":
            vote = {"kind": "approval_vote", "payload": record_payload, "actor": record_payload.get("actor")}
        else:
            vote = record_payload.get("input")
        if not isinstance(vote, Mapping) or vote.get("kind") != "approval_vote":
            continue
        vote_payload = vote.get("payload")
        if not isinstance(vote_payload, Mapping) or vote_payload.get("decision") != "allow_session":
            continue
        target_operation = vote_payload.get("operation_id") or vote.get("operation_id")
        target_operation = target_operation or record_payload.get("target_operation_id") or record["operation_id"]
        if operation_id is None or target_operation != operation_id:
            continue
        if session_id is not None and record["session_id"] not in (None, session_id):
            continue
        if request_digest is not None and vote_payload.get("request_digest") != request_digest:
            continue
        if policy_digest is not None and vote_payload.get("policy_digest") != policy_digest:
            continue
        if rule_id is not None and vote_payload.get("rule_id") != rule_id:
            continue
        scope = vote_payload.get("scope")
        if isinstance(scope, Mapping):
            if session_id is not None and scope.get("session_id") not in (None, session_id):
                continue
            if scope.get("operation_id") not in (None, operation_id):
                continue
        vote_quorum = vote_payload.get("quorum", 1)
        if type(vote_quorum) is not int or vote_quorum < 1:
            continue
        if quorum is None:
            quorum = vote_quorum
        elif quorum != vote_quorum:
            return ()
        actor = vote.get("actor") or record_payload.get("actor")
        approval = dict(vote_payload)
        approval["actor"] = actor
        actor_key = str(_approval_actor(approval))
        if actor_key in seen_actors:
            continue
        seen_actors.add(actor_key)
        approvals.append(approval)
    if quorum is None or len(approvals) < quorum:
        return ()
    return tuple(approvals)


def explain_operation_policy(
    operation: Mapping[str, Any] | Sequence[Any],
    *,
    approval: Mapping[str, Any] | None = None,
    session_log: Iterable[Any] | None = None,
) -> str:
    """Explain a recorded operation using ledger fields only.

    No policy is re-evaluated and no plaintext request or result is required.
    """
    if not isinstance(operation, Mapping):
        records = tuple(operation)
        operation_record = next(
            (view for view in (_ledger_record_view(record) for record in records) if view and view["kind"] == "op_completed"),
            None,
        )
        operation = operation_record or {}
        if session_log is None:
            session_log = records
    elif session_log is None and isinstance(operation.get("records"), Iterable):
        session_log = operation["records"]
        if "policy_decision" not in operation and not isinstance(operation.get("payload"), Mapping):
            records = tuple(session_log)
            operation_record = next(
                (view for view in (_ledger_record_view(record) for record in records) if view and view["kind"] == "op_completed"),
                None,
            )
            operation = operation_record or operation
            session_log = records
    payload = operation.get("payload") if isinstance(operation.get("payload"), Mapping) else operation
    decision = payload.get("policy_decision") if isinstance(payload, Mapping) else None
    session_id = operation.get("session_id") or payload.get("session_id") or "unknown"
    if approval is None:
        candidate = operation.get("approval") or payload.get("approval")
        if isinstance(candidate, Mapping):
            approval = candidate
    if approval is None and session_log is not None and isinstance(operation, Mapping):
        matched = _approvals_from_session_log(operation, session_log)
        if matched:
            approval = matched[0] if len(matched) == 1 else {"_approvals": matched}
    if not isinstance(decision, Mapping):
        return f"Session {session_id} has no recorded policy decision for this operation."
    text = (
        f"Session {session_id} used policy {decision.get('policy_digest', 'unknown')} and matched rule "
        f"{decision.get('rule_id', 'unknown')}, resulting in {decision.get('effect', 'unknown')}."
    )
    if approval is not None:
        approvals = approval.get("_approvals")
        if isinstance(approvals, Sequence) and not isinstance(approvals, str | bytes | bytearray):
            details = ", ".join(f"{_approval_actor(item)} at {_approval_time(item)}" for item in approvals)
            text += f" Approved by {details}."
        else:
            actor = _approval_actor(approval)
            when = _approval_time(approval)
            text += f" Approved by {actor} at {when}."
    return text


explain_policy_decision = explain_operation_policy
policy_explanation = explain_operation_policy
explain_operation = explain_operation_policy
normalize_policy = normalize_policy_document
policy_digest = policy_document_digest


__all__ = [
    "DeclarativePolicyDecisionPoint",
    "PolicyAdmission",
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
