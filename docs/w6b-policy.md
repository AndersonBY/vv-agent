# W6b policy preparation

`vv_agent.policy` provides a standard-library policy document normalizer,
RFC 8785/SHA-256 digest, local matcher, and `PolicyDecisionPoint` protocol.
Policy facts are supplied by trusted host code. A policy decision has the
Contract 45 shape `{policy_digest, rule_id, effect}` and is frozen into the
existing `policy_decision` slot for feature-level 6 records.

`ToolPolicy.to_policy_document()` and `tool_policy_to_document()` convert the
existing allow, deny, metadata, terminal, and approval fields into ordered
rules. A `can_use_tool` callback is evaluated only after a declarative `allow`
and can turn that result into a deny. It cannot widen a deny or bypass an
approval requirement.

`explain_operation_policy()` reads a recorded operation and optional approval
answer. It does not re-evaluate policy or read request and result bodies, so it
is safe to use as a ledger-only explanation while the Contract 44 S1 reducer
remains active.

Feature level 5 retains the W6a baseline bytes and skips the W6b decision point.
`PolicyAdmission.operation_fields()` evaluates the decision point only at
admission. Recovery callers pass the retained decision to `replay_decision()`
and therefore never re-query policy. Full host-facing session creation and
multi-approver record publication remain pending the producer adoption gate.
