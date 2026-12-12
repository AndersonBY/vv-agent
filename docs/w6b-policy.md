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

`explain_operation_policy()` reads a recorded operation and can derive durable
approval votes from the same session log. It matches the operation, request
digest, policy decision and scope before rendering distinct approvers and their
approval times. It does not re-evaluate policy or read request and result
bodies, so it is safe to use as a ledger-only explanation while the Contract
45 S1 reducer remains active.

Feature level 5 retains the W6a baseline bytes and skips the W6b decision point.
`PolicyAdmission.operation_fields()` evaluates the decision point only at
admission. Recovery callers pass the retained decision to `replay_decision()`
and therefore never re-query policy.

Feature level 6 records the retained policy digest and decision. The S1 reducer
accepts only Contract 45 `approval_vote` records whose operation, request,
policy, rule, expiry, tenant, scope and Principal match the parked approval.
Votes from distinct same-tenant users are counted toward the declared quorum.
Duplicate actors and self-approval are rejected, and a quorum creates one
durable `allow_session` grant that the start gate consumes.

The Contract 45 snapshot and cross-runtime fixture validation are complete in
the released Python 1.2.0 tree. Central adoption and release passed for the
exact Python/Contract pair; see the [release notes](releases/1.2.0.md) and the
Contract [support matrix](https://github.com/AndersonBY/vv-agent-contract/blob/main/support-matrix.json).
