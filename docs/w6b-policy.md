# W6b policy preparation

`vv_agent.policy` provides a standard-library policy document normalizer,
RFC 8785/SHA-256 digest, local matcher, and `PolicyDecisionPoint` protocol.
Policy facts are supplied by trusted host code. A policy decision has the S1
shape `{policy_digest, rule_id, effect}` and can be copied into the existing
`policy_decision` slot when the level-6 contract is adopted.

`ToolPolicy.to_policy_document()` and `tool_policy_to_document()` convert the
existing allow, deny, metadata, terminal, and approval fields into ordered
rules. A `can_use_tool` callback is evaluated only after a declarative `allow`
and can turn that result into a deny. It cannot widen a deny or bypass an
approval requirement.

`explain_operation_policy()` reads a recorded operation and optional approval
answer. It does not re-evaluate policy or read request and result bodies, so it
is safe to use as a ledger-only explanation while the Contract 44 S1 reducer
remains active.

The current package contract is 44.2.0. This module deliberately does not add
level-6 persistence, approval quorum, or reducer changes until the corresponding
contract snapshot is adopted.
