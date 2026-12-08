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

<<<<<<< HEAD
Feature level 5 retains the W6a baseline bytes and skips the W6b decision point.
`PolicyAdmission.operation_fields()` evaluates the decision point only at
admission. Recovery callers pass the retained decision to `replay_decision()`
and therefore never re-query policy. Full host-facing session creation and
multi-approver record publication remain pending the producer adoption gate.

`vv_agent.kernel._approval_durable` provides the Contract 45 vote payload
shape and deterministic replay ledger used by parity tests. It validates the
retained request, policy, rule, expiry, tenant, scope and complete Principal
for each vote, rejects duplicate actors, and emits one quorum grant. The
active S1 reducer consumes the vote only after the canonical Contract 45
schema is adopted.
=======
The current package contract is 44.2.0. This module deliberately does not add
level-6 persistence, approval quorum, or reducer changes until the corresponding
contract snapshot is adopted.

`vv_agent.kernel._approval_durable` contains the Contract 45 vote payload shape
and a deterministic replay ledger for preparation and parity tests. It validates
the retained request, policy, rule, expiry, tenant, scope and complete Principal
for every vote, rejects duplicate actors, and emits one quorum grant. The active
S1 reducer does not consume this payload until the canonical Contract 45 schema
and its cross-runtime fixtures are adopted.
>>>>>>> 571def93 (feat(approval): add contract45 durable vote replay)
