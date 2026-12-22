# Context capacity and usage

The SDK uses provider measurements for token budgets. Missing usage stays
unavailable, including failed attempts, output repair and calls made for
Session Memory. A reported zero remains zero. An explicitly estimated custom
adapter result cannot supply billed usage. The host's unavailable metric
policy determines whether a limited run may continue. The App Server context
view and live stream progress are estimates only.

## Planning a request

For an unchanged primary input prefix, the kernel uses the latest successful
primary input measurement in this turn. It adds the estimated size of messages
after that prefix, including the assistant response, tool calls, tool results
and newly admitted user input. It never adds completion usage twice. A changed
prefix, model selection, context replacement, strict rendering or unavailable
input measurement causes the host to size the rendered messages again.

Planning uses compact UTF-8 JSON for the projected messages and UTF-8 for
Session Memory text. Three bytes per planning unit, rounded up, gives a
stable approximation for the existing thresholds. Empty inputs use zero.
Serialization includes image URLs and tool-call arguments. Image encoding,
tool schemas, provider framing and compression ratios can make the provider's
measurement differ substantially. Keep an output reserve and compaction
buffer. The provider remains authoritative for prompt-too-long errors.
Recovery uses bounded summary and emergency attempts and preserves unread
inputs, tool groups and artifact references.

## Replay

A previous usage observation can trigger planning. Eligibility for replacing
a tool result and accepting a summary always uses the deterministic local
policy. A level-4 worker binds the model to the UTF-8 policy, authenticates
the digest of each logical request and retains the resulting planning
observations. Historical exact receipts still use their original digest,
binding and observations. A worker cannot claim or continue a different
active binding. Drain such turns with the original worker before rollout.
