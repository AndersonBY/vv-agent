# Cross-Language Parity & Forward-Only Rules

Canonical shared behavior lives in sibling `../vv-agent-contract/` and its versioned GitHub releases.
Python (`vv-agent`) is the required implementation (`v46.0.0+`); `vv-agent-rs` is frozen at contract `23.0.0` / package series `0.21.x` for maintenance only. Implementations are not independent contract sources.

## Snapshot & Verification Workflow

- `contract.lock.json` pins the exact contract version, Git revision, release artifact, and fixture digest. Read it before any parity work.
- `tests/fixtures/parity/` is a generated vendored snapshot. Never edit it directly; update `vv-agent-contract/` first and run `scripts/contract_snapshot.py sync`.
- Follow `vv-agent-contract/docs/change-workflow.md` for classification, required implementation adoption, status transitions, and central CI gates. Support-matrix schema 2 lists required implementations explicitly and pins each implementation's own contract version; schema 1 is rejected.
- Model-visible prompts and built-in tools, public defaults, errors, side effects, cancellation, persistence, events, App Server protocol, and wire fixtures require canonical changes and real producer behavior tests in each required implementation.
- Language-idiomatic API spelling must preserve canonical inputs, outputs, and safety boundaries; record the shared rule centrally and the Python mapping in `docs/parity-contract.md`.
- Do not mark a version `verified` until required implementations select the contract, their real producer suites and full gates pass, and central CI records their revisions. Frozen Rust does not block Python adoption; preserve its pinned version and verified baseline.
- Record incomplete required adoption as an explicit open gap. Reactivating Rust needs a new maintainer decision and full adoption of the then-current contract.

## Forward-Only & Storage Major Rules

- Keep `HEAD` forward-only. Maintain one current public and wire shape, and delete superseded readers, aliases, shims, migrations, fixtures, tests, and documentation in the same change across required implementations. Git tags provide old runtimes.
- Within one storage major, add optional fields, enum values, or record kinds only behind a higher feature level. Missing additions must preserve old behavior, unknown fields and kinds must remain rejected, and changing the meaning or removing an existing field requires a new store major.
- Do not keep old behavior alive in code for compatibility. Prefer a breaking replacement when it improves the design, and update active callers in the same change.
- Schema and protocol versions are strict rejection boundaries, not decoder selectors. Reject missing, stale, unknown, and malformed versions, and reject unknown fields unless the central contract defines a typed extension map.
- A record or inbox schema bump makes every stored session unreadable, finished ones included. Mark such a change as a store boundary in release notes and keep `docs/upgrading.md` accurate about how hosts migrate across it.
