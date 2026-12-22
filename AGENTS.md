# AGENTS.md

This file is a routing map; `docs/` is the versioned source of truth. (`CLAUDE.md` symlinks here.)

## Documentation Index

- `docs/index.md` — master documentation map; read first for multi-file changes.
- `docs/architecture.md` — runtime, SDK, tools, memory, backend, and workspace boundaries.
- `contract.lock.json`, `docs/parity-contract.md`, `docs/cross-language-parity-rules.md` — canonical `vv-agent-contract` (`v46.0.0`) parity, snapshot sync, and forward-only store rules.
- `docs/development.md` — setup, test selection, linting, and release hygiene.
- `docs/model-settings.md` — model defaults, `LLM_SETTINGS` resolution, and live-test configuration.
- `docs/upgrading.md` — session store (record, inbox, SQL schema) breaking-change boundaries.

## Repository Rules

- Work from the repository root and run Python tooling via `uv run ...`.
- Never read, edit, or commit `local_settings.py` (contains real keys); use `local_settings.example.py` for templates.
- Never add model aliases for independent provider models; resolve exact keys from `LLM_SETTINGS`.
- Never edit `tests/fixtures/parity/` directly; update `../vv-agent-contract/` and run `scripts/contract_snapshot.py sync`.
- Keep `HEAD` strictly forward-only (`vv-agent-rs` is frozen at `23.0.0` / `0.21.x` and does not block Python adoption). Reject stale/unknown schema versions and unknown fields.
- Keep defaults aligned across CLI, README, examples, tests, and `local_settings.example.py`, and update `docs/` when behavior changes.

## Common Commands

```bash
uv sync --dev
uv run python scripts/contract_snapshot.py check
uv run ruff format --check .
uv run ruff check
uv run pytest
# Targeted iteration:
uv run pytest tests/test_config.py tests/test_sdk_client.py tests/test_runtime.py
# Opt-in live tests:
VV_AGENT_RUN_LIVE_TESTS=1 uv run pytest -m live
```

## Change Boundaries

- Config & CLI: `src/vv_agent/config.py`, `src/vv_agent/cli.py`
- Runtime & SDK: `src/vv_agent/runtime/`, `src/vv_agent/sdk/`
- Tools & Workspace backends: `src/vv_agent/tools/`, `src/vv_agent/workspace/`
- Update matching `tests/test_*.py` modules whenever changes cross these boundaries.
