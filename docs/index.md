# vv-agent documentation

These documents are the source of truth for how vv-agent works. They are
versioned with the code, so a reader or a coding agent can rely on the
repository instead of chat history. `README.md` (and `README_ZH.md`) is the
place to start if you are new.

## Using vv-agent

| Document | Read it when you want to |
| --- | --- |
| [architecture.md](architecture.md) | Understand the runtime layout, module boundaries and invariants. |
| [model-settings.md](model-settings.md) | Configure `LLM_SETTINGS`, key files, model defaults and exact model resolution. |
| [token-counting.md](token-counting.md) | Understand provider usage, capacity planning and retained evidence. |
| [runtime-control.md](runtime-control.md) | Wait for and resume replies, approvals, background work, cancellation and events. |
| [run-budgets.md](run-budgets.md) | Limit tokens, tool calls, wall time or host cost for a run. |
| [output-validation.md](output-validation.md) | Validate a typed final output and allow one tools-free repair. |
| [bash-process-management.md](bash-process-management.md) | Run, query and stop shell commands, including background ones. |

## Hosting vv-agent

| Document | Read it when you want to |
| --- | --- |
| [host-integration.md](host-integration.md) | Run sessions on many workers against one PostgreSQL database. |
| [gateway.md](gateway.md) | Try the W5 WebSocket and HTTP/SSE gateway with separate workers. |
| [session-model-selection.md](session-model-selection.md) | Let users switch the model of a running session. |
| [upgrading.md](upgrading.md) | Move a host with stored sessions to a newer release. |
| [app-server.md](app-server.md) | Talk to vv-agent over the JSONL App Server protocol. |
| [app-server-interactions.md](app-server-interactions.md) | Render retained questions and send targeted typed answers. |
| [app-server-tool-results.md](app-server-tool-results.md) | Read paged tool bodies and retained file/image resources. |
| [app-server-host-integration.md](app-server-host-integration.md) | Embed the App Server in a desktop app, IDE or service. |
| [app-server-runtime-mapping.md](app-server-runtime-mapping.md) | See how App Server threads, turns and items map onto sessions. |

## Working on vv-agent

| Document | Read it when you want to |
| --- | --- |
| [development.md](development.md) | Set up, test, lint and run live tests. |
| [session-kernel.md](session-kernel.md) | Change the session kernel: log, inbox, leases, recovery, stores. |
| [parity-contract.md](parity-contract.md) | Change behavior governed by `vv-agent-contract`. |
| [session-kernel-capability-matrix.md](session-kernel-capability-matrix.md) | Find the module and test behind each runtime capability. |
| [session-kernel-baseline.md](session-kernel-baseline.md) | Check or reproduce the kernel performance measurements. |

## Releases

The 2.0.0 candidate targets Contract 46.0.0. See [upgrade notes](upgrading.md#200).

The current release is [1.3.1](releases/1.3.1.md). It includes the W5 gateway,
the P6 W6b policy and W8 audit features, with Contract 45.1.0 centrally
verified for Python. The [1.1.0 W5 candidate](releases/1.1.0.md) is retained
as historical context; it was superseded by the 1.3.0 release.
The [0.42.0 release](releases/0.42.0.md) added remote execution environments.
[0.41.0](releases/0.41.0.md) introduced the W4 distributed driver.
The S1 storage release is [0.40.0](releases/0.40.0.md).
Release notes live in [releases/](releases/): [0.36.0](releases/0.36.0.md), [0.35.4](releases/0.35.4.md), [0.35.0](releases/0.35.0.md), [0.34.1](releases/0.34.1.md), [0.34.0](releases/0.34.0.md), [0.33.3](releases/0.33.3.md), [0.33.2](releases/0.33.2.md), [0.33.1](releases/0.33.1.md), [0.33.0](releases/0.33.0.md), [0.32.0](releases/0.32.0.md), [0.31.3](releases/0.31.3.md), [0.31.2](releases/0.31.2.md), [0.31.1](releases/0.31.1.md), [0.31.0](releases/0.31.0.md), [0.30.5](releases/0.30.5.md), [0.30.4](releases/0.30.4.md), [0.30.3](releases/0.30.3.md), [0.30.2](releases/0.30.2.md), [0.30.1](releases/0.30.1.md), [0.30.0](releases/0.30.0.md), [0.29.0](releases/0.29.0.md), [0.28.0](releases/0.28.0.md), [0.27.1](releases/0.27.1.md), [0.27.0](releases/0.27.0.md), [0.26.0](releases/0.26.0.md), [0.25.0](releases/0.25.0.md), [0.24.0](releases/0.24.0.md),
[0.23.1](releases/0.23.1.md), [0.23.0](releases/0.23.0.md),
[0.22.0](releases/0.22.0.md). Store and API changes that hosts must act on are
collected in [upgrading.md](upgrading.md#version-notes).

## Other entry points

- `examples/README.md`: runnable examples.
- `local_settings.example.py`: settings template with placeholder keys.
- `pyproject.toml`: package metadata, dependency groups, pytest markers and
  lint settings.
- `tests/`: the executable behavior contract.

## Keeping docs useful

- Put a change in the one document that owns the behavior, and link to it from
  elsewhere instead of restating it.
- Describe how things work now. Test counts, gate results and adoption status
  belong in release notes and the contract support matrix, not in reference
  docs.
- Keep `AGENTS.md` short; it points here.
- Use commands that run from the repository root and relative paths such as
  `src/vv_agent/config.py`.
- If a documented behavior can drift, point to the test that pins it.
