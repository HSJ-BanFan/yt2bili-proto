---
status: accepted
---

# CLI and File Contracts as Primary Agent Interface

We make a JSON-first CLI paired with deterministic bidirectional file contracts (`agent_context_pack.json`, `publish_plan.json`, `chapters_plan.json`, `comment_plan.json`, `cover_spec.json`) and portable `SKILL.md`/`AGENTS.md` instructions the primary control plane for external agents (Claude Code, Codex, Agy, Pi). An MCP server is deliberately deferred to an optional thin stateless wrapper in Phase 3.

## Considered Options

- **MCP-first server**: Exposing pipeline and publishing steps primarily as MCP tools. Rejected as the primary layer because video localization and upload jobs run for minutes to hours, MCP client behavior varies across agent runtimes, and tool-argument payloads are harder for humans to inspect, diff, and hand-edit than workspace files.

## Consequences

- Every automation-facing CLI subcommand separates structured JSON on `stdout` from human logs on `stderr`, defaults external writes to `--dry-run`, and validates file contracts locally before any network side effect.
- Any future MCP server must remain a stateless adapter delegating to the same CLI/service contracts rather than introducing divergent logic.
