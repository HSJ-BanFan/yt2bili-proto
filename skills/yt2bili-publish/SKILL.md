---
name: yt2bili-publish
description: Prepare, edit, validate, and execute a Job's Bilibili Publish Plan through the JSON-first CLI; recover uncertain uploads and human verification pauses.
---

# Agent-First Bilibili publishing

This workflow is portable across Claude Code, Codex, Agy, and Pi. Run commands
from the installed CLI or from the repository with `uv run yt2bili-proto`.
Use an existing Job and its local file contracts as the shared editing surface.
For a source video or a Job needing production or translation/dubbing-sync repair,
complete [the production Skill](../yt2bili-produce/SKILL.md) before this workflow.

Before publishing work, read `GLOSSARY.md` and these accepted contracts:

- `docs/adr/0001-orthogonal-style-profile-and-channel.md`: Style Profile controls aesthetics; Channel controls identity and publishing policy.
- `docs/adr/0002-cli-and-file-contracts-as-primary-agent-interface.md`: JSON stdout and editable local contracts are the primary agent interface.
- `docs/adr/0003-bilibili-hybrid-publish-and-human-pause-boundary.md`: Visibility Gate, uncertain-upload reconciliation, and human verification boundary.

## Workflow

1. Run `yt2bili-proto publish-prepare --job JOB --jobs-root JOBS --json`.
   Add `--profile NAME`, `--channel NAME`, and `--config FILE` when needed.
   Preparation resolves configuration without opening credentials, recovers a
   missing Timeline Map by probing existing media, and samples cover candidates.
   Use `--skip-keyframes` when sampling is unnecessary or ffmpeg is unavailable.
   Existing editable plans are preserved; use `--force` only when discarding their
   edits is intended. `--no-emit-context-pack` suppresses the Context Pack file.
2. Inspect `agent_context_pack.json` and `cover_grid.jpg` in the Job. The Context
   Pack bounds encoded UTF-8 size below 8,000 bytes and contains no raw Cue lists
   or full transcripts. Inspect selected frame images when the grid is absent.
3. Edit `publish_plan.json`, `chapters_plan.json`, `comment_plan.json`, and
   `cover_spec.json` directly. Keep `schema_version: 1`. Fill title, tags,
   source attribution with `【转载声明】`, and the actual `human_type2` separately
   from `tid_v2`; use a local cached `bili_catalog.json` when available. Keep all
   mapped starts in `full_chapters`, select at most 10 Native Chapters, and retain
   every full chapter start in the pinned Seek Directory. Media paths are relative
   to the Job and must stay inside it. `publish_plan.cover` must equal the cover
   spec's `output_path`. For `external_gen`, supply a local `external_image_path`.
4. Run `yt2bili-proto publish-validate --job JOB --jobs-root JOBS --json`.
   Completion requires `ok: true` and exit code 0. Correct every violation;
   inspect warnings, particularly missing cover builds and visual review requests.
   This Gate is offline and does not modify the Job's image or plan contracts.
   It also enforces current production evidence, semantic/timing quality, full-plan
   PCM coverage, and actual media clocks. Missing/stale generation bindings require
   production repair, re-render, and re-stitch; editing saved reports cannot waive them.
5. Run `yt2bili-proto publish --job JOB --jobs-root JOBS --dry-run --json`.
   This is also the default without `--exec`. Review the structured result before
   requesting authorization. Dry-run opens no cookies, builds no cover, and makes
   no network writes; production validation may invoke local ffprobe.
6. Ask the human for explicit confirmation of this Job's upload before adding
   `--exec`. Ask separately for public release before adding `--confirm-public`.
   The Visibility Gate sends `is_only_self=1` even when the editable plan requests
   public visibility. Only authorized `--confirm-public` sends `is_only_self=0`.
   Production quality is rechecked before upload and a separately confirmed public
   release. Uncertain-upload readback remains available even when local quality is
   stale; a new upload after `not_found` still requires all validation gates.
   A human may explicitly authorize both boundaries for a single run.
7. Run `yt2bili-proto publish --job JOB --jobs-root JOBS --channel NAME --exec --json`
   after confirmation. Add `--confirm-public` only with its separate authorization.
   Execution builds stale or missing covers with `html_playwright` and local
   `pillow_template` fallback, or the selected backend, and requires CoverPostGate
   success before upload. Inspect `publish_receipt.json` and the Job Manifest.
8. If `status` is `uncertain`, keep the receipt intact and resume the authorized
   `publish --exec --json` command: it performs remote reconciliation before any
   new upload. Recovery uses the original receipt's title, source, and attempt
   time even after plan edits. An ambiguous or incomplete readback remains fenced;
   only a complete `not_found` result permits retry. A succeeded receipt is
   idempotent: rerunning does not upload again or change its actual visibility.
9. If `status` is `awaiting_human`, stop for the human to resolve login, captcha,
   or risk-control in a normal browser session. Resume with the receipt intact
   for reconciliation.
10. Review `yt2bili-proto post-publish --job JOB --jobs-root JOBS --dry-run --json`.
    It loads the Publish Receipt, plans, and Timeline Map without credentials or
    remote calls. After authorization, add `--channel NAME --exec`; public release
    and public-only chapters/comments also require `--confirm-public`.
    Use `--only human_type2,visibility_public,collection_season,native_chapters,pinned_comment`
    to select unfinished substeps. `--refresh-catalog` plans a catalog refresh in
    dry-run and atomically refreshes the Job's catalog during execution.
    Preserve receipts across `awaiting_human` and `uncertain` results, resolve
    challenges in a normal browser, then rerun to resume from remote readback.
    Completed substeps are skipped, including previously posted comments.
    If the platform explicitly denies chapters because the video is at most one
    minute, the runner records chapters as skipped and continues to the pinned
    Seek Directory. Other permission failures remain blocked.
11. For a human-authorized combined run, add `--post-publish` (and optionally
    `--only SUBSTEPS`) to `publish --exec --confirm-public --json`. Upload must
    succeed before enrichment starts; blocked, uncertain, or awaiting-human
    uploads stop the chain. Dry-run plans both stages. Without `--post-publish`,
    the existing upload workflow retains its behavior.

The optional `yt2bili-proto mcp-serve` (or `python -m yt2bili_proto.mcp_server`)
exposes the same four services as stateless JSON-RPC tools. Tool results use the
same sanitized JSON contracts and authorization defaults as the CLI.

## Hard safety rules

- Always use `--json`. Parse stdout as exactly one JSON object; stderr holds
  sanitized diagnostics. Exit code 2 means blocked, uncertain, or awaiting human.
- Never read or print cookie files, cookie contents, tokens, or credential values.
  The Channel's `cookie_file` is the external cookie reference (`cookie_ref`);
  pass that reference to the publisher, which owns credential handling.
- Always run default `--dry-run` first. Live writes require explicit human
  confirmation before `--exec`, and public visibility requires separate confirmation.
- Never bypass captcha or risk-control. Preserve `awaiting_human` and `uncertain`
  receipts; deleting them defeats duplicate-upload protection.
- Keep credentials outside the Job. Plans, Context Packs, and receipts are
  reviewable public metadata contracts with sanitized diagnostics.
