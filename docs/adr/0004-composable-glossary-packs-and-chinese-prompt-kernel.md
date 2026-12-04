---
status: accepted
---

# Composable Glossary Packs and Chinese Prompt Kernel

We separate reusable domain `Glossary Pack`s (`glossaries/*.toml` plus gitignored `glossaries/local.toml`) from `Style Profile`s and per-Job `Glossary` files under an explicit 5-layer merge precedence (`confirmed manual Job entries > local.toml > CLI/Profile domain packs > base.toml > Pass-0 / Chunk LLM discoveries`) with opt-in `glossary promote` write-back. Across all ten localization LLM stages, we also replace the split English/Chinese prompt stack with a single-source-of-truth always-on Chinese `role="system"` prompt kernel (structural invariants, the exact stage JSON Schema, and `<tone_card>` JSON data) paired with pure dynamic-data `role="user"` payloads.

## Considered Options

- **Hardcoded Python whitelists, profile-embedded glossaries, or automatic write-back**: Hardcoding kept acronyms and brands in Python coupled engine logic to vocabulary and leaked ad-hoc test names; embedding full term tables inside each `Style Profile` prevented sharing domain packs (`ai_coding`, `gamedev_godot`, `gaming_acg`) across styles; auto-mutating persistent packs from single-video runs risked polluting future Jobs with transient terms.
- **Stacking English `role="system"` Tone Card prose onto rule-heavy Chinese `role="user"` prompts**: Duplicating constraints across two languages caused Pass-0 JSON Schema drift between `system` and `user` messages, leaked hardcoded software-engineering examples into non-technical genres, and reduced provider system-prompt prefix cache hits.

## Consequences

- Explicit `--config` / `YT2BILI_CONFIG` hermetic mode skips `glossaries/local.toml` (matching ADR 0001), `pack_locked` entries cannot be overwritten by Pass-0 or Chunk LLM calls, and persisting new terms requires explicit `yt2bili-proto glossary promote` (`--dry-run` diff and conflict check by default before `--write`).
- Within each stage and `Style Profile`, `role="system"` stays invariant across Chunks and batches—maximizing LLM prefix caching—while `<tone_card>` remains isolated editorial data that cannot override structural invariants or stage JSON Schemas.
- Downstream `publish-prepare` and `publish-validate` consume the same frozen Job `Glossary` `policy` (`keep`, `keep_with_note`, `translate`) and `strictness` (`hard` blocking violations vs. `soft` warnings) across `Publish Plan`, cover text, `Native Chapter`s, and `Seek Directory`.
