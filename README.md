# yt2bili-proto

Modular source-to-Chinese video localization and Agent-First Bilibili publishing pipeline: silence- and ASR-snapped Chunk planning, composable domain Glossary Packs, sentence-group coherent Chinese translation, bidirectional A/V dubbing sync, POS-aware single-line / bilingual hardsub rendering, 3-layer cover production, and gated hybrid Bilibili release with post-release viewer feedback alignment.

## Highlights

- **Silence- & ASR-snapped lossless Chunk planning (`plan`)**: Downloads lightweight full audio (unless `--no-full-audio`) and snaps both chapter sub-splits and chapterless boundaries to silence midpoints (`silencedetect`) plus local continuous-audio ASR + RMS trough probing (unless `--no-asr-boundary-snap`), guaranteeing gapless coverage without cutting mid-utterance.
- **Single-download fast-cut, auto-resume & staggered prefetch (`run-all`)**: Reuses `full_source.mp4` once per Job across `run-chunk` and `run-all`, slices Chunks locally with uniform `yuv420p` / `90000` timescale, resumes past completed Chunks when Subtitle Variant, boundaries, Glossary fingerprint, and audio lock match (`[SKIP resumed]`, warning if `needs_review_cues > 0`), and prefetches Chunk `k+1`'s slice + CPU ASR in the background while Chunk `k` runs network-bound LLM/TTS IO.
- **Hybrid Soft-VAD + seam re-ASR + syntactic Cue grouping (`asr/`)**: Thread-safe singleton caches (`Parakeet-TDT-0.6B-v3 int8` + Silero VAD at ~10x real-time / 0 VRAM for EN/25 EU languages; `faster-whisper` for CJK/other via `--asr-engine auto|parakeet|whisper`) combine soft-dip trough segmentation, overlap deduplication, forced-edge punctuation downgrade, targeted `±2.5s` re-ASR on broken lexical seams, protected syntactic spans, and global DP `sentence_id` grouping (`group_size <= 4`, `<= 18s`, `boundary_movable_after`).
- **Composable Glossary Packs + unified Chinese prompt kernel + O(1) story memory (`glossary/`, `llm/`, `translation/`)**:
  - **Composable `Glossary Pack`s & Pass-0 freeze**: Seeds each Job's `Glossary` from domain packs (`glossaries/*.toml` + optional gitignored `local.toml`) under 5-layer precedence before Pass-0 global recall freezes terminology across Chunks; `glossary promote` reviews and writes curated Job terms back to packs on demand.
  - **Always-on Chinese `role="system"` kernel & pure-data `role="user"`**: All 10 LLM stages share structural invariants, stage-verified JSON Schemas, and `<tone_card>` editorial data in `role="system"` while `role="user"` carries only compact dynamic Cue/Glossary/context payloads—maximizing provider prefix cache hits.
  - **Sentence-group Tier-1 & bounded-concurrent Tier-2**: Translates sibling Cues sharing `sentence_id` jointly into natural Chinese spoken cadence, maintains `story_state.json` (`premise` + per-Chunk snapshots), and escalates timing-infeasible groups to whole-group Tier-2 rewrites (`<= 12` Cues/call, bounded concurrency) with deterministic number/acronym/disfluency coherence guards (`check_group_coherence`) and `Index-Homura-9B` single-Cue fallback.
- **Zero-LLM `±350ms` boundary sliding + bidirectional duration sync (`dubbing/`)**: Pluggable async TTS (`edge` or `fish-audio`, `--tts-concurrency 3`), exact 1D DP internal boundary sliding within `sentence_id` groups (respecting `locked` Cues, scene cuts, and outer bounds), and parallel `rubberband` tempo fitting via explicit `SyncRewriteHooks`. Impossible slots surface honestly via `needs_review` + `infeasible_reason`.
- **Adaptive H.264 encoding + POS-safe hardsubs + template-driven `review.html` (`rendering/`)**: Cached hardware/software encoder probing (`auto|nvenc|qsv|mf|x264|x264-medium`), lazy `jieba.posseg` POS-aware single-line and 2-line bilingual cards (`WrapStyle=2`), top-left ASS visual `NOTE` overlays on first appearance of `keep_with_note` terms, and standalone template-rendered `review.html` + `cues_editable.json`.
- **Zero-drift PCM-WAV `stitch` & Agent-First hybrid Bilibili publishing (`pipeline/`, `cover/`, `bilibili/`)**: Sample-accurate 48kHz PCM WAV concatenation with `-c:v copy`, 3-layer cover generation (`KeyframeSampler` -> `CoverBuilderRegistry` -> `CoverPostGate`), JSON-first `publish-prepare` / `publish-validate` (with tiered `Glossary` consistency gate) / `publish` / `post-publish` contracts behind the `Visibility Gate`, and cookie-free `feedback-fetch` viewer comment/danmaku timeline alignment.

## Modular Architecture

Core packages under `src/yt2bili_proto/` follow deep-module boundaries with explicit dependency seams (see `GLOSSARY.md` and `docs/adr/0001..0004.md`):

| Module / Subpackage | Responsibility |
| --- | --- |
| `profiles.py`, `config.py` | Orthogonal `Style Profile` (`profiles/*.toml`) and `Channel` (`[channels.<name>]`) resolution, plus hermetic/layered `[audio]`, `[llm]`, and runtime configuration ([ADR 0001](docs/adr/0001-orthogonal-style-profile-and-channel.md)). |
| `asr/` (`engines`, `vad_seams`, `segmentation`, `boundary`) | Model caches & ASR engine adapters, Soft-VAD speech segmentation & local seam re-ASR, protected syntactic spans & global DP Cue/group builder, and continuous-audio Chunk boundary probing. |
| `glossary/` (`schema`, `packs`, `recall`, `matcher`, `audit`, `promote`) | Schema v2 `Glossary` normalization & fingerprinting, composable TOML `Glossary Pack` 5-layer merging, statistical candidate recall, NFKC/inflection phrase matching, Cue-group terminology auditing, and atomic `glossary promote` diff/write-back ([ADR 0004](docs/adr/0004-composable-glossary-packs-and-chinese-prompt-kernel.md)). |
| `llm/` (`client`, `tracker`) | `LLMTransport` protocol and `UrllibLLMClient` HTTP transport, `thinking_level` / `thinking_protocol` wire assembly, truncation detection (`LLMOutputTruncatedError`), and `LLMCallTracker` accounting. |
| `translation/` (`prompts`, `memory`, `coherence`, `tier1`, `tier2`) | Always-on Chinese `role="system"` prompt kernels & pure-data `role="user"` builders, `story_state.json` two-layer memory, deterministic coherence guards, Tier-1 block translation/repair/reflection, and bounded-concurrent Tier-2 group rewrites ([ADR 0004](docs/adr/0004-composable-glossary-packs-and-chinese-prompt-kernel.md)). |
| `dubbing/` (`adapters`, `audio_ops`, `slider`, `sync`) | `EdgeTTSAdapter` & `FishAudioTTSAdapter`, WAV silence trim & `rubberband` tempo ops, `±350ms` 1D DP intra-group boundary sliding, and bidirectional duration sync with explicit `SyncRewriteHooks`. |
| `rendering/` (`audio_mix`, `subtitle_cards`, `ass_writer`, `encoder`, `review_report`, `templates/review.html.tpl`) | Sidechain-ducking FFmpeg filtergraph, `jieba.posseg` POS-safe card splitting, SRT/ASS & visual `NOTE` overlays, H.264 encoder probing/muxing, and template-based `review.html` verification. |
| `pipeline/` (`deps`, `plan_flow`, `pass0_flow`, `chunk_flow`, `stitch_flow`, `publish_flow`, `manifest`, `timeline`, `registries`, `runner`) | Explicit `PipelineDependencies` injection, `plan` / Pass-0 / `run-chunk` / `run-all` / `re-render` / `stitch` orchestration, `Job Manifest` lifecycle tracking, authoritative `Timeline Map`, and gated publishing workflows. |
| `cover/` (`sampler`, `spec`, `builders`, `gate`) | 3-layer cover pipeline: keyframe candidate sampling (`cover_grid.jpg`), `CoverSpec` contract, `html_playwright` / `pillow_template` / `external_gen` builders, and `CoverPostGate` checks. |
| `bilibili/` (`catalog`, `validators`, `publisher`, `web_client`, `post_publish`, `feedback`), `mcp_server.py` | Hybrid `biliup-cli` + `BiliWebClient` release (`human_type2`, `Visibility Gate`, `<= 10` `Native Chapter`s, pinned `Seek Directory`), `uncertain` / `awaiting_human` recovery, read-only `feedback-fetch`, and optional stateless stdio `mcp-serve` ([ADR 0002](docs/adr/0002-cli-and-file-contracts-as-primary-agent-interface.md), [ADR 0003](docs/adr/0003-bilibili-hybrid-publish-and-human-pause-boundary.md)). |

## Style Profiles & Composable Glossary Packs

### Style Profiles (`profiles/*.toml`)

A `Style Profile` (`--profile <name-or-path>`) bundles account-independent voice, pacing elasticity, audio mix, subtitle look, `Tone Card`, cover defaults, and mounted `Glossary Pack`s, kept orthogonal to publishing `Channel` (`--channel <name>`) credentials and destination policy. Resolution checks explicit TOML paths first, then `./profiles/<name>.toml`, `~/.config/yt2bili/profiles/<name>.toml`, and embedded wheel built-ins:

| Style Profile | Target Genre | Default Voice & Subtitle Stance | Default `glossary_packs` |
| --- | --- | --- | --- |
| `tech_walkthrough` *(default)* | Software engineering, coding demos, technical tutorials | `tech` (`+0%`), `zh_single`, top-left term `NOTE`s, `wilderness` mix | `["base", "ai_coding"]` |
| `gaming_commentary` | Game breakdowns, new-release gameplay, indie gamedev devlogs | `lively` (`+4%`), `zh_single`, top-left term `NOTE`s, `balanced` mix | `["base", "gamedev_godot", "gaming_acg"]` |
| `science_explainer` | Science and causal explainers | `news` (`+0%`), `zh_single`, `separate-cpu` BGM stem routing | `["base"]` |
| `podcast_interview` | Multi-speaker interviews and podcasts | `speaker_voices` (`host`/`guest`), `bilingual` boxed subs, `700ms` pauses | `["base"]` |
| `vlog_lifestyle` | Personal vlogs, travel, everyday stories | `female`, compact `zh_single` without term `NOTE`s, `balanced` mix | `["base"]` |
| `fast_entertainment` | High-tempo entertainment & reaction videos | `lively` (`+6%`), `0.92x–1.25x` tempo, tight `zh_single` (`15.0` width) | `["base"]` |

### Composable Glossary Packs (`glossaries/*.toml`) & `glossary promote`

Built-in packs live in `glossaries/*.toml`:
- `base`: Universal technical acronyms (`API`, `CLI`, `GPU`, `LLM`, `FPS`, etc.) and major platform/product/language names (`keep`, `strictness = "hard"`).
- `ai_coding`: AI, Agent workflows, LLM engineering, and modern software development (`AGENTS.md`, `worktree`, `context window`, `sub-agent`, etc.).
- `gamedev_godot`: Godot 4 nodes (`SceneTree`, `TileMapLayer`, `GDScript`, `CharacterBody2D`), shaders, pixel art, and indie gamedev terms.
- `gaming_acg`: Online game mechanics (`PVE`, `PVP`, `DPS`, `roguelike`, `metroidvania`, `cooldown`, `skill tree`) and ACG community vocabulary.
- `local` (`glossaries/local.toml`, gitignored): Optional personal override layer automatically applied in standard mode and skipped in hermetic `--config` / `YT2BILI_CONFIG` runs.

When seeding or updating `jobs/<job>/glossary.json`, entries merge in strict 5-layer precedence:
1. **Confirmed manual Job entries** (`origin = "manual"` / `human_locked`)
2. **`glossaries/local.toml`** (non-hermetic runs only)
3. **CLI `--glossary-pack` overrides** above **`Style Profile` `glossary_packs`**
4. **`glossaries/base.toml`**
5. **Pass-0 and per-Chunk LLM discoveries** (never overwriting `pack_locked` entries)

Job generation activates only pack entries found in source cues, the title, or content metadata. Use `[keep_named]` entries such as `"Claude Code" = { aliases = ["clawed code"] }` to keep a complete name and its transcription variants. Pass-0 prefers configured Tier-2, falls back to Tier-1, and requires one decision per `candidate_id` before freezing. Cache reuse requires the current `build_identity`; historical frozen files without it are rebuilt while preserving manual and `pack_locked` entries.

Single-video Jobs never silently mutate persistent packs. Curate confirmed Job terms back into a target pack with `glossary promote` (defaults to `--dry-run`):

```bash
# Preview additions and conflicts against a target pack (read-only dry-run):
uv run yt2bili-proto glossary promote --job godot_devlog --to gamedev_godot --json

# Promote selected confirmed terms atomically to glossaries/local.toml:
uv run yt2bili-proto glossary promote --job godot_devlog --to local --terms "Coyote Time,Hitstop" --write
```

## Agent-Driven Production

Agents localize a selected source video through [skills/yt2bili-produce/SKILL.md](skills/yt2bili-produce/SKILL.md): plan or resume a Job, run production, inspect quality, apply supported repairs, re-render, and verify the stitched result before handing off to the publishing Skill. Detailed translation, dubbing-sync, and mix repair branches live in [the quality-repair reference](skills/yt2bili-produce/references/quality-repair.md).

The production Skill makes the CLI and editable Cue contracts a bidirectional interface: the tool produces media and diagnostic evidence, and the Agent interprets that evidence and submits supported edits for regeneration. It is an operating workflow, not an installed autonomous supervisor or a guarantee that every warning can be resolved automatically.

Expose the Skill folder and its referenced project docs through the Bot runtime's skill-discovery mechanism, alongside CLI and workspace access. Installing the Python package alone does not register these repository Skills. `plan`, `run-*`, `re-render`, and `stitch` print indented JSON on success but have no `--json` flag or structured failure envelope.

The Agent repair interface uses one JSON object on stdout (and exit 2 when blocked):

```bash
yt2bili-proto --jobs-dir JOBS_ROOT quality-prepare --job JOB --chunk 0 --output PACKET --json
yt2bili-proto --jobs-dir JOBS_ROOT quality-import --job JOB --chunk 0 --input RESPONSE --json
yt2bili-proto --jobs-dir JOBS_ROOT quality-validate --job JOB --json
```

Review every packet group and save its `response_template` as a separate response. Corrections are pending until regenerated targets receive a current review; bounded timing proposals are acoustic-relative and cannot override human locks. Re-render affected Chunks and stitch before validation. The read-only production gate checks fresh byte-bound evidence, accepted semantic coverage, raw timing/coherence/terminology, full-plan PCM assembly, and actual media clocks. Publishing validation and upload/public-release execution enforce it too. Agent judgments remain attributed attestations, not code-proven content truth.

## Production Commands

Run commands via `uv run yt2bili-proto <subcommand>`:

### 1. `plan` — Probe metadata & build silence/ASR-snapped Chunk plan

```bash
uv run yt2bili-proto plan "https://youtu.be/jVBlkOF8sHk" \
  --job demo_job \
  --target-chunk-sec 180 \
  --max-chunk-sec 300
```

Add `--no-full-audio` to skip full-audio download and silence detection, or `--no-asr-boundary-snap` to skip local continuous-audio ASR + RMS boundary refinement.

### 2. `run-chunk` — Run full localization pipeline on one Chunk (or `--range MM:SS-MM:SS`)

Automatically reuses `jobs/<job>/full_source.mp4` when cached.

```bash
uv run yt2bili-proto run-chunk \
  --job demo_job \
  --chunk 0 \
  --profile gaming_commentary \
  --glossary-pack gamedev_godot \
  --asr-engine auto \
  --video-encoder auto \
  --tts-concurrency 3 \
  --both-subs
```

Key flags:
- `--profile`: `Style Profile` name (`tech_walkthrough`, `gaming_commentary`, `science_explainer`, `podcast_interview`, `vlog_lifestyle`, `fast_entertainment`) or explicit TOML path
- `--channel`: Publishing `Channel` name from `[channels.<name>]`
- `--glossary-pack`: Repeatable extra `Glossary Pack` name or TOML path layered above the `Style Profile` packs
- `--asr-engine`: `auto|parakeet|whisper` (default `auto` -> `Parakeet-TDT-0.6B-v3 int8` for EN/EU, `faster-whisper` for CJK/other)
- `--asr-model`: `faster-whisper` fallback/CJK model (`tiny|base|small|medium|turbo|large-v3-turbo`, default `small`)
- `--asr-device`: `auto|cpu|cuda` (default `auto`)
- `--voice`: preset (`tech` -> `zh-CN-YunxiNeural`, `news` -> `zh-CN-YunyangNeural`, `lively` -> `zh-CN-YunjianNeural`, `female` -> `zh-CN-XiaoxiaoNeural`), Fish voice ID, or raw Edge-TTS voice ID
- `--tts-provider`: pluggable TTS adapter (`edge` or `fish-audio`)
- `--diarizer`: optional `pause_turn` offline heuristic or lazy `pyannote` speaker diarizer
- `--tts-rate`: base speaking rate (e.g. `+0%`, `+4%`)
- `--tts-concurrency`: max concurrent async TTS synthesis requests (default `3`)
- `--bgm-mode`: `auto|none|duck-original|separate-cpu` (default `auto`)
- `--audio-consistency`: `global|per-chunk` (default `global`)
- `--video-encoder`: `auto|nvenc|qsv|mf|x264|x264-medium` (default `auto`)
- `--bilingual`, `--both-subs`, `--no-sub`, `--sub-box`, `--no-term-notes`
- `--max-height` (default `1080`), `--no-scene-detect`, `--force-glossary`, `--reset-human-edits`, `--two-pass-reflect`

Fish Audio reads `FISH_AUDIO_API_KEY` from the environment and uses Fish voice reference IDs in `--voice` or `tts.speaker_voices`. Synthesized WAVs are cached by text, voice, model, and rate. For a diarized `podcast_interview` `Style Profile`, configure `speaker_voices = { SPEAKER_00 = "FISH_VOICE_ID_A", SPEAKER_01 = "FISH_VOICE_ID_B" }` under `[tts]`; Edge users can map `tech` and `female`. Unmapped Cues fall back to the default voice. `pause_turn` alternates labels at pauses per Chunk without acoustic speaker identification; `pyannote` requires the optional `pyannote.audio` package, accepted community-1 model terms, and `HF_TOKEN` when loading an uncached model.

### 3. `run-all` — Multi-Chunk batch execution with Pass-0 Glossary, auto-resume & prefetch

```bash
uv run yt2bili-proto run-all \
  --job demo_long \
  --from-chunk 0 \
  --to-chunk 2 \
  --profile tech_walkthrough \
  --asr-engine auto \
  --video-encoder auto \
  --tts-concurrency 3 \
  --llm-base-url https://api.example.com/v1 \
  --llm-model google/models/gemini-3.5-flash-lite \
  --tier2-model anycodex/gpt-6.1-sol
```

Extra `run-all` flags:
- `--no-full-source`: disable one-time `full_source.mp4` download (fall back to per-Chunk `yt-dlp`)
- `--force-rerun`: ignore auto-resume skip checks and re-run completed Chunks
- `--no-prefetch`: disable background IO/CPU staggered prefetch of next Chunk's slice + ASR
- `--no-global-glossary-pass`: skip Pass-0 full-range ASR pre-scan and global frozen `Glossary` blueprint

### 4. `re-render` — Incremental re-dub & re-render from `cues_editable.json`

Edit `jobs/<job>/chunks/chunk_000/cues_editable.json` (tweak `"zh"` / `"en_clean"` and optionally set `"locked": true`), then run:

```bash
uv run yt2bili-proto re-render --job demo_job --chunk 0 --both-subs
```

Preserves locked human edits (unless `--reset-human-edits` is passed), group provenance, and existing `llm_usage` metrics.

### 5. `stitch` — Zero-drift lossless concatenation & `publish_package.json` export

```bash
uv run yt2bili-proto stitch --job demo_long
# Stitch bilingual hardsubs (output_dub_bilingual.mp4):
uv run yt2bili-proto stitch --job demo_long --bilingual
# Or stitch clean (no-hardsub) archive:
uv run yt2bili-proto stitch --job demo_long --clean
```

`Subtitle Variant` filenames stay consistent across Chunk and stitched outputs:

| Subtitle Variant | Chunk output | Stitched output |
| --- | --- | --- |
| `zh_single` | `output_dub_sub.mp4` | `stitched_dub_sub.mp4` |
| `bilingual` | `output_dub_bilingual.mp4` | `stitched_dub_bilingual.mp4` |
| `none` | `output_dub_clean.mp4` | `stitched_dub_clean.mp4` |

`sync_report.json` and `stitch_report.json` record `subtitle_variant` (and `subtitle_variants` under `--both-subs`). `stitch` also exports `publish_package.json` with shared `Glossary` expressions, aligned metadata, and rendered-Cue terminology checks; see [docs/publish-package.md](docs/publish-package.md).

## Agent-First Publishing & Post-Release Feedback

External coding agents (Claude Code, Codex, Agy, Pi) drive Bilibili release preparation, validation, hybrid upload, and post-release verification through JSON-first CLI contracts (`stdout` emits one sanitized JSON object; `stderr` carries diagnostics; exit code `2` signals blocked, `uncertain`, or `awaiting_human`). Follow [skills/yt2bili-publish/SKILL.md](skills/yt2bili-publish/SKILL.md) and [.agents/skills/verify-published-video/SKILL.md](.agents/skills/verify-published-video/SKILL.md):

1. **Prepare editable contracts (`publish-prepare`)**:
   ```bash
   uv run yt2bili-proto publish-prepare --job demo_long --profile gaming_commentary --channel main --json
   ```
   Recovers a missing `Timeline Map` from media if needed, samples cover keyframes (`cover_grid.jpg`), pre-aligns initial `publish_plan.json`, `chapters_plan.json`, `comment_plan.json`, and `cover_spec.json` against the Job's `Glossary` (preserving existing edits unless `--force`), and writes an `< 8000`-byte `agent_context_pack.json` containing structured `glossary_highlights` (`policy` + `strictness`).
2. **Validate offline (`publish-validate`)**:
   ```bash
   uv run yt2bili-proto publish-validate --job demo_long --json
   ```
   Verifies metadata bounds, `tid_v2` / `human_type2` taxonomy, cover spec & readiness, `<= 10` `Native Chapter`s, full `Seek Directory` coverage, and tiered `terminology_consistency` across `publish_plan.json`, `cover_spec.json`, `chapters_plan.json`, and `comment_plan.json` (`hard` term drift or ambiguous aliases block with `ok: false`; `soft` drift and untranslated generic English emit warnings).
3. **Dry-run & gated upload (`publish`)**:
   ```bash
   # Default safe dry-run (no cookie reads, cover builds, or network calls):
   uv run yt2bili-proto publish --job demo_long --channel main --dry-run --json

   # Private upload after explicit human confirmation (is_only_self=1 behind Visibility Gate):
   uv run yt2bili-proto publish --job demo_long --channel main --exec --json
   ```
   Live `--exec` builds/verifies the cover via `CoverPostGate` (`html_playwright`, `pillow_template`, or `external_gen`), uploads via `biliup-cli` behind the `Visibility Gate`, and records `publish_receipt.json`. Public visibility requires separate human-authorized `--confirm-public`. Preserved `uncertain` receipts reconcile against remote readback before any retry; `awaiting_human` pauses for human captcha/risk-control resolution in a normal browser.
4. **Resumable post-publish enrichment (`post-publish`)**:
   ```bash
   uv run yt2bili-proto post-publish --job demo_long --channel main --exec --confirm-public --json
   ```
   Executes idempotent substeps (`human_type2`, `visibility_public`, `collection_season`, `native_chapters`, `pinned_comment`; selectable via `--only`, catalog refresh via `--refresh-catalog`, or chained from `publish --post-publish`).
5. **Read-only viewer feedback & stream verification (`feedback-fetch`)**:
   ```bash
   uv run yt2bili-proto feedback-fetch --job demo_long --since 2026-01-01T00:00:00Z --json
   # Or online-only by BVID without a local Job:
   uv run yt2bili-proto feedback-fetch --bvid BV1xx411c7mD --json
   ```
   Requires no cookies, keeps `jobs/` strictly read-only, fetches public archive view, player chapters, comments, and danmaku, and maps viewer timestamps back to `Timeline Map` Chunks and nearby Cues (`untrusted_external_text: true`).
6. **Optional MCP adapter (`mcp-serve`)**: `uv run yt2bili-proto mcp-serve` exposes `publish-prepare`, `publish-validate`, `publish`, and `post-publish` as stateless stdio JSON-RPC tools sharing the exact same contracts and safety gates.

## Configurable Audio Mixing

`run-chunk`, `run-all`, and `re-render` accept an `[audio]` table in the same TOML configuration as the LLM settings. The default `wilderness` style (alias `discovery`) blends quiet original ambience and vocal cadence under the Chinese dub: original gain 0.14, a gentle −5 dB vocal-presence dip at 1800 Hz, and a soft ducking knee with 750 ms release to smooth short clause pauses. `balanced` keeps more original audio, `subtle` keeps less, and `clean` (alias `dub-only`) sets original and instrumental gains to zero. `custom` starts from the wilderness defaults.

```toml
[audio]
preset = "wilderness"
bgm_mode = "duck-original"
# orig_weight = 0.10
# duck_release_ms = 900.0
```

`bgm_mode = "auto"` uses the BGM detector; set `duck-original` to keep the blend on every video. `none` renders only the dub. `separate-cpu` uses `bgm_weight` for a pre-separated instrumental stem and requires that stem to exist. Weights are linear gains before final loudness normalization; the default target is −16 LUFS.

Override any mix field with `YT2BILI_AUDIO_<FIELD>` (for example `YT2BILI_AUDIO_ORIG_WEIGHT=0.1`, `YT2BILI_AUDIO_DUCK_RELEASE_MS=900`, or `YT2BILI_AUDIO_BGM_MODE=duck-original`). CLI flags override environment variables, which override TOML. A preset selected at a higher layer resets lower-layer style values, while explicit fields at its own or a higher layer override the preset. An omitted `--bgm-mode` respects the file/environment setting; an explicit `--bgm-mode auto` selects detection.

```bash
uv run yt2bili-proto re-render --job demo_job --chunk 0 \
  --audio-preset subtle --bgm-mode duck-original --orig-weight 0.1 --duck-release-ms 900
```

Flags also include `--dub-weight`, `--bgm-weight`, `--duck-threshold`, `--duck-ratio`, `--duck-attack-ms`, `--duck-knee`, `--orig-vocal-cut-db`, and `--target-lufs`. See [yt2bili.example.toml](yt2bili.example.toml) for bounds and tuning notes. Resolved mix settings appear in `sync_report.json` and the `review.html` metadata header.

## Pluggable & Tiered LLM Configuration

By default, glossary extraction and duration-budgeted bulk translation use Bilibili's free `Index-Translate-35B-A3B` endpoint, while syllable-bounded timing rewrites fall back to `Index-Homura-9B`.

Copy [yt2bili.example.toml](yt2bili.example.toml) to `yt2bili.toml` and set your endpoints and model names. Local config files (`yt2bili.toml`, `yt2bili.local.toml`, `glossaries/local.toml`) are ignored by Git. Without config files, built-in stage defaults apply. Tier-2 defaults use 8192 tokens, scale by 600 tokens per Cue, and cap at 16384 tokens.

`run-chunk`, `run-all`, and `re-render` load only the file selected by `--config PATH` or `YT2BILI_CONFIG`. These explicit selections are hermetic and skip automatic `yt2bili.local.toml` and `glossaries/local.toml` overlays. A missing selected file is an error.

Without an explicit selection, discovery loads `./yt2bili.toml` and overlays `./yt2bili.local.toml` when present. Nested tables preserve lower-layer keys that the local file does not replace. Explicit CLI flags override `YT2BILI_*` environment variables, which override TOML, which overrides built-in defaults. Stage settings override role settings within TOML; CLI and environment role parameters override file stage settings.

```bash
uv run yt2bili-proto run-chunk --job demo_job --config yt2bili.local.toml
```

Use `[llm.tier1]`, `[llm.tier2]`, and `[llm.fallback]` for endpoints and role parameters. Tier-2 inherits the resolved Tier-1 URL and key when omitted or empty. Set `enabled = false` to disable Tier-2. Tier-2 group rewrites run at most two batches concurrently within each round (`--tier2-max-concurrency 1`, `YT2BILI_TIER2_MAX_CONCURRENCY=1`, or `max_concurrency = 1` under `[llm.tier2]` runs serially). Set credentials through `api_key_env = "OPENAI_API_KEY"` and export that variable in your shell; plaintext `api_key` is forbidden in TOML.

### Thinking Level Configuration & Truncation Handling

- **Managed fields**: Configure `thinking_level` (`auto`, `off`, `on`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) at the role level (`[llm.tier1]`, `[llm.tier2]`, `[llm.fallback]`) or per stage (`[llm.stages.*]`), and `thinking_protocol` (`auto`, `openai_effort`, `openrouter`, `chat_template`, `deepseek_thinking`, `none`) at the role level.
- **Conservative auto-detection**: `thinking_protocol = "auto"` maps known official hosts (`api.openai.com` and `generativelanguage.googleapis.com` -> `openai_effort`; `openrouter.ai` -> `openrouter`; `api.deepseek.com` -> `deepseek_thinking`; `index-translate.bilibili.com` -> `chat_template`) without guessing wire protocols from model names. Unrecognized gateways resolve to `unknown` unless `thinking_protocol` is configured explicitly (or provider parameters are passed via `extra_body`).
- **Strict validation & truncation recovery**: Unsupported `thinking_level` combinations raise `ConfigError` rather than clamping silently. Responses ending with `finish_reason="length"` raise `LLMOutputTruncatedError`, allowing multi-item batches to split and recover cleanly without caching truncated JSON.
