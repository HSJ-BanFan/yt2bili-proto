# yt2bili-proto

Generalizable YouTube-to-Chinese batch video dubbing, bidirectional A/V synchronization, strict single-line hardsub rendering, and sentence-group coherent long-video production pipeline (`v0.4.0`).

## Highlights

- **Silence-snapped lossless batching (`plan`)**: Downloads lightweight full audio (unless `--no-full-audio`) and snaps both chapter sub-splits and chapterless boundaries to real silence midpoints (`silencedetect`), guaranteeing 100% gapless coverage without cutting mid-sentence.
- **Single-download fast-cut + auto-resume + IO/CPU staggered prefetch (`run-all`)**: Downloads `full_source.mp4` once per job (auto-reused by `run-chunk` and `run-all`), fast-cuts chunks locally with uniform `yuv420p` / `90000` timescale, automatically resumes past completed chunks (`[SKIP resumed]`, with explicit warning if `needs_review_cues > 0`), and prefetches chunk `k+1`'s local slice + CPU ASR in a background thread while chunk `k` runs network-bound LLM/TTS IO.
- **Hybrid soft-dip VAD + targeted seam re-ASR + hard protected syntactic spans (`asr.py`)**: Thread-safe singleton caches (`Parakeet-TDT-0.6B-v3 int8` + Silero VAD at ~10x real-time / 0 VRAM for EN/25 EU languages; `faster-whisper` for CJK/other via `--asr-engine auto|parakeet|whisper`) replace mechanical 20s chopping with soft-dip trough cutting, same-audio overlap deduplication, precision-first forced-edge `.` downgrade, targeted `±2.5s` local re-ASR on broken lexical seams only, hard protected syntactic spans (phrasal verbs, `about 560 lines`, `det+noun`, `aux+verb`), and deterministic `sentence_id` grouping (`group_size <= 4`, `<= 18s`, `boundary_movable_after`).
- **Sentence-group joint LLM pipeline + living glossary + two-layer O(1) memory (`translator.py`)**:
  - **Sentence-group joint Tier-1 (+0 extra calls)**: Translates sibling cues sharing `sentence_id` together into one cohesive Chinese sentence without cutting inside groups across blocks, naturally dissolving spoken disfluencies without unwarranted `……` glue or duplicate boundary verbs.
  - **Global Pass-0 Glossary and story memory**: Multi-Chunk `run-all` freezes a Job-wide Glossary before translation and projects terms into each Chunk. `story_state.json` keeps an immutable `premise` and per-Chunk snapshots. Its top-level progress and `recent_summary` always describe the highest Chunk snapshot, including after an earlier Chunk rerun.
  - **Whole-group Tier-2 escalation + deterministic coherence guard (`check_group_coherence`)**: Sub-batches strictly on whole-group boundaries (`<= 12` cues/call) with neighbor group context, rejecting cross-cue `……`, boundary modal/verb duplication, and dropped numbers/acronyms.
- **Zero-LLM `±350ms` boundary sliding + concurrent bidirectional sync + honest `needs_review` (`dubber.py`)**: Bounded async Edge-TTS (`--tts-concurrency 3`) + exact 1D DP internal boundary sliding within `sentence_id` groups (respecting `locked` cues, scene cuts, and outer bounds) + parallel `0.88x–1.18x` rubberband fitting. Impossible slots are surfaced honestly via `needs_review` + `infeasible_reason` rather than over-speeding or silently clipping tails.
- **Adaptive H.264 encoder + strict single-line / POS-safe bilingual hardsubs + group-aware `review.html` (`render.py`)**: Cached encoder probing (`--video-encoder auto|nvenc|qsv|mf|x264|x264-medium`), lazy `jieba.posseg` POS-aware single-line cards (`WrapStyle=2`, `<= 18.5` CJK width, auto-stripping accidental non-final continuation `……`), `G{id}` group pills, `滑界 ±Nms` indicators, and an explicit red `needs_review` alert card in `review.html`.
- **Zero-drift PCM-WAV `stitch` & incremental `re-render`**: Sample-accurate 48kHz PCM WAV concatenation with single-pass AAC encode + lossless `-c:v copy` (`audio_stitch_mode="pcm_zero_drift"`), `--bilingual` / `--clean` stitch modes, and locked-sibling-safe `re-render` preserving v0.4 group provenance and `llm_usage`.

## Commands

Run commands from `yt2bili-proto/` via `uv run yt2bili-proto <subcommand>`:

### 1. `plan` — Probe metadata & build silence-snapped chunk plan

```bash
uv run yt2bili-proto plan "https://youtu.be/jVBlkOF8sHk" \
  --job mattpocock_demo \
  --target-chunk-sec 180 \
  --max-chunk-sec 300
```

Add `--no-full-audio` to skip downloading full audio / silence detection.

### 2. `run-chunk` — Run full pipeline on one batch (or `--range MM:SS-MM:SS`)

Automatically reuses `jobs/<job>/full_source.mp4` if already cached.

```bash
uv run yt2bili-proto run-chunk \
  --job mattpocock_demo \
  --chunk 0 \
  --asr-engine auto \
  --voice tech \
  --bgm-mode auto \
  --video-encoder auto \
  --tts-concurrency 3 \
  --both-subs
```

Key flags:
- `--asr-engine`: `auto|parakeet|whisper` (default `auto` -> `Parakeet-TDT-0.6B-v3 int8` for EN/EU, `faster-whisper` for CJK/other)
- `--asr-model`: `faster-whisper` fallback/CJK model (`tiny|base|small|medium|turbo|large-v3-turbo`, default `small`)
- `--asr-device`: `auto|cpu|cuda` (default `auto`)
- `--voice`: preset (`tech` -> `zh-CN-YunxiNeural`, `news` -> `zh-CN-YunyangNeural`, `lively` -> `zh-CN-YunjianNeural`, `female` -> `zh-CN-XiaoxiaoNeural`) or any raw Edge-TTS voice ID (default `tech`)
- `--tts-provider`: pluggable TTS adapter (`edge` or `fish-audio`; documented hooks for `azure-f0`, `indextts-2.5`)
- `--diarizer`: optional `pause_turn` offline heuristic or lazy `pyannote` adapter
- `--tts-rate`: base speaking rate (default `+0%`)
- `--tts-concurrency`: max concurrent async TTS synthesis requests (default `3`)
- `--bgm-mode`: `auto|none|duck-original|separate-cpu` (default `auto`)
- `--video-encoder`: `auto|nvenc|qsv|mf|x264|x264-medium` (default `auto`)
- `--bilingual`: render `output_dub_bilingual.mp4` in strict 2-line ZH+EN mode
- `--both-subs`: render BOTH strict 1-line `output_dub_sub.mp4` and strict 2-line `output_dub_bilingual.mp4` with toggle in `review.html`
- `--no-sub`: render only `output_dub_clean.mp4` without subtitles
- `--sub-box`: semi-opaque dark box behind subtitles
- `--max-height`: max download resolution height (default `1080`)
- `--no-scene-detect`, `--force-glossary`

Fish Audio uses `FISH_AUDIO_API_KEY` from the environment and Fish voice reference
IDs in `--voice` or `tts.speaker_voices`. Synthesized WAVs are cached by text,
voice, model, and rate. For a diarized `podcast_interview` Style Profile, configure
`speaker_voices = { SPEAKER_00 = "FISH_VOICE_ID_A", SPEAKER_01 = "FISH_VOICE_ID_B" }`
under `[tts]`; Edge users can use `tech` and `female` instead. Unmapped cues use
the default voice. `pause_turn` alternates labels at pauses and does not identify
speakers acoustically; labels restart per Chunk. `pyannote` requires the optional
`pyannote.audio` package, accepted community-1 model terms, and `HF_TOKEN` when
loading an uncached model. Its pipeline runs only when selected.

For JSON-first upload and resumable post-publish enrichment, follow
[the publishing skill](skills/yt2bili-publish/SKILL.md). The optional `mcp-serve`
command exposes the same four publishing services over stateless stdio JSON-RPC.

### 3. `run-all` — Batch range with single-download fast-cut, auto-resume & staggered prefetch

```bash
uv run yt2bili-proto run-all \
  --job mattpocock_v3_long \
  --from-chunk 0 \
  --to-chunk 2 \
  --asr-engine auto \
  --voice tech \
  --bgm-mode auto \
  --video-encoder auto \
  --tts-concurrency 3 \
  --llm-base-url https://api.example.com/v1 \
  --llm-model google/models/gemini-3.5-flash-lite \
  --tier2-model anycodex/gpt-6.1-sol
```

Extra `run-all` flags:
- `--no-full-source`: disable one-time `full_source.mp4` download (fall back to per-chunk `yt-dlp`)
- `--force-rerun`: ignore auto-resume skip checks and re-run completed chunks
- `--no-prefetch`: disable background IO/CPU staggered prefetch of next chunk's slice + ASR

### 4. `re-render` — Fast incremental re-dub & re-render from `cues_editable.json`

Edit `jobs/<job>/chunks/chunk_000/cues_editable.json` (tweak `"zh"` / `"en_clean"` and optionally set `"locked": true`), then run:

```bash
uv run yt2bili-proto re-render --job mattpocock_demo --chunk 0 --both-subs
```

Supports `--voice`, `--tts-provider`, `--tts-rate`, `--tts-concurrency`, `--bgm-mode`, `--video-encoder`, `--bilingual`, `--both-subs`, `--no-sub`, and `--sub-box` while preserving existing `llm_usage` metrics.

### 5. `stitch` — Zero-drift lossless concatenation back into full video

```bash
uv run yt2bili-proto stitch --job mattpocock_v3_long
# Stitch bilingual hardsubs (output_dub_bilingual.mp4):
uv run yt2bili-proto stitch --job mattpocock_v3_long --bilingual
# Or stitch clean (no-hardsub) archive:
uv run yt2bili-proto stitch --job mattpocock_v3_long --clean
```

Subtitle Variant filenames are consistent across Chunk and stitched outputs:

| Subtitle Variant | Chunk output | Stitched output |
| --- | --- | --- |
| `zh_single` | `output_dub_sub.mp4` | `stitched_dub_sub.mp4` |
| `bilingual` | `output_dub_bilingual.mp4` | `stitched_dub_bilingual.mp4` |
| `none` | `output_dub_clean.mp4` | `stitched_dub_clean.mp4` |

`sync_report.json` and `stitch_report.json` record `subtitle_variant`. With `--both-subs`, the sync report describes the primary `zh_single` output and lists both outputs in `subtitle_variants`. Legacy Jobs with bilingual `output_dub_sub.mp4` remain readable when their sync report has `bilingual: true`.

`stitch` also exports `publish_package.json` with the shared glossary expressions, aligned title, description, and chapter metadata, and rendered-cue terminology checks. See the [publish package reference](docs/publish-package.md) for input files, validation fields, and reusable helpers.

## Configurable Audio Mixing

`run-chunk`, `run-all`, and `re-render` accept an `[audio]` table in the same TOML configuration as the LLM settings. The default `wilderness` style (alias `discovery`) blends quiet original ambience and vocal cadence under the Chinese dub: original gain 0.14, a gentle −5 dB vocal-presence dip at 1800 Hz, and a soft ducking knee with 750 ms release to smooth short clause pauses. `balanced` keeps more original audio, `subtle` keeps less, and `clean` (alias `dub-only`) sets original and instrumental gains to zero. `custom` starts from the wilderness defaults.

```toml
[audio]
preset = "wilderness"
bgm_mode = "duck-original"
# orig_weight = 0.10
# duck_release_ms = 900.0
```

`bgm_mode = "auto"` uses the existing BGM detector; set `duck-original` to keep the blend on every video. `none` renders only the dub. `separate-cpu` uses `bgm_weight` for a pre-separated instrumental stem and requires that stem to exist. Weights are linear gains before final loudness normalization; the default target is −16 LUFS.

Override any mix field with `YT2BILI_AUDIO_<FIELD>` (for example `YT2BILI_AUDIO_ORIG_WEIGHT=0.1`, `YT2BILI_AUDIO_DUCK_RELEASE_MS=900`, or `YT2BILI_AUDIO_BGM_MODE=duck-original`). CLI flags override environment variables, which override TOML. A preset selected at a higher layer resets lower-layer style values, while explicit fields at its own or a higher layer override the preset. An omitted `--bgm-mode` respects the file/environment setting; an explicit `--bgm-mode auto` selects detection.

```bash
uv run yt2bili-proto re-render --job myjob --chunk 0 \
  --audio-preset subtle --bgm-mode duck-original --orig-weight 0.1 --duck-release-ms 900
```

Flags also include `--dub-weight`, `--bgm-weight`, `--duck-threshold`, `--duck-ratio`, `--duck-attack-ms`, `--duck-knee`, `--orig-vocal-cut-db`, and `--target-lufs`. See [yt2bili.example.toml](yt2bili.example.toml) for bounds and tuning notes. Resolved mix settings appear in `sync_report.json` and the `review.html` metadata header. Use `re-render` or `run-all --force-rerun` to apply a changed mix to completed chunks.

## Pluggable & Tiered LLM Configuration

By default, glossary extraction and duration-budgeted bulk translation use Bilibili's free `Index-Translate-35B-A3B` endpoint, while syllable-bounded timing rewrites fall back to `Index-Homura-9B`.

Copy [yt2bili.example.toml](yt2bili.example.toml) to `yt2bili.toml` and set your endpoints and model names. The local config files are ignored by Git. Without config files, built-in stage defaults apply. Tier-2 defaults use 8192 tokens, scale by 600 tokens per Cue, and cap at 16384 tokens.

`run-chunk`, `run-all`, and `re-render` load only the file selected by `--config PATH` or `YT2BILI_CONFIG`. These explicit selections are hermetic and never add an automatic local overlay. A missing selected file is an error.

Without an explicit selection, discovery loads `./yt2bili.toml` and overlays `./yt2bili.local.toml` when present. Nested tables preserve lower-layer keys that the local file does not replace. Each file receives strict validation before overlay. An `[audio]` preset in the local file resets lower-layer gains and ducking settings, then applies local field overrides. BGM routing retains its own priority.

Explicit CLI flags override `YT2BILI_*` environment variables, which override TOML, which overrides built-in defaults. Omitted flags have no effect. Stage settings override role settings within TOML. CLI and environment role parameters also override file stage settings.

```bash
uv run yt2bili-proto run-chunk --job myjob --config yt2bili.local.toml
```

Use `[llm.tier1]`, `[llm.tier2]`, and `[llm.fallback]` for endpoints and role parameters. Tier-2 inherits the resolved Tier-1 URL and key when omitted or empty. Set `enabled = false` to disable Tier-2. The fallback defaults to `Index-Homura-9B` and supports `YT2BILI_FALLBACK_BASE_URL`, `YT2BILI_FALLBACK_MODEL`, and `YT2BILI_FALLBACK_API_KEY`.

Tier-2 group rewrites run at most two batches concurrently within each round. Set `--tier2-max-concurrency 1`, `YT2BILI_TIER2_MAX_CONCURRENCY=1`, or `max_concurrency = 1` under `[llm.tier2]` to compare with serial execution. `[llm.stages.batch_group_rewrite]` can override the role value; CLI and environment role overrides take precedence over TOML stages. Batches retain whole sentence groups and a fixed context snapshot. Results and call records merge in input order before cross-group checks and candidate TTS; the next round still waits for TTS feedback. Recursive split recovery uses the same worker slot. Parameter rejections stop queued requests while already-running requests finish. Changing only concurrency preserves accepted-text cache keys. Recorded LLM latency remains a sum of logical-call durations, not wall-clock time when requests overlap.

Set credentials through `api_key_env = "OPENAI_API_KEY"` and export that variable in your shell. Plaintext `api_key` is forbidden in TOML. `extra_body` rejects credential and request control keys. Reports contain safe model and endpoint metadata, with credentials and URL query strings removed.

The example lists all ten stage tables and their fields, including `glossary_pass0_global` and `tier1_term_repair`. Both stages support stage parameters and `thinking_level`. Token budgets scale with Cue count before applying the cap. Use `--llm-temperature`, `--tier2-max-tokens`, `--tier2-thinking-level`, `--tier2-thinking-protocol`, or the corresponding `YT2BILI_*` environment variables for temporary overrides. Numeric fields, capability flags, thinking controls, and batch limits support the `llm`, `tier2`, and `fallback` prefixes. Configure `extra_body` in TOML. Boolean environment values accept `true`, `false`, `1`, or `0`. Changing LLM settings invalidates translation and polish caches. `run-all` resumes completed Chunks only when their Subtitle Variant, boundaries, Glossary fingerprint, and audio lock match.

### Thinking Level Configuration & Truncation Handling

- **Managed fields**: Configure `thinking_level` (`auto`, `off`, `on`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) at the role level (`[llm.tier1]`, `[llm.tier2]`, `[llm.fallback]`) or per stage (`[llm.stages.*]`), and `thinking_protocol` (`auto`, `openai_effort`, `openrouter`, `chat_template`, `deepseek_thinking`, `none`) at the role level.
- **Conservative auto-detection**: `thinking_protocol = "auto"` only maps known official hosts (`api.openai.com` and `generativelanguage.googleapis.com` -> `openai_effort`; `openrouter.ai` -> `openrouter`; `api.deepseek.com` -> `deepseek_thinking`; `index-translate.bilibili.com` -> `chat_template`) and never guesses a gateway's wire protocol from model names. Unrecognized/custom gateways resolve to `unknown` and remain unconfigured unless you set `thinking_protocol` explicitly (or pass provider parameters via `extra_body`). When Tier-2 inherits Tier-1's `base_url`, it also inherits Tier-1's `thinking_protocol` unless overridden.
- **Strict validation (no silent clamping)**: Capability checks operate at the protocol level plus documented mandatory-reasoning restrictions (for example `o1`/`o3`/`o4` and `deepseek-r1`/`deepseek-reasoner` reject `thinking_level = "off"`, and `gpt-5-pro` rejects levels other than `high`; other models' exact supported effort subsets remain unverified locally). Unsupported `thinking_level` values for the resolved protocol (such as `medium` on binary `chat_template`/`deepseek_thinking`, `on` on `openai_effort`, or any explicit non-`auto` level on `unknown`/`none`) raise `ConfigError` instead of clamping or converting `off` into enabled thinking. Explicit `thinking_level` (including `auto`) fails fast when combined with explicit `enable_thinking_false`, while explicit non-`auto` `thinking_level` fails fast when combined with thinking keys in `extra_body` (`reasoning_effort`, `reasoning`, `thinking`, `chat_template_kwargs.enable_thinking`, `google.thinking_config`); leaving `thinking_level` at `auto` or omitted still allows manual `extra_body` thinking parameters on custom gateways. Provider `HTTP 400`/`422` parameter rejections fail immediately across both transport retries and batch splitting without stripping the setting (genuine context-length `HTTP 400` errors can still split batches).
- **Truncation & timeout notes**: Responses ending with `finish_reason="length"` raise `LLMOutputTruncatedError` rather than returning partial JSON, allowing multi-item batches to split and recover cleanly while preventing truncated outputs from being returned or cached as complete (some callers may still cache subsequent successful single-item fallback outputs). Reasoning-token accounting and supported effort subsets vary by provider and model, and `timeout` is passed to Python `urllib` as a socket operation timeout rather than a guaranteed whole-request deadline.

For highest quality and minimum LLM calls on long videos, pair a fast Tier-1 translator (e.g. `google/models/gemini-3.5-flash-lite`) with a batched Tier-2 surgical fixer (e.g. `anycodex/gpt-6.1-sol`) via CLI flags or environment variables:

```bash
# Via CLI flags:
uv run yt2bili-proto run-chunk --job myjob --chunk 0 \
  --asr-engine auto --voice tech --bgm-mode auto --both-subs \
  --llm-base-url https://api.example.com/v1 \
  --llm-model google/models/gemini-3.5-flash-lite \
  --tier2-model anycodex/gpt-6.1-sol

# Optional extra reflection pass (normally unnecessary when using strong Tier-1):
#   --two-pass-reflect

# Or via environment variables:
# Tier-1: YT2BILI_LLM_BASE_URL, YT2BILI_LLM_API_KEY, YT2BILI_LLM_MODEL
# Tier-2: YT2BILI_TIER2_BASE_URL, YT2BILI_TIER2_API_KEY, YT2BILI_TIER2_MODEL
```
