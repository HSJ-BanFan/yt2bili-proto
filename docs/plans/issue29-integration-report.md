# Issue 29 local integration result

Issue 29's core modules now run through the public Job pipeline and PR34's existing cache ownership. This report records the local integration delivery before commit and PR creation were authorized. It does not establish production translation-quality acceptance. Reviewers can use the [committed evidence and reproduction commands](../evidence/issue29.md) without relying on the local scratch paths below.

## Baseline and preservation

The core slice began at `0b3d46887f100bac3f0bd0726d6987ef25fa84e8`. Its report and evidence remain in `docs/issue29-core.md`. Before integration, all 19 changed/untracked files were copied byte-for-byte to `D:\99_Temp\issue29-preintegration-lv659taj\files`, with hashes, binary patch and HEAD record beside them. No core source or evidence was discarded.

`git merge --ff-only origin/main` fast-forwarded only this isolated worker branch to independently verified PR34 merge `910f97ab14b9a7fca0ef9132f91baaf11898e86f`. No commit was created during reconciliation. All 19 preserved file SHA-256 values still matched after the fast-forward. The branch is `HSJ-BanFan/source-caption-core-issue29`, at `D:\02_Dev\Workbenches\Orca\yt2bili-proto\source-caption-core-issue29`. The integration baseline is `910f97a`.

## Integrated behavior

`PipelineDependencies.source_caption_fetcher` is the single acquisition seam. `run-all` and `run-chunk` acquire one bounded source snapshot per invocation before cache checks or prefetch. Local configuration is `[source_caption]` with `sidecar`, `provenance` and `enabled`; CLI accepts `--source-caption`, `--caption-provenance manual|auto` and `--no-source-caption`. TOML paths resolve relative to the explicit config file. A plan can save a sidecar declaration, and resume inherits it when omitted. Omitted provenance is auto.

The existing default fetcher probes metadata through `run_cmd`, chooses source-language manual then native auto, screens out target-language and `tlang` tracks, and fetches the screened native URL without cookie arguments. Acquisition uses unique external temporary scratch. The Job retains bounded content, provenance, format, status and a content identity in `source_caption_track.json`. It does not retain a signed caption URL. Failures produce visible `fetch_failed` class-only diagnostics and pure local ASR behavior.

The existing audio-only Pass-0 and video prep paths project whole source caption spans to Chunk-local coordinates and verify them against local acoustic words. Cross-Chunk caption spans are omitted conservatively, without text clipping or invented timing. Each Chunk has `source_caption_audit.json`; the Job has a scoped `source_caption_audit.json` summary. Mixed local results remain `mixed_local_verification`, rather than a global success claim. Missing/corrupt snapshot and missing audit artifacts recover on subsequent public execution.

S5 Cue config carries bounded content/provenance/language/policy identity. Caption changes invalidate Cue-derived stages while retaining acoustic ASR where its inputs remain unchanged. Both prep paths pass verified results to the real ASR segmentation interface. Raw ASR words are retained, captions provide only bounded soft weights at existing word cuts, and only locally accepted manual references enter Tier-1 lexical hints or confirmed semantic evidence. Auto never gains confirmation from a caller flag. Existing negation, numeric and code-identity contradiction checks and uncertain review behavior remain in force.

Pass-0 seeds premise immediately after its existing global classification call. Non-Pass-0 execution seeds bounded provisional metadata before first translation, with no premise-only request. The first completed Chunk can finalize background while the actual opening premise is retained for stable Chunk 0 resume. A changed Pass-0 build can refresh its model-derived premise. Recent summary and previous-tail context remain empty on Chunk 0.

Tier-1 lookahead stays in the supplied Chunk and uses up to three raw source Cues after each group-safe block. Final lookahead is empty. Context-only IDs cannot enter the final output; malformed/unknown/duplicate/reordered responses use bounded existing fallback or explicit `TranslationCoherenceError`. Human locks persist through caption-driven Cue regeneration and translation.

PR34 `translation_config` now includes premise, actual prior context, title and Tier-1 policy in the existing translation identity. It records source/context subidentities so deterministic glossary revalidation cannot silently accept caption or premise changes. Caption/reference data propagate through Cue source identity. `chunk_identities` includes source evidence in audit identity; `audit_policy_version` includes caption and semantic policy. Audit-only policy bumps revalidate saved products without TTS or encoding. This extends the accepted #27 owner rather than introducing another cache.

Reading settings flow through the existing Style Profile subtitle config and `SubtitleStyler` into public rendering. They remain outside translation and TTS configuration. `reading_cps` and `max_hold_ms` alter layout only. Existing audio, translation, TTS and mix bytes remain reusable. The core card rules retain actual speech, internal card timing and next starts, cap added hold at 800ms after existing mouth-close hold, enforce a 40ms safe gap and actual Chunk cap, and reject impossible overlapping/out-of-Chunk speech instead of truncating it.

## Evidence and commands

All test Jobs and artifacts are in unique external scratch. Real pipeline, caption verification, ASR segmentation, glossary processing, memory, Tier-1 prompt/response validation, semantic review, sync and subtitle code ran behind fake external caption/model/TTS/media adapters. No live model, paid TTS, platform acceptance or actual translation quality is measured.

The preserved core-only result was 1082 tests and 505 subtests passing, followed by 86 tests for its final human-evidence compatibility delta. The integrated sequence is recorded as follows:

| Command or case | Exit and observed result | Evidence |
| --- | --- | --- |
| Initial public Job tests | Exit 1; 12 fixture adapter signature failures | `D:\99_Temp\issue29-public-job1.txt` |
| Public Job fixture correction | Exit 1; 10 passed, 2 resume/premise failures | `D:\99_Temp\issue29-public-job2.txt` |
| Opening premise resume fix plus PR34 regressions | Exit 0; 34 passed | `D:\99_Temp\issue29-public-job3.txt` |
| Core plus integrated public contracts | Exit 0; 71 passed | `D:\99_Temp\issue29-public-job4.txt` |
| Integration, PR34 cache, pipeline, audio consistency and phase1b | Exit 0; 105 passed, 14 subtests | `D:\99_Temp\issue29-integrated-related.txt` |
| First integrated full offline suite | Exit 0; 1114 passed, 505 subtests | `D:\99_Temp\yt2bili-issue29-offline-4rmfloum\pytest.txt` |
| Expanded public Job plus PR34 cache cases | Exit 0; 42 passed | `D:\99_Temp\issue29-public-final1.txt` |
| Expanded full offline suite | Exit 0; 1124 passed, 505 subtests | `D:\99_Temp\yt2bili-issue29-offline-yizuje0k\pytest.txt` |
| Delivered full offline suite | Exit 0; 1124 passed, 505 subtests | `D:\99_Temp\yt2bili-issue29-offline-quwua7se\pytest.txt` |

Reproduce the full verification from this worktree:

```powershell
$env:UV_PROJECT_ENVIRONMENT='D:\99_Temp\yt2bili-issue29-core-zoceq6em\venv'
$env:PYTHONIOENCODING='utf-8'
uv run --offline python .audit/run_issue29_offline.py
```

The script proves two barriers before tests run. An intentional socket connection fails with `Issue29 offline socket guard`, and an attempted URL subprocess fails with `Issue29 offline remote subprocess guard`. Both probe logs are retained beside the final `pytest.txt`. This covers Python socket calls and caption command execution. UV uses offline dependency resolution. Fake transport contracts still do not certify provider behavior.

The exact related command was `uv run --offline --with pytest python -m pytest tests/test_issue29_integration.py tests/test_cache_revalidation_and_parallel_dl.py tests/test_pipeline_deps_and_cli.py tests/test_audio_consistency.py tests/test_phase1b_pipeline.py -q --basetemp D:\99_Temp\issue29-integrated-related`. Later expanded public/cache tests ran under the same proven startup guard.

`.audit/compare_issue29_integration.py` exports PR34 source plus preserved core files to external scratch and uses the same public Job fixture for both versions. It compares observable contracts, not identity constants. Run with `uv run --offline --with pytest python .audit/compare_issue29_integration.py`. The successful JSON is `D:\99_Temp\issue29-integration-comparison-9cvecd2i\comparison.json`:

| Public Job behavior | Core only | Integrated |
| --- | --- | --- |
| Caption fetch count | 0 | 1 |
| First target has manual `ref_en` | false | true |
| Premise available on first block | false | true |
| Chunk caption audit exists | false | true |

The first comparison fixture omitted legacy BGM fields and failed; its trace remains in `D:\99_Temp\issue29-integration-comparison-wvmys_3r`. The corrected fixture feeds the same complete BGM adapter data to both versions.

Public tests cover URL/local manual/auto/missing/failed/rejected/malformed/wrong-language/shifted/sparse caption tracks; screened native source-language selection excluding `tlang`; local sidecar default auto; Pass-0/no-Pass-0 first premise; Chunk-local timing; lookahead and final empty context; caption content/provenance/policy invalidation; premise invalidation; ASR reuse; audit-only revalidation; layout-only reuse; missing artifacts/corrupt snapshot recovery; and locked human text. The core file independently covers immutable acoustic words with a changed safe segmentation, forged auto confirmation, local contradictory spans, context-only ID rejection/retries, quote/length guards, bilingual/internal card and no-room/timing cap cases.

## Sensitive outputs, scope and limitations

`.audit/check_issue29_sensitive_outputs.py` reads only changed source/test/docs and synthetic caption artifacts. It does not read credential stores. It checked 32 changed text files and 91 caption artifacts with no findings. The first scanner pattern matched its own generic regex; the scanner was narrowed to actual PEM/key shapes, and the corrected result is `D:\99_Temp\issue29-sensitive-check2.txt`. Structured caption audit/snapshot fields have no signed URLs, authorization headers, cookie references or API keys. External caption text remains untrusted data and is deliberately preserved as content.

The delivered check included this report and final Job summaries: 33 changed text files and 149 caption artifacts, no findings, exit 0. Its output is `D:\99_Temp\issue29-delivered-sensitive.txt`.

`git diff --check` passed. No original Job, credential, account or media artifact was read or written during tests. No other active worktree was modified. No commit, push, PR, Issue closure, main merge, release, deployment or video publication occurred. The fast-forward affected only this worker branch and was explicitly authorized.

Remaining limits are real platform transport acceptance, live model quality, actual reading-speed calibration and independent review. Local language/person heuristics and caption association remain conservative and are documented in `docs/issue29-core.md`. Caption spans crossing a Chunk or Cue boundary can be omitted; the system falls back to local ASR. The read-hold API has no scene-cut knowledge. Job caption summaries are scoped to selected Chunks, not evidence of full-video correctness. No unresolved local test blocker remains. Independent review was not run because this dispatch requires this worker alone.
