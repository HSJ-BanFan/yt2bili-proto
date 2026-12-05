# Issue37 fixed text timing evidence

Goal: preserve the accepted Chinese text during normal timing adaptation and stop repeated duration rewriting and review.

## Implementation and ownership

Initial semantic acceptance still precedes TTS. Ordinary timing uses digital edge-silence trimming, declared silence allowance, and pitch-preserving FFmpeg Rubber Band. It never expands a short sentence or requests a timing rewrite. Existing tempo bounds stay unchanged. The planner does not transfer a spoken source window across a sentence, scene boundary or human lock.

Optional `timing_rewrite_enabled=false`, `rewrite_call_budget=2` and `rewrite_budget_seconds=30` are available in SyncProfileConfig, the sync API, the dubber facade and pipeline invocation. `max_rewrites` still caps each stage's rounds and zero disables rewriting. The separate call budget counts rewrite and candidate-review hook invocations across both routes. Initial acceptance is outside this budget. One review hook can make a correction verification, so request counts can exceed hook counts; transport retries use one attempt. Remaining budget limits subsequent calls and stage timeouts. An injected hook or already running HTTP request cannot be forcibly cancelled. TTS or local FFmpeg work already in flight is also not preempted.

Real coherence defects retain bounded repair with original-target, human-lock, source binding, semantic, number and terminology gates. Timing-only rewrite needs explicit opt-in and an overflow beyond the configured maximum tempo. Source uncertainty stops attempts without new accepted evidence. Repeated candidates reuse the semantic result before TTS. Unchanged audio is reused during a sync call. Persistent adapter caches are namespaced by timing policy, voice, rate, model policy, layout and quality parameters; text remains in the adapter's cache key.

Issue35 owns final actual placement, canvas, tail handling and final review reasons. This branch does not alter that code. Its known base tail-clipping behavior remains an executable strict xfail in `test_locked_text_cannot_fit_tail_is_rejected_before_canvas`. Remove the marker when integrating PR40: the combined behavior must raise, preserve full cue WAVs and avoid a derived master for unsafe placement. Ordinary short sentences currently retain the base underflow review warning; they do not trigger expansion or slowdown. The final status/placement owner can distinguish a natural pause from a semantic defect.

Issue36 PR39 preserves `review_cues` and `cache_path`. Candidate calls now pass the same cache path as initial acceptance. Its schema2 failures remain failures; a cached temporary transport failure requires cache clearing for a deliberate retry. This branch does not edit semantic.py or merge that parallel branch. Local candidate identity includes the current group, neighboring targets, source evidence, context, tone, glossary and policy.

## Red and green

Base was `910f97ab14b9a7fca0ef9132f91baaf11898e86f`. The failing check was committed as `44b57a0`, then merged new main `3a93741cb77384f7db75b21384782c2d23712a9b` as requested. PR38 caption evidence and semantic context are retained.

`tests/test_fixed_text_timing_37.py::test_ordinary_timing_keeps_text_and_synthesizes_once` failed for all 1140ms, 300ms and 1800ms inputs. The mismatch included `{'review': 2} != {'review': 1}` and extra `{'rewrite': 3}`. [Red log](issue37/red.txt) records the actual failures. Regression coverage now includes real FFmpeg output decode/duration, silence trimming, adjacent no-gap windows, scene restrictions, locked text, source uncertainty, independent coherence repair, duplicate rejection, budget exhaustion and cache identity.

The final full suite passed 1152 tests and 505 subtests, with one strict Issue35 xfail, in 129.67s. The private Python environment uses copied existing dependencies, not a shared mutable venv. Tests use external basetemp and a startup socket guard. Reproduce with an environment containing the project's existing dependencies:

```powershell
python scripts/verify_fixed_text_timing_37_offline.py --scratch C:/Users/33308/AppData/Local/Temp/issue37-check
```

Full-suite results and the tested socket probe are saved in [pytest.txt](issue37/pytest.txt) and [socket-probe.txt](issue37/socket-probe.txt). The tail xfail is a known base defect owned by Issue35, not an Issue37 failure hidden by dropping an assertion.

## Replay measurement

The local replay removes redundant work. It does not establish live inference or TTS speed.

Three existing chunk007 speech WAVs, cue IDs 22, 29 and 31, were copied into independent scratch. Both sides use exactly the same Chinese text, voice and PCM bytes. [Input hashes](issue37/replay-inputs.json) bind those artifacts. The selected WAVs had already been processed by the historical pipeline; they are not untreated natural TTS. Replayed cue windows use original source durations with explicit 1500ms gaps, so this is timing adaptation, not a reproduction of the original chunk's collision geometry.

Five alternating runs per side used new output directories and the same injected services. [Raw runs](issue37/replay-runs.json) record 7 timing rewrite hook calls before and 0 after, and 8 versus 3 replay adapter synthesis invocations. Both sides make one synthetic initial semantic transport call. Adapter calls return existing WAVs and are not live synthesis. Median local sync time was 0.1884s before, range 0.1748–0.1917s, and 0.1578s after, range 0.1492–0.1647s. No percentage or live speedup is claimed. The machine had 12 logical cores and 59% CPU load with other local Python/FFmpeg processes; alternating runs reduce but do not eliminate that noise.

A separate cProfile run found the new sync path at 0.178s, with 0.146s in FFmpeg Rubber Band and thread waiting. This establishes a local subprocess limiter. Reading artifacts and semantic fixture work were small. The timed region includes complete sync and master creation; post-run decoding is outside the timing. Both sides decode all WAV frames and have zero text mismatches or decode errors. A separate final replay fully decodes each output with FFmpeg. [Output details](issue37/replay-output.json) record cue durations and actual placement.

Cue31 remains 2081ms against a 1762ms window at 1.18x and explicitly reports `cannot_fit`. Cues22/29 keep natural pauses and retain the legacy underflow warning. The copied replays show no collision or clipping in their deliberately spaced layout. They do not prove the original full chunk is fixed, and cannot override Issue35's actual placement gate.

```powershell
python scripts/replay_fixed_text_timing_37.py --source-chunk C:/Users/33308/Videos/yt2bili/hX7yG1KVYhI-main-20261205/jobs/hX7yG1KVYhI_latest/chunks/chunk_007 --output C:/Users/33308/AppData/Local/Temp/issue37-replay
```

## Remaining acceptance

No new model service, paid inference, paid TTS, video-speed change, full-film run or publishing action occurred. No credentials or cookie files were read. There is no listening acceptance: pitch preservation does not prove clarity or naturalness.

The user-authorized production instruction snapshot requires `quality-prepare`, `quality-import` and `quality-validate`. Current merged main lacks these CLI commands. Production quality integration remains coordinator-owned after the production interface and Issues35/36 are combined. No report or binding was fabricated to satisfy that gate.

This is reversible code/configuration work. Rollback restores the former strategy but invalidates the new audio namespace and policy generation. The impact is limited to dubbing strategy and its profile/manifest identity; final assembly remains Issue35-owned. Independent review is coordinator-owned under the explicit single-worker dispatch.

Applied principles: Laziness Protocol removed mechanical expansion instead of adding more retries; Model the Domain put both routes behind a per-group budget; Test Behavior, Not Implementation checks service effects and output PCM; Prove It Works used real FFmpeg and read back artifacts; Sequence work into Verifiable Units committed the failing test before implementation.
