# Issues 35, 36 and 37 local integration

The combined synchronizer preserves fixed Chinese text during ordinary timing adaptation, isolates semantic failures by group, and rejects unsafe complete PCM placement. This is local integration evidence. It is not production quality acceptance or a repaired historical video.

## Branch and commits

- Branch `HSJ-BanFan/sync-integration-35-37` in `D:/02_Dev/Workbenches/Orca/yt2bili-proto/sync-integration-35-37`.
- Initial base `3a93741cb77384f7db75b21384782c2d23712a9b`, including PR38.
- Sequential local merges `7b32afd` for PR39 `4907d2420dbdf1dc6a32966ecb161e7e1cdc24ca`, `66b27af` for PR40 `0a353bc18b71e85f9680503e1bf50badc9128e14`, and `3ddeeb6` for PR41 `d63eef20873c3c5dfa1afcca3cc44f66b6c9ba79`.
- Integration fixes and executable checks `7391046a63139a8468c30cfea3c608a09c5ab12b`. The full suite ran against this committed code. The final documentation commit adds this report and its evidence only.

No push, main merge, new PR, existing PR edit, or issue closure occurred. Source branch heads still equal the three supplied commits. Source worktrees and original Jobs remain read-only. Production instructions were read only from the coordinator-authorized snapshot.

## Conflict and corrections

Production files merged automatically. The single conflict was `test_sync_rejects_semantically_unverified_rewrite` in `tests/test_quality_repair.py`. Resolution keeps PR41's explicit `timing_rewrite_enabled=True`, PR40's placement exception and absent master, and all assertions about rejected semantic candidates and unchanged healthy text.

The strict tail xfail was removed. Its test now executes the expected exception and reads the saved full post-tempo WAV. With the deterministic tempo adapter it contains all 73,200 expected frames, corresponding to the complete 1,800 ms input at the chosen 1.18x tempo. It records failed placement and zero truncation, and no master exists. The separate PR40 pulse regression preserves all 1,694 ms at 1.0x and removes a preexisting stale master.

The first combined run found 20 failures, 83 passes and three optional historical skips. Most failures were API configuration compatibility or correct rejection of formerly accepted unsafe output. The new API guard rejected existing calls that set `max_tempo=1.0` while leaving the default comfort target at 1.08. The integration clamps that preferred target to the configured hard maximum and keeps invalid numeric inputs rejected. The explicit Profile ordering validation remains unchanged.

PR41's tests for 1,800 ms speech in a fixed 1,000 ms group previously expected a master despite `cannot_fit`. They now expect a placement exception and read saved cues. Every original text, review count, rewrite budget, candidate rejection, source uncertainty and synthesis count assertion is preserved. Failure checks additionally verify complete PCM intervals, zero truncation and absent master. No boundary, lock or semantic gate was relaxed.

The PR40 exact-zero-tail test now injects identity edge trimming so it continues to exercise final planner trimming directly. Its original exact 4,800-frame trim assertion and one-LSB speech rejection remain. PR41 independently tests digital edge trimming and retention of internal pauses.

Final actual PCM measurement also updates `timing_adaptation.output_ms` and `state`. This prevents optimistic provider durations from disagreeing with `final_tts_ms`; the real drift regression asserts the measured 1,080 ms result.

## Verification

All test and replay output used private external scratch at `C:/Users/33308/AppData/Local/Temp/yt2bili-integration-35-37-20261205`. A private venv copies already installed dependencies rather than sharing a mutable environment. It uses CPython 3.14.7, NumPy 2.5.5 and pytest 9.2.0. Real FFmpeg 9.0.1 includes librubberband. No paid inference, live TTS, model service, full-film run or cookie reads occurred.

- Initial failures are summarized in `initial-failures.txt`; the complete trace remains in scratch `targeted-initial/pytest.txt`.
- Final targeted run passed 111 tests, exit 0, with no skip or xfail. [Log](targeted.txt).
- One full socket-blocked suite passed 1204 tests and 505 subtests, exit 0, with no skip or xfail. [Log](full.txt).
- The inherited startup socket guard rejected its explicit connection probe. [Probe](socket-probe.txt).
- The instruction hash comparison rejected a deliberately incorrect expected digest before tests or replay. [Control](snapshot-control.txt).

The tests cover normal long/short timing with zero timing rewrites and only necessary synthesis, candidate deduplication, shared route budget, source uncertainty stopping, original target and lock preservation, failed semantic groups and healthy group cache reuse, policy/model/prompt/context/source identity invalidation, and facade forwarding. A combined test uses the actual semantic parser/cache behind the facade twice. A healthy short group stays `pass`; the bad group stays `request_failure` or `source_uncertain`; repeat transport calls are zero.

PR38 is preserved through `confirmed_evidence(cue)`, not a raw supplied confirmation field. PR39 bumps policy to `evidence-bound-groups-v3-local-captions`, uses schema 2 group entries, binds acoustic words, caption digest/references/status, and keeps neighboring targets and prior context in identity. Verified manual captions remain accepted; forged automatic confirmations and mismatched digests do not acquire confirmed evidence. Existing tests prove this and caller signatures remain compatible.

New timing options appear in `SyncProfileConfig`, the dubber facade, the pipeline call and the manifest's serialized sync configuration. Dubbing manifest identity includes current semantic and fixed-text policy generations; current semantic report checks reject the old policy. Candidate review passes the same `semantic_review_cache.json` as initial acceptance. Audio adapter namespaces bind voice/rate/model/layout/quality and budget options. Tests prove the new options invalidate namespaces and are forwarded. Cached failed semantic identities remain failed; a deliberate retry requires new evidence/identity or explicit cache reset.

## Actual recorded WAVs

The targeted and full runs copy all synced cue WAVs from chunks 000, 007 and 009 into separate scratch, with no hardlinks. Before/after SHA256 checks keep original inputs unchanged; output WAVs are checked byte for byte at tempo 1.0. The fixtures preserve recorded cue and group geometry. Each chunk raises placement failure, records collision IDs and zero truncated speech, and has no master. These results establish safe rejection. They do not establish repair of those historical chunks.

The recorded baseline overlap annotations are 971, 1220 and 1186 ms. New failed-placement intervals differ because the new planner chooses bounded intended positions. The representative receiving cues measure 619, 1295 and 1228 ms respectively. These are failed plans, never accepted mixed audio. Chunk007 cue31 still records tail overflow and remains reviewable.

Separate small replays use only chunk007 cues 22, 29 and 31 with their original per-cue window and a local zero origin. They do not add artificial gaps or reproduce multi-cue geometry. Each uses one copied-WAV adapter invocation, one injected bound semantic response and zero rewrite calls. [Input hashes and output details](replay.json).

- Cue22 keeps 1.0x tempo and measures 1,715 ms against 4,139 ms. It preserves the underflow warning and has a safe exact-length master.
- Cue29 keeps 1.0x tempo and measures 684 ms against 1,200 ms. It preserves the underflow warning and has a safe exact-length master.
- Cue31 measures 2,081 ms at the 1.18x maximum against 1,762 ms. It raises, preserves the complete 99,904-frame cue WAV, reports a sample-derived 320 ms tail overflow, and has no master.

FFmpeg fully decodes every single-cue output WAV and existing master with no errors. Feasible synthetic acceptance also checks nonoverlapping sample intervals, interior output samples and end pulses. Pitch-preserving processing and successful decode do not prove listening quality or semantic truth. No live speedup or historical geometry repair is claimed.

## Underflow and production limits

Underflow is carried as `timing_underflow`, fill ratio, `infeasible_reason=underflow:...`, `needs_review` and final sync status. It does not change a healthy semantic `pass` to semantic failure and does not request expansion or slowdown. Safe PCM can be assembled while this warning remains. The existing release behavior was not loosened.

Both instruction snapshot hashes match `snapshot.json` exactly:

- `skills/yt2bili-produce/SKILL.md` is `e07c5a8237ccf0a46f6903c85f58bc561fd7628496555106f8761fcb68ad4c57`.
- `skills/yt2bili-produce/references/quality-repair.md` is `858029d52646d2cae932f1d61c39cd61ad06aef12b524d4a12456c36720e00d2`.

Observed CLI help has no `quality-prepare`, `quality-import` or `quality-validate`. Their combination with production repair, byte bindings, stitch and release acceptance remains unexecuted. No fake quality acceptance was created. The user's first-ten-chunk maximum scope remains; this run only performed single cues and the already synthesized 000/007/009 regression fixtures. A later production run needs the actual quality interface and current accepted semantic/source evidence, followed by bounded regeneration, stitch and quality validation.

Independent read-only integration review is coordinator-owned and remains pending. This worker started no agents. Rollback is a revert on the integration branch; infeasible output now raises and the existing stage handler records failure. No original Job is modified.

## Reproduce

Use the existing private venv or another isolated environment with these offline dependencies. Give each run a new external scratch directory. Run from the integration worktree:

```powershell
$python = 'C:/Users/33308/AppData/Local/Temp/yt2bili-integration-35-37-20261205/venv/Scripts/python.exe'
$snapshot = 'C:/Users/33308/AppData/Local/Temp/yt2bili-parallel-sync-20261205/production-instructions-20261205'
$chunks = 'C:/Users/33308/Videos/yt2bili/hX7yG1KVYhI-main-20261205/jobs/hX7yG1KVYhI_latest/chunks'
& $python scripts/verify_sync_integration_35_37.py --suite targeted --scratch C:/Users/33308/AppData/Local/Temp/integration-targeted-rerun --snapshot $snapshot --historical-chunks $chunks
& $python scripts/verify_sync_integration_35_37.py --suite full --scratch C:/Users/33308/AppData/Local/Temp/integration-full-rerun --snapshot $snapshot --historical-chunks $chunks
& $python scripts/verify_sync_integration_35_37.py --suite replay --scratch C:/Users/33308/AppData/Local/Temp/integration-replay-rerun --snapshot $snapshot --historical-chunks $chunks
```

Build the Lever produced the rerunnable verifier and fixed-WAV replay scripts. Prove It Works changed acceptance to read actual PCM, persisted failures, hashes and process exit codes. The decision trail is [decisions.tsv](decisions.tsv); this worker's local transcript was checked for the recorded merge, failure and verification checkpoints. Exact command timestamps are in [transcript-checkpoints.json](transcript-checkpoints.json), while trail timestamps are reconstructed checkpoint labels. The task explicitly assigns independent review to the coordinator, so no additional trail reviewer was started.
