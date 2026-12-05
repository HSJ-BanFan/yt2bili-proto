# Final audio collision and complete speech acceptance

Issue35 prevents a successful dubbing stage from containing colliding speech or a silently discarded voiced tail.

The worktree started at `910f97ab14b9a7fca0ef9132f91baaf11898e86f`. The failing regression was committed first as `7eb3827`. Coordinator-authorized PR38 main `3a93741cb77384f7db75b21384782c2d23712a9b` was merged before the implementation. Source caption trust, source identity, semantic acceptance, and candidate timing routes are preserved.

## Before

The baseline final assembler sums overlapping PCM into its canvas, clips samples after the chunk clock, and suppresses timing reasons for manual overrides. It computes overlap before its last pullback adjustment and omits overlap from final review reasons.

The failing tests produced `Failed: DID NOT RAISE RuntimeError` for all three large collision cases and the voiced tail. The first regression run had seven failures.

The [baseline PCM proof](issue35/baseline-proof.json) independently loads the original synchronizer from git and executes injected pulse WAVs. A receiving cue had 721 ms of actual intersection after bounded shifting, `needs_review=false`, and an empty reason. The locked tail case discarded 33,312 frames, exactly 694 ms, including 13,603 nonzero samples, and still had `needs_review=false`.

## After

The final planner reads the WAV samples after rubberband. It reserves complete PCM intervals, uses bounded pullback and forward movement, freezes locked starts, respects fixed internal boundaries and group/scene limits, and audits all final intersections. Successful plans write nonoverlapping full audio to an exact chunk-length stereo master. Every interior PCM sample is checked against its source in the repair regression.

Unsafe plans save full intended intervals, both affected cue IDs and overlap reasons. They preserve complete cue WAV files, remove a stale derived `dub_master.wav`, and raise a placement failure. The existing pipeline stage records `failed`. They never mix a collision or clip speech to produce success. Exact zero tail samples may be omitted; even a one-LSB tail is treated as speech.

The [targeted run](issue35/targeted.txt) passed all 17 tests covering real FFmpeg rubberband, repaired sample-clock drift, end pulses, locks, group/scene boundaries, nonadjacent collisions, exact silence, quiet speech, pipeline failure, and optional recorded WAV replay. The [full offline suite](issue35/pytest.txt) passed 1141 tests and 505 subtests with exit code 0. The [socket probe](issue35/socket-probe.txt) confirms inherited startup blocking.

## Historical recorded audio

All inputs were copied, without hardlinks, to external scratch from `C:/Users/33308/Videos/yt2bili/hX7yG1KVYhI-main-20261205/jobs/hX7yG1KVYhI_latest/chunks/`. The original Jobs were read-only. Replay covered all existing synced WAVs in chunks 000, 007 and 009. It checked the recorded overlaps of cue 5 at 971 ms, cue 10 at 1220 ms, and cue 16 at 1186 ms, and the chunk007 cue31 tail. Replaying the fixed text and recorded PCM rejected unsafe masters, marked the receiving IDs, and preserved every per-cue WAV byte for byte.

These recorded inputs cannot fit safely within the existing constraints. Their new result is explicit failure, not a claim that the old audio became repaired. The synthetic feasible case proves actual elimination of collisions with complete audio retained.

## Reproduce

Use an isolated Python environment with the project's offline test dependencies, NumPy and pytest, and an existing FFmpeg with rubberband. No model or TTS service is required.

```powershell
python scripts/verify_issue35_offline.py
python scripts/verify_issue35_offline.py --targeted --replay-root C:/path/to/external/copied-fixtures
python scripts/prove_issue35_baseline.py
```

The optional fixture root contains `chunk_000`, `chunk_007`, and `chunk_009`. Each directory holds copied `synced_cues.json`, all `cue_NNNN.wav` files, and `clock.json` with the recorded chunk `duration_ms`. Without those external inputs the three historical tests skip; synthetic FFmpeg acceptance remains mandatory when FFmpeg is available.

## Integration and limits

The production diff changes only final metadata, placement, canvas, tail handling, and reasons in `dubbing/sync.py`. It leaves Phase3 tempo planning and rubberband execution to Issue37. Three existing test files now expect explicit failure where they previously expected an unsafe master; all semantic rejection and healthy-cue text preservation assertions remain.

Rollback is a code revert. The affected caller now receives a RuntimeError for infeasible audio, and its normal stage exception handler records failure. A later human repair or bounded timing repair must resolve it before the chunk proceeds. No paid inference, publication, dependency upgrade, direct listening, or full human semantic acceptance occurred. Independent review is assigned to coordinator integration by the dispatch contract.

The coordinator subsequently required the main workspace's `skills/yt2bili-produce/SKILL.md` and `references/quality-repair.md`; both were read. This branch's CLI has no `quality-prepare`, `quality-import`, or `quality-validate` commands. Their production implementation is not included in this PR. After integration, a separately authorized repair must import Agent verdicts/boundaries through those commands, regenerate the affected chunks and stitch, and pass `quality-validate --json` before publishing handoff. No quality gate success or repaired historical production master is claimed here.
