# Issue 29 source caption and context integration evidence

Source captions previously did not enter public Job execution, and Chunk 0 discarded a preseeded premise. The pipeline now acquires one bounded native source track per run, verifies local acoustic associations, passes accepted manual references to translation/review, seeds the opening premise, and keeps subtitle reading settings in layout identity.

## Before and after

The [core comparison](issue29/core-comparison.json) exports the required original source files from `0b3d468` into external scratch. Both Chunk 0 premise loading and optional subtitle reading configuration fail before and pass after. Reproduce with:

```sh
uv run --with pytest python scripts/compare_issue29_baseline.py
```

The [public Job comparison](issue29/job-comparison.json) ran PR34 source plus the preserved core-only implementation and the integrated implementation with the same external adapters. The core-only Job made zero caption fetches and had no manual reference, opening premise or caption audit. The integrated Job made one fetch and emitted all three. This historical comparison used the preserved local core snapshot; the public Job tests provide the portable contract checks for the final implementation.

## Offline validation

The [full test log](issue29/pytest.txt) reports 1124 passed and 505 subtests passed. The [socket probe](issue29/socket-probe.txt) and [remote subprocess probe](issue29/subprocess-probe.txt) fail intentionally before the suite starts, proving that Python network connections and URL subprocess commands are blocked.

```sh
uv run --with pytest python scripts/verify_issue29_offline.py
```

The script resolves test dependencies with `uv --offline`. Populate the dependency cache before running it in a fresh environment. Every run uses a unique external scratch directory for the guard, synthetic Jobs and evidence.

The public Job tests in `tests/test_issue29_integration.py` drive real preparation, segmentation, translation, semantic review, dubbing synchronization, subtitle generation and cache logic behind fake caption, model, TTS and media adapters. They cover source-language/native-track selection, local sidecars, nonblocking failures and rejections, Chunk-local association, first-block premise, lookahead, manual-only evidence, content/provenance/policy changes, missing artifacts, human locks, audit-only revalidation and layout-only rendering. The core tests cover local contradictions, forged auto confirmation, acoustic word immutability, safe segmentation changes, malformed model output, deterministic guards and subtitle timing caps.

## Impact and limits

The integration baseline is PR34 merge `910f97a`. Caption changes invalidate Cue-derived stages while retaining acoustic ASR when its inputs are unchanged. Reading settings change layout without invalidating translation, TTS or mix products. Existing Jobs require no destructive migration; reverting the change can make internal fingerprints stale and require regeneration.

The tests establish code contracts, not real model translation quality, platform acceptance or reading-speed calibration. Cross-Chunk/Cue caption spans may be omitted conservatively. Language and person-name heuristics remain bounded and incomplete. Subtitle holds have no scene-cut knowledge. No live provider, credential store or production Job was used. Independent review was not performed during the single-worker implementation assignment.
