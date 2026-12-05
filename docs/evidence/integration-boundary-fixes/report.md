# F1 and F2 integration fixes

The local integration now preserves exact int16 samples during edge-only trimming and checks the shared remaining deadline before every built-in semantic transport. Both independently reproduced P2 defects have executable failing-before and passing-after checks. Production quality acceptance and listening acceptance remain unexecuted.

## Identity

Branch `HSJ-BanFan/sync-integration-35-37` started this repair at `60eb473eaf1f402eccd3f6cd7fb975b561c3306f`. The original combined base remains `3a93741cb77384f7db75b21384782c2d23712a9b`.

- Regression-first commit `4c88f6b20a9bb2edb23789bc3e596242890aa3b9` produced three failures with no skip or xfail.
- Fixed code HEAD `60744fb3d5c934fbdc9346060993ad887e0dd078` contains the two repairs, nine regression cases, verifier inclusion and whitespace cleanup of historical diagnostic `docs/evidence/issue36/before.txt`.
- The final evidence commit only adds files under `docs/evidence/integration-boundary-fixes/`. The targeted run exercised the exact code subsequently committed as `60744fb`; the full suite and final replay ran at that committed code HEAD.

The independent source was `C:/Users/33308/AppData/Local/Temp/yt2bili-integration-review-20261205/report.md`, `proof.py` and `budget_proof.py`, plus coordinator results under `yt2bili-integration-parent-repro-20261205`. No source PR branch, main branch, other worktree or original Job was changed. No push or main merge occurred.

## F1 sample preservation

The old new-trim path read signed int16 values as float32 divided by 32768, then passed the slice into a shared writer multiplying by 32767 and truncating. Both `1` and `-1` became zero. Exact-zero placement then removed the newly zeroed tail and created a master.

The regression runs the full synchronizer without bypassing trimming. Input has 57,600 frames: 4,800 zero lead, 43,200 normal samples, 4,800 one-LSB samples, and 4,800 zero trail. At 1.0x with a 48,000-frame window, the old result had `0 == 4800` for both signs. [Red log](red.txt).

The fix is limited to the new trim-only write. It multiplies the exact decoded float32 slice by 32768 and writes int16 PCM directly, with no gain, limiter or clipping. Every signed 16-bit integer is exactly representable by this power-of-two conversion. An executed regression traverses all 65,536 int16 values, including -32768 and 32767, and compares the complete final cue samples to the expected zero-padded slice. The shared mono and stereo writers and their other callers are unchanged.

The positive full-path tests now retain 49,920 frames, all 4,800 signed one-LSB samples, and last nonzero index 48,719. Placement fails, the saved cue WAV equals the expected trimmed input sample for sample, no speech is marked truncated, and a stale master is removed. [Positive proof](positive-proofs.json). Real FFmpeg decodes the saved WAVs without error. [Decode results](trim-decode.json). This proves bit preservation, not subjective audibility.

The fixed-text timing policy changes to `fixed-text-silence-tempo-v2`, invalidating prior audio namespaces and dubbing manifest identities that could refer to the old trim result. The exact-zero final-planner and one-LSB refusal assertions remain intact. The original exact-zero test still isolates final placement; the new full-path test additionally covers the upstream trim.

## F2 shared deadline

Two designs were considered. A dynamically reduced LLM configuration at semantic-hook entry keeps the old API but cannot govern internal recovery and contaminates cache identity with elapsed time. An optional runtime remaining-time callback gives the per-group budget one owner and lets each semantic transport query that owner. The latter is implemented.

`review_cues(..., remaining_seconds: Callable[[], float] | None = None)` is additive. With no callback, existing semantic requests retain their batching, recovery, correction verification and retry behavior. With a callback, `_request_review` queries it immediately before invoking the transport. Nonpositive remainder returns `request_failure` with `category=rewrite_budget_exhausted` and starts no transport. Positive remainder clamps timeout to the smaller of configured timeout and actual remaining seconds and forces one transport attempt. Initial requests, batch singleton recovery, correction verification and verification recovery all use this path.

The synchronizer passes the same group's `budget.remaining` into deadline-aware review hooks. It passes the original effective model configuration rather than a runtime-reduced copy. An explicit old hook without the optional keyword still receives the former bounded configuration and remains callable. Arbitrary external hooks and their in-flight operations cannot be forcibly cancelled; the guarantee concerns built-in requests and wrappers that forward the callback. The hook reports exhaustion back to timing metadata after returning.

The controlled-clock positive proof begins the budget at 100 and sets deadline 130. Ordinary initial acceptance remains outside that budget. Candidate transport starts are exactly 100, 112 and 124; timeouts are 30, 18 and 6; retries are one. The correction-verification recovery at 130 returns a budget failure without calling transport. A second case deliberately ignores the 6-second timeout and finishes at 136, but still starts no later transport. No candidate text or TTS is committed. Both cases retain complete original speech and no unsafe master. [Positive proof](positive-proofs.json).

The red code instead started at 100, 112, 124 and 136 with unchanged 15-second timeouts. [Red log](red.txt). This is a scheduling contract test using a controlled clock, not a live timing or speed measurement.

The callback and deadline are absent from semantic content identity. The original model, policy, prompt, endpoint, structured generation config and source/context identity remain included. Tests execute accepted and failed cache reuse with different remaining times, including zero remaining, without new transport. Changed acoustic geometry still invalidates identity and clamps the next timeout. Failed content identities remain failed; no cache failure is promoted to pass. Human locks, source binding and the existing correction checks are unchanged. The separate baseline cross-cue source-quote issue was not modified.

## Verification and limitations

All work uses the existing private Python environment and new external scratch `C:/Users/33308/AppData/Local/Temp/yt2bili-integration-boundary-fixes-20261205`. CPython 3.14.7, NumPy 2.5.5, pytest 9.2.0 and real FFmpeg with rubberband are unchanged. No paid inference, live TTS, model service, full-film run, credentials or cookies were used.

- The regression-first run failed three cases at the intended sample/count disagreements. [Red](red.txt).
- One intermediate evidence-output edit had an unmatched parenthesis and failed test collection. It was corrected before the accepted targeted run; the rejected run remains in external scratch `targeted-final/run.txt`.
- The final targeted run passed 120 tests, exit 0, no skip or xfail. It includes the former 111 integration checks and nine new cases. [Targeted](targeted.txt).
- One full startup socket-blocked suite at `60744fb` passed 1213 tests and 505 subtests, exit 0, no skip or xfail. [Full](full.txt), [socket probe](socket-probe.txt).
- Full base-to-HEAD `git diff --check` exits 0 after stripping only six historical diagnostic trailing-whitespace lines.
- Original-layout copied WAVs in 000/007/009 still fail safely with complete byte-preserved cues at 1.0x and no master. Original inputs are SHA256-checked before and after each suite.
- Fixed-WAV replay still uses zero timing rewrites. Cue22 and cue29 retain 1.0x natural pauses and timing-underflow warnings; cue31 still fails at 1.18x, preserving its complete 99,904-frame WAV and reporting sample-derived tail overflow. [Replay](replay.json). It is not a claim of repaired original geometry.

Copies of the original reviewer scripts were pointed only at this owned worktree and external scratch. Both exit 1 after the fix because they assert the old defects: `proof.py` now encounters the required placement exception, and `budget_proof.py` no longer sees five transports. [Reverse PCM result](reverse-proof.txt), [reverse budget result](reverse-budget.txt). These are reverse checks, not successful acceptance. The new positive regression proofs are the acceptance evidence.

Snapshot digests still match `e07c5a8237ccf0a46f6903c85f58bc561fd7628496555106f8761fcb68ad4c57` and `858029d52646d2cae932f1d61c39cd61ad06aef12b524d4a12456c36720e00d2`. The CLI still lacks quality-prepare/import/validate; production quality acceptance, source truth, subjective listening, stitch/release and live cost/speed remain unverified. The first-ten-chunk maximum remains unchanged. Coordinator will send this head to the original independent reviewer for the two-point recheck; no agents were started by this worker.

## Reproduce

Run from the integration checkout. Each scratch argument must name a new directory outside the worktree.

```powershell
$python = 'C:/Users/33308/AppData/Local/Temp/yt2bili-integration-35-37-20261205/venv/Scripts/python.exe'
& $python scripts/verify_fixed_text_timing_37_offline.py --scratch C:/Users/33308/AppData/Local/Temp/boundary-focused-rerun tests/test_sync_boundary_fixes.py
$snapshot = 'C:/Users/33308/AppData/Local/Temp/yt2bili-parallel-sync-20261205/production-instructions-20261205'
$chunks = 'C:/Users/33308/Videos/yt2bili/hX7yG1KVYhI-main-20261205/jobs/hX7yG1KVYhI_latest/chunks'
& $python scripts/verify_sync_integration_35_37.py --suite targeted --scratch C:/Users/33308/AppData/Local/Temp/boundary-targeted-rerun --snapshot $snapshot --historical-chunks $chunks
& $python scripts/verify_sync_integration_35_37.py --suite full --scratch C:/Users/33308/AppData/Local/Temp/boundary-full-rerun --snapshot $snapshot --historical-chunks $chunks
& $python scripts/verify_sync_integration_35_37.py --suite replay --scratch C:/Users/33308/AppData/Local/Temp/boundary-replay-rerun --snapshot $snapshot --historical-chunks $chunks
```

Each signed PCM and nested deadline test writes `fixed-proof.json` in its external pytest fixture. The scripts read actual saved WAVs, process exits, snapshot hashes and protected original input hashes. Build the Lever kept this proof repeatable; Prove It Works required sample equality and actual transport-start observations. Shared PCM writer changes and extra scope were rejected to keep this repair reversible and limited to F1/F2.
