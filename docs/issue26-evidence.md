# Issue 26 verification evidence

Issue 26 removes false quality failures and isolates cue repairs. Jarvis item 99.
The implementation extends the existing subpackages and retains the compatibility facades.
The branch incorporates PR31 and PR32 through main commit `432c3abc`.

## Before

At the requested baseline `19084b5`, the injected acceptance suite reported
`15 failed, 5 passed`. Reproduction tests are committed before the implementation
in `972ee7e`. The errors included `group_dropped_acronym:UI`,
`group_dropped_number:40`, `short_sibling:0:1<2`, absent stage timeout, and
absent `original_target` in sync requests. The synthetic transport also exposed
missing Tier2 rescue and unnecessary repair calls for estimated syllable overrun.

## After

The acceptance suite exercises the real coherence, translation, transport and
sync implementations through `LLMTransport`, `SyncRewriteHooks`, and TTS adapters.

| Requirement | Verification |
| --- | --- |
| Generic acronym decoupling | Base TOML and embedded fallback agree. Current tone and explicit glossary keep override equivalents. |
| Controlled equivalents | UI, OS, 20/25/40/50 percent discounts and short Yeah responses pass. Long sentences reduced to one syllable fail. |
| Numeric conservation | Ordinary missing or wrong integers, version decimals, and reused discount numbers fail. Half equivalents require source context. |
| Stage timeout | TOML and reports carry a positive timeout. Default repair timeout is 18 seconds. Zero, negative, boolean and non-finite values fail. |
| Zero timeout retries | Real UrllibLLMClient with injected urlopen records one 18-second attempt and no backoff even with retries=4. |
| Hard error rescue | Timeout followed by one Tier2 call fixes term drift. Failed or disabled rescue raises TranslationCoherenceError before output cache or TTS. |
| Estimated overrun | Pure syllable estimate overrun bypasses both repair tiers and reaches downstream dubbing. |
| Healthy cue freeze | A three-cue group repairs only cue 1. Cues 2 and 3 retain their text and have one initial synthesis each, zero repeated TTS. |
| Stale updates | Missing or mismatched original_target fails on guarded Tier2 requests. Stale hook updates never reach TTS. |
| Precise review | Only the failed cue needs review. Boundary duplication attributes only its two endpoints. |
| Cross-cue exceptions | Boundary duplication or an exhausted individual syllable budget opens only the affected neighboring cues. |
| PR32 coexistence | Existing semantic review, source uncertainty, continuation identity, and video-clock PCM alignment tests remain in the full suite. |

## Reproduction command and limits

Run `uv run python scripts/verify_issue26_offline.py`. It probes a blocked local
socket and then runs `uv run --with pytest pytest tests/ -q`. The guard replaces
socket connection functions in the Python test process before application import.
Logs and synthetic media are saved in a dedicated external temporary directory.
Dependencies may be provisioned by uv before the guarded Python test process starts.

All model and speech results are synthetic. These tests prove deterministic
contracts and routing, not live model quality, voice quality or production latency.
No real model or media endpoint, cookie, credential file, or existing Job was used.
The changes do not migrate Jobs or alter remote data and can be reverted in Git.
The translation cache schema changes so prior drafts cannot silently bypass the new gate.

Legacy direct Tier2 callers retain complete-response compatibility. Production
sync requests carry original_target and mutable, and require matching sparse updates.
