---
status: accepted
---

# Source Caption Track Trust Tiers and Local Acoustic Authority

We treat any platform-provided or sidecar `Source Caption Track` strictly as a read-only textual reference layer alongside local acoustic transcription, keeping local ASR as the sole authority for speech timing and word-level acoustic boundaries across every `Chunk` and `Cue`. Every ingested `Source Caption Track` carries an explicit provenance tier (`manual` vs. `auto`) and must pass language, time-coverage, and lexical-alignment verification before use; only a verified `manual` track may enter downstream semantic review as confirmed source evidence (`confirmed: true`), while a verified `auto` track remains permanently unconfirmed (`confirmed: false`) and is restricted to upstream punctuation and clause-boundary weighting. Fetching or verification failure is always non-blocking: the `Job` degrades cleanly to pure local ASR and persists an explicit provenance and rejection status for auditability.

## Considered Options

- **Replace local ASR text with platform manual captions and forced alignment**: Skipping local transcription when manual captions exist would introduce a forced-alignment runtime dependency, risk broken `Cue` timing when creator captions drift from edited audio, and couple dubbing sync and subtitle-card word alignment to external caption quality.
- **Treat platform auto-generated captions as confirmed source evidence**: Empirical inspection of modern YouTube auto-captions confirmed that while they often provide useful punctuation and clause structure, they still mishear domain proper nouns (such as channel or speaker names); admitting `auto` captions into confirmed source evidence would let one ASR system overwrite another with false authority.
- **Fail the `Job` when declared platform captions cannot be fetched or verified**: Platform caption endpoints routinely rate-limit (`429`) and creator tracks occasionally cover only lyrics or intros; making caption ingestion blocking would turn an optional quality enhancement into an availability regression.

## Consequences

- `asr` keeps full ownership of acoustic speech boundaries and word timestamps; `verified_manual` and `verified_auto` tracks may weight clause-boundary segmentation without mutating acoustic timestamps.
- `translation` Tier-1 receives read-only lexical reference hints (`ref_en`) only when a `verified_manual` track diverges materially from local ASR, preventing `verified_auto` noise from inflating prompts or introducing conflicting ASR guesses.
- Downstream semantic review accepts only `verified_manual` entries as confirmed source evidence, preserving honest `source_uncertain` reporting whenever no human-authored reference exists.
- Local media inputs may attach a sidecar `Source Caption Track` only with explicit provenance declaration (defaulting to `auto` when unspecified), preventing unverified local captions from silently escalating to confirmed status.
