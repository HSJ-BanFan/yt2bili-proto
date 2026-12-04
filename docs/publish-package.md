# Publish package reference

`stitch` writes `jobs/<job>/publish_package.json` alongside the stitched video and `stitch_report.json`.
The export makes no LLM calls. Existing commands and glossary files remain valid.

## Inputs

The expression table uses confirmed entries from `glossary.json`.
Flat `glossary` targets remain authoritative for legacy files.
When `term_entries` supplies a confirmed target and policy, the table uses that entry.
Existing English targets and explicit `keep` or `keep_with_note` policies retain English.

Newly generated glossary entries translate ordinary concepts such as `concept` and `data model`.
Literal code, identifiers, paths, and commands retain English.
An optional `kind: "identifier"` marks a project identifier in a term entry.

The metadata comes from optional `publish_metadata.json`, falling back to `meta.json`.
The export includes `title`, `description`, `chapters`, and `tags` when present.
Chapter objects keep their timing fields.
Source paths and unrelated job settings are excluded from the export.

Subtitle and dubbing validation reads `synced_cues.json` for each stitched chunk.
If that file is absent, malformed, or has no cues, validation reads the `cues` field of a valid `sync_report.json`.
Pending edits in `cues_editable.json` do not describe the rendered media.
Missing chunks retain the existing stitch behavior and appear in `stitch_report.json`.

## Expressions and aliases

The `expression_table` contains a sorted `expressions` array and `glossary_revision`.
Each expression contains `source`, `target`, `policy`, `kind`, `aliases`, and `zh_aliases`.
Source aliases are English variants. Optional `term_entries[*].zh_aliases` contains Chinese variants.
Recorded conflicting targets also provide aliases for translated terms.

For confirmed `smart zone` and `dumb zone` entries, the table recognizes the known Chinese variants.
A job that chooses `智能区` and `变笨区` aligns `聪明区/傻瓜区` and `聪明区控温` to that choice.
A job that chooses `聪明区` and `傻瓜区` aligns the opposite variants to its choice.
Other concepts require explicit Chinese aliases or recorded conflicts.

Replacement uses the longest matching expression and runs once.
Literal code, paths, commands, and keep-English terms are protected.
An alias with multiple canonical targets appears in `ambiguous_aliases` and is never replaced automatically.

## Validation fields

`metadata` contains the aligned copy. Source metadata files remain unchanged.
`metadata_issues` records drift before alignment. `metadata_remaining_issues` records unresolved issues after alignment.
`subtitle_dubbing_issues` records drift in the rendered cue text, with chunk and cue IDs.
The export does not modify rendered subtitles or audio.

`consistent` reports whether the aligned metadata and rendered cue text have unresolved issues.
`validation_complete` reports whether glossary, metadata, and cue evidence are available for all stitched chunks.
Check both values before treating the package as verified.
`unavailable_cue_chunks` identifies chunks whose cue evidence is absent.

Each optional artifact is checked for read errors, invalid JSON, and unsupported container or item shapes.
`artifact_errors` names the artifact relative to the job directory and records the error type or invalid field shape.
Exception messages and corrupt JSON contents are excluded from these errors.
Malformed `publish_metadata.json` falls back to valid `meta.json`, and malformed synced cues can fall back to valid report cues.
Fallback preserves the original error. Any artifact error makes both `consistent` and `validation_complete` false.
Metadata artifacts are checked independently when present, as are synced cues and sync reports.

Optional publish failures do not discard a successfully stitched video or prevent a fresh `stitch_report.json`.
If package export or writing fails, the report sets `publish_package` to null and both publish validation flags to false.
`publish_export_error` records that failure. A pre-existing package is never referenced as fresh proof after an export failure.
The report also records `bgm_artifact_errors` when optional sync reports cannot provide valid BGM metadata before stitching.

The CLI also returns `publish_package`, `publish_consistent`, and `publish_validation_complete`.

## Text validation helpers

`build_publish_expression_table` projects the living glossary without changing the input.
`align_publish_text` detects drift and returns an aligned copy by default.
Set `normalize=False` to validate subtitle or dubbing text without changing that text.
`canonicalize_publish_metadata` aligns title, description, and chapter titles in a copy.

Translation, reflection, and group rewrite validation use the same expression table.
Automatic translation raises `TranslationCoherenceError` for identifiable adjacent duplicates, broken modifiers, or terminology drift.
Fatal duplicate detection requires English restart or disfluency evidence. Complete English paraphrases can share identical Chinese text.
Translation and reflection skip cue-local defects on protected cues and pair defects where both cues are protected.
Previous-chunk validation checks the shared boundary without revalidating defects local to the already-completed previous cue.
Tier-2 group rewrites reject an unsafe whole-group candidate.
The checks preserve cue IDs, ordering, and timing. Protected cue text remains unchanged.
The grammar and near-duplicate checks are conservative and do not replace semantic or audio review.
