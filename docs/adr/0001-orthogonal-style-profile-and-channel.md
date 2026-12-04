---
status: accepted
---

# Orthogonal Style Profile and Channel

We separate production aesthetics (`Style Profile`) from publishing identity and policy (`Channel`) into two orthogonal configuration layers. A Style Profile is account-independent and shareable in Git (`profiles/*.toml`), while a Channel holds credentials references, taxonomy allowlists, collection routing, and visibility policy in local or project TOML config.

## Considered Options

- **Unified single Profile**: Bundled voice/subtitle/mix settings together with Bilibili credentials, `tid`, and season IDs. Rejected because the same genre style is reused across accounts/test channels, a single account publishes multiple genres, and bundling risks leaking account-specific settings into shared presets.

## Consequences

- Explicit `--config` remains hermetic (no implicit `yt2bili.local.toml` overlay), while default config discovery layers `yt2bili.toml` followed by `yt2bili.local.toml`.
- CLI flags and reports distinguish `--profile` from `--channel` rather than overloading a single preset concept.
