---
status: accepted
---

# Bilibili Hybrid Publish and Human-Pause Boundary

We split Bilibili automation between `biliup-cli` (credentials, chunked upload, multi-part append, and collection/season management) and a thin Python `BiliWebClient` (cached `human_type2` catalog, archive status polling, web edit, ≤10 `Native Chapter` submission with `catalog_state=1` polling, and pinned `Seek Directory` comment). When Bilibili issues a risk-control or captcha challenge, the pipeline transitions to `awaiting_human` for resolution in a normal browser session instead of attempting automated bypass.

## Considered Options

- **Full browser automation (Playwright)**: Driving the Creator Center DOM for every post-publish action. Rejected because Creator Center markup changes frequently and makes idempotent state verification brittle.
- **`biliup-cli` only**: Leaving `human_type2` correction, public flip, chapters, and pinned comments as ad-hoc manual or agent-scripted steps. Rejected because `biliup-cli 1.3.6` does not expose `edit`, `card/submit`, or pinned comments, and these contracts are already empirically verified.

## Consequences

- Uploads default to private (`is_only_self=1`) behind a `Visibility Gate`; flipping to public and running public-only chapter submission requires explicit `--confirm-public` authorization (either as a second step or an explicitly authorized single run).
- An upload timeout marks the stage `uncertain` and forces remote readback reconciliation before any retry, preventing duplicate submissions.
- Post-publish substeps record independent idempotent status so partial failures (such as `-702` rate limits during chapter polling) resume cleanly without posting duplicate pinned comments.
