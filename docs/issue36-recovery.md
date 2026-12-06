# Issue 36 semantic recovery

`review_cues` retains its signature and result fields. `dubbing/sync.py` and its callers are unchanged.

A parseable response is checked by requested group ID. Stale hashes, missing groups, duplicate groups, correction cue IDs, original targets, source quotes and human locks fail their affected groups. An unknown ID that replaces a requested row fails the missing requested group. Extra unknown rows with every requested ID present fail the envelope, because the extra row cannot be assigned safely. A malformed envelope gets one recovery request for each group. Transport exceptions do not start another semantic retry loop.

The parser accepts ordinary JSON or one whole-response `json` or unlabelled Markdown fence. It rejects surrounding prose, extra envelopes and nested fences. Normalization does not relax response binding. Failed outcomes have `category`, `stage` and the requested `group_id` in their reason; provider exceptions and raw responses are never copied into failure diagnostics.

Corrections are proposals until a bound verification response passes. The corrected group and its immediate boundaries run the existing deterministic translation gates. An unrelated invalid group cannot invalidate a healthy correction. A failed verification retains the original text. Another correction from verification is not applied and does not start a rewrite loop.

## Cache contract

Cache schema 2 keeps raw successful decisions and a history indexed by complete group identities. Identity includes source and target entries, timing, source-caption association, confirmed evidence, neighbors, prior context, glossary, tone, target field, system prompt, model, endpoint, generation settings, policy and review phase. The correction verification identity also includes its proposed text and current neighbors. Replays validate response binding and deterministic correction gates again.

Changing group 3 can invalidate groups 2 and 4 because their actual neighbor inputs change. It does not invalidate distant groups. Returning to an earlier candidate reuses its identity. Failed requests and failed verifications remain failures and suppress repeated calls for that identity. Remove the disposable cache file to retry a transient failure. Different identities and policy changes request fresh reviews. Cache history grows with distinct candidates; this patch does not impose a storage eviction policy.

Policy `evidence-bound-groups-v3-local-captions` invalidates older caches. PR38's `confirmed_evidence(cue)` remains the authority. Locally verified manual captions can provide confirmed evidence; automatic captions cannot be promoted by a caller's `confirmed` flag. Caption digests, reference metadata and acoustic association participate in identity.

## Call limits and evidence

For `N` uncached groups, batch cap `K <= 6`, and `C` corrected groups, the upper bound is `ceil(N/K) + N + 2C` transport invocations. The extra `N` requests occur only after malformed envelopes, and the extra correction request occurs only after malformed verification. Each invocation passes the configured retry count capped at three to the transport. An injected custom transport must honor that setting to enforce HTTP-attempt limits.

- [Before](evidence/issue36/before.txt): both regressions failed at the assigned base. One stale hash failed all six groups; one candidate change requested all six groups again.
- [After](evidence/issue36/after.txt): 1153 tests and 505 subtests passed with socket connections disabled at Python startup. The driver first attempts a connection and requires the block to fire.
- [Affected chunk](evidence/issue36/chunk005.json): copied chunk 005 has 33 cues and 24 groups. Four injected batch calls fail only stale group `9`; the repeated input adds zero calls.
- Dedicated regressions observe seven invocations for an unparseable six-group batch, three for an initial correction followed by two unparseable verifications, and zero added calls for repeated failed candidates.

Run `python scripts/verify_issue36_offline.py` with pytest, NumPy, Pillow, Jieba and edge-tts installed in an isolated environment. To repeat the affected-input check, set `PYTHONPATH=src` and run `python scripts/verify_issue36_chunk.py <polished_cues.json> <external-scratch>`.

These are injected transport acceptance checks. No live inference, TTS, publication or direct listening was performed. Original Jobs were read only and the chunk input was copied. The historical live JSONDecode responses were not retained, so fenced JSON is a proven boundary case, not an established explanation of those live failures. Independent integration review belongs to the coordinator under the dispatch contract.

Boundary Discipline shaped the parser change: external rows are bound once before decisions enter correction logic. Test Behavior, Not Implementation shaped the regressions: they assert returned statuses, preserved text and requests observed by the injected transport.
