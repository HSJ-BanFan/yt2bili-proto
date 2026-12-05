# Issue 27 verification

The goal is to reuse compliant saved Chunk media after glossary or deterministic audit changes, render subtitle style changes without translation or dubbing, and overlap a staged full-source download with audio-backed Pass-0.

The fixed baseline is `0b3d46887f100bac3f0bd0726d6987ef25fa84e8`. These results use temporary synthetic Jobs and explicitly injected `PipelineDependencies`. They are execution evidence for cache decisions, quality repair selection and scheduling. They do not measure a real YouTube download, model quality, TTS service latency or production video throughput.

## Before and after

The same five behavior tests were run against the baseline source extracted with `git archive`. All five failed with exit code 1. The unrelated glossary increment ran translation and TTS again. A legacy zero-violation report was trusted despite dropped source facts. Video download finished before Pass-0 started. Download failure and Pass-0 failure left a full-source file in the Job. See [baseline output](issue27/baseline.txt).

On the changed implementation, the full offline suite passes. See [pytest output](issue27/pytest.txt). The socket guard was separately probed before the suite. Python socket connections raise an error. Existing production Jobs, source media and credentials were never read or changed by these controls.

The new behavior tests exercise the following cases.

- Three Chunks contain a new `VS Code` rule only in the third Chunk. The first two retain byte-identical dub, mix and encoded media. Only the third Chunk enters execution. Offline review updates generation and revalidation fingerprints.
- A deterministic audit version upgrade with unchanged glossary invokes offline review and retains media. A saved zero-violation report with a missing source number is rejected.
- A violating adopted final sentence is sent to the existing group repair function. Its repaired text is semantically reviewed before TTS. The healthy sentence keeps its final text and cached TTS result. Failed repair does not dub or encode.
- Subtitle font changes reuse translation and mix and generate subtitles and encode once. Direct re-render also revalidates cached final text.
- Download and Pass-0 start before the other ends. The join publishes verified bytes and records their digest. Both exception paths drain the download thread and discard private staging.
- Deferred video preparation reuses the audio Pass-0 ASR results. Replacing a published cached source cannot reuse its recorded digest.

## Controlled scheduling measurement

The committed [benchmark command](../../scripts/benchmark_issue27.py) runs five alternating baseline/after pairs. Each side receives identical 200 ms download and 200 ms audio Pass-0 delay stubs, two Chunk executions and 150,000 verified media bytes. It times the real `cmd_run_all` call, including file work and joins. It excludes interpreter startup. Every run has zero errors and the same media SHA-256. See [all samples](issue27/benchmark.json).

The baseline median is 408.589 ms, range 407.849 to 410.197 ms. The changed median is 215.962 ms, range 213.858 to 218.321 ms. The saved median time is 192.627 ms. This is consistent with hiding one 200 ms delay. The ranges do not overlap.

A separate unreported profile identified the two `time.sleep` calls as the baseline limiter, consuming 401 ms of a 411 ms run. This control measures waiting and scheduling, so it cannot establish CPU ASR throughput or download bandwidth. The host has 8 physical cores and 12 logical CPUs and was busy with other workloads. The sides were interleaved without stopping other work. Neither side has different cache or tuning flags. The timed region consumes the final media and verifies both Chunk executions.

Reproduce the controls with `uv run --with pytest python scripts/benchmark_issue27.py` and the full suite with `uv run python scripts/verify_issue27_offline.py`. The latter runs the required `uv run --with pytest pytest tests/ -q` inside a socket-blocked interpreter with external temporary fixtures.

## Scope and limitations

This is a two-way change to internal pipeline cache metadata, local deterministic report refresh and full-source scheduling. Stage output byte checks, source entity protection, frozen Pass-0 build identity, old translation matching, semantic review before TTS, human locks and video-clock stitching remain covered by the full suite. No schema migration deletes existing artifacts. Reverting the code makes old stage fingerprints stale and can require regeneration.

The new optional identity records can certify only successful audit states. Failed audit records remain `needs_review`. Legacy reports are rechecked only when upstream and retained output bytes are verifiable; uncertain inputs use the existing regeneration path. Subtitle notes that change for matched terms invalidate subtitle rendering while unrelated terms do not.

The download worker cannot force-cancel an in-flight external downloader. Its context waits for it to finish or hit the existing downloader timeout, then removes staging. Process termination outside Python exception handling can leave a private staging directory, but it cannot publish a new `full_source.mp4` or successful download manifest entry.

No production model, account, credential, live YouTube download or Bilibili publishing acceptance was performed. No independent helper review was run because this dispatch explicitly requires working alone and does not require a heavy review for this implementation. Repository CI and review requirements are recorded on the PR at its fixed head.
