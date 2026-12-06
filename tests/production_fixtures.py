"""Explicit offline production evidence for publishing contract fixtures.

Media probing is the only injected seam: callers install ``synthetic_media_probe``
for these synthetic files. The real production gate, byte hashes, semantic coverage,
raw metrics, and seal recomputation remain active. Real media is covered separately.
"""

from __future__ import annotations

import hashlib
import json
import wave
from pathlib import Path

from yt2bili_proto.quality.gate import seal_chunk, seal_stitch
from yt2bili_proto.subtitle_variants import CHUNK_FILENAMES
from yt2bili_proto.utils import read_json, write_json


def synthetic_media_probe(path: Path) -> dict:
    """Supply finite clocks for a fixture's exact planned media duration."""
    path = Path(path)
    job = next(parent for parent in path.parents if (parent / "timeline_map.json").is_file())
    timeline = read_json(job / "timeline_map.json")
    if path.parent.parent.name == "chunks":
        chunks = read_json(job / "chunks.json")
        chunk = next(c for c in chunks if c["chunk_id"] == path.parent.name)
        duration = chunk["source_end_ms"] - chunk["source_start_ms"]
    else:
        duration = timeline["total_stitched_video_ms"]
    return {"duration_ms": duration, "video_duration_ms": duration, "audio_duration_ms": duration,
            "has_audio": True, "has_video": True, "width": 1920, "height": 1080, "fps": 25.0,
            "video_start_pts": 0, "video_time_base": "1/1000", "video_duration_ts": duration,
            "audio_start_pts": 0, "audio_time_base": "1/48000", "audio_duration_ts": duration * 48}


def _pcm(path: Path) -> None:
    # A small genuine PCM file; media duration comes from the injected fixture probe.
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(48000)
        output.writeframes(b"\0" * 1920)


def complete_localized_production(job: Path) -> None:
    """Complete a planned localized fixture after its Timeline Map is prepared."""
    chunks = read_json(job / "chunks.json")
    timeline = read_json(job / "timeline_map.json")
    variant = timeline.get("subtitle_variant", "zh_single")
    for chunk in chunks:
        directory = job / "chunks" / chunk["chunk_id"]
        directory.mkdir(parents=True, exist_ok=True)
        duration = chunk["source_end_ms"] - chunk["source_start_ms"]
        draft = {"id": 1, "sentence_id": 1, "text_en": "This is a useful result.",
                 "en_clean": "This is a useful result.", "zh_initial": "这是一个有用的结果。",
                 "start_ms": 0, "end_ms": duration}
        outcome = {"group_id": "1", "cue_ids": [1], "status": "pass", "reason": "Offline fixture review",
                   "draft_hash": hashlib.sha256(json.dumps(draft, sort_keys=True).encode()).hexdigest()}
        cue = dict(draft, final_zh=draft["zh_initial"], actual_start_ms=0, actual_end_ms=min(duration, 1000),
                   timing_overflow=False, timing_underflow=False, overlap_ms=0, truncated_tail_ms=0,
                   group_coherence_ok=True, needs_review=False, semantic_review=outcome)
        write_json(directory / "polished_cues.json", [draft])
        write_json(directory / "synced_cues.json", [cue])
        write_json(directory / "semantic_review.json", {"policy": "evidence-bound-groups-v1", "reviews": [
            {"phase": "before_tts", "groups": [outcome], "judgment_basis": "offline_test_attestation"}]})
        report_path = directory / "sync_report.json"
        report = read_json(report_path) if report_path.exists() else {}
        report.update(chunk=chunk, cues=[cue], subtitle_variant=variant, subtitle_variants=[variant],
                      sync_metrics={"cue_count": 1, "overflow_cues": 0, "overlap_cues": 0,
                                    "truncated_tail_cues": 0, "needs_review_cues": 0},
                      human_edit_warnings=[], term_hard_violations=[])
        write_json(report_path, report)
        _pcm(directory / "dub_master.wav")
        _pcm(directory / "mix_final.wav")
        if not (directory / CHUNK_FILENAMES[variant]).exists():
            (directory / CHUNK_FILENAMES[variant]).write_bytes(b"synthetic localized media")
        seal_chunk(job, directory, variants=(variant,))
    output = Path(timeline["stitched_video"])
    if not output.is_absolute():
        output = job / output
    report_path = job / "stitch_report.json"
    report = read_json(report_path) if report_path.exists() else {}
    report.update(output=str(output), subtitle_variant=variant, audio_stitch_mode="pcm_zero_drift",
                  stitched_chunks=[c["chunk_id"] for c in chunks], missing_chunks=[])
    write_json(report_path, report)
    _pcm(job / "stitched_mix.wav")
    seal_stitch(job, output)


def attest_external_media(job: Path, paths: list[Path]) -> None:
    """Attest only nonlocalized fixture media; never remove localization evidence."""
    assert not (job / "chunks").exists() and not list(job.glob("chunk_*"))
    assert not (job / "agent_repair.json").exists()
    write_json(job / "external_media_review.json", {"schema_version": 1, "reviewer": "offline-fixture-agent",
        "videos": [{"path": path.relative_to(job).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "audio_video_checked": True, "content_checked": True,
                    "reason": "Nonlocalized synthetic media reviewed for publishing contract tests."}
                   for path in paths]})
