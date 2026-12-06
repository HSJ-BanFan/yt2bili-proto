"""Read-only production release gate and byte-bound regeneration receipts.

Seals establish freshness, not quality or source truth. Only successful regeneration
should write them; validation always audits raw cues and probes the selected media.
"""

from __future__ import annotations

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any, NoReturn, Sequence

from ..subtitle_variants import CHUNK_FILENAMES, chunk_output_for_variant
from ..utils import ffprobe_media

__all__ = ["validate_production", "seal_chunk", "seal_stitch"]

_JOB_INPUTS = ("meta.json", "chunks.json", "glossary.json", "agent_repair.json", "full_source.mp4", "source_caption_track.json")
_CHUNK_INPUTS = (
    "polished_cues.json", "translated_cues.json", "cues_editable.json", "cues.json",
    "asr_words.json", "scenes.json", "source_meta.json", "source.mp4", "agent_repair.json",
    "audio_16k.wav", "bgm_profile.json", "glossary.json", "source_caption_audit.json",
)
_CHUNK_OUTPUTS = (
    "semantic_review.json", "synced_cues.json", "dub_master.wav", "mix_final.wav",
    "sync_report.json", "review.html",
)
_REQUIRED_CHUNK = ("semantic_review.json", "synced_cues.json", "dub_master.wav", "mix_final.wav", "sync_report.json")
_LOCALIZATION_MARKERS = (*_CHUNK_INPUTS, *_CHUNK_OUTPUTS, "production_binding.json", *CHUNK_FILENAMES.values())


class _Invalid(ValueError):
    def __init__(self, code: str, field: str, message: str) -> None:
        self.issue = {"code": code, "field": field, "message": message}
        super().__init__(message)


def _fail(code: str, field: str, message: str) -> NoReturn:
    raise _Invalid(code, field, message)


def _path(job: Path, value: Any) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        _fail("invalid_path", "media", "A confined Job artifact path is required.")
    candidate = Path(value)
    # Reports may contain cwd-relative Job paths; never guess a basename on failure.
    if not candidate.is_absolute():
        if candidate.resolve().is_relative_to(job) and candidate.exists():
            candidate = candidate.resolve()
        else:
            candidate = job / candidate
    resolved = candidate.resolve()
    if not resolved.is_relative_to(job):
        _fail("invalid_path", "media", "Artifact paths must remain inside the Job.")
    if candidate.is_symlink():
        _fail("invalid_path", "media", "Symlink artifacts cannot establish production evidence.")
    return resolved


def _relative(job: Path, path: Path) -> str:
    return _path(job, path).relative_to(job).as_posix()


def _load(path: Path, expected: type | tuple[type, ...] = dict) -> Any:
    if path.is_symlink():
        _fail("invalid_path", path.name, "Symlink artifacts cannot establish production evidence.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeError):
        _fail("invalid_artifact", path.name, "Required artifact is missing, unreadable, or invalid JSON.")
    if not isinstance(data, expected):
        _fail("invalid_artifact", path.name, "Artifact has an invalid JSON structure.")
    return data


def _digest(path: Path) -> str | None:
    if not path.exists():
        return None
    if not path.is_file():
        _fail("invalid_artifact", path.name, "An artifact must be a regular file.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(job: Path, paths: list[Path]) -> dict[str, str | None]:
    return {_relative(job, path): _digest(_path(job, path)) for path in paths}


def _schema(data: dict, field: str) -> None:
    if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        _fail("invalid_schema", field, "Production evidence requires literal integer schema version 1.")


def _write_seal(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _variants(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)) or not raw or any(not isinstance(v, str) or v not in CHUNK_FILENAMES for v in raw) or len(set(raw)) != len(raw):
        _fail("invalid_binding", "variants", "Binding requires distinct supported Subtitle Variants.")
    return tuple(raw)


def _chunk_snapshot(job: Path, directory: Path, variants: tuple[str, ...]) -> dict:
    report_path = directory / "sync_report.json"
    report = _load(report_path) if report_path.exists() else {}
    media = [chunk_output_for_variant(directory, v, report) or directory / CHUNK_FILENAMES[v] for v in variants]
    paths = [job / name for name in _JOB_INPUTS]
    paths.extend(directory / name for name in (*_CHUNK_INPUTS, *_CHUNK_OUTPUTS))
    paths.extend(media)
    from .repair import analysis_source_binding, caption_source_binding, source_binding
    from ..pipeline.manifest import content_digest
    from ..translation.memory import load_story_context
    index = 0
    plan_path = job / "chunks.json"
    for planned in _load(plan_path, list) if plan_path.exists() else []:
        if planned["chunk_id"] == directory.name:
            index = int(planned.get("chunk_index", index))
            break
        index += 1
        previous = job / "chunks" / planned["chunk_id"]
        paths.extend(previous / name for name in ("synced_cues.json", "polished_cues.json", "translated_cues.json"))
    return {"schema_version": 1, "chunk": _relative(job, directory), "variants": list(variants),
            "analysis_source_binding": analysis_source_binding(job, directory),
            "caption_source_binding": caption_source_binding(job, directory),
            "semantic_context_binding": content_digest(load_story_context(job / "story_state.json", index)),
            "semantic_input_binding": source_binding(job, directory),
            "media_paths": [_relative(job, p) for p in media], "artifacts": _snapshot(job, paths)}


def seal_chunk(job_dir: Path, chunk_dir: Path, *, variants: tuple[str, ...]) -> None:
    """Record the exact present/missing bytes after successful Chunk regeneration."""
    job = Path(job_dir).resolve()
    directory = _path(job, chunk_dir)
    _write_seal(directory / "production_binding.json", _chunk_snapshot(job, directory, _variants(variants)))


def refresh_cached_chunk_seal(job_dir: Path, chunk_dir: Path, *, retained: dict | None = None) -> dict | None:
    """Guard a glossary-only audit refresh before and after its report writes.

    The first call captures proof from an existing seal, permitting only a Job
    glossary change. The second call permits only the audit report/HTML writes;
    it never creates a missing seal or blesses changed retained evidence.
    """
    job = Path(job_dir).resolve()
    try:
        directory = _path(job, chunk_dir)
        path = directory / "production_binding.json"
        seal = _load(path)
        _schema(seal, "production_binding")
        snapshot = _chunk_snapshot(job, directory, _variants(seal.get("variants")))
        if retained is None:
            ignored_fields = {"artifacts", "semantic_input_binding"}
            if ({k: v for k, v in seal.items() if k not in ignored_fields}
                != {k: v for k, v in snapshot.items() if k not in ignored_fields}):
                return None
            if ({k: v for k, v in seal["artifacts"].items() if k != "glossary.json"}
                != {k: v for k, v in snapshot["artifacts"].items() if k != "glossary.json"}):
                return None
            return {"seal": seal, "snapshot": snapshot}
        if seal != retained["seal"]:
            return None
        before = retained["snapshot"]
        refreshed = {_relative(job, directory / name) for name in ("sync_report.json", "review.html")}
        if ({k: v for k, v in before.items() if k != "artifacts"}
            != {k: v for k, v in snapshot.items() if k != "artifacts"}):
            return None
        if ({k: v for k, v in before["artifacts"].items() if k not in refreshed}
            != {k: v for k, v in snapshot["artifacts"].items() if k not in refreshed}):
            return None
        _write_seal(path, snapshot)
        return snapshot
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return None


def _plan(job: Path) -> list[dict]:
    chunks = _load(job / "chunks.json", list)
    ids = []
    prior_end = None
    for chunk in chunks:
        if not isinstance(chunk, dict):
            _fail("invalid_plan", "chunks", "Planned Chunks must be objects.")
        cid = chunk.get("chunk_id")
        if not isinstance(cid, str) or not cid or Path(cid).name != cid or "/" in cid or "\\" in cid or cid in (".", ".."):
            _fail("invalid_plan", "chunks", "Chunk IDs must be confined directory names.")
        start = _number(chunk.get("source_start_ms"), "source_start_ms")
        end = _number(chunk.get("source_end_ms"), "source_end_ms")
        if start < 0 or end <= start or (prior_end is not None and start < prior_end):
            _fail("invalid_plan", "chunks", "Planned source intervals must be positive, ordered, and nonoverlapping.")
        prior_end = end
        ids.append(cid)
    if not ids or len(set(ids)) != len(ids):
        _fail("invalid_plan", "chunks", "A nonempty unique full Chunk plan is required.")
    return chunks


def _directory(job: Path, cid: str) -> Path:
    canonical, legacy = job / "chunks" / cid, job / cid
    if canonical.exists() and legacy.exists():
        _fail("ambiguous_chunk", "chunks", "Both canonical and legacy Chunk directories exist.")
    return _path(job, canonical if canonical.exists() or not legacy.exists() else legacy)


def _stitch_snapshot(job: Path, output: Path) -> dict:
    report = _load(job / "stitch_report.json")
    variant = _variants([report.get("subtitle_variant")])[0]
    chunks = _plan(job)
    paths = [job / name for name in (*_JOB_INPUTS, "stitch_report.json", "timeline_map.json", "stitched_mix.wav")]
    media = []
    for chunk in chunks:
        directory = _directory(job, chunk["chunk_id"])
        selected = chunk_output_for_variant(directory, variant) or directory / CHUNK_FILENAMES[variant]
        media.append(selected)
        paths.extend((selected, directory / "production_binding.json", directory / "sync_report.json", directory / "mix_final.wav"))
    paths.append(output)
    return {"schema_version": 1, "output": _relative(job, output), "subtitle_variant": variant,
            "chunk_ids": [c["chunk_id"] for c in chunks], "media_paths": [_relative(job, p) for p in media],
            "artifacts": _snapshot(job, paths)}


def seal_stitch(job_dir: Path, output: Path) -> None:
    """Record the final media, full planned Chunk selections, seals, and timeline."""
    job = Path(job_dir).resolve()
    _write_seal(job / "stitch_binding.json", _stitch_snapshot(job, _path(job, output)))


def _number(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        _fail("invalid_metric", field, "A finite numeric timing value is required.")
    return float(value)


def _clock(info: dict, stream: str) -> float:
    try:
        if stream + "_start_pts" in info and stream + "_time_base" in info:
            base = Fraction(str(info[stream + "_time_base"]))
            if base <= 0 or isinstance(info[stream + "_start_pts"], bool):
                raise ValueError
            origin = Fraction(str(info[stream + "_start_pts"])) * base * 1000
        else:
            origin = Fraction(str(info[stream + "_start_time"])) * 1000
        result = float(origin)
        if not math.isfinite(result):
            raise ValueError
        # Validate every supplied clock, including fields not used for the origin.
        for key in ("start_time", "time_base", "start_pts", "duration_ts"):
            if stream + "_" + key in info:
                clock = Fraction(str(info[stream + "_" + key]))
                if key in ("time_base", "duration_ts") and clock <= 0:
                    raise ValueError
        return result
    except (KeyError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        _fail("invalid_media_clock", "media", "Actual media requires finite audio and video presentation clocks.")


def _probe(path: Path, probe_fn, *, expected_ms: float | None = None) -> dict:
    if not path.is_file():
        _fail("missing_media", "media", "Selected media is missing.")
    try:
        info = probe_fn(path)
    except Exception:
        _fail("probe_failed", "media", "Actual media probing failed; regenerate or inspect locally.")
    if not isinstance(info, dict) or info.get("has_audio") is not True or info.get("has_video") is not True:
        _fail("missing_media_stream", "media", "Selected media requires both audio and video streams.")
    video = _number(info.get("video_duration_ms"), "media.video_duration_ms")
    audio = _number(info.get("audio_duration_ms"), "media.audio_duration_ms")
    duration = _number(info.get("duration_ms"), "media.duration_ms")
    fps = _number(info.get("fps"), "media.fps")
    if min(video, audio, duration, fps) <= 0:
        _fail("invalid_media_duration", "media", "Actual media durations and frame rate must be positive.")
    video_origin, audio_origin = _clock(info, "video"), _clock(info, "audio")
    if abs(video - audio) > 80 or abs(video_origin - audio_origin) > 80:
        _fail("av_desync", "media", "Actual audio/video durations or origins differ by more than 80 ms.")
    tolerance = max(80.0, 1000.0 / fps)
    if expected_ms is not None and abs(video - expected_ms) > tolerance:
        _fail("source_output_drift", "media", "Actual video duration differs from planned source by more than 80 ms or one frame.")
    return {"video_duration_ms": video, "audio_duration_ms": audio,
            "av_delta_ms": abs(video - audio), "av_origin_delta_ms": abs(video_origin - audio_origin),
            "source_tolerance_ms": tolerance}


def _groups(cues: list[dict]) -> list[list[dict]]:
    groups: list[list[dict]] = []
    for cue in cues:
        sid = cue.get("sentence_id") if cue.get("sentence_id") is not None else cue["id"]
        previous = groups[-1][0] if groups else None
        prior_sid = previous.get("sentence_id") if previous and previous.get("sentence_id") is not None else previous["id"] if previous else None
        if not groups or sid != prior_sid:
            groups.append([])
        groups[-1].append(cue)
    return groups


def _semantic(cues: list[dict], report: dict) -> None:
    # Real sync reports retain initial review plus selected/rejected timing attempts.
    # The inline outcome chooses the accepted attempt; skipped unrelated groups in
    # a surgical timing attempt do not invalidate an earlier accepted outcome.
    reviews = report.get("reviews", [report])
    if not isinstance(reviews, list):
        _fail("semantic_coverage", "semantic_review", "Semantic evidence requires group coverage.")
    def valid_ids(value: Any) -> bool:
        return isinstance(value, list) and bool(value) and all(type(cid) is int for cid in value) and len(set(value)) == len(value)

    outcomes = []
    for review in reviews:
        if not isinstance(review, dict) or not isinstance(review.get("groups"), list):
            _fail("semantic_coverage", "semantic_review", "Semantic evidence requires reviewed group outcomes.")
        for outcome in review["groups"]:
            if not isinstance(outcome, dict) or not valid_ids(outcome.get("cue_ids")):
                _fail("semantic_coverage", "semantic_review", "Persisted semantic groups require unique literal integer cue IDs.")
            outcomes.append(outcome)
    for group in _groups(cues):
        ids = [c["id"] for c in group]
        first_outcome = group[0].get("semantic_review")
        for cue in group:
            outcome = cue.get("semantic_review")
            if not isinstance(outcome, dict) or outcome.get("status") not in ("pass", "corrected"):
                _fail("semantic_status", "semantic_review", "Every final cue requires accepted pass/corrected semantic judgment.")
            if not valid_ids(outcome.get("cue_ids")) or outcome.get("cue_ids") != ids or outcome != first_outcome:
                _fail("semantic_coverage", "semantic_review", "All sibling cues must reference the same exact accepted sentence-group outcome.")
            if any(not isinstance(outcome.get(key), str) or not outcome[key].strip() for key in ("group_id", "draft_hash")):
                _fail("semantic_coverage", "semantic_review", "Accepted semantic outcomes require nonempty group and draft bindings.")
            matching = [o for o in outcomes if isinstance(o, dict) and o.get("cue_ids") == ids
                        and o.get("status") == outcome["status"]
                        and all(o.get(k) == outcome.get(k) for k in ("group_id", "draft_hash"))]
            if not matching:
                _fail("semantic_coverage", "semantic_review", "Final cue judgment has no matching persisted review outcome.")


def _audit_cues(cues: list, report: dict, semantic: dict, glossary: dict, duration: float, previous: dict | None, warn) -> None:
    from ..glossary.audit import audit_group_terminology
    from ..translation.coherence import check_adjacent_cue_coherence, check_group_coherence

    if not cues or any(not isinstance(c, dict) or type(c.get("id")) is not int for c in cues) or len({c["id"] for c in cues}) != len(cues):
        _fail("invalid_cues", "synced_cues", "Final cues require nonempty unique integer IDs.")
    _semantic(cues, semantic)
    prior_end = 0.0
    for cue in cues:
        start = _number(cue.get("actual_start_ms"), "actual_start_ms")
        end = _number(cue.get("actual_end_ms"), "actual_end_ms")
        if start < 0 or end <= start or end > duration:
            _fail("invalid_cue_interval", "synced_cues", "Actual cue intervals must be positive and inside the planned Chunk.")
        if start < prior_end or _number(cue.get("overlap_ms", 0), "overlap_ms") > 0:
            _fail("cue_overlap", "synced_cues", "Final cue audio intervals overlap.")
        prior_end = end
        if cue.get("timing_overflow") or cue.get("sync_status") == "overflow":
            _fail("timing_overflow", "synced_cues", "Raw cue timing overflow remains unresolved.")
        if _number(cue.get("truncated_tail_ms", 0), "truncated_tail_ms") > 0:
            _fail("truncated_tail", "synced_cues", "Final cue audio has a truncated tail.")
        if cue.get("group_coherence_ok") is False or cue.get("cue_coherence_issues"):
            _fail("cue_coherence", "synced_cues", "Raw deterministic coherence issues remain unresolved.")
        if cue.get("timing_underflow") or cue.get("sync_status") == "underflow":
            warn("timing_underflow", "synced_cues", "Residual cue underflow needs listening review but is not a universal blocker.")
        if cue.get("needs_review"):
            warn("review_flag", "synced_cues", "Review flag is advisory; release authority comes from raw checks and accepted evidence.")
    for group in _groups(cues):
        en = [str(c.get("text_en") or c.get("en_clean") or "") for c in group]
        zh = [str(c.get("final_zh") or c.get("zh_initial") or c.get("zh_draft") or "") for c in group]
        windows = [_number(c.get("end_ms"), "end_ms") - _number(c.get("start_ms"), "start_ms") for c in group]
        if any(not text.strip() for text in en) or any(window <= 0 for window in windows):
            _fail("invalid_cues", "synced_cues", "Source text and positive source windows are required for deterministic review.")
        audit = audit_group_terminology(en, zh, glossary)
        if audit["hard_issues"]:
            _fail("hard_terminology", "synced_cues", "Final text fails the deterministic hard terminology audit.")
        if audit["soft_warnings"]:
            warn("soft_terminology", "synced_cues", "Final text has soft terminology warnings.")
        ok, _ = check_group_coherence(en, zh, glossary_data=glossary, source_windows_ms=[round(window) for window in windows])
        if not ok:
            _fail("cue_coherence", "synced_cues", "Final text fails deterministic sentence coherence or fact conservation.")
    all_cues = ([previous] if previous is not None else []) + cues
    ok, _ = check_adjacent_cue_coherence(
        [str(c.get("text_en") or c.get("en_clean") or "") for c in all_cues],
        [str(c.get("final_zh") or c.get("zh_initial") or c.get("zh_draft") or "") for c in all_cues],
    )
    if not ok:
        _fail("cue_coherence", "synced_cues", "Final text fails adjacent-cue or cross-Chunk coherence.")
    if report.get("human_edit_warnings"):
        _fail("human_edit_warnings", "sync_report", "Human-edited terminology warnings require resolution before release.")
    if report.get("term_hard_violations"):
        _fail("hard_terminology", "sync_report", "The sync report contains hard terminology violations.")
    metrics = report.get("sync_metrics", {})
    if not isinstance(metrics, dict):
        _fail("invalid_artifact", "sync_report", "Sync metrics must be an object.")
    for key in ("overflow_cues", "overlap_cues", "truncated_tail_cues", "term_hard_violations"):
        if _number(metrics.get(key, 0), "sync_metrics." + key) > 0:
            _fail("reported_quality_failure", "sync_report", "The sync report records unresolved raw production failures.")


def _check_stitch(job: Path, chunks: list[dict], report: dict, timeline: dict, output: Path) -> tuple[str, float]:
    ids = [c["chunk_id"] for c in chunks]
    variant = _variants([report.get("subtitle_variant")])[0]
    if report.get("missing_chunks") != [] or report.get("stitched_chunks") != ids:
        _fail("partial_coverage", "stitch_report", "Stitch must include every planned Chunk exactly once in plan order.")
    if report.get("audio_stitch_mode") != "pcm_zero_drift":
        _fail("non_pcm_stitch", "stitch_report", "Localized release requires PCM zero-drift assembly, not stream-copy audio.")
    if _path(job, report.get("output")) != output or _path(job, timeline.get("stitched_video")) != output:
        _fail("wrong_video_path", "video_paths", "Selected upload media must be the exact stitched final output.")
    mapped = timeline.get("chunks")
    _schema(timeline, "timeline_map")
    if not isinstance(mapped, list) or len(mapped) != len(chunks) or timeline.get("subtitle_variant") != variant:
        _fail("partial_coverage", "timeline_map", "Timeline must cover the full planned Chunk selection and variant.")
    cursor = 0.0
    for planned, actual in zip(chunks, mapped):
        if not isinstance(actual, dict) or any(actual.get(k) != planned[k] for k in ("chunk_id", "source_start_ms", "source_end_ms")):
            _fail("plan_coverage_mismatch", "timeline_map", "Timeline source intervals must exactly match the current full plan.")
        start = _number(actual.get("stitched_start_ms"), "stitched_start_ms")
        end = _number(actual.get("stitched_end_ms"), "stitched_end_ms")
        if abs(start - cursor) > 80 or end <= start:
            _fail("invalid_timeline", "timeline_map", "Stitched intervals must be positive and continuous within 80 ms.")
        cursor = end
    total = sum(c["source_end_ms"] - c["source_start_ms"] for c in chunks)
    if _number(timeline.get("total_source_planned_ms"), "total_source_planned_ms") != total:
        _fail("plan_coverage_mismatch", "timeline_map", "Timeline source total does not match the current full plan.")
    return variant, total


def _has_localization(job: Path) -> bool:
    if (job / "agent_repair.json").exists():
        return True
    directories = list((job / "chunks").glob("*")) + list(job.glob("chunk_*"))
    return any(d.is_dir() and any((d / name).exists() for name in _LOCALIZATION_MARKERS) for d in directories)


def _external(job: Path, selected: list[Path] | None, probe_fn, checks: dict, warn) -> None:
    if _has_localization(job):
        _fail("external_localization_bypass", "external_media_review", "External attestation cannot exempt a Job containing localization or repair artifacts.")
    review = _load(job / "external_media_review.json")
    if type(review.get("schema_version")) is not int or review["schema_version"] != 1 or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        _fail("invalid_external_review", "external_media_review", "External evidence requires schema version 1 and a named reviewer.")
    videos = review.get("videos")
    if not isinstance(videos, list) or not videos:
        _fail("invalid_external_review", "external_media_review", "External evidence requires explicitly reviewed videos.")
    reviewed = []
    for item in videos:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str) or Path(item["path"]).is_absolute() or ".." in Path(item["path"]).parts:
            _fail("invalid_external_review", "external_media_review", "External video paths must be confined Job-relative media paths.")
        path = _path(job, job / item["path"])
        if path.suffix.lower() not in (".mp4", ".mkv", ".mov", ".webm"):
            _fail("invalid_external_review", "external_media_review", "External reviewed assets must be video media.")
        if item.get("audio_video_checked") is not True or item.get("content_checked") is not True or not isinstance(item.get("reason"), str) or not item["reason"].strip():
            _fail("invalid_external_review", "external_media_review", "External evidence requires explicit content/A/V checks and a review reason.")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or _digest(path) != digest:
            _fail("stale_external_review", "external_media_review", "External review does not bind the current full media bytes.")
        reviewed.append(path)
    if len(set(reviewed)) != len(reviewed) or (selected is not None and selected != reviewed):
        _fail("wrong_video_path", "video_paths", "Upload paths must exactly match the external reviewed video selection.")
    for path in reviewed:
        checks["media"][_relative(job, path)] = _probe(path, probe_fn)
    checks["evidence_mode"] = "external_attestation"
    warn("external_judgment_limitation", "external_media_review", "External evidence is attested Agent judgment, not programmatic proof of content or source truth.")


def validate_production(job_dir: Path, *, video_paths: Sequence[str | Path] | None = None, ffprobe_fn=None) -> dict:
    """Audit current production evidence without writing or trusting success JSON."""
    job = Path(job_dir).resolve()
    violations: list[dict] = []
    warnings: list[dict] = []
    checks: dict[str, Any] = {"evidence_mode": "localized", "chunks": {}, "media": {}}

    def warn(code: str, field: str, message: str) -> None:
        issue = {"code": code, "field": field, "message": message}
        if issue not in warnings:
            warnings.append(issue)

    def attempt(fn):
        try:
            return fn()
        except _Invalid as exc:
            violations.append(exc.issue)
        except Exception:
            violations.append({"code": "validation_failed", "field": "production", "message": "Production evidence could not be safely validated; inspect artifacts locally."})
        return None

    def validate() -> None:
        selected = [_path(job, p) for p in video_paths] if video_paths is not None else None
        probe_fn = ffprobe_fn or ffprobe_media
        if (job / "external_media_review.json").exists():
            _external(job, selected, probe_fn, checks, warn)
            return
        for name in ("meta.json", "chunks.json", "glossary.json"):
            if not (job / name).is_file():
                _fail("missing_production_artifact", name, "Required production input is missing; no implicit external exemption is permitted.")
        _load(job / "meta.json")
        glossary = _load(job / "glossary.json")
        chunks = _plan(job)
        report = _load(job / "stitch_report.json")
        timeline = _load(job / "timeline_map.json")
        output = _path(job, report.get("output"))
        if selected is not None and selected != [output]:
            _fail("wrong_video_path", "video_paths", "Upload selection must be the exact final stitched media, not another render or source.")
        variant, total = _check_stitch(job, chunks, report, timeline, output)
        binding_path = job / "stitch_binding.json"
        if not binding_path.is_file():
            _fail("missing_stitch_binding", "stitch_binding", "Regenerate the Stitch to establish its own production binding.")
        stitch_binding = _load(binding_path)
        _schema(stitch_binding, "stitch_binding")
        if stitch_binding != _stitch_snapshot(job, output):
            _fail("stale_stitch_binding", "stitch_binding", "Stitch inputs, Chunk seals, timeline, or final media have changed since regeneration.")
        if not (job / "stitched_mix.wav").is_file():
            _fail("missing_production_artifact", "stitched_mix", "Localized Stitch requires its generated PCM master.")
        previous = None
        bgm_modes = set()
        for chunk in chunks:
            cid = chunk["chunk_id"]
            directory = _directory(job, cid)
            duration = chunk["source_end_ms"] - chunk["source_start_ms"]

            def validate_chunk():
                for name in _REQUIRED_CHUNK:
                    if not (directory / name).is_file():
                        _fail("missing_production_artifact", name, "Required generated Chunk artifact is missing.")
                if not any((directory / name).is_file() for name in ("polished_cues.json", "translated_cues.json")):
                    _fail("missing_production_artifact", "polished_cues", "A polished or translated source draft is required.")
                chunk_binding = directory / "production_binding.json"
                if not chunk_binding.is_file():
                    _fail("missing_chunk_binding", "production_binding", "Every planned Chunk requires its own regeneration binding.")
                seal = _load(chunk_binding)
                _schema(seal, "production_binding")
                variants = _variants(seal.get("variants"))
                if variant not in variants:
                    _fail("unsealed_variant", "production_binding", "Selected Stitch variant was not generated and sealed for this Chunk.")
                if seal != _chunk_snapshot(job, directory, variants):
                    _fail("stale_chunk_binding", "production_binding", "Chunk source, editable or repair inputs, review, audio, or media changed since regeneration.")
                chunk_report = _load(directory / "sync_report.json")
                mode = chunk_report.get("config", {}).get("bgm_mode")
                if isinstance(mode, str) and mode:
                    bgm_modes.add(mode)
                if not isinstance(chunk_report.get("chunk"), dict) or any(chunk_report["chunk"].get(k) != chunk[k] for k in ("chunk_id", "source_start_ms", "source_end_ms")):
                    _fail("plan_coverage_mismatch", "sync_report", "Chunk review source interval must match the current plan.")
                cues = _load(directory / "synced_cues.json", list)
                draft_path = directory / "polished_cues.json"
                draft = _load(draft_path if draft_path.is_file() else directory / "translated_cues.json", (dict, list))
                draft = draft.get("cues") if isinstance(draft, dict) else draft
                if (not isinstance(draft, list) or not draft
                    or any(not isinstance(c, dict) or type(c.get("id")) is not int for c in draft)
                    or [c.get("id") for c in cues] != [c["id"] for c in draft]):
                    _fail("source_cue_coverage", "synced_cues", "Final Cue IDs must exactly cover the current source draft in order.")
                _audit_cues(cues, chunk_report, _load(directory / "semantic_review.json"), glossary, duration, previous, warn)
                media = chunk_output_for_variant(directory, variant, chunk_report)
                if media is None:
                    _fail("missing_media", "media", "Planned Chunk lacks the selected Subtitle Variant media.")
                media_check = _probe(media, probe_fn, expected_ms=duration)
                checks["media"][_relative(job, media)] = media_check
                mapped = timeline["chunks"][len(checks["chunks"])]
                mapped_duration = mapped["stitched_end_ms"] - mapped["stitched_start_ms"]
                if abs(mapped_duration - duration) > media_check["source_tolerance_ms"] or abs(mapped_duration - media_check["video_duration_ms"]) > media_check["source_tolerance_ms"]:
                    _fail("plan_coverage_mismatch", "timeline_map", "Each stitched Chunk interval must match its source and actual selected media duration.")
                return cues[-1]

            last = attempt(validate_chunk)
            checks["chunks"][cid] = {"ok": last is not None}
            if last is not None:
                previous = last
        if len(bgm_modes) > 1 or report.get("bgm_mode_consistent") is False:
            warn("bgm_inconsistent", "stitch_report", "BGM modes vary across Chunks; verify the variation is intentional and listen across joins.")
        result = attempt(lambda: _probe(output, probe_fn, expected_ms=total))
        if result is not None:
            checks["media"][_relative(job, output)] = result
            tolerance = result["source_tolerance_ms"]
            for key in ("total_stitched_video_ms", "total_stitched_audio_ms"):
                if abs(_number(timeline.get(key), key) - result["video_duration_ms" if key.endswith("video_ms") else "audio_duration_ms"]) > tolerance:
                    _fail("invalid_timeline", "timeline_map", "Timeline totals do not match the actual final media.")
            if abs(timeline["chunks"][-1]["stitched_end_ms"] - result["video_duration_ms"]) > tolerance:
                _fail("invalid_timeline", "timeline_map", "Timeline endpoint does not match the actual final video.")
        warn("semantic_judgment_limitation", "semantic_review", "Accepted semantic review is evidence-bound judgment, not programmatic proof of source truth.")

    attempt(validate)
    passed = not violations
    return {"ok": passed, "command": "quality-validate", "status": "passed" if passed else "blocked",
            "violations": violations, "warnings": warnings, "checks": checks,
            "next_action": "publish-validate" if passed else "Repair blocked production evidence, regenerate affected Chunks and Stitch, then rerun quality-validate."}
