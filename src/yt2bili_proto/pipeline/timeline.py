"""Source-to-stitched Timeline Maps, including probe-only legacy recovery."""

from __future__ import annotations

from pathlib import Path
from fractions import Fraction
from typing import Any, Callable

from ..utils import ffprobe_media, read_json, write_json


def map_source_ms_to_stitched_ms(timeline_map: dict[str, Any], source_ms: int) -> int:
    chunks = timeline_map["chunks"]
    for chunk in chunks:
        start, end = chunk["source_start_ms"], chunk["source_end_ms"]
        if start <= source_ms < end:
            ratio = (source_ms - start) / max(1, end - start)
            return round(
                chunk["stitched_start_ms"]
                + ratio * (chunk["stitched_end_ms"] - chunk["stitched_start_ms"])
            )
    if chunks and source_ms == chunks[-1]["source_end_ms"]:
        return chunks[-1]["stitched_end_ms"]
    raise ValueError(f"Source time {source_ms}ms is outside stitched Chunks")


def _read_optional_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        loaded = read_json(path)
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def build_timeline_map(
    job_dir: Path,
    *,
    stitched_video: Path,
    subtitle_variant: str,
    chunk_ids: list[str],
    media_info: dict[str, Any],
    ffprobe_fn: Callable = ffprobe_media,
) -> dict[str, Any]:
    meta_path, chunks_path = job_dir / "meta.json", job_dir / "chunks.json"
    meta = _read_optional_dict(meta_path)
    planned = read_json(chunks_path)
    by_id = {c["chunk_id"]: c for c in planned}
    mapped = []
    precise_clocks = {clock["chunk_id"]: clock for clock in media_info.get("stitch_timing", [])}
    cursor = source_total = 0
    for cid in chunk_ids:
        chunk = by_id[cid]
        directory = job_dir / "chunks" / cid
        if not directory.exists():
            directory = job_dir / cid
        report_path = directory / "sync_report.json"
        report = _read_optional_dict(report_path)
        raw_chunk = report.get("chunk")
        report_chunk = raw_chunk if isinstance(raw_chunk, dict) else {}
        raw_media = report.get("media")
        report_media = raw_media if isinstance(raw_media, dict) else {}
        source_start = int(
            chunk.get(
                "source_start_ms",
                report_chunk.get("source_start_ms", source_total),
            )
        )
        source_end = int(
            chunk.get(
                "source_end_ms",
                report_chunk.get("source_end_ms", source_start),
            )
        )
        duration = report_media.get("sub_duration_ms") or report_media.get("clean_duration_ms")
        if duration is None:
            from ..subtitle_variants import chunk_output_for_variant

            output = chunk_output_for_variant(directory, subtitle_variant)
            if output is not None:
                probe = ffprobe_fn(output)
                duration = probe.get("video_duration_ms") or probe.get("duration_ms")
        duration = int(duration if duration is not None else source_end - source_start)
        if source_end <= source_start:
            source_end = source_start + duration
        source_total += source_end - source_start
        mapped.append(
            {
                "chunk_id": cid,
                "source_start_ms": source_start,
                "source_end_ms": source_end,
                "stitched_start_ms": cursor,
                "stitched_end_ms": cursor + duration,
                "drift_ms": duration - (source_end - source_start),
            }
        )
        if cid in precise_clocks:
            clock = precise_clocks[cid]
            start = Fraction(clock["stitched_video_start_seconds"])
            end = start + Fraction(clock["video_end_seconds"]) - Fraction(clock["video_start_seconds"])
            mapped[-1].update(stitched_start_ms=round(start * 1000), stitched_end_ms=round(end * 1000),
                drift_ms=round((end - start) * 1000) - (source_end - source_start),
                video_start_seconds=str(start), video_end_seconds=str(end),
                audio_start_seconds=clock["stitched_audio_start_seconds"],
                audio_start_sample=clock["pcm_start_sample"], av_start_delta_ms=clock["av_start_delta_ms"])
        cursor += duration
    video_ms = int(
        media_info.get("video_duration_ms") or media_info.get("duration_ms") or cursor
    )
    audio_ms = int(
        media_info.get("audio_duration_ms") or media_info.get("duration_ms") or cursor
    )
    # Container rounding belongs to the final Chunk; do not scale preceding boundaries.
    if mapped and not precise_clocks:
        mapped[-1]["stitched_end_ms"] += video_ms - cursor
        mapped[-1]["drift_ms"] += video_ms - cursor
    source_planned = sum(
        int(c.get("source_end_ms", 0)) - int(c.get("source_start_ms", 0))
        for c in planned
    )
    result = {
        "schema_version": 1,
        "job": job_dir.name,
        "stitched_video": str(stitched_video),
        "subtitle_variant": subtitle_variant,
        "total_source_planned_ms": source_planned or source_total,
        "total_stitched_video_ms": video_ms,
        "total_stitched_audio_ms": audio_ms,
        "chunks": mapped,
        "chapters_mapped": [],
    }
    for key in ("video_start_pts", "video_time_base", "audio_start_pts", "audio_time_base"):
        if key in media_info:
            result[key] = media_info[key]
    raw_chapters = meta.get("chapters")
    for chapter in (raw_chapters if isinstance(raw_chapters, list) else []):
        if not isinstance(chapter, dict):
            continue
        start = int(
            chapter.get(
                "source_start_ms",
                chapter.get("start_ms", float(chapter.get("start_time", 0)) * 1000),
            )
        )
        end = int(
            chapter.get(
                "source_end_ms",
                chapter.get(
                    "end_ms", float(chapter.get("end_time", source_total / 1000)) * 1000
                ),
            )
        )
        # Intersect with included Chunks: never invent playback time for omitted source gaps.
        overlaps = [
            c
            for c in mapped
            if c["source_end_ms"] > start and c["source_start_ms"] < end
        ]
        if not overlaps:
            continue
        start = max(start, overlaps[0]["source_start_ms"])
        end = min(end, overlaps[-1]["source_end_ms"])
        stitched_start = map_source_ms_to_stitched_ms(result, start)
        last = overlaps[-1]
        stitched_end = (
            last["stitched_end_ms"]
            if end == last["source_end_ms"]
            else map_source_ms_to_stitched_ms(result, end)
        )
        result["chapters_mapped"].append(
            {
                "title": chapter.get("title", ""),
                "source_start_ms": start,
                "source_end_ms": end,
                "stitched_start_ms": stitched_start,
                "stitched_end_ms": stitched_end,
                "platform_from_sec": stitched_start / 1000,
                "platform_to_sec": stitched_end / 1000,
            }
        )
    return result


def synthesize_timeline_map_from_job(
    job_dir: Path, *, ffprobe_fn: Callable = ffprobe_media
) -> dict[str, Any]:
    job_dir = Path(job_dir)
    report_path = job_dir / "stitch_report.json"
    report = read_json(report_path) if report_path.exists() else {}
    output = (
        Path(report["output"])
        if report.get("output")
        else next(iter(sorted(job_dir.glob("stitched_*.mp4"))), None)
    )
    if output is not None and not output.is_absolute():
        output = output if output.is_file() else job_dir / output
    if (
        output is not None
        and not output.is_file()
        and (job_dir / output.name).is_file()
    ):
        output = job_dir / output.name
    if output is None or not output.is_file():
        raise FileNotFoundError(
            "No stitched video available for Timeline Map synthesis"
        )
    from ..subtitle_variants import STITCH_FILENAMES, chunk_output_for_variant

    variant = report.get("subtitle_variant") or next(
        (v for v, name in STITCH_FILENAMES.items() if name == output.name), "zh_single"
    )
    ids = report.get("stitched_chunks") or [
        c["chunk_id"]
        for c in read_json(job_dir / "chunks.json")
        if chunk_output_for_variant(job_dir / "chunks" / c["chunk_id"], variant)
        is not None
    ]
    result = build_timeline_map(
        job_dir,
        stitched_video=output,
        subtitle_variant=variant,
        chunk_ids=ids,
        media_info={**ffprobe_fn(output), **({"stitch_timing": report["media_info"]["stitch_timing"]}
                    if report.get("media_info", {}).get("stitch_timing") else {})},
        ffprobe_fn=ffprobe_fn,
    )
    write_json(job_dir / "timeline_map.json", result)
    return result
