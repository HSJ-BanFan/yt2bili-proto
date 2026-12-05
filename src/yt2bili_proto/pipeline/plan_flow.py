"""Plan stage flow (S0 metadata probe + S1 silence/ASR-snapped chunk plan)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .deps import PipelineDependencies, resolve_deps
from .deps import resolve_caption_config
from dataclasses import asdict
from .manifest import JobManifest, StageSpec


def _resolve_full_source_path(
    job_dir: Path, explicit_path: Path | None = None
) -> Path | None:
    """Return explicit full_source_path or auto-reuse cached job_dir/full_source.mp4 (>100KB)."""
    if explicit_path is not None:
        return explicit_path
    candidate = job_dir / "full_source.mp4"
    if candidate.exists() and candidate.stat().st_size > 100_000:
        return candidate
    return None


def _resolve_chunk_target(
    chunks: list[dict[str, Any]],
    chunk_idx: int,
    custom_range: str | None = None,
    *,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    if custom_range:
        s_str, e_str = custom_range.split("-", 1)
        s_ms = d.parse_timestamp_to_ms(s_str)
        e_ms = d.parse_timestamp_to_ms(e_str)
        return {
            "chunk_index": 999,
            "chunk_id": f"custom_{s_ms}_{e_ms}",
            "title": f"Custom {custom_range}",
            "source_start_ms": s_ms,
            "source_end_ms": e_ms,
            "duration_ms": e_ms - s_ms,
            "strategy": "custom-range",
            "snapped_to_silence": False,
        }
    if chunk_idx < 0 or chunk_idx >= len(chunks):
        raise IndexError(f"chunk index {chunk_idx} out of range (0..{len(chunks) - 1})")
    return chunks[chunk_idx]


def cmd_plan(
    args: argparse.Namespace,
    *,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    job_dir = d.ensure_dir(Path(args.jobs_dir) / args.job)
    d.log(f"Probing metadata for {args.source} ...")
    meta = d.fetch_source_metadata(args.source)
    caption_config = resolve_caption_config(args)
    if caption_config.sidecar or not caption_config.enabled:
        meta["source_caption_config"] = asdict(caption_config)
    d.write_json(job_dir / "meta.json", meta)

    silences: list[dict[str, int]] | None = None
    full_audio_path: Path | None = None
    if not args.no_full_audio:
        d.log(
            "Downloading/reusing full audio for silence-snapped lossless chunk planning ..."
        )
        full_audio_path = d.download_full_audio(meta, job_dir)
        meta["full_audio_path"] = str(full_audio_path)
        d.write_json(job_dir / "meta.json", meta)
        d.log(
            f"Detecting silences in {full_audio_path.name} (noise=-32dB, min_dur=0.35s) ..."
        )
        silences = d.detect_silences(
            full_audio_path, noise_db="-32dB", min_dur_s=0.35
        )
        d.log(f"Detected {len(silences)} silence spans")

    chunks = d.plan_chunks(
        meta,
        target_chunk_sec=args.target_chunk_sec,
        max_chunk_sec=args.max_chunk_sec,
        silences=silences,
    )

    boundary_report: list[dict[str, Any]] = []
    boundary_report_path = job_dir / "boundary_report.json"
    if (
        full_audio_path is not None
        and full_audio_path.exists()
        and not getattr(args, "no_asr_boundary_snap", False)
        and len(chunks) > 1
    ):
        resolve_full_fn = d.resolve_full_source_path or _resolve_full_source_path
        resolved_full_source = resolve_full_fn(job_dir, None)
        d.log(
            f"Refining {len(chunks) - 1} internal chunk boundaries on continuous audio "
            f"(ASR + RMS trough{' + visual cuts' if resolved_full_source else ''}) ..."
        )
        chunks, boundary_report = d.refine_chunk_boundaries_with_asr(
            chunks,
            full_audio_path=full_audio_path,
            job_dir=job_dir,
            full_source_path=resolved_full_source,
            language=meta.get("language") or "en",
        )
        d.write_json(boundary_report_path, boundary_report)
        safe_b = sum(1 for b in boundary_report if b.get("status") != "needs_review")
        rev_b = sum(1 for b in boundary_report if b.get("status") == "needs_review")
        d.log(
            f"Boundary refinement complete: {safe_b}/{len(boundary_report)} safe, {rev_b} needs_review"
        )

    d.write_json(job_dir / "chunks.json", chunks)
    manifest = JobManifest.load(job_dir)
    manifest.record_success(
        StageSpec(
            "S0", outputs=(job_dir / "meta.json",), config={"source": args.source}
        )
    )
    manifest.record_success(
        StageSpec(
            "S1",
            inputs=(job_dir / "meta.json",),
            outputs=(job_dir / "chunks.json",),
            config={
                "target_chunk_sec": args.target_chunk_sec,
                "max_chunk_sec": args.max_chunk_sec,
            },
        )
    )
    manifest.save()
    snapped_count = sum(1 for c in chunks if c.get("snapped_to_silence"))

    return {
        "ok": True,
        "command": "plan",
        "job_dir": str(job_dir),
        "title": meta["title"],
        "duration_ms": meta["duration_ms"],
        "duration_hms": d.ms_to_hms(meta["duration_ms"]),
        "has_manual_subtitles": meta["has_manual_subtitles"],
        "full_audio_path": str(full_audio_path) if full_audio_path else None,
        "silences_detected": len(silences) if silences is not None else 0,
        "chunk_count": len(chunks),
        "snapped_to_silence": snapped_count,
        "boundary_report": str(boundary_report_path) if boundary_report else None,
        "boundary_summary": {
            "total": len(boundary_report),
            "safe": sum(
                1 for b in boundary_report if b.get("status") != "needs_review"
            ),
            "needs_review": sum(
                1 for b in boundary_report if b.get("status") == "needs_review"
            ),
            "visual_cut_aligned": sum(
                1 for b in boundary_report if b.get("visual_cut_aligned")
            ),
            "stage2_expanded": sum(
                1 for b in boundary_report if b.get("search_stage") == 2
            ),
        }
        if boundary_report
        else None,
        "chunks_preview": [
            {
                "index": c["chunk_index"],
                "id": c["chunk_id"],
                "title": c["title"],
                "range": f"{d.ms_to_hms(c['source_start_ms'])} - {d.ms_to_hms(c['source_end_ms'])}",
                "sec": round(c["duration_ms"] / 1000.0, 1),
                "strategy": c.get("strategy", ""),
                "snapped_to_silence": bool(c.get("snapped_to_silence", False)),
            }
            for c in chunks
        ],
    }
