"""Stitch stage flow (S9 zero-drift full video assembly and timeline map)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from ..profiles import sanitize_channel_for_report
from .deps import (
    PipelineDependencies,
    _resolve_cli_runtime,
    _with_runtime_args,
    execute_stage,
    resolve_deps,
)
from .manifest import JobManifest, StageSpec


def cmd_stitch(
    args: argparse.Namespace,
    *,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    from ..media import PCM_STITCH_POLICY
    d = resolve_deps(deps)
    job_dir = Path(args.jobs_dir) / args.job
    runtime = _resolve_cli_runtime(args, deps=d)
    args = _with_runtime_args(args, runtime)
    clean = args.clean or runtime.style_profile.subtitle.mode == "none"
    manifest = JobManifest.load(job_dir)
    manifest.configure(
        style_profile=runtime.style_profile.name,
        channel=runtime.channel.name if runtime.channel else None,
        config={
            "style_profile": runtime.style_profile.name,
            "clean": clean,
            "bilingual": args.bilingual,
        },
    )
    from ..subtitle_variants import STITCH_FILENAMES, chunk_output_for_variant

    variant = "none" if clean else "bilingual" if args.bilingual else "zh_single"
    inputs = [job_dir / "chunks.json"]
    if (job_dir / "meta.json").is_file():
        inputs.append(job_dir / "meta.json")
    for chunk in d.read_json(job_dir / "chunks.json"):
        directory = job_dir / "chunks" / chunk["chunk_id"]
        output = chunk_output_for_variant(directory, variant)
        if output is not None:
            inputs.append(output)
            inputs.extend(
                path
                for path in (
                    directory / "sync_report.json",
                    directory / "mix_final.wav",
                )
                if path.is_file()
            )
    spec = StageSpec(
        "S9",
        tuple(inputs),
        (
            job_dir / STITCH_FILENAMES[variant],
            job_dir / "stitch_report.json",
            job_dir / "timeline_map.json",
        ),
        {
            "clean": clean,
            "bilingual": args.bilingual,
            "pcm_stitch_policy": PCM_STITCH_POLICY,
        },
    )
    out = execute_stage(
        manifest,
        spec,
        d.stitch_chunks,
        job_dir,
        hardsub=not clean,
        bilingual=args.bilingual,
    )
    from ..quality.gate import seal_stitch
    seal_stitch(job_dir, Path(out))
    report_path = job_dir / "stitch_report.json"
    report = d.read_json(report_path) if report_path.exists() else {}
    return {
        "ok": True,
        "command": "stitch",
        "output": str(out),
        "stitch_report": str(report_path),
        "timeline_map": str(job_dir / "timeline_map.json"),
        "job_manifest": str(job_dir / "job_manifest.json"),
        "style_profile": runtime.style_profile.name,
        "channel": sanitize_channel_for_report(runtime.channel)
        if runtime.channel
        else None,
        "audio_stitch_mode": report.get("audio_stitch_mode"),
        "bilingual": report.get("bilingual"),
        "subtitle_variant": report.get("subtitle_variant"),
        "av_delta_ms": report.get("av_delta_ms"),
        "stitched_chunks": report.get("stitched_chunks"),
        "missing_chunks": report.get("missing_chunks"),
        "media_info": report.get("media_info"),
        "bgm_modes_seen": report.get("bgm_modes_seen"),
        "bgm_mode_consistent": report.get("bgm_mode_consistent"),
        "bgm_consistency_warning": report.get("bgm_consistency_warning"),
        "publish_package": report.get("publish_package"),
        "publish_consistent": report.get("publish_consistent"),
        "publish_validation_complete": report.get("publish_validation_complete"),
    }
