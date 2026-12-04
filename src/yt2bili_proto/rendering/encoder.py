"""Hardware/software H.264 encoder probing and single-stage Chunk video rendering."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..utils import ensure_dir, escape_ffmpeg_filter_path, run_cmd

VIDEO_ENCODER_PRESETS: dict[str, dict[str, Any]] = {
    "nvenc": {
        "codec": "h264_nvenc",
        "args": ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-b:v", "0", "-pix_fmt", "yuv420p"],
        "hardware": True,
    },
    "qsv": {
        "codec": "h264_qsv",
        "args": ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "20", "-pix_fmt", "nv12"],
        "hardware": True,
    },
    "mf": {
        "codec": "h264_mf",
        "args": ["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "80", "-pix_fmt", "nv12"],
        "hardware": True,
    },
    "x264": {
        "codec": "libx264",
        "args": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
        "hardware": False,
    },
    "x264-medium": {
        "codec": "libx264",
        "args": ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p"],
        "hardware": False,
    },
}

_VIDEO_ENCODER_PRESETS = VIDEO_ENCODER_PRESETS

_ENCODER_LOCK = threading.Lock()
_ENCODER_PROBE_CACHE: dict[str, tuple[bool, str | None]] = {}
_HW_PROBE_CACHE = _ENCODER_PROBE_CACHE
_ENCODER_RESOLVE_CACHE: dict[str, dict[str, Any]] = {}


def clear_encoder_caches() -> None:
    """Reset both hardware probe and resolved encoder caches (thread-safe)."""
    with _ENCODER_LOCK:
        _ENCODER_PROBE_CACHE.clear()
        _ENCODER_RESOLVE_CACHE.clear()


def _probe_hw_encoder(
    preset_name: str,
    *,
    run_cmd_fn: Callable[..., Any] | None = None,
    use_cache: bool = True,
) -> tuple[bool, str | None]:
    """Run a cached 0.2s FFmpeg smoke test for a hardware H.264 encoder candidate."""
    if use_cache:
        cached = _ENCODER_PROBE_CACHE.get(preset_name)
        if cached is not None:
            return cached

    spec = VIDEO_ENCODER_PRESETS[preset_name]
    codec = str(spec["codec"])
    cmd_runner = run_cmd_fn or run_cmd
    try:
        proc = cmd_runner(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=30:d=0.2",
                *spec["args"],
                "-f",
                "null",
                "-",
            ],
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            result = (True, None)
        else:
            err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
            meaningful = [
                ln
                for ln in err_lines
                if not any(
                    noise in ln
                    for noise in ("Nothing was written", "Terminating thread", "Conversion failed")
                )
            ]
            chosen = (meaningful or err_lines)[:2]
            summary = " | ".join(chosen) if chosen else f"exit code {proc.returncode}"
            result = (False, f"{codec} unavailable: {summary[:220]}")
    except Exception as exc:
        result = (False, f"{codec} probe error: {str(exc)[:220]}")

    if use_cache:
        _ENCODER_PROBE_CACHE[preset_name] = result
    return result


_DEFAULT_PROBE_HW_ENCODER = _probe_hw_encoder


def resolve_video_encoder(
    requested: str = "auto",
    *,
    probe_fn: Callable[[str], tuple[bool, str | None]] | None = None,
) -> dict[str, Any]:
    """Resolve and cache H.264 video encoder flags (`auto | nvenc | qsv | mf | x264 | x264-medium`).

    Returns dict `{name, codec, args, requested, fallback_reason}`.
    In `auto` mode, probes `h264_nvenc` first and falls back silently to `x264` (`libx264 veryfast crf 19`).
    """
    req = (requested or "auto").strip().lower()
    if req != "auto" and req not in VIDEO_ENCODER_PRESETS:
        raise ValueError(
            f"Unsupported video_encoder '{requested}'; expected one of: auto, nvenc, qsv, mf, x264, x264-medium"
        )

    active_probe = probe_fn if probe_fn is not None else _probe_hw_encoder
    use_cache = active_probe is _DEFAULT_PROBE_HW_ENCODER

    with _ENCODER_LOCK:
        if use_cache:
            cached = _ENCODER_RESOLVE_CACHE.get(req)
            if cached is not None:
                return {**cached, "args": list(cached["args"])}

        fallback_reason: str | None = None
        if req == "auto":
            ok, reason = active_probe("nvenc")
            if ok:
                selected = "nvenc"
            else:
                selected = "x264"
                fallback_reason = reason
        elif VIDEO_ENCODER_PRESETS[req]["hardware"]:
            ok, reason = active_probe(req)
            if ok:
                selected = req
            else:
                selected = "x264"
                fallback_reason = reason
        else:
            selected = req

        spec = VIDEO_ENCODER_PRESETS[selected]
        resolved: dict[str, Any] = {
            "name": selected,
            "codec": spec["codec"],
            "args": list(spec["args"]),
            "requested": req,
            "fallback_reason": fallback_reason,
        }
        if use_cache:
            _ENCODER_RESOLVE_CACHE[req] = resolved
        return {**resolved, "args": list(resolved["args"])}


def render_chunk_outputs(
    *,
    source_video: Path,
    mix_wav: Path,
    ass_path: Path | None,
    chunk_dir: Path,
    sub_filename: str = "output_dub_sub.mp4",
    skip_clean: bool = False,
    video_encoder: str = "auto",
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
    max_height: int | None = None,
    run_cmd_fn: Callable[..., Any] | None = None,
    resolve_encoder_fn: Callable[[str], dict[str, Any]] | None = None,
) -> tuple[Path, Path]:
    """Produce optional clean dubbed archive and single-stage ASS hardsub final MP4."""
    if ass_path is None and skip_clean:
        raise ValueError("A clean-only render cannot skip the clean output")
    ensure_dir(chunk_dir)
    cmd_runner = run_cmd_fn or run_cmd
    encoder_resolver = resolve_encoder_fn or resolve_video_encoder

    clean_mp4 = chunk_dir / "output_dub_clean.mp4"
    sub_mp4 = chunk_dir / sub_filename
    direct_slice = source_start_ms is not None and source_duration_ms is not None
    seek_args: list[str] = (
        [
            "-ss",
            f"{max(0, int(source_start_ms)) / 1000.0:.3f}",
            "-t",
            f"{max(1, int(source_duration_ms)) / 1000.0:.3f}",
        ]
        if direct_slice
        else []
    )
    scale_filter = (
        f"scale='if(gt(ih,{int(max_height)}),-2,iw)':'if(gt(ih,{int(max_height)}),{int(max_height)},ih)'"
        if (direct_slice and max_height is not None and int(max_height) > 0)
        else ""
    )

    def _run_encoded_video_cmd(out_mp4: Path, vf_chain: str) -> None:
        enc = encoder_resolver(video_encoder)

        def _cmd(encoder_spec: dict[str, Any]) -> list[str]:
            return [
                "ffmpeg",
                "-y",
                "-hide_banner",
                *seek_args,
                "-i",
                str(source_video),
                "-i",
                str(mix_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                vf_chain,
                *encoder_spec["args"],
                "-video_track_timescale",
                "90000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]

        try:
            cmd_runner(_cmd(enc), timeout=900)
        except RuntimeError:
            if enc["name"] != "x264" and (video_encoder or "auto").strip().lower() == "auto":
                cmd_runner(_cmd(encoder_resolver("x264")), timeout=900)
            else:
                raise

    # 1. Clean dubbed video (zero re-encoding when pre-sliced; single-stage encode on direct source)
    if not skip_clean:
        if direct_slice:
            clean_vf = ",".join(p for p in (scale_filter, "setpts=PTS-STARTPTS") if p)
            _run_encoded_video_cmd(clean_mp4, clean_vf)
        else:
            cmd_runner(
                [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-i",
                    str(source_video),
                    "-i",
                    str(mix_wav),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(clean_mp4),
                ]
            )

    if ass_path is None:
        return clean_mp4, clean_mp4

    # 2. Single-pass hardsubbed MP4 with uniform 90kHz timescale for zero-drift stitch
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    vf_parts = [
        p
        for p in (
            scale_filter,
            f"ass='{escaped_ass}'",
            "setpts=PTS-STARTPTS" if direct_slice else "",
        )
        if p
    ]
    _run_encoded_video_cmd(sub_mp4, ",".join(vf_parts))
    return clean_mp4, sub_mp4
