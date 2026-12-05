"""Background audio ducking filtergraph construction and broadcast loudnorm mixing."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..config import AudioMixConfig
from ..utils import ensure_dir, ffmpeg_seek_window_args, run_cmd


def build_audio_mix_filtergraph(
    effective_mode: str,
    audio_config: AudioMixConfig,
    *,
    trim_duration_s: float | None = None,
) -> str:
    """Build an FFmpeg audio filter graph without filesystem or process effects.

    Dub-only graphs are used with -af and a single dub input. Mixed graphs use
    input 0 for original audio or the instrumental stem and input 1 for the dub.
    """
    cfg = audio_config
    dub_gain = f"volume={cfg.dub_weight}," if cfg.dub_weight != 1.0 else ""
    loudnorm = f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"
    if effective_mode == "none" or (effective_mode == "duck-original" and cfg.orig_weight <= 0):
        return dub_gain + loudnorm
    if effective_mode not in ("duck-original", "separate-cpu"):
        raise ValueError(f"Unsupported bgm_mode: {effective_mode}")
    original = effective_mode == "duck-original"
    label = "orig" if original else "bgm"
    weight = cfg.orig_weight if original else cfg.bgm_weight
    trim_chain = (
        f"atrim=0:{trim_duration_s:.6f},asetpts=PTS-STARTPTS,"
        if (original and trim_duration_s is not None and trim_duration_s > 0)
        else ""
    )
    vocal_eq = (
        f"equalizer=f=1800:t=q:w=1.2:g={cfg.orig_vocal_cut_db},"
        if original and cfg.orig_vocal_cut_db < 0
        else ""
    )
    return (
        f"[0:a]aresample=48000,{trim_chain}aformat=channel_layouts=stereo,{vocal_eq}volume={weight}[{label}];"
        f"[1:a]{dub_gain}asplit=2[dub_main][dub_det];"
        f"[{label}][dub_det]sidechaincompress=threshold={cfg.duck_threshold}:"
        f"ratio={cfg.duck_ratio}:attack={cfg.duck_attack_ms}:release={cfg.duck_release_ms}:"
        f"knee={cfg.duck_knee}[bg_ducked];"
        f"[bg_ducked][dub_main]amix=inputs=2:duration=first:normalize=0,{loudnorm}[out]"
    )


def mix_audio(
    *,
    source_video: Path,
    dub_master_wav: Path,
    out_wav: Path,
    bgm_mode: str = "none",
    stem_wav: Path | None = None,
    bgm_profile: dict[str, Any] | None = None,
    audio_config: AudioMixConfig | None = None,
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
    run_cmd_fn: Callable[..., Any] | None = None,
) -> Path:
    """Mix dubbed voice track with optional BGM/original ducking and broadcast loudnorm."""
    ensure_dir(out_wav.parent)
    cfg = audio_config or AudioMixConfig()
    cmd_runner = run_cmd_fn or run_cmd

    effective_mode = bgm_mode
    if effective_mode == "auto":
        effective_mode = str((bgm_profile or {}).get("recommended_mode") or "none")

    direct_seek = (
        effective_mode == "duck-original"
        and source_start_ms is not None
        and source_duration_ms is not None
    )
    trim_dur_s = (max(1, int(source_duration_ms)) / 1000.0) if direct_seek else None
    filtergraph = build_audio_mix_filtergraph(effective_mode, cfg, trim_duration_s=trim_dur_s)
    if effective_mode == "none" or (effective_mode == "duck-original" and cfg.orig_weight <= 0):
        cmd_runner(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-i",
                str(dub_master_wav),
                "-af",
                filtergraph,
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        return out_wav

    if effective_mode == "separate-cpu":
        if not stem_wav or not stem_wav.exists():
            raise RuntimeError(
                "bgm_mode='separate-cpu' requires a pre-separated instrumental stem (bgm_stem.wav) "
                "produced by an isolated CPU MDX separator; refusing to silently fake separation."
            )
    input0_args = (
        [
            *ffmpeg_seek_window_args(source_start_ms, source_duration_ms),
            "-vn",
            "-i",
            str(source_video),
        ]
        if direct_seek
        else ["-i", str(stem_wav if effective_mode == "separate-cpu" else source_video)]
    )
    cmd_runner(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            *input0_args,
            "-i",
            str(dub_master_wav),
            "-filter_complex",
            filtergraph,
            "-map",
            "[out]",
            "-ac",
            "2",
            "-ar",
            "48000",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav
