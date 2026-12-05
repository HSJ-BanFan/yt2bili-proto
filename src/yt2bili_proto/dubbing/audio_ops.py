"""48 kHz PCM WAV I/O, sample-exact dead-air trimming, and pitch-preserving tempo operations."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from ..utils import ensure_dir, run_cmd, wav_duration_ms

SAMPLE_RATE = 48000


def _read_mono_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == SAMPLE_RATE
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _write_mono_s16(path: Path, mono_f32: np.ndarray) -> None:
    ensure_dir(path.parent)
    clipped = np.clip(mono_f32, -0.98, 0.98)
    s16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(s16.tobytes())


def _write_stereo_s16(path: Path, mono_f32: np.ndarray) -> None:
    ensure_dir(path.parent)
    clipped = np.clip(mono_f32, -0.98, 0.98)
    s16 = (clipped * 32767.0).astype(np.int16)
    stereo = np.column_stack((s16, s16)).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())


def _trim_dead_air_numpy(
    samples: np.ndarray,
    *,
    threshold: float = 0.004,
    lead_pad_ms: int = 15,
    trail_pad_ms: int = 25,
) -> tuple[np.ndarray, int]:
    """Sample-exact leading/trailing dead-air trim preserving internal pauses; returns (trimmed, leading_trim_ms)."""
    if len(samples) == 0:
        return samples, 0

    lead_pad = int(round(lead_pad_ms * SAMPLE_RATE / 1000.0))
    trail_pad = int(round(trail_pad_ms * SAMPLE_RATE / 1000.0))

    active = np.flatnonzero(np.abs(samples) >= threshold)
    if len(active) == 0:
        return samples, 0

    first_active = int(active[0])
    last_active = int(active[-1]) + 1
    trim_start = max(0, first_active - lead_pad)
    trim_end = min(len(samples), last_active + trail_pad)
    trimmed = samples[trim_start:trim_end]

    extra_trail = (last_active + trail_pad) - len(samples)
    if extra_trail > 0:
        trimmed = np.concatenate([trimmed, np.zeros(extra_trail, dtype=np.float32)])

    leading_trim_ms = int(round(trim_start * 1000.0 / SAMPLE_RATE))
    return trimmed, leading_trim_ms


def apply_rubberband_tempo(in_wav: Path, out_wav: Path, tempo: float) -> tuple[Path, int]:
    """Apply pitch-preserving FFmpeg rubberband speed adjustment (tempo > 1.0 speeds up, < 1.0 slows down)."""
    ensure_dir(out_wav.parent)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-i",
            str(in_wav),
            "-af",
            f"rubberband=tempo={tempo:.4f}:pitch=1.0:transients=crisp:formant=preserved",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav, wav_duration_ms(out_wav)


def _scale_word_boundaries(
    boundaries: list[dict[str, Any]],
    tempo: float,
    final_duration_ms: int,
) -> list[dict[str, Any]]:
    if not boundaries:
        return []
    scale = 1.0 / tempo if tempo > 0 else 1.0
    out: list[dict[str, Any]] = []
    for wb in boundaries:
        s_ms = max(0, min(final_duration_ms, int(round(int(wb["start_ms"]) * scale))))
        e_ms = max(s_ms, min(final_duration_ms, int(round(int(wb["end_ms"]) * scale))))
        out.append(
            {
                "text": wb["text"],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_ms": max(0, e_ms - s_ms),
            }
        )
    return out


__all__ = [
    "SAMPLE_RATE",
    "_read_mono_f32",
    "_write_mono_s16",
    "_write_stereo_s16",
    "_trim_dead_air_numpy",
    "apply_rubberband_tempo",
    "_scale_word_boundaries",
]
