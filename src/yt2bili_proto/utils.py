"""Shared utilities: subprocess runner, ffprobe, hashing, timestamps, syllable estimation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import wave
from pathlib import Path
from typing import Any


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def sha256_obj(obj: Any) -> str:
    blob = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(blob)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def run_cmd(
    argv: list[str],
    *,
    cwd: Path | None = None,
    timeout: int = 600,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("PYTHONIOENCODING", "utf-8")
    proc = subprocess.run(
        argv,
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}): {' '.join(argv)}\n"
            f"STDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def ffprobe_media(path: Path) -> dict[str, Any]:
    proc = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_format",
            "-show_streams",
            "-show_data_hash",
            "sha256",
            "-of",
            "json",
            str(path),
        ]
    )
    info = json.loads(proc.stdout)
    fmt = info.get("format") or {}
    streams = info.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    def _dur_ms(obj: dict[str, Any] | None) -> int | None:
        if not obj:
            return None
        val = obj.get("duration")
        if val is None or val == "N/A":
            return None
        return int(round(float(val) * 1000))

    dur_ms = _dur_ms(fmt) or _dur_ms(v_stream) or _dur_ms(a_stream) or 0
    v_dur_ms = _dur_ms(v_stream)
    a_dur_ms = _dur_ms(a_stream)

    fps = 30.0
    if v_stream:
        r_rate = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "30/1"
        if "/" in r_rate:
            n, d = r_rate.split("/", 1)
            if float(d) > 0:
                fps = float(n) / float(d)
        else:
            fps = float(r_rate)

    timing = {}
    if v_stream:
        timing["video_frame_rate"] = v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate")
        timing["video_codec_signature"] = sha256_obj({key: v_stream.get(key) for key in (
            "codec_name", "codec_tag_string", "width", "height", "pix_fmt", "time_base", "extradata_hash")})
    for name, stream in (("video", v_stream), ("audio", a_stream)):
        if stream:
            for field in ("time_base", "start_pts", "duration_ts", "start_time"):
                if field in stream:
                    timing[name + "_" + field] = stream[field]
    return {
        **timing,
        "path": str(path),
        "duration_ms": dur_ms,
        "video_duration_ms": v_dur_ms,
        "audio_duration_ms": a_dur_ms,
        "width": int(v_stream.get("width", 1920)) if v_stream else 0,
        "height": int(v_stream.get("height", 1080)) if v_stream else 0,
        "fps": round(fps, 3),
        "has_video": v_stream is not None,
        "has_audio": a_stream is not None,
    }


def wav_duration_ms(path: Path) -> int:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return int(round(frames * 1000.0 / rate)) if rate > 0 else 0


def ms_to_hms(ms: int) -> str:
    ms = max(0, int(ms))
    s, rem = divmod(ms, 1000)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}.{rem:03d}"


def ms_to_srt_time(ms: int) -> str:
    return ms_to_hms(ms).replace(".", ",")


def ms_to_ass_time(ms: int) -> str:
    ms = max(0, int(ms))
    cs = int(round(ms / 10.0))
    s, cs = divmod(cs, 100)
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def parse_timestamp_to_ms(text: str) -> int:
    """Parse 'MM:SS', 'HH:MM:SS', or seconds string into integer ms."""
    s = text.strip()
    if ":" not in s:
        return int(round(float(s) * 1000))
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 2:
        return int(round((parts[0] * 60 + parts[1]) * 1000))
    if len(parts) == 3:
        return int(round((parts[0] * 3600 + parts[1] * 60 + parts[2]) * 1000))
    raise ValueError(f"Unsupported timestamp format: {text}")


_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)*")


def count_spoken_syllables(text: str) -> int:
    """Approximate spoken syllable count for mixed Chinese + English + numbers."""
    cjk = len(_CJK_RE.findall(text))
    extra = 0
    for tok in _WORD_RE.findall(text):
        if tok.isdigit():
            # e.g. 21000 -> ~3-4 Chinese syllables ("两万一千")
            extra += max(1, min(len(tok), 4))
        elif tok.isupper() and len(tok) <= 4:
            # Acronym like PR, ADR, API -> 1 syllable per letter
            extra += len(tok)
        else:
            # Rough English syllable count
            vowels = re.findall(r"[aeiouyAEIOUY]+", tok)
            extra += max(1, len(vowels))
    return max(1, cjk + extra)


def extract_numbers_and_codes(text: str) -> list[str]:
    """Extract numeric literals so semantic checks can catch dropped numbers."""
    nums = re.findall(r"\d+(?:[.,]\d+)*", text)
    return [n.replace(",", "") for n in nums]


def escape_ffmpeg_filter_path(path: Path) -> str:
    """Escape Windows path for FFmpeg libass filter syntax: ass='...'."""
    s = str(path.resolve()).replace("\\", "/")
    s = s.replace(":", "\\:")
    s = s.replace("'", "\\'")
    return s


def ffmpeg_seek_window_args(start_ms: int | None, duration_ms: int | None) -> list[str]:
    """Build pre-input FFmpeg seek and duration flags for a Chunk window."""
    if start_ms is None or duration_ms is None:
        return []
    return [
        "-ss",
        f"{max(0, int(start_ms)) / 1000.0:.3f}",
        "-t",
        f"{max(1, int(duration_ms)) / 1000.0:.3f}",
    ]
