"""Media ingestion, lossless batch chunk planning, scene/silence/BGM detection, and stitching."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import subprocess
import time
import wave
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .publish import export_publish_package, read_publish_artifact
from .utils import (
    ensure_dir,
    ffmpeg_seek_window_args,
    ffprobe_media,
    ms_to_hms,
    read_json,
    run_cmd,
    write_json,
)

BOUNDARY_POLICY_VERSION = 1
PCM_STITCH_POLICY = "video-clock-pcm-v1"
MAX_FINAL_SILENT_TAIL_MS = 250

_BGM_WINDOW_MS = 50
_BGM_FLOOR_DB = -44.0
_BGM_MIN_WINDOWS = 5
_BGM_STEADY_RATIO = 0.6

_IGNORED_AUDIO_SUFFIXES = {".part", ".ytdl", ".tmp", ".json", ".txt"}
_PREFERRED_AUDIO_SUFFIXES = (".m4a", ".webm", ".opus", ".mp3", ".aac", ".ogg", ".wav", ".mp4", ".mkv")


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def fetch_source_metadata(source: str) -> dict[str, Any]:
    """Probe either a YouTube/web URL (via yt-dlp) or a local media file."""
    if is_url(source):
        proc = run_cmd(
            ["yt-dlp", "--skip-download", "--dump-single-json", "--no-warnings", source],
            timeout=120,
        )
        raw = json.loads(proc.stdout)
        chapters = []
        for idx, ch in enumerate(raw.get("chapters") or []):
            start_ms = int(round(float(ch["start_time"]) * 1000))
            end_ms = int(round(float(ch["end_time"]) * 1000))
            if end_ms > start_ms:
                chapters.append(
                    {
                        "index": idx,
                        "title": (ch.get("title") or f"Chapter {idx + 1}").strip(),
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                    }
                )
        duration_ms = int(round(float(raw.get("duration") or 0) * 1000))
        if duration_ms == 0 and chapters:
            duration_ms = chapters[-1]["end_ms"]
        return {
            "source_type": "url",
            "source": source,
            "video_id": raw.get("id") or "video",
            "title": (raw.get("title") or "Untitled").strip(),
            "uploader": (raw.get("uploader") or raw.get("channel") or "").strip(),
            "upload_date": raw.get("upload_date") or "",
            "language": raw.get("language") or "en",
            "duration_ms": duration_ms,
            "description": (raw.get("description") or "")[:4000],
            "chapters": chapters,
            "has_manual_subtitles": bool(raw.get("subtitles")),
            "manual_subtitle_langs": list((raw.get("subtitles") or {}).keys()),
        }

    p = Path(source).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Local source media not found: {p}")
    info = ffprobe_media(p)
    return {
        "source_type": "local",
        "source": str(p),
        "video_id": p.stem,
        "title": p.stem,
        "uploader": "",
        "upload_date": "",
        "language": "en",
        "duration_ms": info["duration_ms"],
        "description": "",
        "chapters": [],
        "has_manual_subtitles": False,
        "manual_subtitle_langs": [],
    }


def _find_existing_full_audio(job_dir: Path, *, min_bytes: int = 10_000) -> Path | None:
    """Return an existing downloaded full_audio.* file in job_dir if valid and above min_bytes."""
    candidates: list[Path] = []
    for p in sorted(job_dir.glob("full_audio.*")):
        if not p.is_file():
            continue
        suffix_l = p.suffix.lower()
        if suffix_l in _IGNORED_AUDIO_SUFFIXES or p.name.lower().endswith(".part"):
            continue
        if p.stat().st_size > min_bytes:
            candidates.append(p)
    if not candidates:
        return None
    for ext in _PREFERRED_AUDIO_SUFFIXES:
        for c in candidates:
            if c.suffix.lower() == ext:
                return c
    return candidates[0]


def download_full_audio(meta: dict[str, Any], job_dir: Path) -> Path:
    """Return local source path or download a lightweight audio-only stream for full-video silence planning."""
    if meta.get("source_type") == "local":
        return Path(meta["source"])

    ensure_dir(job_dir)
    existing = _find_existing_full_audio(job_dir, min_bytes=10_000)
    if existing is not None:
        return existing

    out_tmpl = str(job_dir / "full_audio.%(ext)s")
    run_cmd(
        [
            "yt-dlp",
            "--no-warnings",
            "-f",
            "bestaudio[ext=m4a]/bestaudio/best",
            "-o",
            out_tmpl,
            meta["source"],
        ],
        timeout=600,
    )
    downloaded = _find_existing_full_audio(job_dir, min_bytes=10_000) or _find_existing_full_audio(
        job_dir, min_bytes=0
    )
    if downloaded is None:
        raise RuntimeError(f"yt-dlp did not create expected full_audio.* in {job_dir}")
    return downloaded


def download_full_source(
    meta: dict[str, Any],
    job_dir: Path,
    *,
    max_height: int = 1080,
) -> Path:
    """Return local source path or download & cache full_source.mp4 once via yt-dlp."""
    if meta.get("source_type") == "local":
        return Path(meta["source"])

    ensure_dir(job_dir)
    out_video = job_dir / "full_source.mp4"
    if out_video.exists() and out_video.stat().st_size > 100_000:
        return out_video

    fmt = (
        f"bestvideo[height<={max_height}][vcodec^=avc1][ext=mp4]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}][vcodec^=avc1]+bestaudio[ext=m4a]/"
        f"bestvideo[height<={max_height}]+bestaudio/"
        f"best[height<={max_height}]/best"
    )
    run_cmd(
        [
            "yt-dlp",
            "--no-warnings",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_video),
            meta["source"],
        ],
        timeout=3600,
    )
    if not out_video.exists() or out_video.stat().st_size == 0:
        raise RuntimeError(f"yt-dlp did not create expected full source file: {out_video}")
    return out_video


def detect_silences(media_path: Path, noise_db: str = "-32dB", min_dur_s: float = 0.35) -> list[dict[str, int]]:
    """Detect silent spans via FFmpeg silencedetect for natural chunk split points."""
    proc = run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            str(media_path),
            "-vn",
            "-map",
            "0:a:0",
            "-af",
            f"silencedetect=noise={noise_db}:d={min_dur_s}",
            "-f",
            "null",
            "-",
        ],
        check=False,
        timeout=300,
    )
    silences: list[dict[str, int]] = []
    cur_start: int | None = None
    for line in proc.stderr.splitlines():
        m_start = re.search(r"silence_start:\s*([0-9.]+)", line)
        if m_start:
            cur_start = int(round(float(m_start.group(1)) * 1000))
            continue
        m_end = re.search(r"silence_end:\s*([0-9.]+)", line)
        if m_end and cur_start is not None:
            end_ms = int(round(float(m_end.group(1)) * 1000))
            silences.append({"start_ms": cur_start, "end_ms": end_ms, "mid_ms": (cur_start + end_ms) // 2})
            cur_start = None
    return silences


def detect_scenes(
    video_path: Path,
    threshold: float = 0.35,
    *,
    start_ms: int | None = None,
    duration_ms: int | None = None,
) -> list[int]:
    """Detect visual scene cuts (in integer ms) so cues and pauses respect picture edits."""
    seek_args = ffmpeg_seek_window_args(start_ms, duration_ms)
    vf_prefix = "setpts=PTS-STARTPTS," if seek_args else ""
    proc = run_cmd(
        [
            "ffmpeg",
            "-hide_banner",
            *seek_args,
            "-i",
            str(video_path),
            "-an",
            "-vf",
            f"{vf_prefix}select='gt(scene,{threshold})',showinfo",
            "-vsync",
            "vfr",
            "-f",
            "null",
            "-",
        ],
        check=False,
        timeout=300,
    )
    cuts: list[int] = []
    for line in proc.stderr.splitlines():
        m = re.search(r"pts_time:([0-9.]+)", line)
        if m:
            ms = int(round(float(m.group(1)) * 1000))
            if not cuts or ms - cuts[-1] >= 400:
                cuts.append(ms)
    return cuts


def plan_chunks(
    meta: dict[str, Any],
    *,
    target_chunk_sec: int = 180,
    max_chunk_sec: int = 300,
    silences: list[dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Build a 100% lossless gapless full-video batch chunk plan with silence snapping.

    - If chapters exist: preserve chapter structure (optionally snapping chapter boundaries
      to a silence midpoint within ±2.5s when safe) and sub-split overly long chapters at
      silence midpoints within ±25s of ideal split points (keeping each chunk >= 20s).
    - If no chapters exist: split along silence midpoints within ±25s of ideal split points
      (keeping each chunk >= 20s), falling back to even splits when silence info is unavailable.
    """
    duration_ms = int(meta["duration_ms"])
    if duration_ms <= 0:
        raise ValueError("Source duration_ms must be > 0")

    target_ms = max(1, int(target_chunk_sec)) * 1000
    max_ms = max(int(max_chunk_sec), int(target_chunk_sec), 1) * 1000
    chapters = meta.get("chapters") or []
    min_chunk_ms = 20_000
    subsplit_snap_ms = 25_000
    chapter_snap_ms = 2_500

    silence_mids: list[int] = sorted(
        {
            int(s["mid_ms"]) if "mid_ms" in s else (int(s["start_ms"]) + int(s["end_ms"])) // 2
            for s in (silences or [])
            if isinstance(s, dict) and ("mid_ms" in s or ("start_ms" in s and "end_ms" in s))
        }
    )

    def _pick_split(
        win_start: int,
        win_end: int,
        ideal: int,
        *,
        remaining_after: int = 1,
        max_shift_ms: int = subsplit_snap_ms,
    ) -> tuple[int, bool]:
        if not silence_mids:
            return ideal, False
        lo = win_start + min_chunk_ms
        hi = win_end - max(1, remaining_after) * min_chunk_ms
        if lo > hi:
            return ideal, False
        candidates = [
            m
            for m in silence_mids
            if lo <= m <= hi and abs(m - ideal) <= max_shift_ms
        ]
        if candidates:
            best = min(candidates, key=lambda x: (abs(x - ideal), x))
            return best, True
        return ideal, False

    raw_spans: list[list[Any]] = []

    if chapters:
        # Ensure gapless coverage from 0 to duration_ms
        ordered = sorted(chapters, key=lambda c: int(c["start_ms"]))
        cursor = 0
        for ch in ordered:
            s = min(duration_ms, max(cursor, int(ch["start_ms"])))
            e = min(duration_ms, int(ch["end_ms"]))
            if s > cursor:
                raw_spans.append([cursor, s, "Pre-chapter", "chapter-gap"])
                cursor = s
            if e > s:
                raw_spans.append([s, e, (ch.get("title") or "Chapter").strip(), "chapter"])
                cursor = e
        if cursor < duration_ms:
            raw_spans.append([cursor, duration_ms, "Outro", "chapter-tail"])
    else:
        raw_spans.append([0, duration_ms, meta.get("title") or "Full Video", "auto"])

    # Remember original span lengths before ±2.5s chapter snapping so a tiny snap
    # does not unexpectedly force a chapter that was <= max_ms into a 2-part subsplit.
    orig_span_lens = [e - s for s, e, _, _ in raw_spans]

    # Track whether each internal boundary between raw_spans[j] and raw_spans[j+1] snapped to silence
    boundary_snapped: list[bool] = [False] * max(0, len(raw_spans) - 1)
    if silence_mids and len(raw_spans) > 1:
        for j in range(len(raw_spans) - 1):
            left_s, boundary, _, _ = raw_spans[j]
            _, right_e, _, _ = raw_spans[j + 1]
            left_len = boundary - left_s
            right_len = right_e - boundary
            min_left = min_chunk_ms if left_len >= min_chunk_ms else max(1_000, left_len // 2)
            min_right = min_chunk_ms if right_len >= min_chunk_ms else max(1_000, right_len // 2)
            lo = left_s + min_left
            hi = right_e - min_right
            if lo > hi:
                continue
            candidates = [
                m
                for m in silence_mids
                if lo <= m <= hi and abs(m - boundary) <= chapter_snap_ms
            ]
            if candidates:
                best = min(candidates, key=lambda x: (abs(x - boundary), x))
                raw_spans[j][1] = best
                raw_spans[j + 1][0] = best
                boundary_snapped[j] = True

    # Subdivide any span exceeding max_ms so every batch stays lightweight
    chunks: list[dict[str, Any]] = []
    for span_idx, (s, e, label, strategy) in enumerate(raw_spans):
        left_snapped = boundary_snapped[span_idx - 1] if span_idx > 0 else False
        right_snapped = boundary_snapped[span_idx] if span_idx < len(raw_spans) - 1 else False
        span_len = e - s
        if span_len <= max_ms or orig_span_lens[span_idx] <= max_ms:
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "chunk_id": f"chunk_{len(chunks):03d}",
                    "title": label,
                    "source_start_ms": s,
                    "source_end_ms": e,
                    "duration_ms": span_len,
                    "strategy": strategy,
                    "snapped_to_silence": bool(left_snapped or right_snapped),
                }
            )
            continue

        parts = max(2, math.ceil(span_len / max_ms), int(round(span_len / target_ms)))
        cur = s
        cur_start_snapped = left_snapped
        for p_idx in range(parts):
            if p_idx == parts - 1:
                nxt = e
                nxt_snapped = right_snapped
            else:
                remaining_parts = parts - p_idx
                ideal = cur + (e - cur) // remaining_parts
                nxt, nxt_snapped = _pick_split(
                    cur,
                    e,
                    ideal,
                    remaining_after=remaining_parts - 1,
                )
            chunks.append(
                {
                    "chunk_index": len(chunks),
                    "chunk_id": f"chunk_{len(chunks):03d}",
                    "title": f"{label} (Part {p_idx + 1}/{parts})",
                    "source_start_ms": cur,
                    "source_end_ms": nxt,
                    "duration_ms": nxt - cur,
                    "strategy": f"{strategy}+subsplit",
                    "snapped_to_silence": bool(cur_start_snapped or nxt_snapped),
                }
            )
            cur = nxt
            cur_start_snapped = nxt_snapped

    return chunks


def _fast_media_content_digest(path: Path, sample_bytes: int = 65_536) -> str:
    """Compute a fast byte-content digest from file size and head/mid/tail blocks."""
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha256()
    h.update(f"size:{size}:".encode("utf-8"))
    if size > 0:
        offsets = sorted({0, max(0, (size - sample_bytes) // 2), max(0, size - sample_bytes)})
        with path.open("rb") as fh:
            for off in offsets:
                fh.seek(off)
                h.update(fh.read(sample_bytes))
    return h.hexdigest()[:16]


def compute_chunk_media_fingerprint(
    meta: dict[str, Any],
    chunk: dict[str, Any],
    *,
    full_source_path: Path | None = None,
    max_height: int = 1080,
) -> dict[str, Any]:
    """Compute a deterministic fingerprint for a chunk's sliced media boundaries and source."""
    src_path: Path | None = None
    if full_source_path and full_source_path.exists():
        src_path = full_source_path
    elif meta.get("source_type") == "local" and meta.get("source"):
        cand = Path(str(meta["source"]))
        if cand.exists():
            src_path = cand

    src_stat: dict[str, Any] = {}
    if src_path is not None:
        st = src_path.stat()
        src_stat = {
            "name": src_path.name,
            "size": int(st.st_size),
            "content_digest": _fast_media_content_digest(src_path),
        }
    else:
        src_stat = {"source": str(meta.get("source") or ""), "video_id": str(meta.get("video_id") or "")}

    payload = {
        "source_start_ms": int(chunk["source_start_ms"]),
        "source_end_ms": int(chunk["source_end_ms"]),
        "duration_ms": int(chunk["source_end_ms"]) - int(chunk["source_start_ms"]),
        "max_height": int(max_height),
        "boundary_policy_version": int(chunk.get("boundary_policy_version", BOUNDARY_POLICY_VERSION)),
        "source_stat": src_stat,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]
    return {**payload, "fingerprint": digest}


def _refine_visual_cut_native_ms(
    video_path: Path,
    *,
    coarse_ms: int,
    radius_ms: int = 180,
    mad_threshold: float = 5.0,
) -> int:
    """Refine a coarse 10fps visual cut to the exact native-framerate new-scene frame 0 timestamp (ceil ms)."""
    w, h = 160, 90
    frame_bytes = w * h
    fine_start_ms = max(0, int(coarse_ms) - max(60, int(radius_ms)))
    fine_end_ms = int(coarse_ms) + max(60, int(radius_ms))
    fine_start_s = fine_start_ms / 1000.0
    fine_end_s = fine_end_ms / 1000.0
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-ss",
        f"{fine_start_s:.3f}",
        "-copyts",
        "-i",
        str(video_path),
        "-to",
        f"{fine_end_s:.3f}",
        "-vf",
        f"showinfo,scale={w}:{h},format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=20)
        if proc.returncode != 0 or not proc.stdout:
            return coarse_ms
        stderr_txt = proc.stderr.decode("utf-8", errors="replace") if isinstance(proc.stderr, bytes) else str(proc.stderr)
        pts_list = [
            float(m.group(1))
            for m in re.finditer(r"n:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([0-9.]+)", stderr_txt)
        ]
        n_raw = len(proc.stdout) // frame_bytes
        nf = min(len(pts_list), n_raw)
        if nf < 2:
            return coarse_ms
        arr = np.frombuffer(proc.stdout[: nf * frame_bytes], dtype=np.uint8).reshape((nf, h, w)).astype(np.float32)
        mads = np.mean(np.abs(np.diff(arr, axis=0)), axis=(1, 2))
        peak_idx = int(np.argmax(mads))
        if float(mads[peak_idx]) < mad_threshold:
            return coarse_ms
        target_pts_s = pts_list[peak_idx + 1]
        if abs(pts_list[0] - fine_start_s) <= 1.0:
            refined_ms = int(math.ceil(target_pts_s * 1000.0))
        else:
            refined_ms = int(math.ceil(fine_start_ms + (target_pts_s - pts_list[0]) * 1000.0))
        return max(fine_start_ms, min(fine_end_ms, refined_ms))
    except Exception:
        return coarse_ms


def _detect_window_visual_cuts_ms(
    video_path: Path,
    *,
    window_start_ms: int,
    window_dur_ms: int,
    fps: float = 10.0,
    mad_threshold: float = 7.5,
) -> list[int]:
    """Two-stage visual hard-cut detector: fast 10fps scan + native-FPS sub-frame PTS refinement."""
    if not video_path.exists() or window_dur_ms <= 200:
        return []
    w, h = 160, 90
    frame_bytes = w * h
    start_s = max(0.0, window_start_ms / 1000.0)
    dur_s = max(0.2, window_dur_ms / 1000.0)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur_s:.3f}",
        "-vf",
        f"fps={fps},scale={w}:{h},format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=30)
        if proc.returncode != 0 or not proc.stdout:
            return []
        raw = proc.stdout
        n_frames = len(raw) // frame_bytes
        if n_frames < 2:
            return []
        arr = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8).reshape((n_frames, h, w)).astype(np.float32)
        mads = np.mean(np.abs(np.diff(arr, axis=0)), axis=(1, 2))
        coarse_cuts: list[int] = []
        step_ms = int(round(1000.0 / fps))
        for i, val in enumerate(mads):
            if float(val) >= mad_threshold:
                t_ms = window_start_ms + (i + 1) * step_ms
                if coarse_cuts and (t_ms - coarse_cuts[-1]) < 250:
                    continue
                coarse_cuts.append(int(t_ms))
        if not coarse_cuts:
            return []

        fine_radius = max(150, int(round(step_ms * 1.8)))
        refined_cuts: list[int] = []
        for c_ms in coarse_cuts:
            exact_ms = _refine_visual_cut_native_ms(
                video_path,
                coarse_ms=c_ms,
                radius_ms=fine_radius,
                mad_threshold=max(4.5, mad_threshold * 0.65),
            )
            if refined_cuts and (exact_ms - refined_cuts[-1]) < 250:
                continue
            refined_cuts.append(int(exact_ms))
        return refined_cuts
    except Exception:
        return []


_SAFE_BOUNDARY_STATUSES = ("safe_sentence_end", "safe_pause", "safe_clause_pause")


def refine_chunk_boundaries_with_asr(
    chunks: list[dict[str, Any]],
    *,
    full_audio_path: Path,
    job_dir: Path,
    full_source_path: Path | None = None,
    language: str | None = None,
    engine: str = "auto",
    model_size: str = "turbo",
    device: str = "auto",
    window_radius_ms: int = 4500,
    max_shift_ms: int = 3800,
    stage2_window_radius_ms: int = 9000,
    stage2_max_shift_ms: int = 8000,
    min_chunk_ms: int = 20_000,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Refine every internal chunk boundary on continuous audio BEFORE physical slicing.

    Moves shared boundary ``chunks[j].source_end_ms == chunks[j+1].source_start_ms`` together
    so full-video coverage remains strictly gapless with zero overlap, while avoiding mid-word
    or mid-phrase splits and aligning with audio energy troughs (and visual hard cuts if available).
    When Stage-1 returns ``needs_review``, automatically widens to Stage-2 (default ±8.0s shift /
    ±9.0s probe) while still strictly respecting ``[lo_ms, hi_ms]`` and ``min_chunk_ms``.
    """
    from .asr import probe_boundary_window, select_best_boundary_cut

    if len(chunks) <= 1 or not full_audio_path.exists():
        for ch in chunks:
            ch.setdefault("boundary_policy_version", BOUNDARY_POLICY_VERSION)
        return chunks, []

    total_dur_ms = int(chunks[-1]["source_end_ms"])
    probe_dir = ensure_dir(job_dir / "_boundary_probes")
    report: list[dict[str, Any]] = []

    for j in range(len(chunks) - 1):
        left_ch = chunks[j]
        right_ch = chunks[j + 1]
        hint_ms = int(left_ch["source_end_ms"])
        left_ch.setdefault("chapter_hint_end_ms", hint_ms)
        right_ch.setdefault("chapter_hint_start_ms", hint_ms)

        left_start = int(left_ch["source_start_ms"])
        right_end = int(right_ch["source_end_ms"])
        left_len = hint_ms - left_start
        right_len = right_end - hint_ms
        eff_min_left = min_chunk_ms if left_len >= min_chunk_ms else max(2_000, left_len // 2)
        eff_min_right = min_chunk_ms if right_len >= min_chunk_ms else max(2_000, right_len // 2)
        lo_ms = left_start + eff_min_left
        hi_ms = right_end - eff_min_right

        if lo_ms >= hi_ms:
            report.append(
                {
                    "boundary_index": j,
                    "left_chunk_id": left_ch["chunk_id"],
                    "right_chunk_id": right_ch["chunk_id"],
                    "chapter_hint_ms": hint_ms,
                    "selected_ms": hint_ms,
                    "delta_ms": 0,
                    "status": "needs_review",
                    "reason": "window_too_tight",
                    "search_stage": 1,
                    "search_radius_ms": 0,
                    "boundary_policy_version": BOUNDARY_POLICY_VERSION,
                }
            )
            continue

        def _probe_stage(radius_ms: int, shift_ms: int) -> tuple[dict[str, Any], dict[str, Any]]:
            win_start = max(0, hint_ms - radius_ms)
            win_end = min(total_dur_ms, hint_ms + radius_ms)
            win_dur = max(500, win_end - win_start)

            probe_key = f"b{j:03d}_{win_start}_{win_end}"
            probe_wav = probe_dir / f"{probe_key}.wav"
            probe_json = probe_dir / f"{probe_key}.json"

            p_data: dict[str, Any] | None = None
            if probe_json.exists():
                try:
                    cached = read_json(probe_json)
                    if (
                        int(cached.get("win_start_ms", -1)) == win_start
                        and int(cached.get("win_end_ms", -1)) == win_end
                        and isinstance(cached.get("words"), list)
                        and isinstance(cached.get("rms_db_10ms"), list)
                    ):
                        p_data = cached
                except Exception:
                    p_data = None

            if p_data is None:
                if not probe_wav.exists() or probe_wav.stat().st_size < 1000:
                    run_cmd(
                        [
                            "ffmpeg",
                            "-y",
                            "-hide_banner",
                            "-ss",
                            f"{win_start / 1000.0:.3f}",
                            "-i",
                            str(full_audio_path),
                            "-t",
                            f"{win_dur / 1000.0:.3f}",
                            "-vn",
                            "-ac",
                            "1",
                            "-ar",
                            "16000",
                            "-c:a",
                            "pcm_s16le",
                            str(probe_wav),
                        ],
                        timeout=120,
                    )
                p_data = probe_boundary_window(
                    probe_wav,
                    engine=engine,
                    language=language,
                    model_size=model_size,
                    device=device,
                )
                p_data["win_start_ms"] = win_start
                p_data["win_end_ms"] = win_end
                write_json(probe_json, p_data)

            visual_cuts_ms: list[int] = []
            if full_source_path and full_source_path.exists():
                visual_cuts_ms = _detect_window_visual_cuts_ms(
                    full_source_path,
                    window_start_ms=win_start,
                    window_dur_ms=win_dur,
                )

            dec = select_best_boundary_cut(
                p_data.get("words") or [],
                rms_db_10ms=p_data.get("rms_db_10ms") or [],
                window_start_ms=win_start,
                hint_ms=hint_ms,
                lo_ms=lo_ms,
                hi_ms=hi_ms,
                max_shift_ms=shift_ms,
                visual_cuts_ms=visual_cuts_ms,
                protected_cuts=set(int(x) for x in (p_data.get("protected_cuts") or [])),
            )
            return p_data, dec

        probe_data, decision = _probe_stage(window_radius_ms, max_shift_ms)
        search_stage = 1
        search_radius_ms = int(max_shift_ms)

        if decision["status"] == "needs_review":
            s2_radius = max(int(window_radius_ms), int(stage2_window_radius_ms))
            s2_shift = max(int(max_shift_ms), int(stage2_max_shift_ms))
            if s2_radius > window_radius_ms or s2_shift > max_shift_ms:
                probe_data_2, decision_2 = _probe_stage(s2_radius, s2_shift)
                if decision_2["status"] in _SAFE_BOUNDARY_STATUSES:
                    probe_data = probe_data_2
                    decision = decision_2
                    search_stage = 2
                    search_radius_ms = s2_shift

        selected_ms = max(lo_ms, min(hi_ms, int(decision["selected_ms"])))
        left_ch["source_end_ms"] = selected_ms
        left_ch["duration_ms"] = selected_ms - int(left_ch["source_start_ms"])
        right_ch["source_start_ms"] = selected_ms
        right_ch["duration_ms"] = int(right_ch["source_end_ms"]) - selected_ms

        is_safe = decision["status"] in _SAFE_BOUNDARY_STATUSES
        left_ch["boundary_end_status"] = decision["status"]
        right_ch["boundary_start_status"] = decision["status"]
        left_ch["snapped_to_silence"] = bool(left_ch.get("snapped_to_silence") or is_safe)
        right_ch["snapped_to_silence"] = bool(right_ch.get("snapped_to_silence") or is_safe)
        left_ch["boundary_policy_version"] = BOUNDARY_POLICY_VERSION
        right_ch["boundary_policy_version"] = BOUNDARY_POLICY_VERSION

        report.append(
            {
                "boundary_index": j,
                "left_chunk_id": left_ch["chunk_id"],
                "right_chunk_id": right_ch["chunk_id"],
                "chapter_hint_ms": hint_ms,
                "selected_ms": selected_ms,
                "delta_ms": int(selected_ms - hint_ms),
                "status": decision["status"],
                "reason": decision["reason"],
                "search_stage": search_stage,
                "search_radius_ms": search_radius_ms,
                "left_words": decision.get("left_words", ""),
                "right_words": decision.get("right_words", ""),
                "gap_ms": decision.get("gap_ms"),
                "gap_min_rms_db": decision.get("gap_min_rms_db"),
                "visual_cut_aligned": bool(decision.get("visual_cut_aligned")),
                "visual_cut_ms": decision.get("visual_cut_ms"),
                "asr_engine": probe_data.get("engine"),
                "boundary_policy_version": BOUNDARY_POLICY_VERSION,
            }
        )

    for ch in chunks:
        ch.setdefault("boundary_policy_version", BOUNDARY_POLICY_VERSION)

    return chunks, report


def prepare_chunk_media(
    meta: dict[str, Any],
    chunk: dict[str, Any],
    chunk_dir: Path,
    *,
    full_source_path: Path | None = None,
    max_height: int = 1080,
) -> Path:
    """Ensure chunk_dir/source.mp4 exists and matches the exact boundary fingerprint."""
    ensure_dir(chunk_dir)
    out_video = chunk_dir / "source.mp4"
    meta_path = chunk_dir / "source_meta.json"
    expected_fp = compute_chunk_media_fingerprint(
        meta,
        chunk,
        full_source_path=full_source_path,
        max_height=max_height,
    )

    if out_video.exists() and out_video.stat().st_size > 10_000 and meta_path.exists():
        try:
            saved_meta = read_json(meta_path)
            if saved_meta.get("fingerprint") == expected_fp["fingerprint"]:
                return out_video
        except Exception:
            pass
        # Stale boundary or source change: discard stale slice cleanly
        out_video.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
    elif out_video.exists() and out_video.stat().st_size > 10_000 and not meta_path.exists():
        # Legacy chunk directory without source_meta.json: verify duration tolerance
        try:
            info = ffprobe_media(out_video)
            old_dur = int(info.get("duration_ms") or 0)
            planned_dur = int(chunk["source_end_ms"]) - int(chunk["source_start_ms"])
            if abs(old_dur - planned_dur) <= 250:
                write_json(meta_path, expected_fp)
                return out_video
        except Exception:
            pass
        out_video.unlink(missing_ok=True)

    start_ms = int(chunk["source_start_ms"])
    dur_ms = int(chunk["source_end_ms"]) - start_ms

    if full_source_path and full_source_path.exists():
        # Frame-accurate clean cut from already-downloaded full source
        vf_args: list[str] = []
        if max_height and int(max_height) > 0:
            mh = int(max_height)
            vf_args = [
                "-vf",
                f"scale='if(gt(ih,{mh}),-2,iw)':'if(gt(ih,{mh}),{mh},ih)',setsar=1",
            ]
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                *ffmpeg_seek_window_args(start_ms, dur_ms),
                "-i",
                str(full_source_path),
                *vf_args,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-video_track_timescale",
                "90000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-avoid_negative_ts",
                "make_zero",
                str(out_video),
            ]
        )
        write_json(meta_path, expected_fp)
        return out_video

    if meta["source_type"] == "local":
        return prepare_chunk_media(
            meta,
            chunk,
            chunk_dir,
            full_source_path=Path(meta["source"]),
            max_height=max_height,
        )

    # Download ONLY this batch section via yt-dlp (fast for long videos!)
    section = f"*{ms_to_hms(chunk['source_start_ms'])}-{ms_to_hms(chunk['source_end_ms'])}"
    fmt = f"bestvideo[height<={max_height}][vcodec^=avc1]+bestaudio[ext=m4a]/bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]/best"
    run_cmd(
        [
            "yt-dlp",
            "--no-warnings",
            "-f",
            fmt,
            "--merge-output-format",
            "mp4",
            "--download-sections",
            section,
            "--force-keyframes-at-cuts",
            "-o",
            str(out_video),
            meta["source"],
        ],
        timeout=600,
    )
    if not out_video.exists():
        raise RuntimeError(f"yt-dlp did not create expected chunk file: {out_video}")
    write_json(meta_path, expected_fp)
    return out_video


def extract_audio_16k(video_path: Path, wav_out: Path) -> Path:
    if wav_out.exists() and wav_out.stat().st_size > 1000:
        return wav_out
    ensure_dir(wav_out.parent)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-i",
            str(video_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ]
    )
    return wav_out


def extract_chunk_audio_from_full(full_audio: Path, chunk: dict[str, Any], wav_out: Path) -> Path:
    """Fast-slice chunk[source_start_ms..source_end_ms] from full_audio into 16kHz mono PCM WAV."""
    if wav_out.exists() and wav_out.stat().st_size > 1000:
        return wav_out
    start_ms = int(chunk["source_start_ms"])
    end_ms = int(chunk["source_end_ms"])
    dur_ms = end_ms - start_ms
    if start_ms < 0 or dur_ms <= 0:
        raise ValueError(f"Invalid chunk audio range: {start_ms}..{end_ms}")
    ensure_dir(wav_out.parent)
    dur_s = dur_ms / 1000.0
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            *ffmpeg_seek_window_args(start_ms, dur_ms),
            "-i",
            str(full_audio),
            "-vn",
            "-map",
            "0:a:0",
            "-af",
            f"atrim=0:{dur_s:.6f},asetpts=PTS-STARTPTS",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_out),
        ]
    )
    return wav_out


def _rms_dbfs(arr: np.ndarray) -> float:
    if arr.size == 0:
        return -96.0
    rms = float(np.sqrt(np.mean(arr.astype(np.float64) ** 2)))
    return max(-96.0, 20.0 * math.log10(max(rms, 1e-10)))


def _window_rms_db(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    window = max(1, round(sample_rate * _BGM_WINDOW_MS / 1000))
    usable = samples.size // window * window
    if not usable:
        return np.array([], dtype=np.float64)
    frames = samples[:usable].reshape(-1, window).astype(np.float64)
    power = np.mean(frames ** 2, axis=1)
    return np.maximum(-96.0, 10.0 * np.log10(np.maximum(power, 1e-20)))


def _background_metrics(frame_db: np.ndarray) -> dict[str, Any]:
    median = float(np.median(frame_db)) if frame_db.size else -96.0
    p90 = float(np.percentile(frame_db, 90)) if frame_db.size else -96.0
    steady_ratio = float(np.mean(frame_db > _BGM_FLOOR_DB)) if frame_db.size else 0.0
    return {
        "bg_median_db": round(median, 2),
        "bg_p90_db": round(p90, 2),
        "bg_steady_ratio": round(steady_ratio, 4),
        "has_significant_bgm": bool(
            frame_db.size >= _BGM_MIN_WINDOWS
            and median > _BGM_FLOOR_DB
            and steady_ratio >= _BGM_STEADY_RATIO
        ),
    }


def detect_bgm_profile(wav_16k: Path, speech_spans_ms: list[tuple[int, int]]) -> dict[str, Any]:
    """Detect a sustained non-speech bed, rejecting isolated clicks and vocal bursts.

    Excludes a 150ms margin on both sides of every speech span so trailing breaths and room
    reverb do not inflate the measured background floor. Only contiguous 50ms background
    windows contribute to the median and duty cycle; gaps are never joined across speech.
    Five windows (250ms) suffice for a steady bed, avoiding the old 1500ms duration cliff.
    Aggregate RMS and the speech ratio remain diagnostics for older report consumers.
    """
    with wave.open(str(wav_16k), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_pcm = wf.readframes(n_frames)

    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit PCM WAV for BGM detection, got {sampwidth * 8}-bit")

    if n_frames == 0 or sample_rate <= 0:
        return {
            "speech_rms_db": -96.0,
            "bg_rms_db": -96.0,
            "bg_to_speech_db": 0.0,
            "non_speech_ms": 0,
            "has_significant_bgm": False,
            "recommended_mode": "none",
            "reason": "empty audio",
            **_background_metrics(np.array([], dtype=np.float64)),
        }

    samples = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    n_samples = samples.size
    margin_samples = int(round(0.150 * sample_rate))
    speech_mask = np.zeros(n_samples, dtype=bool)
    excluded_from_bg = np.zeros(n_samples, dtype=bool)

    for span in speech_spans_ms:
        s_ms, e_ms = int(span[0]), int(span[1])
        s_idx = max(0, min(n_samples, int(round(s_ms * sample_rate / 1000.0))))
        e_idx = max(0, min(n_samples, int(round(e_ms * sample_rate / 1000.0))))
        if e_idx <= s_idx:
            continue
        speech_mask[s_idx:e_idx] = True
        bg_lo = max(0, s_idx - margin_samples)
        bg_hi = min(n_samples, e_idx + margin_samples)
        excluded_from_bg[bg_lo:bg_hi] = True

    bg_mask = ~excluded_from_bg
    non_speech_samples = int(np.count_nonzero(bg_mask))
    non_speech_ms = int(round(non_speech_samples * 1000.0 / sample_rate))

    speech_rms_db = round(_rms_dbfs(samples[speech_mask]), 2)
    bg_rms_db = round(_rms_dbfs(samples[bg_mask]), 2)
    bg_to_speech_db = round(bg_rms_db - speech_rms_db, 2)

    edges = np.flatnonzero(np.diff(np.r_[False, bg_mask, False]))
    windows = [_window_rms_db(samples[lo:hi], sample_rate) for lo, hi in edges.reshape(-1, 2)]
    frame_db = np.concatenate(windows) if windows else np.array([], dtype=np.float64)
    metrics = _background_metrics(frame_db)
    if not frame_db.size and non_speech_samples:
        # Preserve useful diagnostics for tiny/fragmented gaps without confirming a bed.
        metrics["bg_median_db"] = bg_rms_db
        metrics["bg_p90_db"] = bg_rms_db
    has_significant_bgm = metrics["has_significant_bgm"]
    recommended_mode = "duck-original" if has_significant_bgm else "none"

    if has_significant_bgm:
        reason = (
            f"sustained BGM/ambience detected (median={metrics['bg_median_db']:.1f} dBFS, "
            f"steady={metrics['bg_steady_ratio']:.0%}, "
            f"across {non_speech_ms}ms non-speech)"
        )
    elif frame_db.size < _BGM_MIN_WINDOWS:
        reason = f"insufficient contiguous non-speech windows ({frame_db.size} < {_BGM_MIN_WINDOWS})"
    elif metrics["bg_median_db"] <= _BGM_FLOOR_DB:
        reason = f"quiet non-speech median floor ({metrics['bg_median_db']:.1f} dBFS); transient peaks ignored"
    else:
        reason = f"intermittent non-speech peaks (steady bed fraction={metrics['bg_steady_ratio']:.0%})"

    return {
        "speech_rms_db": float(speech_rms_db),
        "bg_rms_db": float(bg_rms_db),
        "bg_to_speech_db": float(bg_to_speech_db),
        "non_speech_ms": int(non_speech_ms),
        "has_significant_bgm": has_significant_bgm,
        "recommended_mode": recommended_mode,
        "reason": reason,
        **metrics,
    }


def probe_bgm_floor(full_source_path: Path) -> dict[str, Any]:
    """Probe at most twelve evenly spaced 8s excerpts without ASR or ML dependencies.

    A bimodal level distribution separates a quieter bed from foreground speech using
    its lower mode. For continuous music/ambience with little level separation, use all
    frames. WAV excerpts are read by seeking; video excerpts use bounded FFmpeg decode.
    """
    segments: list[np.ndarray] = []
    if full_source_path.suffix.lower() == ".wav":
        with wave.open(str(full_source_path), "rb") as wf:
            if wf.getsampwidth() != 2:
                raise ValueError("Expected 16-bit PCM WAV for BGM floor probe")
            sr, channels, total = wf.getframerate(), wf.getnchannels(), wf.getnframes()
            length = min(total, sr * 8)
            count = min(12, max(1, math.ceil(total / max(1, length))))
            for start in np.linspace(0, max(0, total - length), count, dtype=int):
                wf.setpos(int(start))
                samples = np.frombuffer(wf.readframes(length), dtype=np.int16).astype(np.float32) / 32768
                if channels > 1:
                    samples = samples.reshape(-1, channels).mean(axis=1)
                segments.append(_window_rms_db(samples, sr))
    else:
        duration_ms = int(ffprobe_media(full_source_path)["duration_ms"])
        length_ms = min(duration_ms, 8000)
        count = min(12, max(1, math.ceil(duration_ms / max(1, length_ms))))
        for start_ms in np.linspace(0, max(0, duration_ms - length_ms), count):
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start_ms / 1000:.3f}",
                    "-i", str(full_source_path), "-t", f"{length_ms / 1000:.3f}",
                    "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
                ],
                capture_output=True, check=True, timeout=120,
            )
            samples = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768
            segments.append(_window_rms_db(samples, 16000))
    all_frames = np.concatenate(segments) if segments else np.array([], dtype=np.float64)
    low_frames = all_frames
    if all_frames.size:
        p10, p80 = np.percentile(all_frames, [10, 80])
        if p80 - p10 >= 8:
            # Dense narration can occupy >80% of frames; the lower decile reaches
            # room-floor gaps that the lower quintile would mistake for soft speech.
            low_frames = all_frames[all_frames <= p10 + 4]
    metrics = _background_metrics(low_frames)
    return {
        **metrics,
        "recommended_mode": "duck-original" if metrics["has_significant_bgm"] else "none",
        "non_speech_ms": int(low_frames.size * _BGM_WINDOW_MS),
        "sampled_ms": int(all_frames.size * _BGM_WINDOW_MS),
        "reason": "bounded full-source lower-mode floor probe",
    }


def resolve_job_bgm_mode(
    job_dir: Path,
    *,
    bgm_mode: str = "auto",
    audio_consistency: str = "global",
    bgm_profile: dict[str, Any] | None = None,
    full_source_path: Path | None = None,
) -> str:
    """Resolve and atomically persist one immutable auto mode for every chunk in a job.

    Explicit modes and per-chunk auto bypass the lock. A non-speech-weighted 60% quorum
    over cached profiles requires continuity metrics when present; legacy profiles retain
    their recommendations. The full-source probe contributes video-wide evidence before
    chunk zero is rendered. With no evidence, leave the decision unlocked until preparation.
    """
    if bgm_mode != "auto":
        return bgm_mode
    if audio_consistency == "per-chunk":
        return str((bgm_profile or {}).get("recommended_mode") or "none")
    if audio_consistency != "global":
        raise ValueError(f"Unknown audio consistency policy: {audio_consistency}")

    decision_path = job_dir / "bgm_decision.json"
    if decision_path.exists():
        return _read_locked_bgm_mode(decision_path)

    profile_paths = sorted((job_dir / "chunks").glob("*/bgm_profile.json"))
    profiles = [read_json(path) for path in profile_paths]
    if bgm_profile is not None and bgm_profile not in profiles:
        profiles.append(bgm_profile)
    positive_ms = 0
    total_ms = 0
    for profile in profiles:
        weight = max(0, int(profile.get("non_speech_ms") or 0))
        continuous = profile.get("recommended_mode") == "duck-original"
        if "bg_median_db" in profile and "bg_steady_ratio" in profile:
            continuous = continuous and (
                float(profile["bg_median_db"]) > _BGM_FLOOR_DB
                and float(profile["bg_steady_ratio"]) >= _BGM_STEADY_RATIO
            )
        total_ms += weight
        positive_ms += weight if continuous else 0
    quorum = positive_ms / total_ms if total_ms else 0.0
    mode = "duck-original" if quorum >= 0.6 else "none"

    if full_source_path is None:
        for name in ("full_source.mp4", "full_source.wav", "full_audio.wav"):
            candidate = job_dir / name
            if candidate.exists():
                full_source_path = candidate
                break
        if full_source_path is None:
            full_source_path = _find_existing_full_audio(job_dir, min_bytes=10_000)
    probe = None
    probe_error = None
    if full_source_path is not None and full_source_path.exists():
        try:
            probe = probe_bgm_floor(full_source_path)
        except (OSError, EOFError, ValueError, KeyError, wave.Error, subprocess.SubprocessError) as exc:
            probe_error = str(exc)
            logging.getLogger(__name__).warning("BGM full-source probe failed: %s", exc)
        if probe and probe["sampled_ms"] >= _BGM_MIN_WINDOWS * _BGM_WINDOW_MS:
            # The probe spans the video; a single prepared chunk cannot outvote it.
            # A prepared majority can still preserve beds that the sparse probe missed.
            mode = "duck-original" if (
                probe["has_significant_bgm"] or (len(profiles) > 1 and quorum >= 0.6)
            ) else "none"
    if not profiles and (probe is None or probe["sampled_ms"] < _BGM_MIN_WINDOWS * _BGM_WINDOW_MS):
        return mode
    return _persist_bgm_decision(
        decision_path,
        {
            "version": 1,
            "audio_consistency": "global",
            "locked": True,
            "effective_bgm_mode": mode,
            "profile_count": len(profiles),
            "non_speech_ms": total_ms,
            "bgm_quorum": round(quorum, 4),
            "full_source_probe": probe,
            "probe_error": probe_error,
            "reason": "video-wide floor probe and non-speech-weighted continuity quorum",
        },
    )


def _read_locked_bgm_mode(decision_path: Path) -> str:
    decision = read_json(decision_path)
    mode = decision.get("effective_bgm_mode")
    if mode not in ("none", "duck-original") or decision.get("locked") is not True:
        raise ValueError(f"Invalid locked BGM decision: {decision_path}")
    return str(mode)


def _persist_bgm_decision(decision_path: Path, decision: dict[str, Any]) -> str:
    """Serialize first writers so concurrent run-chunk processes share the winning lock."""
    ensure_dir(decision_path.parent)
    lock_path = decision_path.with_suffix(".lock")
    deadline = time.monotonic() + 5
    while True:
        try:
            fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if decision_path.exists():
                return _read_locked_bgm_mode(decision_path)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"BGM decision writer busy or interrupted: {lock_path}")
            time.sleep(0.02)
        else:
            os.close(fd)
            break
    try:
        if decision_path.exists():
            return _read_locked_bgm_mode(decision_path)
        write_json(decision_path, decision)
        return str(decision["effective_bgm_mode"])
    finally:
        lock_path.unlink(missing_ok=True)


def _concat_pcm_wavs_48k(wav_paths: list[Path], out_wav: Path, *,
                         video_boundaries: list[Fraction] | None = None,
                         frame_tolerances: list[Fraction] | None = None) -> Path:
    """Place 48kHz 16-bit PCM on supplied video boundaries, normalizing mono/stereo.

    Short blocks receive tail silence. Only exact-zero overflow may be removed,
    up to one frame internally or 250ms at the final boundary. Longer or voiced
    overflow raises ValueError.
    """
    target_sr = 48_000
    target_sw = 2
    channels_list: list[int] = []
    for wp in wav_paths:
        with wave.open(str(wp), "rb") as wf:
            sr = wf.getframerate()
            sw = wf.getsampwidth()
            ch = wf.getnchannels()
            if sr != target_sr or sw != target_sw:
                raise ValueError(
                    f"Expected 48kHz 16-bit PCM WAV for zero-drift stitch, got {sr}Hz {sw * 8}-bit in {wp}"
                )
            if ch not in (1, 2):
                raise ValueError(f"Expected mono or stereo PCM WAV for stitch, got {ch}ch in {wp}")
            channels_list.append(ch)

    out_channels = 2 if any(ch == 2 for ch in channels_list) else 1
    ensure_dir(out_wav.parent)
    tmp_wav = out_wav.with_suffix(out_wav.suffix + ".tmp")
    block_frames = 65_536
    try:
        with wave.open(str(tmp_wav), "wb") as out_wf:
            out_wf.setnchannels(out_channels)
            out_wf.setsampwidth(target_sw)
            out_wf.setframerate(target_sr)
            for index, wp in enumerate(wav_paths):
                with wave.open(str(wp), "rb") as in_wf:
                    in_ch = in_wf.getnchannels()
                    source_frames = in_wf.getnframes()
                    target_frames = source_frames
                    if video_boundaries is not None:
                        target_frames = round(video_boundaries[index + 1] * target_sr) - round(video_boundaries[index] * target_sr)
                        overflow = source_frames - target_frames
                        if overflow > 0:
                            tolerance = round(frame_tolerances[index] * target_sr) if frame_tolerances else 0
                            if index == len(wav_paths) - 1:
                                tolerance = max(tolerance, MAX_FINAL_SILENT_TAIL_MS * target_sr // 1000)
                            if overflow > tolerance:
                                raise ValueError(f"PCM exceeds video clock by {overflow} samples in {wp}; needs review")
                            in_wf.setpos(target_frames)
                            tail = np.frombuffer(in_wf.readframes(overflow), dtype=np.int16)
                            if np.any(tail):
                                raise ValueError(f"Voiced PCM exceeds video boundary in {wp}; refusing to trim speech")
                            in_wf.rewind()
                    remaining = min(source_frames, target_frames)
                    while True:
                        raw = in_wf.readframes(min(block_frames, remaining))
                        if not raw:
                            break
                        remaining -= len(raw) // (in_ch * target_sw)
                        if in_ch == out_channels:
                            out_wf.writeframesraw(raw)
                        elif in_ch == 1 and out_channels == 2:
                            mono = np.frombuffer(raw, dtype=np.int16)
                            stereo = np.empty(mono.size * 2, dtype=np.int16)
                            stereo[0::2] = mono
                            stereo[1::2] = mono
                            out_wf.writeframesraw(stereo.tobytes())
                    padding = max(0, target_frames - source_frames)
                    while padding:
                        count = min(block_frames, padding)
                        out_wf.writeframesraw(bytes(count * out_channels * target_sw))
                        padding -= count
        os.replace(tmp_wav, out_wav)
    except Exception:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)
        raise
    return out_wav


def _video_concat_boundaries(concat_list: Path, expected_chunks: int) -> tuple[list[Fraction], Fraction]:
    """Read presented packet boundaries from the same concat demuxer used for muxing."""
    proc = run_cmd(["ffprobe", "-v", "error", "-f", "concat", "-safe", "0", "-auto_convert", "0",
        "-segment_time_metadata", "1", "-select_streams", "v:0", "-show_packets", "-show_streams",
        "-show_entries", "packet=pts,duration:packet_tags:stream=time_base", "-of", "json", str(concat_list)])
    info = json.loads(proc.stdout)
    base = Fraction(info["streams"][0]["time_base"])
    spans = {}
    for packet in info["packets"]:
        tags = packet.get("tags") or {}
        segment = tags.get("lavf.concatdec.start_time", tags.get("lavf.concat.start_time"))
        if segment is None or "pts" not in packet or "duration" not in packet:
            raise ValueError("Missing concat packet presentation metadata")
        start = int(packet["pts"]) * base
        end = start + int(packet["duration"]) * base
        if int(packet["duration"]) <= 0:
            raise ValueError("Invalid concat video packet duration")
        key = int(segment)
        previous = spans.get(key, (start, end))
        spans[key] = (min(start, previous[0]), max(end, previous[1]))
    ordered = [spans[key] for key in sorted(spans)]
    if len(ordered) != expected_chunks or not ordered or ordered[0][0] != 0:
        raise ValueError("Concat video clock does not match completed chunks")
    if any(abs(right[0] - left[1]) > base for left, right in zip(ordered, ordered[1:])):
        raise ValueError("Discontinuous concat video presentation clock")
    return [span[0] for span in ordered] + [ordered[-1][1]], base


def stitch_chunks(
    job_dir: Path,
    *,
    hardsub: bool = True,
    bilingual: bool = False,
    out_name: str | None = None,
) -> Path:
    """Losslessly concatenate completed batch outputs back into one continuous video.

    When every ready chunk has a 48kHz PCM ``mix_final.wav``, video presentation
    durations define the concat boundaries and PCM placements. Video packets are
    copied and ``stitched_mix.wav`` is encoded once to AAC.
    Falls back to ``-c copy`` only when any chunk lacks ``mix_final.wav``.
    """
    from .subtitle_variants import CHUNK_FILENAMES, STITCH_FILENAMES, chunk_output_for_variant

    chunks = read_json(job_dir / "chunks.json")
    variant = "none" if not hardsub else ("bilingual" if bilingual else "zh_single")
    target_filename = CHUNK_FILENAMES[variant]
    concat_filename = {"zh_single": "concat_sub.txt", "bilingual": "concat_bilingual.txt",
                       "none": "concat_clean.txt"}[variant]
    default_out_name = STITCH_FILENAMES[variant]

    ready: list[Path] = []
    missing: list[str] = []
    for ch in chunks:
        p = chunk_output_for_variant(job_dir / "chunks" / ch["chunk_id"], variant)
        if p is not None:
            ready.append(p)
        else:
            missing.append(ch["chunk_id"])

    if not ready:
        raise RuntimeError(f"No completed chunks found ({target_filename})")

    bgm_modes_seen = set()
    bgm_artifact_errors: list[dict[str, Any]] = []
    for output in ready:
        report_path = output.parent / "sync_report.json"
        report = read_publish_artifact(report_path, job_dir=job_dir, kind="report", artifact_errors=bgm_artifact_errors)
        if report is not None:
            mode = report.get("config", {}).get("bgm_mode")
            if mode:
                bgm_modes_seen.add(str(mode))
    bgm_mode_consistent = len(bgm_modes_seen) <= 1
    bgm_consistency_warning = None
    if not bgm_mode_consistent:
        bgm_consistency_warning = (
            f"Mixed BGM modes across stitched chunks: {', '.join(sorted(bgm_modes_seen))}; "
            "audio may switch at chunk boundaries. Re-render with --audio-consistency global."
        )
        logging.getLogger(__name__).warning(bgm_consistency_warning)

    concat_list = job_dir / concat_filename
    lines = []
    chunk_clocks = []
    video_boundaries = [Fraction(0)]
    frame_tolerances = []
    wav_paths = [p.parent / "mix_final.wav" for p in ready]
    all_have_pcm = all(wp.exists() and wp.stat().st_size > 44 for wp in wav_paths)
    codec_signature = None
    for p in ready:
        escaped = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
        if all_have_pcm:
            probe = ffprobe_media(p)
            try:
                time_base = Fraction(probe["video_time_base"])
                duration = int(probe["video_duration_ts"]) * time_base
                start = int(probe["video_start_pts"]) * time_base
                frame = 1 / Fraction(probe["video_frame_rate"])
            except (KeyError, ValueError, TypeError, ZeroDivisionError) as exc:
                raise ValueError(f"Missing exact video timing for PCM stitch: {p}") from exc
            if duration <= 0 or frame <= 0 or start != 0:
                raise ValueError(f"Unsupported video presentation origin or duration in {p}; needs review")
            signature = probe.get("video_codec_signature")
            if codec_signature is not None and signature != codec_signature:
                raise ValueError("Incompatible video codec parameters for packet-preserving stitch")
            codec_signature = signature
            begin = video_boundaries[-1]
            video_boundaries.append(begin + duration)
            frame_tolerances.append(frame)
            # The concat demuxer otherwise uses the container/audio duration for its next offset.
            lines.append(f"duration {float(duration):.12f}")
            with wave.open(str(wav_paths[len(chunk_clocks)]), "rb") as stream:
                frames, rate = stream.getnframes(), stream.getframerate()
            chunk_clocks.append({"chunk_id": p.parent.name, "video_time_base": str(time_base),
                "input_video_start_pts": probe["video_start_pts"], "video_duration_ts": probe["video_duration_ts"],
                "video_start_seconds": str(begin), "video_end_seconds": str(begin + duration),
                "pcm_start_sample": round(begin * 48000), "pcm_end_sample": round((begin + duration) * 48000),
                "input_pcm_samples": frames, "input_pcm_rate": rate,
                "tail_adjustment_samples": round((begin + duration) * 48000) - round(begin * 48000) - frames})
    concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if all_have_pcm:
        video_boundaries, concat_base = _video_concat_boundaries(concat_list, len(ready))
        for index, clock in enumerate(chunk_clocks):
            begin, end = video_boundaries[index:index + 2]
            clock.update(planned_video_start_seconds=clock["video_start_seconds"],
                video_start_seconds=str(begin), video_end_seconds=str(end),
                concat_time_base=str(concat_base), concat_start_pts=int(begin / concat_base), concat_end_pts=int(end / concat_base),
                pcm_start_sample=round(begin * 48000), pcm_end_sample=round(end * 48000),
                tail_adjustment_samples=round(end * 48000) - round(begin * 48000) - clock["input_pcm_samples"])
            clock["padded_samples"] = max(0, clock["tail_adjustment_samples"])
            clock["trimmed_zero_samples"] = max(0, -clock["tail_adjustment_samples"])
            clock["trim_verification"] = "exact_zero_tail" if clock["trimmed_zero_samples"] else "none"

    out_path = job_dir / (out_name or default_out_name)

    stitched_wav = job_dir / "stitched_mix.wav"
    if all_have_pcm:
        _concat_pcm_wavs_48k(wav_paths, stitched_wav, video_boundaries=video_boundaries,
                             frame_tolerances=frame_tolerances)
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-copyts",
                "-f",
                "concat",
                "-safe",
                "0",
                "-auto_convert",
                "0",
                "-i",
                str(concat_list),
                "-i",
                str(stitched_wav),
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
                "-avoid_negative_ts",
                "disabled",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            timeout=1800,
        )
        audio_stitch_mode = "pcm_zero_drift"
    else:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ],
            timeout=1800,
        )
        audio_stitch_mode = "stream_copy"

    media_info = ffprobe_media(out_path)
    if all_have_pcm:
        try:
            video_origin = Fraction(int(media_info["video_start_pts"])) * Fraction(media_info["video_time_base"])
            audio_origin = Fraction(int(media_info["audio_start_pts"])) * Fraction(media_info["audio_time_base"])
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("Cannot verify final presentation origins") from exc
        if abs(video_origin - audio_origin) > Fraction(1, 48000):
            raise ValueError("Final audio/video presentation origins differ; needs review")
        for clock in chunk_clocks:
            clock["stitched_video_start_seconds"] = str(video_origin + Fraction(clock["video_start_seconds"]))
            clock["stitched_audio_start_seconds"] = str(audio_origin + Fraction(clock["pcm_start_sample"], 48000))
            clock["av_start_delta_ms"] = float((Fraction(clock["stitched_audio_start_seconds"]) - Fraction(clock["stitched_video_start_seconds"])) * 1000)
        media_info["stitch_timing"] = chunk_clocks
    v_dur = media_info.get("video_duration_ms")
    a_dur = media_info.get("audio_duration_ms")
    av_delta_ms = abs(int(v_dur) - int(a_dur)) if (v_dur is not None and a_dur is not None) else None
    publish_package_path: str | None = None
    publish_consistent = False
    publish_validation_complete = False
    publish_export_error: dict[str, str] | None = None
    try:
        publish_package = export_publish_package(job_dir, [p.parent.name for p in ready])
        publish_consistent = publish_package["consistent"]
        publish_validation_complete = publish_package["validation_complete"]
        publish_package_path = str(job_dir / "publish_package.json")
    except Exception as exc:
        publish_package_path = None
        publish_consistent = False
        publish_validation_complete = False
        publish_export_error = {"type": type(exc).__name__, "error": "Publish package export failed"}
        logging.getLogger(__name__).warning("Stitched video preserved; publish package export failed (%s)", type(exc).__name__)

    write_json(
        job_dir / "stitch_report.json",
        {
            "output": str(out_path),
            "subtitle_variant": variant,
            "hardsub": hardsub,
            "bilingual": variant == "bilingual",
            "audio_stitch_mode": audio_stitch_mode,
            "pcm_stitch_policy": PCM_STITCH_POLICY,
            "stitched_mix_wav": str(stitched_wav) if audio_stitch_mode == "pcm_zero_drift" else None,
            "av_delta_ms": av_delta_ms,
            "stitched_chunks": [p.parent.name for p in ready],
            "missing_chunks": missing,
            "media_info": media_info,
            "bgm_modes_seen": sorted(bgm_modes_seen),
            "bgm_mode_consistent": bgm_mode_consistent,
            "bgm_consistency_warning": bgm_consistency_warning,
            "bgm_artifact_errors": bgm_artifact_errors,
            "publish_package": publish_package_path,
            "publish_consistent": publish_consistent,
            "publish_validation_complete": publish_validation_complete,
            "publish_export_error": publish_export_error,
        },
    )
    from .pipeline.timeline import build_timeline_map
    timeline = build_timeline_map(job_dir, stitched_video=out_path, subtitle_variant=variant,
                                  chunk_ids=[p.parent.name for p in ready], media_info=media_info,
                                  ffprobe_fn=ffprobe_media)
    write_json(job_dir / "timeline_map.json", timeline)
    return out_path
