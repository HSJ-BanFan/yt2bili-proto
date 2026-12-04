"""Deterministic frame choices and a labeled visual Agent Context Pack asset."""

from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .spec import CoverBackendUnavailableError, CoverValidationError


def pick_timestamps(
    duration_ms: int, *, count: int = 4, strategy: str = "uniform",
    chapter_peaks: Sequence[int] = (), scene_scores: Sequence[tuple[int, float]] = (),
) -> list[int]:
    """Choose unique source milliseconds, then order chronologically for stable IDs.

    chapter_peaks contains editorial peak timestamps; scene_scores contains
    (timestamp_ms, contrast_score) pairs from an upstream scene analyzer. No
    heuristic scene detector or subprocess runs in this pure selection function.
    Missing chapter/scene candidates are filled with uniform interval midpoints.
    """
    if type(duration_ms) is not int or duration_ms <= 0:
        raise CoverValidationError("duration_ms must be a positive integer")
    if type(count) is not int or not 1 <= count <= 1000:
        raise CoverValidationError("count must be an integer in [1, 1000]")
    if strategy not in {"uniform", "chapter_peaks", "scene_high_contrast"}:
        raise CoverValidationError(f"Unknown frame selection strategy: {strategy}")

    def timestamp(value: int) -> int:
        if type(value) is not int or not 0 <= value < duration_ms:
            raise CoverValidationError("Candidate timestamps must be integer milliseconds within the video")
        return value

    target = min(count, duration_ms)
    uniform = [(2 * index + 1) * duration_ms // (2 * target) for index in range(target)]
    preferred: list[int] = []
    if strategy == "chapter_peaks":
        preferred = sorted({timestamp(value) for value in chapter_peaks})
    elif strategy == "scene_high_contrast":
        scores: dict[int, float] = {}
        for value, score in scene_scores:
            timestamp(value)
            if type(score) not in (int, float) or not math.isfinite(score) or score < 0:
                raise CoverValidationError("Scene contrast scores must be finite nonnegative numbers")
            scores[value] = max(scores.get(value, 0), score)
        preferred = sorted(scores, key=lambda value: (-scores[value], value))
    selected: list[int] = []
    for value in preferred + uniform:
        if value not in selected:
            selected.append(value)
        if len(selected) == target:
            break
    return sorted(selected)


def format_timestamp(timestamp_ms: int) -> str:
    if type(timestamp_ms) is not int or timestamp_ms < 0:
        raise CoverValidationError("timestamp_ms must be a nonnegative integer")
    minutes, seconds = divmod(timestamp_ms // 1000, 60)
    return f"{minutes:02d}:{seconds:02d}"


@dataclass(frozen=True)
class FrameCandidate:
    candidate_id: int
    path: Path
    timestamp_ms: int | None
    source: str = "frame"

    def __post_init__(self) -> None:
        if type(self.candidate_id) is not int or self.candidate_id < 1:
            raise CoverValidationError("candidate_id must be a positive integer")
        if not isinstance(self.path, Path):
            raise CoverValidationError("FrameCandidate.path must be a Path")
        if self.timestamp_ms is not None:
            format_timestamp(self.timestamp_ms)
        if self.source not in {"frame", "yt_original_thumb"}:
            raise CoverValidationError("Unknown candidate source")

    @property
    def label(self) -> str:
        time = format_timestamp(self.timestamp_ms) if self.timestamp_ms is not None else "YouTube original"
        return f"#{self.candidate_id}  {time}"


class KeyframeSampler:
    def __init__(self, ffmpeg: str = "ffmpeg", *, timeout: float = 60) -> None:
        self.ffmpeg = ffmpeg
        self.timeout = timeout

    pick_timestamps = staticmethod(pick_timestamps)

    def extract_frame(self, video_path: Path, timestamp_ms: int, output_path: Path) -> Path:
        format_timestamp(timestamp_ms)
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # A failed extraction must never leave an old candidate looking successful.
        temporary = output_path.with_name(output_path.stem + ".extracting.jpg")
        temporary.unlink(missing_ok=True)
        argv = [
            self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss",
            f"{timestamp_ms / 1000:.3f}", "-i", str(video_path.resolve()),
            "-frames:v", "1", "-q:v", "2", str(temporary.resolve()),
        ]
        try:
            try:
                completed = subprocess.run(argv, capture_output=True, text=True, timeout=self.timeout, check=False)
            except FileNotFoundError as exc:
                raise CoverBackendUnavailableError("Install ffmpeg and put it on PATH, or pass ffmpeg=...") from exc
            if completed.returncode != 0:
                raise RuntimeError(f"ffmpeg frame extraction failed: {completed.stderr[-2000:]}")
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError(f"ffmpeg produced no frame at {timestamp_ms}ms")
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return output_path

    def sample(
        self, video_path: Path, work_dir: Path, *, duration_ms: int, count: int = 4,
        strategy: str = "uniform", chapter_peaks: Sequence[int] = (),
        scene_scores: Sequence[tuple[int, float]] = (), original_thumbnail: Path | None = None,
    ) -> list[FrameCandidate]:
        timestamps = pick_timestamps(
            duration_ms, count=count, strategy=strategy, chapter_peaks=chapter_peaks, scene_scores=scene_scores,
        )
        work_dir.mkdir(parents=True, exist_ok=True)
        candidates: list[FrameCandidate] = []
        if original_thumbnail is not None:
            if not original_thumbnail.is_file():
                raise FileNotFoundError(original_thumbnail)
            copied = work_dir / "yt_original_thumb.jpg"
            if original_thumbnail.resolve() != copied.resolve():
                shutil.copy2(original_thumbnail, copied)
            candidates.append(FrameCandidate(1, copied, None, "yt_original_thumb"))
        for timestamp_ms in timestamps:
            index = len(candidates) + 1
            path = self.extract_frame(video_path, timestamp_ms, work_dir / f"cover_frame_{index:02d}.jpg")
            candidates.append(FrameCandidate(index, path, timestamp_ms))
        return candidates

    @staticmethod
    def build_contact_sheet(
        candidates: Sequence[FrameCandidate], output_path: Path, *, columns: int = 2,
        tile_size: tuple[int, int] = (640, 360),
    ) -> Path:
        from .builders import _font, require_pillow

        Image, ImageDraw, _, ImageOps = require_pillow()
        if not candidates:
            raise CoverValidationError("A contact sheet requires at least one candidate")
        if type(columns) is not int or columns < 1:
            raise CoverValidationError("columns must be a positive integer")
        if len(tile_size) != 2 or any(type(v) is not int or v < 64 for v in tile_size):
            raise CoverValidationError("tile_size must contain two integer dimensions >= 64")
        if len({candidate.candidate_id for candidate in candidates}) != len(candidates):
            raise CoverValidationError("Contact sheet candidate IDs must be unique")
        rows = math.ceil(len(candidates) / columns)
        width, height = tile_size
        label_height = 48
        sheet = Image.new("RGB", (columns * width, rows * (height + label_height)), "#111827")
        draw = ImageDraw.Draw(sheet)
        font, _ = _font(24, bold=True)
        for index, candidate in enumerate(candidates):
            x, y = (index % columns) * width, (index // columns) * (height + label_height)
            with Image.open(candidate.path) as image:
                tile = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), tile_size, method=Image.Resampling.LANCZOS)
            sheet.paste(tile, (x, y))
            draw.text((x + 12, y + height + 10), candidate.label, font=font, fill="white")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(output_path, format="JPEG", quality=95, subsampling=0)
        return output_path
