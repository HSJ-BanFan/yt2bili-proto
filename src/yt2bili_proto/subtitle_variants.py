"""Subtitle Variant filenames and backward-compatible Chunk output discovery."""

from pathlib import Path
from typing import Any

from .utils import read_json

CHUNK_FILENAMES = {
    "zh_single": "output_dub_sub.mp4",
    "bilingual": "output_dub_bilingual.mp4",
    "none": "output_dub_clean.mp4",
}
STITCH_FILENAMES = {
    "zh_single": "stitched_dub_sub.mp4",
    "bilingual": "stitched_dub_bilingual.mp4",
    "none": "stitched_dub_clean.mp4",
}


def subtitle_variant_from_report(report: dict[str, Any]) -> str:
    config = report.get("config") or {}
    explicit = report.get("subtitle_variant", config.get("subtitle_variant"))
    if explicit is not None:
        if explicit not in CHUNK_FILENAMES:
            raise ValueError(f"Invalid subtitle_variant: {explicit!r}")
        return explicit
    return "bilingual" if report.get("bilingual", config.get("bilingual", False)) else "zh_single"


def chunk_output_for_variant(
    chunk_dir: Path, variant: str, report: dict[str, Any] | None = None,
) -> Path | None:
    """Find a canonical output, or the legacy bilingual file when its report proves it."""
    canonical = chunk_dir / CHUNK_FILENAMES[variant]
    if report is None:
        report_path = chunk_dir / "sync_report.json"
        report = read_json(report_path) if report_path.exists() else {}
    primary = subtitle_variant_from_report(report)
    config = report.get("config") or {}
    available = set(report.get("subtitle_variants") or [primary])
    if config.get("has_bilingual_mp4"):
        available.add("bilingual")
    # Every render can also retain an unsubtitled archive.
    if variant != "none" and report and variant not in available:
        return None
    if canonical.exists():
        return canonical
    if variant == "bilingual" and "subtitle_variant" not in report and "subtitle_variant" not in config:
        legacy = chunk_dir / CHUNK_FILENAMES["zh_single"]
        if primary == "bilingual" and legacy.exists():
            return legacy
    return None
