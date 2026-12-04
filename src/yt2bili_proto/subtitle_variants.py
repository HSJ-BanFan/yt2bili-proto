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


def subtitle_variant_from_report(report: Any) -> str:
    if not isinstance(report, dict):
        return "zh_single"
    raw_config = report.get("config")
    config = raw_config if isinstance(raw_config, dict) else {}
    explicit = report.get("subtitle_variant", config.get("subtitle_variant"))
    if explicit is not None:
        if not isinstance(explicit, str) or explicit not in CHUNK_FILENAMES:
            raise ValueError(f"Invalid subtitle_variant: {explicit!r}")
        return explicit
    return "bilingual" if report.get("bilingual", config.get("bilingual", False)) else "zh_single"


def chunk_output_for_variant(
    chunk_dir: Path, variant: str, report: Any = None,
) -> Path | None:
    """Find a canonical output, or the legacy bilingual file when its report proves it."""
    canonical = chunk_dir / CHUNK_FILENAMES[variant]
    loaded_from_disk = report is None
    if loaded_from_disk:
        report_path = chunk_dir / "sync_report.json"
        if report_path.exists():
            try:
                loaded = read_json(report_path)
            except (OSError, ValueError):
                loaded = {}
            report = loaded if isinstance(loaded, dict) else {}
        else:
            report = {}
    elif not isinstance(report, dict):
        report = {}
    try:
        primary = subtitle_variant_from_report(report)
    except ValueError:
        if not loaded_from_disk:
            raise
        report = {}
        primary = "zh_single"
    raw_config = report.get("config")
    config = raw_config if isinstance(raw_config, dict) else {}
    raw_variants = report.get("subtitle_variants")
    available = {v for v in raw_variants if isinstance(v, str)} if isinstance(raw_variants, list) else set()
    if not available:
        available = {primary}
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
