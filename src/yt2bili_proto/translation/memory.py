"""Two-layer long-video narrative memory (immutable premise + per-chunk rolling snapshots)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import read_json, write_json


def _text(value: Any, limit: int = 360) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _read_state(path: Path) -> dict[str, Any]:
    try:
        data = read_json(path)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _tail(value: Any) -> list[dict[str, Any]]:
    return [item for item in value[-3:] if isinstance(item, dict)] if isinstance(value, list) else []


def seed_story_premise(story_state_path: Path, *, meta: dict[str, Any],
                       glossary_data: dict[str, Any] | None = None) -> dict[str, Any]:
    """Zero-request hook. A Pass-0 premise finalizes; metadata fallback stays provisional.

    Metadata and model-derived premise are context data, never confirmed source
    evidence. Existing finalized premise and snapshots are preserved.
    """
    data = _read_state(story_state_path)
    premise = _text((glossary_data or {}).get("video_premise"))
    finalized = bool(premise and (glossary_data or {}).get("video_premise_status") == "finalized")
    if _text(data.get("premise")) and data.get("premise_status") != "provisional":
        if not (finalized and data.get("premise_source") == "pass0_source_summary"
                and data.get("premise_build_identity") != (glossary_data or {}).get("build_identity")):
            return data
    if not finalized:
        import json
        premise = json.dumps({"title": _text(meta.get("title"), 100),
                              "description": _text(meta.get("description"), 220)}, ensure_ascii=False)[:360]
    data.update(premise=premise, premise_status="finalized" if finalized else "provisional",
                premise_source="pass0_source_summary" if finalized else "untrusted_metadata",
                premise_is_evidence=False)
    if finalized:
        data["opening_premise"] = premise
        data["premise_build_identity"] = (glossary_data or {}).get("build_identity")
    write_json(story_state_path, data)
    return data


def load_story_context(
    story_state_path: Path,
    chunk_index: int,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Load two-layer long-video memory: (video_premise, recent_summary, prev_tail_cues)."""
    if chunk_index < 0 or not story_state_path.exists():
        return "", "", []
    try:
        data = read_json(story_state_path)
    except Exception:
        return "", "", []
    if not isinstance(data, dict):
        return "", "", []

    premise = _text(data.get("premise"))
    if chunk_index == 0:
        return _text(data.get("opening_premise")) or premise, "", []
    snapshots = data.get("chunk_snapshots")
    prev_key = str(chunk_index - 1)

    if isinstance(snapshots, dict):
        snap = snapshots.get(prev_key)
        if isinstance(snap, dict):
            summary = _text(snap.get("summary"), 400)
            tail = _tail(snap.get("tail_cues"))
            return premise, summary, tail

    try:
        last_idx = int(data.get("last_chunk_index", -1))
    except (ValueError, TypeError):
        last_idx = chunk_index
    if last_idx < chunk_index:
        summary = _text(data.get("recent_summary") or data.get("summary"), 400)
        tail = _tail(data.get("tail_cues"))
        return premise, summary, tail

    if isinstance(snapshots, dict):
        earlier_indices: list[int] = []
        for k in snapshots:
            try:
                ki = int(k)
                if ki < chunk_index:
                    earlier_indices.append(ki)
            except (ValueError, TypeError):
                pass
        if earlier_indices:
            snap = snapshots.get(str(max(earlier_indices)))
            if isinstance(snap, dict):
                summary = _text(snap.get("summary"), 400)
                tail = _tail(snap.get("tail_cues"))
                return premise, summary, tail

    return premise, "", []


def update_story_state(
    story_state_out: Path,
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    chunk_summary: str,
    out_cues: list[dict[str, Any]],
    video_premise: str = "",
) -> None:
    """Persist two-layer story_state.json keeping fixed `premise` immutable and preserving `chunk_snapshots`."""
    existing: dict[str, Any] = {}
    if story_state_out.exists():
        try:
            loaded = read_json(story_state_out)
            if isinstance(loaded, dict):
                existing = loaded
        except Exception:
            existing = {}

    cur_idx = int(chunk.get("chunk_index", 0))
    cur_id = str(chunk.get("chunk_id") or f"chunk_{cur_idx:03d}")
    clean_summary = str(chunk_summary or "").strip()[:400]

    premise = _text(existing.get("premise"))
    provisional = existing.get("premise_status") == "provisional"
    if not premise or (provisional and clean_summary):
        if (video_premise or "").strip() and not provisional:
            premise = video_premise.strip()[:360]
        else:
            title_part = str(meta.get("title") or "").strip()
            if title_part and clean_summary:
                premise = f"《{title_part}》：{clean_summary}"[:360]
            else:
                premise = (clean_summary or title_part)[:360]

    tail_cues = [
        {
            "en_clean": str(c.get("en_clean") or c.get("text_en", "")),
            "zh_initial": str(c.get("zh_initial") or c.get("zh_draft", "")),
        }
        for c in out_cues[-3:]
    ]

    snapshots_raw = existing.get("chunk_snapshots")
    snapshots: dict[str, Any] = {k: v for k, v in snapshots_raw.items()
        if isinstance(k, str) and k.isdigit() and isinstance(v, dict)} if isinstance(snapshots_raw, dict) else {}
    snapshots[str(cur_idx)] = {
        "chunk_id": cur_id,
        "summary": clean_summary,
        "tail_cues": tail_cues,
    }
    latest_key = max(snapshots, key=int)
    latest_idx = int(latest_key)
    latest = snapshots[latest_key]
    latest_summary = str(latest.get("summary") or "").strip()[:400]

    write_json(
        story_state_out,
        {
            "premise": premise,
            "opening_premise": _text(existing.get("opening_premise")) or (
                _text(existing.get("premise")) if provisional and cur_idx == 0 else ""),
            "premise_status": "finalized" if clean_summary or not provisional else "provisional",
            "premise_source": "chunk_summary" if provisional and clean_summary else existing.get("premise_source", "chunk_summary"),
            "premise_build_identity": existing.get("premise_build_identity"),
            "premise_is_evidence": False,
            "recent_summary": latest_summary,
            "summary": latest_summary,
            "last_chunk_index": latest_idx,
            "last_chunk_id": str(latest.get("chunk_id") or f"chunk_{latest_idx:03d}"),
            "tail_cues": list(latest.get("tail_cues") or [])[-3:],
            "chunk_snapshots": snapshots,
        },
    )


_update_story_state = update_story_state
