"""Two-layer long-video narrative memory (immutable premise + per-chunk rolling snapshots)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..utils import read_json, write_json


def load_story_context(
    story_state_path: Path,
    chunk_index: int,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Load two-layer long-video memory: (video_premise, recent_summary, prev_tail_cues)."""
    if chunk_index <= 0 or not story_state_path.exists():
        return "", "", []
    try:
        data = read_json(story_state_path)
    except Exception:
        return "", "", []
    if not isinstance(data, dict):
        return "", "", []

    premise = str(data.get("premise") or "").strip()
    snapshots = data.get("chunk_snapshots")
    prev_key = str(chunk_index - 1)

    if isinstance(snapshots, dict):
        snap = snapshots.get(prev_key)
        if isinstance(snap, dict):
            summary = str(snap.get("summary") or "").strip()
            tail = list(snap.get("tail_cues") or [])[-3:]
            return premise, summary, tail

    last_idx = int(data.get("last_chunk_index", -1))
    if last_idx < chunk_index:
        summary = str(data.get("recent_summary") or data.get("summary") or "").strip()
        tail = list(data.get("tail_cues") or [])[-3:]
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
                summary = str(snap.get("summary") or "").strip()
                tail = list(snap.get("tail_cues") or [])[-3:]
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

    premise = str(existing.get("premise") or "").strip()
    if not premise:
        if (video_premise or "").strip():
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
    snapshots: dict[str, Any] = dict(snapshots_raw) if isinstance(snapshots_raw, dict) else {}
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
            "recent_summary": latest_summary,
            "summary": latest_summary,
            "last_chunk_index": latest_idx,
            "last_chunk_id": str(latest.get("chunk_id") or f"chunk_{latest_idx:03d}"),
            "tail_cues": list(latest.get("tail_cues") or [])[-3:],
            "chunk_snapshots": snapshots,
        },
    )


_update_story_state = update_story_state
