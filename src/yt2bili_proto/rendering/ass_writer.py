"""Strict single-line SRT, styled ASS subtitles, and first-occurrence visual NOTE annotations."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..utils import ensure_dir, ms_to_ass_time, ms_to_srt_time, write_json
from .subtitle_cards import _en_width, _text_width, build_subtitle_cards


def _escape_ass(text: str) -> str:
    """Escape ASS override braces and neutralize any literal line-break sequences."""
    s = re.sub(r"[\r\n]+", " ", text)
    s = s.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    s = s.replace("{", "（").replace("}", "）")
    return re.sub(r"\s+", " ", s).strip()


def build_term_annotations(
    synced_cues: list[dict[str, Any]],
    glossary_data: dict[str, Any] | None,
    *,
    already_annotated: set[str] | None = None,
    min_dur_ms: int = 3400,
    max_dur_ms: int = 4600,
    chunk_duration_ms: int | None = None,
    max_concurrent_slots: int = 2,
) -> list[dict[str, Any]]:
    """Build first-occurrence visual-only ASS NOTE annotations for ``keep_with_note`` domain terms.

    - Strictly visual-only (never spoken by TTS, never injected into SRT dialogue lines).
    - Appears only on the first meaningful occurrence of each term (respecting ``already_annotated``
      from prior chunks in multi-chunk runs).
    - Uses independent readable duration (~3.4-4.6s) and 2 non-overlapping top-left vertical slots.
    """
    if not synced_cues or not glossary_data:
        return []

    from ..translator import _norm_term_key, _target_present_in_zh, match_terms_in_text

    seen: set[str] = {_norm_term_key(x) for x in (already_annotated or set()) if str(x).strip()}
    slot_free_at: list[int] = [0] * max(1, int(max_concurrent_slots))
    annotations: list[dict[str, Any]] = []

    max_end_cap = int(chunk_duration_ms) if chunk_duration_ms is not None and chunk_duration_ms > 0 else None
    if max_end_cap is None:
        max_end_cap = max(
            (int(c.get("actual_end_ms") or c.get("end_ms") or 0) for c in synced_cues),
            default=0,
        ) + 500

    for cue in synced_cues:
        en_text = str(cue.get("en_clean") or cue.get("text_en") or "").strip()
        zh_text = str(cue.get("final_zh") or cue.get("zh_initial") or cue.get("zh_draft") or "").strip()
        if not en_text or not zh_text:
            continue

        matched = match_terms_in_text(en_text, glossary_data, include_proposed=False)
        if not matched:
            continue

        raw_cs = cue.get("actual_start_ms")
        raw_ce = cue.get("actual_end_ms")
        cue_start = int(raw_cs if raw_cs is not None else cue.get("start_ms", 0))
        cue_end = int(raw_ce if raw_ce is not None else cue.get("end_ms", cue_start + 2000))
        cue_dur = max(400, cue_end - cue_start)

        for ent in matched:
            if ent.get("policy") != "keep_with_note":
                continue
            note = str(ent.get("note") or "").strip()
            if not note:
                continue
            norm_k = _norm_term_key(ent["source"])
            if norm_k in seen:
                continue
            # Only pop a visual note if the retained English term is actually present in the spoken/shown Chinese line
            if not _target_present_in_zh(ent["target"], zh_text):
                continue

            # Pick the earliest-available vertical slot (prefer slot 0 when free)
            best_slot = 0
            for s_idx in range(len(slot_free_at)):
                if slot_free_at[s_idx] <= cue_start:
                    best_slot = s_idx
                    break
            else:
                best_slot = min(range(len(slot_free_at)), key=lambda i: slot_free_at[i])

            start_ms = max(cue_start, slot_free_at[best_slot] + 120) if slot_free_at[best_slot] > cue_start else cue_start
            # Do not queue a note too far after the cue has already passed
            if start_ms > cue_end + 1800:
                continue

            desired_dur = max(min_dur_ms, min(max_dur_ms, max(cue_dur, min_dur_ms)))
            end_ms = start_ms + desired_dur
            if max_end_cap and end_ms > max_end_cap:
                end_ms = max_end_cap
            if end_ms - start_ms < 1400:
                continue

            slot_free_at[best_slot] = end_ms
            seen.add(norm_k)
            annotations.append(
                {
                    "cue_id": int(cue["id"]),
                    "source": ent["source"],
                    "term": ent["target"],
                    "note": note,
                    "status": ent.get("status", "confirmed"),
                    "start_ms": int(start_ms),
                    "end_ms": int(end_ms),
                    "slot": int(best_slot),
                }
            )

    return annotations


def generate_subtitles(
    synced_cues: list[dict[str, Any]],
    *,
    chunk_dir: Path,
    video_width: int = 1920,
    video_height: int = 1080,
    bilingual: bool = False,
    sub_box: bool = False,
    font_name: str = "Microsoft YaHei",
    output_stem: str = "subtitles",
    max_zh_width: float = 18.5,
    max_en_width: float = 62.0,
    glossary_data: dict[str, Any] | None = None,
    enable_term_notes: bool = True,
    already_annotated_terms: set[str] | None = None,
    chunk_duration_ms: int | None = None,
    subtitle_profile: Any = None,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Generate strict single-line SRT, styled ASS hardsub (WrapStyle=2 + \\fscx + visual-only NOTE layer), and cards JSON.

    Returns (srt_path, ass_path, cards). Also writes ``{output_stem}_notes.json`` with visual ASS term annotations.
    """
    _ = (video_width, video_height)
    if subtitle_profile is not None:
        font_name = subtitle_profile.font_family
        max_zh_width, max_en_width = subtitle_profile.max_zh_width, subtitle_profile.max_en_width
        sub_box = subtitle_profile.sub_box
        enable_term_notes = (
            enable_term_notes
            and subtitle_profile.enable_term_notes
            and subtitle_profile.note_anchor != "off"
        )
    ensure_dir(chunk_dir)
    srt_path = chunk_dir / f"{output_stem}.srt"
    ass_path = chunk_dir / f"{output_stem}.ass"
    cards_path = chunk_dir / f"{output_stem}_cards.json"
    notes_path = chunk_dir / f"{output_stem}_notes.json"

    cards = build_subtitle_cards(
        synced_cues,
        max_zh_width=max_zh_width,
        max_en_width=max_en_width,
        bilingual=bilingual,
        reading_cps=getattr(subtitle_profile, "reading_cps", 0.0),
        max_hold_ms=getattr(subtitle_profile, "max_hold_ms", 800),
        chunk_duration_ms=chunk_duration_ms,
    )
    write_json(cards_path, cards)

    term_notes: list[dict[str, Any]] = []
    if enable_term_notes and glossary_data:
        term_notes = build_term_annotations(
            synced_cues,
            glossary_data,
            already_annotated=already_annotated_terms,
            chunk_duration_ms=chunk_duration_ms,
        )
    write_json(notes_path, term_notes)

    # Write strict single-line SRT (1 line ZH when bilingual=False; 1 line ZH + 1 line EN when bilingual=True)
    # Visual-only term annotations are NEVER written into SRT dialogue lines.
    srt_lines: list[str] = []
    for idx, card in enumerate(cards, 1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{ms_to_srt_time(card['start_ms'])} --> {ms_to_srt_time(card['end_ms'])}")
        srt_lines.append(card["zh"])
        if bilingual and card.get("en"):
            srt_lines.append(card["en"])
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Styled ASS (1920x1080 virtual canvas scales automatically; WrapStyle=2 disables auto-wrap)
    border_style = 3 if sub_box else 1
    back_colour = "&H68000000" if sub_box else "&H80000000"
    zh_fontsize = 54 if bilingual else 58
    zh_margin_v = 88 if bilingual else 52
    zh_outline = 10 if sub_box else 4.2
    zh_shadow = 0 if sub_box else 2.0

    en_fontsize = 31
    en_margin_v = 30
    en_outline = 10 if sub_box else 2.8
    en_shadow = 0 if sub_box else 1.2
    if subtitle_profile is not None:
        zh_fontsize, en_fontsize = subtitle_profile.zh_fontsize, subtitle_profile.en_fontsize
        zh_margin_v = subtitle_profile.margin_v
        zh_outline = en_outline = subtitle_profile.outline
        zh_shadow = en_shadow = subtitle_profile.shadow
    note_alignment = (
        9 if subtitle_profile is not None and subtitle_profile.note_anchor == "top_right" else 7
    )
    note_margin_r = subtitle_profile.note_margin_r if subtitle_profile is not None else 540

    # Independent visual-only top-left annotation style (Alignment=7, translucent dark pill box, right margin avoids webcam)
    note_fontsize = 28
    note_slot_margins = (34, 96)

    ass_header = f"""[Script Info]
Title: yt2bili-proto Chinese Dub Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ZH,{font_name},{zh_fontsize},&H00FFFFFF,&H0000FFFF,&H000A0A0A,{back_colour},-1,0,0,0,100,100,1,0,{border_style},{zh_outline},{zh_shadow},2,90,90,{zh_margin_v},1
Style: EN,{font_name},{en_fontsize},&H00DCE6F2,&H0000FFFF,&H000A0A0A,{back_colour},0,0,0,0,100,100,0,0,{border_style},{en_outline},{en_shadow},2,90,90,{en_margin_v},1
Style: NOTE,{font_name},{note_fontsize},&H00F2F4F8,&H0000FFFF,&H0012161E,&H8812161E,0,0,0,0,100,100,0.5,0,3,10,0,{note_alignment},48,{note_margin_r},{note_slot_margins[0]},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for card in cards:
        st = ms_to_ass_time(card["start_ms"])
        et = ms_to_ass_time(card["end_ms"])

        zh_clean = _escape_ass(card["zh"])
        zh_w = _text_width(card["zh"])
        if zh_w > 19.5:
            scale = max(76, int(round(19.5 / zh_w * 100)))
            zh_payload = f"{{\\fscx{scale}}}{zh_clean}"
        else:
            zh_payload = zh_clean

        events.append(f"Dialogue: 1,{st},{et},ZH,,0,0,{zh_margin_v},,{zh_payload}")

        if bilingual and card.get("en"):
            en_clean = _escape_ass(card["en"])
            en_w = _en_width(card["en"])
            if en_w > 60.0:
                scale = max(74, int(round(60.0 / en_w * 100)))
                en_payload = f"{{\\fscx{scale}}}{en_clean}"
            else:
                en_payload = en_clean
            events.append(f"Dialogue: 0,{st},{et},EN,,0,0,{en_margin_v},,{en_payload}")

    for ann in term_notes:
        st = ms_to_ass_time(ann["start_ms"])
        et = ms_to_ass_time(ann["end_ms"])
        slot = int(ann.get("slot", 0))
        margin_v = note_slot_margins[min(slot, len(note_slot_margins) - 1)]
        term_esc = _escape_ass(str(ann["term"]))
        note_esc = _escape_ass(str(ann["note"]))
        plain_display = f"注 {ann['term']}：{ann['note']}"
        disp_w = _text_width(plain_display)
        scale_tag = ""
        if disp_w > 28.0:
            scale = max(76, int(round(28.0 / disp_w * 100)))
            scale_tag = f"\\fscx{scale}"
        note_payload = (
            f"{{\\fad(180,220){scale_tag}\\b1\\c&H0080D4FF&}}注 {term_esc}"
            f"{{\\b0\\c&H00F2F4F8&}}：{note_esc}"
        )
        events.append(f"Dialogue: 2,{st},{et},NOTE,,48,{note_margin_r},{margin_v},,{note_payload}")

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    return srt_path, ass_path, cards
