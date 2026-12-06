"""Editable cues export/import, quantitative sync metrics, and review HTML generation."""

from __future__ import annotations

import html
from collections.abc import Callable
from pathlib import Path
from string import Template
from typing import Any

from ..utils import ensure_dir, ffprobe_media, ms_to_hms, read_json, write_json
from .subtitle_cards import _text_width, build_subtitle_cards

REVIEW_TEMPLATE_PATH = Path(__file__).parent / "templates" / "review.html.tpl"


def audit_policy_version() -> str:
    from ..glossary.audit import AUDIT_POLICY_VERSION as terminology
    from ..translation.coherence import AUDIT_POLICY_VERSION as coherence

    from ..source_captions import CAPTION_POLICY
    from ..translation.semantic import SEMANTIC_REVIEW_POLICY
    return f"{terminology}/{coherence}/{CAPTION_POLICY}/{SEMANTIC_REVIEW_POLICY}"


def audit_final_cues(
    cues: list[dict[str, Any]], glossary_data: dict[str, Any], *, tone=None,
    previous_cue: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Recheck adopted text from source evidence without media probes or remote calls."""
    from ..glossary.audit import audit_group_terminology
    from ..translation.coherence import check_adjacent_cue_coherence, check_group_coherence
    from ..translation.tier1 import _group_contiguous_cues

    hard, soft = [], []
    for group in _group_contiguous_cues(cues):
        en = [str(c.get("text_en") or c.get("en_clean") or "") for c in group]
        zh = [str(c.get("final_zh") or c.get("zh_initial") or "") for c in group]
        ids = [c["id"] for c in group]
        sid = group[0].get("sentence_id", ids[0])
        audit = audit_group_terminology(en, zh, glossary_data)
        _, issues = check_group_coherence(en, zh, glossary_data=glossary_data, tone=tone,
            source_windows_ms=[int(c["end_ms"]) - int(c["start_ms"]) for c in group])
        hard.extend(dict(sentence_id=sid, cue_ids=ids, reason=issue)
                    for issue in dict.fromkeys([*audit["hard_issues"], *issues]))
        soft.extend(dict(detail, sentence_id=sid, cue_ids=ids) for detail in audit["soft_warning_details"])
    sequence = [previous_cue, *cues] if previous_cue else cues
    for left, right in zip(sequence, sequence[1:]):
        _, issues = check_adjacent_cue_coherence(
            [str(c.get("text_en") or c.get("en_clean") or "") for c in (left, right)],
            [str(c.get("final_zh") or c.get("zh_initial") or "") for c in (left, right)],
            check_single_cues=False)
        for issue in issues:
            hard.append(dict(sentence_id=right.get("sentence_id", right["id"]),
                             cue_ids=[right["id"]], reason="adjacent:" + issue))
    return {"hard_violations": hard, "soft_warnings": soft}


def refresh_cached_review(
    chunk_dir: Path, glossary_data: dict[str, Any], cues: list[dict[str, Any]],
    review: dict[str, Any], identities: dict[str, Any],
) -> dict[str, Any]:
    """Refresh saved quantitative evidence and HTML using saved media metadata only."""
    from ..glossary import compute_glossary_fingerprint

    report = read_json(chunk_dir / "sync_report.json")
    generation_fp = report.get("generation_glossary_fingerprint", report.get("glossary_fingerprint"))
    report.update(identities, generation_glossary_fingerprint=generation_fp,
                  revalidated_glossary_fingerprint=compute_glossary_fingerprint(glossary_data) if not review["hard_violations"] else None,
                  audit_status="needs_review" if review["hard_violations"] else "passed",
                  glossary_fingerprint=compute_glossary_fingerprint(glossary_data),
                  term_hard_violations=review["hard_violations"], term_soft_warnings=review["soft_warnings"])
    report["sync_metrics"].update(term_hard_violations=len(review["hard_violations"]),
                                   term_soft_warnings=len(review["soft_warnings"]))
    config = report.get("config", {})
    variant = report.get("subtitle_variant", "zh_single")
    from ..subtitle_variants import CHUNK_FILENAMES
    review_source = report.get("review_source", {})
    review_html = render_review_html(
        meta={"title": report.get("video_title")}, chunk=report["chunk"], glossary_data=glossary_data,
        report=report, synced_cues=cues, cards=report.get("subtitle_cards", []),
        asr_model=config.get("asr_model", "cached"), voice=config.get("voice", "cached"),
        bgm_mode=config.get("bgm_mode", "none"), orig_head_label="原片缓存",
        orig_video_src=review_source.get("video_src", "source.mp4" if (chunk_dir / "source.mp4").is_file() else "../../full_source.mp4"),
        orig_offset_s=0 if (chunk_dir / "source.mp4").is_file() else report["chunk"]["source_start_ms"] / 1000,
        sub_src_name=CHUNK_FILENAMES[variant], bilingual_src_name=CHUNK_FILENAMES["bilingual"],
        has_bilingual_mp4=config.get("has_bilingual_mp4", False), bgm_profile=report.get("bgm_profile"),
        llm_usage=report.get("llm_usage"), audio_config=config.get("audio_mix"),
        video_encoder=config.get("video_encoder")) if "avg_fill_pct" in report["sync_metrics"] else None
    write_json(chunk_dir / "sync_report.json", report)
    if review_html is not None:
        (chunk_dir / "review.html").write_text(review_html, encoding="utf-8")
    return report

_STATUS_BADGE_CLASSES: dict[str, str] = {
    "natural": "ok",
    "homura": "ok",
    "homura-short": "ok",
    "homura-expand": "info",
    "manual": "info",
    "tempo-slow": "warn",
    "tempo-fast": "warn",
    "tempo": "warn",
    "homura+tempo": "warn",
    "underflow": "bad",
    "overflow": "bad",
    "needs_review": "bad",
}


def load_review_template() -> str:
    """Load the review HTML template resource from ``templates/review.html.tpl``."""
    return (Path(__file__).parent / "templates" / "review.html.tpl").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Human / Agent editable cues export & override loader
# ---------------------------------------------------------------------------


def write_editable_cues(
    synced_cues: list[dict[str, Any]],
    path: Path,
    *,
    overwrite: bool = False,
    reset_human_edits: bool = False,
) -> Path:
    """Write clean editable cues JSON for human/Agent review; preserve existing file unless overwrite=True."""
    from ..pipeline.runner import merge_editable_cues

    return merge_editable_cues(
        synced_cues,
        path,
        overwrite=overwrite,
        reset_human_edits=reset_human_edits,
    )


def load_editable_overrides(path: Path) -> dict[int, dict[str, Any]]:
    """Load editable cues JSON into ``{cue_id: item}`` mapping for dubbing overrides."""
    if not path.exists():
        return {}
    raw = read_json(path)
    entries = raw.get("cues") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return {}

    overrides: dict[int, dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            cid = int(item["id"])
        except (TypeError, ValueError):
            continue
        cleaned = dict(item)
        cleaned["id"] = cid
        cleaned["zh"] = str(item.get("zh") or "").strip()
        cleaned["human_locked"] = bool(item.get("human_locked", False))
        cleaned["locked"] = bool(item.get("human_locked") or item.get("locked", False))
        overrides[cid] = cleaned
    return overrides


# ---------------------------------------------------------------------------
# Cue sync metric helpers
# ---------------------------------------------------------------------------


def _cue_base_window_ms(c: dict[str, Any]) -> int:
    if c.get("base_window_ms") is not None:
        return max(1, int(c["base_window_ms"]))
    return max(1, int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)))


def _cue_fill_ratio(c: dict[str, Any]) -> float:
    if c.get("fill_ratio") is not None:
        return float(c["fill_ratio"])
    base = _cue_base_window_ms(c)
    tts = int(c.get("final_tts_ms") or max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0))))
    return round(tts / max(1, base), 3)


def _cue_is_underflow(c: dict[str, Any]) -> bool:
    if "timing_underflow" in c:
        return bool(c["timing_underflow"])
    if c.get("sync_status") == "underflow":
        return True
    base = _cue_base_window_ms(c)
    tts = int(c.get("final_tts_ms") or max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0))))
    underflow_ms = int(c.get("underflow_ms", max(0, base - tts)))
    return _cue_fill_ratio(c) < 0.82 and underflow_ms > 500


def _cue_needs_review(c: dict[str, Any]) -> bool:
    return bool(c.get("needs_review")) or str(c.get("sync_status") or "") == "needs_review"


def _cue_boundary_slid_ms(c: dict[str, Any]) -> int:
    try:
        return int(c.get("boundary_slid_ms") or 0)
    except (TypeError, ValueError):
        return 0


# ---------------------------------------------------------------------------
# Review HTML rendering & quantitative sync report
# ---------------------------------------------------------------------------


def _build_cue_rows_html(
    synced_cues: list[dict[str, Any]],
    cards: list[dict[str, Any]],
) -> str:
    cards_by_cue: dict[int, list[dict[str, Any]]] = {}
    for card in cards:
        cards_by_cue.setdefault(int(card.get("cue_id", 0)), []).append(card)

    rows_html: list[str] = []
    for c in synced_cues:
        cid = int(c["id"])
        status = str(c.get("sync_status") or "natural")
        needs_review = _cue_needs_review(c)
        infeasible_reason = str(c.get("infeasible_reason") or "").strip()
        badge_cls = "bad" if needs_review else _STATUS_BADGE_CLASSES.get(status, "warn")

        group_pill_html = ""
        sent_id = c.get("sentence_id")
        try:
            g_size = int(c.get("group_size") or 1)
            g_idx = int(c.get("group_index") or 0)
        except (TypeError, ValueError):
            g_size, g_idx = 1, 0
        if sent_id is not None and str(sent_id).strip() != "" and g_size > 1:
            group_pill_html = (
                f"<div class='sub'><span class='gpill'>G{html.escape(str(sent_id))} · {g_idx + 1}/{g_size}</span></div>"
            )

        slid_ms = _cue_boundary_slid_ms(c)
        slid_html = f"<div class='sub muted'>滑界 {slid_ms:+d}ms</div>" if slid_ms != 0 else ""

        review_extra_html = ""
        if needs_review and status != "needs_review":
            review_extra_html += "<div class='sub'><span class='badge bad'>needs_review</span></div>"
        if infeasible_reason:
            review_extra_html += f"<div class='sub review-reason'>{html.escape(infeasible_reason)}</div>"

        en_clean = str(c.get("en_clean") or c.get("text_en") or "")
        text_en = str(c.get("text_en") or "")
        en_raw_note = (
            f"<div class='sub'>ASR 原稿：{html.escape(text_en)}</div>"
            if text_en and text_en != en_clean
            else ""
        )

        zh_draft = str(c.get("zh_draft") or "")
        zh_initial = str(c.get("zh_initial") or "")
        final_zh = str(c.get("final_zh") or zh_initial)

        stage_parts: list[str] = []
        if zh_draft and zh_draft != zh_initial:
            stage_parts.append(f"<div class='sub'><span class='stag'>初译</span> {html.escape(zh_draft)}</div>")
        if zh_initial and zh_initial != final_zh:
            lbl = "反思润色" if zh_draft else "初译/润色"
            stage_parts.append(f"<div class='sub'><span class='stag'>{lbl}</span> {html.escape(zh_initial)}</div>")
        elif zh_draft and zh_draft == zh_initial and zh_initial == final_zh:
            stage_parts.append("<div class='sub muted'>初译 → 反思润色 → 最终定稿一致</div>")

        fill_pct = round(_cue_fill_ratio(c) * 100.0, 1)
        if 85.0 <= fill_pct <= 108.0:
            fill_cls = "ok"
        elif 78.0 <= fill_pct < 85.0 or 108.0 < fill_pct <= 115.0:
            fill_cls = "warn"
        else:
            fill_cls = "bad"

        base_ms = _cue_base_window_ms(c)
        allowed_ms = int(c.get("allowed_window_ms", base_ms))
        final_tts_ms = int(
            c.get("final_tts_ms", max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0))))
        )
        tempo = float(c.get("applied_tempo", 1.0))

        cue_cards = cards_by_cue.get(cid, [])
        card_html_parts: list[str] = []
        for card in cue_cards:
            c_zh_w = float(card.get("zh_width", _text_width(str(card.get("zh", "")))))
            w_warn = " card-warn" if c_zh_w > 19.5 else ""
            en_line = (
                f"<div class='card-en'>{html.escape(str(card['en']))} <span class='muted'>({card.get('en_width', 0)}c)</span></div>"
                if card.get("en")
                else ""
            )
            card_html_parts.append(
                f"<div class='subcard{w_warn}'>"
                f"<span class='mono card-ts'>[{card['start_ms']}→{card['end_ms']}ms]</span> "
                f"<span class='card-zh'>{html.escape(str(card['zh']))}</span> "
                f"<span class='muted'>({c_zh_w}字)</span>"
                f"{en_line}</div>"
            )
        cards_cell = "".join(card_html_parts) if card_html_parts else "<span class='muted'>—</span>"

        act_s = int(c.get("actual_start_ms", c.get("start_ms", 0)))
        act_e = int(c.get("actual_end_ms", c.get("end_ms", 0)))
        orig_s = int(c.get("start_ms", act_s))
        orig_e = int(c.get("end_ms", act_e))

        rows_html.append(
            f"""<tr{" class='row-review'" if needs_review else ""}>
              <td class="mono">{cid}{group_pill_html}</td>
              <td class="mono"><a href="javascript:void(0)" class="ts-link" onclick="seekBoth({act_s})" title="点击跳转同步播放">{ms_to_hms(act_s)}<br>→ {ms_to_hms(act_e)}</a><div class="sub muted">原 {orig_s}→{orig_e}ms</div>{slid_html}</td>
              <td>{html.escape(en_clean)}{en_raw_note}</td>
              <td><strong>{html.escape(final_zh)}</strong>{"".join(stage_parts)}</td>
              <td>{cards_cell}</td>
              <td class="mono"><span class="badge {fill_cls}">{fill_pct:.1f}%</span><div class="sub">{final_tts_ms} / {base_ms} ms<br>允许 {allowed_ms} ms</div></td>
              <td class="mono">{tempo:.2f}x</td>
              <td><span class="badge {badge_cls}">{html.escape(status)}</span>{review_extra_html}</td>
            </tr>"""
        )
    return "".join(rows_html)


def render_review_html(
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    report: dict[str, Any],
    synced_cues: list[dict[str, Any]],
    cards: list[dict[str, Any]],
    asr_model: str,
    voice: str,
    bgm_mode: str,
    orig_head_label: str,
    orig_video_src: str,
    orig_offset_s: float,
    sub_src_name: str,
    bilingual_src_name: str = "",
    has_bilingual_mp4: bool = False,
    bgm_profile: dict[str, Any] | None = None,
    llm_usage: dict[str, Any] | None = None,
    video_encoder: str | dict[str, Any] | None = None,
    audio_config: dict[str, Any] | None = None,
) -> str:
    """Render the self-contained Chunk review HTML document from ``templates/review.html.tpl``."""
    term_entries_map = glossary_data.get("term_entries") if isinstance(glossary_data.get("term_entries"), dict) else {}
    glossary_pill_parts: list[str] = []
    for k, v in (glossary_data.get("glossary") or {}).items():
        ent = term_entries_map.get(k) if isinstance(term_entries_map, dict) else None
        note_str = str(ent.get("note") or "").strip() if isinstance(ent, dict) else ""
        note_suffix = f" <span class='muted'>[译注: {html.escape(note_str)}]</span>" if note_str else ""
        glossary_pill_parts.append(
            f"<span class='pill'><b>{html.escape(str(k))}</b> → {html.escape(str(v))}{note_suffix}</span>"
        )
    glossary_pills = "".join(glossary_pill_parts)

    term_notes_list = list(report.get("term_annotations") or [])
    term_notes_html = ""
    if term_notes_list:
        note_items = "".join(
            f"<span class='pill'><a href='javascript:void(0)' class='ts-link' onclick='seekBoth({int(a['start_ms'])})'>{ms_to_hms(int(a['start_ms']))}</a> "
            f"<b>注 {html.escape(str(a['term']))}</b>：{html.escape(str(a['note']))}</span>"
            for a in term_notes_list
        )
        term_notes_html = (
            f"<div class='glossary-sec-info'>本批画面 ASS 视觉译注（共 {len(term_notes_list)} 条，仅视觉浮层不朗读）：</div>"
            f"<div>{note_items}</div>"
        )

    term_conflicts_list = list(report.get("term_conflicts") or [])
    term_conflicts_html = ""
    if term_conflicts_list:
        conf_items = "".join(
            f"<span class='pill pill-warn'><b>{html.escape(str(cf.get('source', '')))}</b>: "
            f"锁定 {html.escape(str(cf.get('canonical_target', '')))} ≠ 冲突提案 {html.escape(str(cf.get('conflicting_target', '')))}</span>"
            for cf in term_conflicts_list
        )
        term_conflicts_html = (
            "<div class='glossary-sec-warn'>术语冲突记录（已保留主表锁定译法，供复核）：</div>"
            f"<div>{conf_items}</div>"
        )

    tier1_repairs_list = list(report.get("tier1_term_repairs") or [])
    tier1_repair_cnt = sum(1 for r in tier1_repairs_list if r.get("accepted", True))
    tier1_repairs_html = ""
    if tier1_repairs_list:
        rep_items = "".join(
            f"<span class='pill pill-info'>G{html.escape(str(r.get('sentence_id', '')))} "
            f"({html.escape(', '.join(str(x) for x in (r.get('issues') or [])))}): "
            f"{'已修复' if r.get('accepted', True) else '未采纳'}</span>"
            for r in tier1_repairs_list
        )
        tier1_repairs_html = (
            f"<div class='glossary-sec-info'>Tier-1 术语自动修复记录（共 {len(tier1_repairs_list)} 组，采纳 {tier1_repair_cnt} 组）：</div>"
            f"<div>{rep_items}</div>"
        )

    term_hard_violations_list = list(report.get("term_hard_violations") or [])
    hard_violations_html = ""
    if term_hard_violations_list:
        hv_items = "".join(
            f"<span class='pill pill-bad'>G{html.escape(str(hv.get('sentence_id', '')))}: "
            f"{html.escape(str(hv.get('reason', '')))}</span>"
            for hv in term_hard_violations_list
        )
        hard_violations_html = (
            f"<div class='glossary-sec-bad'>终稿硬性术语违规（共 {len(term_hard_violations_list)} 项，需复核清零）：</div>"
            f"<div>{hv_items}</div>"
        )

    term_soft_warnings_list = list(report.get("term_soft_warnings") or [])
    soft_warnings_html = ""
    if term_soft_warnings_list:
        sw_items = "".join(
            f"<span class='pill pill-warn'>G{html.escape(str(sw.get('sentence_id', '')))}: "
            f"{html.escape(str(sw.get('source', '')))} → 期望 {html.escape(str(sw.get('target', '')))}</span>"
            for sw in term_soft_warnings_list
        )
        soft_warnings_html = (
            f"<div class='glossary-sec-warn'>软性术语提示（共 {len(term_soft_warnings_list)} 条，时长改写允许词性转换）：</div>"
            f"<div>{sw_items}</div>"
        )

    m = report["sync_metrics"]
    fill_card_cls = "val-ok" if m["avg_fill_pct"] >= 85.0 else ("val-warn" if m["avg_fill_pct"] >= 75.0 else "val-bad")
    underflow_card_cls = "val-ok" if m["underflow_cues"] == 0 else "val-bad"
    width_card_cls = "val-ok" if m["max_zh_card_width"] <= 19.5 else "val-warn"

    bgm_meta_str = ""
    if bgm_profile:
        bgm_meta_str = (
            f" | BGM检测: bg={bgm_profile.get('bg_rms_db', 'N/A')}dB / "
            f"ratio={bgm_profile.get('bg_to_speech_db', 'N/A')}dB → "
            f"{html.escape(str(bgm_profile.get('recommended_mode', bgm_mode)))}"
        )

    enc_meta_str = ""
    if video_encoder:
        enc_label = (
            f"{video_encoder.get('name')} ({video_encoder.get('codec')})"
            if isinstance(video_encoder, dict)
            else str(video_encoder)
        )
        enc_meta_str = f" | Encoder: {html.escape(enc_label)}"

    audio_meta_str = ""
    if audio_config is not None:
        audio_summary = (
            f"Audio mix: {audio_config.get('preset', 'custom')} "
            f"(dub={audio_config.get('dub_weight')}, orig={audio_config.get('orig_weight')}, "
            f"bgm={audio_config.get('bgm_weight')}; release={audio_config.get('duck_release_ms')}ms; "
            f"vocal EQ={audio_config.get('orig_vocal_cut_db')}dB; {audio_config.get('target_lufs')} LUFS)"
        )
        audio_meta_str = f" | {html.escape(audio_summary)}"

    llm_card_html = ""
    if isinstance(llm_usage, dict):
        tot_calls = int(llm_usage.get("total_calls", 0))
        tot_lat = float(llm_usage.get("total_latency_s", 0.0))
        by_tier = llm_usage.get("by_tier") or {}
        tier_parts = [f"{html.escape(str(k))}:{int(v)}" for k, v in by_tier.items()]
        tier_desc = " · ".join(tier_parts) if tier_parts else "缓存命中 (0 次新增)"
        llm_card_cls = "val-ok" if tot_calls <= 6 else ("val-warn" if tot_calls <= 14 else "")
        llm_card_html = (
            f"<div class='card'><div class='k'>LLM 调用账单</div>"
            f"<div class='v {llm_card_cls}'>{tot_calls} 次 ({tot_lat:.1f}s)</div>"
            f"<div class='s'>{tier_desc}</div></div>"
        )

    review_alert_card_html = ""
    if m["needs_review_cues"] > 0:
        review_alert_card_html = (
            f"<div class='card card-alert'><div class='k'>待人工复核 (needs_review)</div>"
            f"<div class='v val-bad'>{m['needs_review_cues']} 句</div>"
            f"<div class='s'>存在无法自动达标/连贯性告警句，请重点核对</div></div>"
        )

    hard_violation_card_html = ""
    if m["term_hard_violations"] > 0:
        hard_violation_card_html = (
            f"<div class='card card-alert'><div class='k'>硬性术语违规 (term_hard_violations)</div>"
            f"<div class='v val-bad'>{m['term_hard_violations']} 项</div>"
            f"<div class='s'>终稿存在硬性锁定术语漂移或括号泄漏，需复核</div></div>"
        )

    slid_sub_str = f" · 滑界 {m['boundary_slid_cues']} 句" if m["boundary_slid_cues"] > 0 else ""

    toggle_html = ""
    if has_bilingual_mp4:
        toggle_html = (
            "<div class='player-toggle'>"
            f"<button id='btnSingle' class='tab-btn active' onclick=\"switchDubTrack('{html.escape(sub_src_name)}','btnSingle')\">单语 1 行版 ({html.escape(sub_src_name)})</button>"
            f"<button id='btnBilingual' class='tab-btn' onclick=\"switchDubTrack('{html.escape(bilingual_src_name)}','btnBilingual')\">中英 2 行版 ({html.escape(bilingual_src_name)})</button>"
            "</div>"
        )

    human_warnings = list(report.get("human_edit_warnings") or [])
    human_warnings_html = ""
    if human_warnings:
        items_html = "".join(
            f"<li>Cue {w['cue_id']}: {html.escape(str(w['source']))} requires "
            f"{html.escape(str(w['target']))}; retained human text: {html.escape(str(w['human_zh']))}</li>"
            for w in human_warnings
        )
        human_warnings_html = (
            f"<section class='human-edit-warnings'><h2>Human-locked Glossary warnings</h2><ul>{items_html}</ul></section>\n"
        )

    media_info = report["media"]
    template = Template(load_review_template())
    return template.substitute(
        chunk_title=html.escape(str(chunk.get("title", ""))),
        video_title=html.escape(str(meta.get("title", ""))),
        chunk_id=html.escape(str(chunk.get("chunk_id", ""))),
        source_start_hms=ms_to_hms(int(chunk.get("source_start_ms") or 0)),
        source_end_hms=ms_to_hms(int(chunk.get("source_end_ms") or 0)),
        asr_model=html.escape(asr_model),
        voice=html.escape(voice),
        bgm_mode=html.escape(bgm_mode),
        bgm_meta_str=bgm_meta_str,
        audio_meta_str=audio_meta_str,
        enc_meta_str=enc_meta_str,
        src_delta_ms=media_info["source_vs_output_delta_ms"],
        av_delta_ms=media_info["sub_av_delta_ms"],
        fill_card_cls=fill_card_cls,
        avg_fill_pct=m["avg_fill_pct"],
        min_fill_pct=m["min_fill_pct"],
        cue_count=m["cue_count"],
        underflow_card_cls=underflow_card_cls,
        underflow_cues=m["underflow_cues"],
        overflow_cues=m["overflow_cues"],
        overlap_cues=m["overlap_cues"],
        truncated_tail_cues=m["truncated_tail_cues"],
        homura_rewritten_cues=m["homura_rewritten_cues"],
        slid_sub_str=slid_sub_str,
        avg_tempo=m["avg_tempo"],
        max_tempo=m["max_tempo"],
        pct_no_speedup=m["pct_no_speedup"],
        pct_within_1_15x=m["pct_within_1_15x"],
        width_card_cls=width_card_cls,
        single_line_card_count=m["single_line_card_count"],
        max_zh_card_width=m["max_zh_card_width"],
        review_alert_card_html=review_alert_card_html,
        hard_violation_card_html=hard_violation_card_html,
        llm_card_html=llm_card_html,
        orig_head_label=html.escape(orig_head_label),
        orig_video_src=html.escape(orig_video_src),
        sub_src_name=html.escape(sub_src_name),
        toggle_html=toggle_html,
        glossary_scope=html.escape(str(report.get("glossary_scope") or "chunk_local")),
        glossary_frozen_badge=" · 已冻结" if report.get("glossary_frozen") else "",
        glossary_fingerprint=html.escape(str(report.get("glossary_fingerprint") or "")),
        glossary_style=html.escape(str(glossary_data.get("style", ""))),
        glossary_pills=glossary_pills,
        term_notes_html=term_notes_html,
        hard_violations_html=hard_violations_html,
        tier1_repairs_html=tier1_repairs_html,
        soft_warnings_html=soft_warnings_html,
        term_conflicts_html=term_conflicts_html,
        rows_html=_build_cue_rows_html(synced_cues, cards),
        orig_offset_s=f"{orig_offset_s:.3f}",
        human_warnings_html=human_warnings_html,
    )


def verify_and_build_review_html(
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    synced_cues: list[dict[str, Any]],
    source_video: Path,
    clean_mp4: Path,
    sub_mp4: Path,
    chunk_dir: Path,
    bgm_mode: str,
    voice: str,
    asr_model: str,
    subtitle_cards: list[dict[str, Any]] | None = None,
    term_annotations: list[dict[str, Any]] | None = None,
    bgm_profile: dict[str, Any] | None = None,
    bilingual_mp4: Path | None = None,
    bilingual: bool = False,
    llm_usage: dict[str, Any] | None = None,
    video_encoder: str | dict[str, Any] | None = None,
    audio_config: dict[str, Any] | None = None,
    tier1_term_repairs: list[dict[str, Any]] | None = None,
    subtitle_variant: str | None = None,
    source_info_override: dict[str, Any] | None = None,
    ffprobe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Compute quantitative A/V sync report and generate upgraded self-contained browser review.html."""
    from ..subtitle_variants import CHUNK_FILENAMES

    probe_media = ffprobe_fn or ffprobe_media
    variant = subtitle_variant or ("bilingual" if bilingual else "zh_single")
    if variant not in CHUNK_FILENAMES:
        raise ValueError(f"Invalid subtitle_variant: {variant!r}")
    ensure_dir(chunk_dir)
    src_info = dict(source_info_override) if source_info_override is not None else probe_media(source_video)
    if (
        source_info_override is None
        and source_video.name != "source.mp4"
        and chunk.get("source_start_ms") is not None
        and chunk.get("source_end_ms") is not None
    ):
        planned_chunk_ms = max(1, int(chunk["source_end_ms"]) - int(chunk["source_start_ms"]))
        if int(src_info.get("duration_ms") or 0) > planned_chunk_ms + 250:
            src_info["duration_ms"] = planned_chunk_ms
    clean_info = probe_media(clean_mp4) if clean_mp4.exists() else src_info
    sub_info = probe_media(sub_mp4)
    has_bilingual_mp4 = bool(bilingual_mp4 and bilingual_mp4.exists())
    bilingual_info = probe_media(bilingual_mp4) if has_bilingual_mp4 and bilingual_mp4 is not None else None

    cards = (
        list(subtitle_cards)
        if subtitle_cards is not None
        else ([] if variant == "none" else build_subtitle_cards(synced_cues, bilingual=bilingual))
    )

    n = max(1, len(synced_cues))
    tempos = [float(c.get("applied_tempo", 1.0)) for c in synced_cues]
    fill_pcts = [round(_cue_fill_ratio(c) * 100.0, 1) for c in synced_cues]
    natural_cnt = sum(1 for c in synced_cues if float(c.get("applied_tempo", 1.0)) <= 1.01)
    comfort_cnt = sum(1 for c in synced_cues if float(c.get("applied_tempo", 1.0)) <= 1.15)
    homura_cnt = sum(1 for c in synced_cues if c.get("used_homura"))
    overflow_cnt = sum(1 for c in synced_cues if c.get("timing_overflow"))
    underflow_cnt = sum(1 for c in synced_cues if _cue_is_underflow(c))
    overlap_cnt = sum(1 for c in synced_cues if int(c.get("overlap_ms", 0)) > 0)
    trunc_cnt = sum(1 for c in synced_cues if int(c.get("truncated_tail_ms", 0)) > 0)
    needs_review_cnt = sum(1 for c in synced_cues if _cue_needs_review(c))
    boundary_slid_cnt = sum(1 for c in synced_cues if abs(_cue_boundary_slid_ms(c)) > 0)

    avg_fill_pct = round(sum(fill_pcts) / len(fill_pcts), 1) if fill_pcts else 0.0
    min_fill_pct = round(min(fill_pcts), 1) if fill_pcts else 0.0
    max_zh_card_width = round(
        max((float(card.get("zh_width", _text_width(str(card.get("zh", ""))))) for card in cards), default=0.0),
        2,
    )

    av_delta_ms = abs(
        (sub_info["video_duration_ms"] or sub_info["duration_ms"])
        - (sub_info["audio_duration_ms"] or sub_info["duration_ms"])
    )
    src_delta_ms = abs(sub_info["duration_ms"] - src_info["duration_ms"])

    media_summary: dict[str, Any] = {
        "source_duration_ms": src_info["duration_ms"],
        "clean_duration_ms": clean_info["duration_ms"],
        "sub_duration_ms": sub_info["duration_ms"],
        "sub_av_delta_ms": av_delta_ms,
        "source_vs_output_delta_ms": src_delta_ms,
        "resolution": f"{sub_info['width']}x{sub_info['height']}",
        "fps": sub_info["fps"],
    }
    if bilingual_info is not None:
        media_summary["bilingual_duration_ms"] = bilingual_info["duration_ms"]

    term_notes_list = list(term_annotations or [])
    term_conflicts_list = list(glossary_data.get("term_conflicts") or [])
    tier1_repairs_list = list(tier1_term_repairs or [])
    tier1_repair_cnt = sum(1 for r in tier1_repairs_list if r.get("accepted", True))

    glossary_scope = str(glossary_data.get("scope") or "chunk_local")
    glossary_frozen = bool(glossary_data.get("frozen", False))

    term_soft_warnings_list: list[dict[str, Any]] = []
    term_hard_violations_list: list[dict[str, Any]] = []
    if glossary_data:
        from ..translator import audit_group_terminology, compute_glossary_fingerprint

        glossary_fingerprint = compute_glossary_fingerprint(glossary_data)
        grouped_cues: list[list[dict[str, Any]]] = []
        for c in synced_cues:
            sid = c.get("sentence_id") if c.get("sentence_id") is not None else c.get("id")
            if grouped_cues and (
                grouped_cues[-1][0].get("sentence_id")
                if grouped_cues[-1][0].get("sentence_id") is not None
                else grouped_cues[-1][0].get("id")
            ) == sid:
                grouped_cues[-1].append(c)
            else:
                grouped_cues.append([c])
        for g_cues in grouped_cues:
            sid = g_cues[0].get("sentence_id") if g_cues[0].get("sentence_id") is not None else g_cues[0].get("id")
            g_en = [str(c.get("en_clean") or c.get("text_en") or "") for c in g_cues]
            g_zh = [str(c.get("final_zh") or c.get("zh_initial") or c.get("zh_draft") or "") for c in g_cues]
            audit = audit_group_terminology(g_en, g_zh, glossary_data)
            cue_ids = [int(c["id"]) for c in g_cues if "id" in c]
            for h_iss in audit.get("hard_issues") or []:
                term_hard_violations_list.append(
                    {
                        "sentence_id": sid,
                        "cue_ids": cue_ids,
                        "reason": h_iss,
                    }
                )
            for det in audit.get("soft_warning_details") or []:
                term_soft_warnings_list.append(
                    {
                        "sentence_id": sid,
                        "cue_ids": cue_ids,
                        "source": det["source"],
                        "target": det["target"],
                        "reason": det["reason"],
                    }
                )
    else:
        from ..translator import compute_glossary_fingerprint

        glossary_fingerprint = compute_glossary_fingerprint(None)

    report: dict[str, Any] = {
        "video_title": meta.get("title"),
        "chunk": chunk,
        "subtitle_variant": variant,
        "subtitle_variants": [variant, "bilingual"] if has_bilingual_mp4 and variant == "zh_single" else [variant],
        "config": {
            "asr_model": asr_model,
            "voice": voice,
            "bgm_mode": bgm_mode,
            "bilingual": bilingual,
            "subtitle_variant": variant,
            "has_bilingual_mp4": has_bilingual_mp4,
            "video_encoder": video_encoder,
        },
        "media": media_summary,
        "bgm_profile": bgm_profile,
        "llm_usage": llm_usage,
        "glossary_scope": glossary_scope,
        "glossary_frozen": glossary_frozen,
        "glossary_fingerprint": glossary_fingerprint,
        "tier1_term_repairs": tier1_repairs_list,
        "term_hard_violations": term_hard_violations_list,
        "term_soft_warnings": term_soft_warnings_list,
        "sync_metrics": {
            "cue_count": len(synced_cues),
            "avg_tempo": round(sum(tempos) / n, 3),
            "max_tempo": round(max(tempos) if tempos else 1.0, 3),
            "min_tempo": round(min(tempos) if tempos else 1.0, 3),
            "pct_no_speedup": round(natural_cnt * 100.0 / n, 1),
            "pct_within_1_15x": round(comfort_cnt * 100.0 / n, 1),
            "avg_fill_pct": avg_fill_pct,
            "min_fill_pct": min_fill_pct,
            "underflow_cues": underflow_cnt,
            "homura_rewritten_cues": homura_cnt,
            "overflow_cues": overflow_cnt,
            "overlap_cues": overlap_cnt,
            "truncated_tail_cues": trunc_cnt,
            "needs_review_cues": needs_review_cnt,
            "boundary_slid_cues": boundary_slid_cnt,
            "single_line_card_count": len(cards),
            "max_zh_card_width": max_zh_card_width,
            "term_note_count": len(term_notes_list),
            "term_conflict_count": len(term_conflicts_list),
            "tier1_term_repairs": tier1_repair_cnt,
            "term_hard_violations": len(term_hard_violations_list),
            "term_soft_warnings": len(term_soft_warnings_list),
            "glossary_scope": glossary_scope,
            "bgm_profile": bgm_profile,
        },
        "term_annotations": term_notes_list,
        "term_conflicts": term_conflicts_list,
        "subtitle_cards": cards,
        "cues": synced_cues,
    }
    if audio_config is not None:
        report["config"]["audio_mix"] = dict(audio_config)
    from ..pipeline.runner import human_glossary_warnings

    human_warnings = human_glossary_warnings(synced_cues, glossary_data)
    report["human_edit_warnings"] = human_warnings
    sub_src_name = sub_mp4.name
    bilingual_src_name = bilingual_mp4.name if has_bilingual_mp4 and bilingual_mp4 is not None else ""
    if (chunk_dir / "source.mp4").exists():
        orig_video_src = "source.mp4"
        orig_offset_s = 0.0
        orig_head_label = "原片切片 (source.mp4)"
    else:
        c_start_ms = max(0, int(chunk.get("source_start_ms") or 0))
        c_end_ms = max(
            c_start_ms + 100,
            int(chunk.get("source_end_ms") or (c_start_ms + int(src_info.get("duration_ms") or 1000))),
        )
        orig_offset_s = c_start_ms / 1000.0
        job_full_src = chunk_dir.parent.parent / "full_source.mp4"
        try:
            same_job_full = job_full_src.exists() and source_video.resolve() == job_full_src.resolve()
        except OSError:
            same_job_full = False
        rel_src = "../../full_source.mp4" if same_job_full else source_video.resolve().as_uri()
        orig_video_src = f"{rel_src}#t={orig_offset_s:.3f},{c_end_ms / 1000.0:.3f}"
        orig_head_label = f"原片直读 ({source_video.name} @ {ms_to_hms(c_start_ms)})"

    report["review_source"] = {"video_src": orig_video_src, "offset_s": orig_offset_s, "label": orig_head_label}
    write_json(chunk_dir / "sync_report.json", report)
    review_html = render_review_html(
        meta=meta,
        chunk=chunk,
        glossary_data=glossary_data,
        report=report,
        synced_cues=synced_cues,
        cards=cards,
        asr_model=asr_model,
        voice=voice,
        bgm_mode=bgm_mode,
        orig_head_label=orig_head_label,
        orig_video_src=orig_video_src,
        orig_offset_s=orig_offset_s,
        sub_src_name=sub_src_name,
        bilingual_src_name=bilingual_src_name,
        has_bilingual_mp4=has_bilingual_mp4,
        bgm_profile=bgm_profile,
        llm_usage=llm_usage,
        video_encoder=video_encoder,
        audio_config=audio_config,
    )
    review_path = chunk_dir / "review.html"
    review_path.write_text(review_html, encoding="utf-8")
    return report, review_path
