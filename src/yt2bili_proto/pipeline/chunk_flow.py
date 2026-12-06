"""Chunk execution, human-edit protection, dub/mix/render, and multi-chunk orchestration."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict
import os
from pathlib import Path
import time
from typing import Any

from ..config import AudioMixConfig, LLMConfig, RuntimeConfig
from ..llm import LLMCallTracker
from ..profiles import SubtitleProfileConfig, sanitize_channel_for_report
from ..utils import read_json, write_json
from .deps import (
    PipelineDependencies,
    _call_with_optional_deps,
    _record_stage_failure,
    _resolve_cli_audio_config,
    _resolve_cli_llm_configs,
    _resolve_cli_runtime,
    _supported_kwargs,
    _with_runtime_args,
    execute_stage,
    resolve_deps,
)
from .manifest import JobManifest, StageSpec, input_fingerprint
from .cache import (
    layout_config,
    repair_cached_final_cues,
    revalidate_cached_chunk,
    save_chunk_identities,
    saved_chunk_config,
    translation_config,
)
from .source_download import FullSourceDownload
from .captions import acquire_job_caption, caption_identity, chunk_caption, summarize_job_caption
from .pass0_flow import (
    ChunkPrefetcher,
    resolve_pass0_prelim_state,
    run_pass0_global_blueprint,
)
from .plan_flow import _resolve_chunk_target, _resolve_full_source_path
from .registries import (
    AudioMixer,
    SubtitleStyler,
    audio_mixer_registry,
    subtitle_styler_registry,
    timing_rewriter_registry,
)

def protect_human_edits(
    path: Path,
    baseline: list[dict[str, Any]],
    drafts: list[dict[str, Any]] = (),
    *,
    reset: bool = False,
) -> dict[int, dict[str, Any]]:
    """Upgrade legacy diff-detected edits to explicit human_locked provenance."""
    if reset or not path.exists():
        return {}
    raw = read_json(path)
    items = raw.get("cues", []) if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise ValueError("cues_editable.json must contain a Cue array")
    by_id = {int(c["id"]): c for c in baseline}
    draft_by_id = {int(c["id"]): c for c in drafts}
    locked = {}
    changed = False
    for item in items:
        cid = int(item["id"])
        ref = by_id.get(cid) or draft_by_id.get(cid)
        text = str(item.get("zh", "")).strip()
        original = str(
            (ref or {}).get("final_zh")
            or (ref or {}).get("zh_initial")
            or (ref or {}).get("zh_draft")
            or ""
        ).strip()
        english = str(item.get("en_clean", "")).strip()
        original_en = str(
            (ref or {}).get("en_clean") or (ref or {}).get("text_en") or ""
        ).strip()
        manual = bool(item.get("human_locked") or item.get("locked")) or (
            ref is not None
            and (
                text != original
                or english != original_en
                or item.get("speaker_id") != ref.get("speaker_id")
            )
        )
        if (ref and ref.get("agent_repaired") and not item.get("human_locked") and not item.get("locked")
            and text == original and english == original_en and item.get("speaker_id") == ref.get("speaker_id")):
            manual = False
        if manual:
            changed |= item.get("human_locked") is not True
            item["human_locked"] = True
            locked[cid] = dict(item)
        if item.get("speaker_id") is not None and not isinstance(
            item["speaker_id"], str
        ):
            raise ValueError("Cue speaker_id must be a string or null")
    if changed:
        write_json(path, raw)
    return locked


def merge_editable_cues(
    cues: list[dict[str, Any]],
    path: Path,
    *,
    overwrite: bool = False,
    reset_human_edits: bool = False,
) -> Path:
    baseline_path = path.parent / "synced_cues_auto.json"
    baseline = read_json(baseline_path) if baseline_path.exists() else cues
    locked = protect_human_edits(path, baseline, cues, reset=reset_human_edits)
    if path.exists() and not overwrite and not reset_human_edits:
        return path
    items = []
    for cue in cues:
        cid = int(cue["id"])
        item = {
            "id": cid,
            "start_ms": int(cue.get("start_ms", cue.get("actual_start_ms", 0))),
            "end_ms": int(cue.get("end_ms", cue.get("actual_end_ms", 0))),
            "en_clean": str(cue.get("en_clean") or cue.get("text_en") or ""),
            "zh": str(cue.get("final_zh") or cue.get("zh_initial") or ""),
            "locked": False,
            "human_locked": False,
            "speaker_id": cue.get("speaker_id"),
            "note": str(cue.get("sync_status") or ""),
        }
        items.append({**item, **locked[cid]} if cid in locked else item)
    # Keep locked entries even when a new ASR segmentation omits their id; surface
    # them for review rather than silently deleting the user's work.
    ids = {item["id"] for item in items}
    items.extend(item for cid, item in locked.items() if cid not in ids)
    write_json(path, items)
    return path


def human_glossary_warnings(
    cues: list[dict[str, Any]], glossary_data: dict[str, Any]
) -> list[dict[str, Any]]:
    from ..translator import match_terms_in_text, _target_present_in_zh

    warnings = []
    for cue in cues:
        if not cue.get("human_locked"):
            continue
        zh = str(cue.get("final_zh") or cue.get("zh") or cue.get("zh_initial") or "")
        terms = match_terms_in_text(
            str(cue.get("en_clean") or cue.get("text_en") or ""), glossary_data
        )
        for term in terms:
            if term.get("strictness") == "hard" and not _target_present_in_zh(
                str(term["target"]), zh
            ):
                warnings.append(
                    {
                        "code": "human_locked_hard_glossary_conflict",
                        "cue_id": int(cue["id"]),
                        "source": term["source"],
                        "target": term["target"],
                        "human_zh": zh,
                        "severity": "warning",
                    }
                )
    return warnings


def _resolve_chunk_media_artifact(job_dir: Path, chunk_dir: Path) -> Path:
    """Return source.mp4 when pre-sliced, or source_meta.json when direct-seeking from full/local source."""
    sliced = chunk_dir / "source.mp4"
    if sliced.is_file():
        return sliced
    meta_marker = chunk_dir / "source_meta.json"
    if meta_marker.is_file():
        return meta_marker
    full_cand = job_dir / "full_source.mp4"
    if full_cand.is_file() and full_cand.stat().st_size > 100_000:
        return meta_marker
    meta_path = job_dir / "meta.json"
    if meta_path.is_file():
        try:
            meta_raw = read_json(meta_path)
            if (
                isinstance(meta_raw, dict)
                and meta_raw.get("source_type") == "local"
                and meta_raw.get("source")
                and Path(meta_raw["source"]).is_file()
            ):
                return meta_marker
        except Exception:
            pass
    return sliced


def _compute_scaled_chunk_src_info(
    raw_info: dict[str, Any],
    chunk: dict[str, Any],
    *,
    max_height: int = 1080,
) -> tuple[dict[str, Any], int, int]:
    """Derive chunk-scoped src_info, start_ms, and duration_ms from a full/local source probe."""
    start_ms = max(0, int(chunk.get("source_start_ms", 0)))
    planned_end = int(
        chunk.get("source_end_ms")
        or (start_ms + int(chunk.get("duration_ms") or raw_info.get("duration_ms") or 1000))
    )
    full_dur = int(raw_info.get("duration_ms") or 0)
    end_ms = min(planned_end, full_dur) if full_dur > start_ms else planned_end
    dur_ms = max(1, end_ms - start_ms)

    width = int(raw_info.get("width") or 1920)
    height = int(raw_info.get("height") or 1080)
    if max_height and int(max_height) > 0 and height > int(max_height):
        scale_ratio = int(max_height) / float(height)
        width = max(2, int(round(width * scale_ratio / 2.0)) * 2)
        height = max(2, (int(max_height) // 2) * 2)

    scoped = dict(raw_info)
    scoped["duration_ms"] = dur_ms
    scoped["video_duration_ms"] = dur_ms
    scoped["audio_duration_ms"] = dur_ms if raw_info.get("has_audio", True) else None
    scoped["width"] = width
    scoped["height"] = height
    return scoped, start_ms, dur_ms


def _resolve_direct_media_source(
    job_dir: Path,
    meta: dict[str, Any],
    full_source_path: Path | None = None,
    *,
    deps: PipelineDependencies | None = None,
) -> tuple[Path | None, Path | None]:
    """Resolve cached/explicit full_source.mp4 and direct seekable source path."""
    d = resolve_deps(deps)
    resolved_full_source = (d.resolve_full_source_path or _resolve_full_source_path)(
        job_dir, full_source_path
    )
    local_source_path = (
        Path(meta["source"])
        if meta.get("source_type") == "local" and meta.get("source")
        else None
    )
    direct_media_source = resolved_full_source or (
        local_source_path if local_source_path and local_source_path.exists() else None
    )
    return resolved_full_source, direct_media_source


def _audio_asr_stage_spec(
    cid: str, wav_16k: Path, asr_words_path: Path, asr_cfg: dict[str, Any]
) -> StageSpec:
    """Build StageSpec for Pass-0 audio-first ASR so deferred video prep reuses it."""
    return StageSpec(
        f"{cid}:S4_audio",
        (wav_16k,),
        (asr_words_path,),
        asr_cfg,
    )


def chunk_stage_specs(
    job_dir: Path,
    chunk_dir: Path,
    *,
    config: dict[str, Any] | None = None,
    variants: tuple[str, ...] = ("zh_single",),
) -> list[StageSpec]:
    """S0-S6 produce script inputs, S7 has independent dub/mix substeps, S8 renders."""
    config = config or {}
    prefix = chunk_dir.name + ":"
    from ..subtitle_variants import CHUNK_FILENAMES

    media_artifact = _resolve_chunk_media_artifact(job_dir, chunk_dir)
    specs = [
        StageSpec(
            prefix + "S2",
            (job_dir / "meta.json", job_dir / "chunks.json"),
            (media_artifact,),
            config.get("media"),
        ),
        StageSpec(
            prefix + "S3",
            (media_artifact,),
            (chunk_dir / "audio_16k.wav",)
            + (
                (chunk_dir / "scenes.json",)
                if (config.get("extract") or {}).get("detect_scene_cuts")
                else ()
            ),
            config.get("extract"),
            (prefix + "S2",),
        ),
        StageSpec(
            prefix + "S4",
            (chunk_dir / "audio_16k.wav",),
            (chunk_dir / "asr_words.json",),
            config.get("asr"),
            (prefix + "S3",),
        ),
        StageSpec(
            prefix + "S5",
            (chunk_dir / "asr_words.json",),
            (chunk_dir / "cues.json", chunk_dir / "bgm_profile.json"),
            config.get("cues"),
            (prefix + "S4",),
        ),
        StageSpec(
            prefix + "S6",
            (chunk_dir / "cues.json", job_dir / "meta.json"),
            (chunk_dir / "translated_cues.json", chunk_dir / "polished_cues.json"),
            translation_config(job_dir, chunk_dir, config.get("translation")),
            (prefix + "S5",),
        ),
        StageSpec(
            prefix + "S7_dub",
            (
                chunk_dir / "polished_cues.json",
                chunk_dir / "cues_editable.json",
            ),
            (chunk_dir / "synced_cues.json", chunk_dir / "dub_master.wav"),
            {**(config.get("dubbing") or {}), "agent_repair_binding": input_fingerprint([chunk_dir / "agent_repair.json"])},
            (prefix + "S6",),
        ),
        StageSpec(
            prefix + "S7_mix",
            (
                media_artifact,
                chunk_dir / "dub_master.wav",
                chunk_dir / "bgm_profile.json",
            )
            + (
                (chunk_dir / "bgm_stem.wav",)
                if (chunk_dir / "bgm_stem.wav").is_file()
                else ()
            ),
            (chunk_dir / "mix_final.wav",),
            config.get("audio"),
            (prefix + "S7_dub",),
        ),
        StageSpec(
            prefix + "S8",
            (
                media_artifact,
                chunk_dir / "mix_final.wav",
                chunk_dir / "synced_cues.json",
            ),
            tuple(chunk_dir / CHUNK_FILENAMES[v] for v in variants)
            + (chunk_dir / "sync_report.json", chunk_dir / "review.html"),
            {**layout_config(job_dir, chunk_dir, config.get("subtitle")),
             "agent_repair_binding": input_fingerprint([chunk_dir / "agent_repair.json"]) },
            (prefix + "S7_mix",),
        ),
    ]
    return specs

def _production_stage_config(
    *,
    runtime: RuntimeConfig | None = None,
    voice: str = "tech",
    tts_provider: str = "edge",
    tts_rate: str = "+0%",
    audio_config: AudioMixConfig | None = None,
    bgm_mode: str = "auto",
    bilingual: bool = False,
    both_subs: bool = False,
    no_sub: bool = False,
    sub_box: bool = False,
    enable_term_notes: bool = True,
    video_encoder: str = "auto",
    llm_config: LLMConfig | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    two_pass_reflect: bool = False,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] | None = None,
    deps: PipelineDependencies | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    style = runtime.style_profile if runtime else None
    from ..translation.semantic import SEMANTIC_REVIEW_POLICY
    from ..dubbing.sync import FIXED_TEXT_TIMING_POLICY
    from ..llm.client import _llm_cache_settings
    effective_packs = (
        list(glossary_packs)
        if glossary_packs is not None
        else (list(style.glossary_packs) if style is not None else None)
    )
    effective_extra = list(extra_glossary_packs or ())
    return {
        "translation": {
            "tone": asdict(style.tone) if style and runtime.tone_active else None,
            "voice_sps": style.tts.voice_sps
            if style
            else d.voice_speech_rate_sps.get(d.resolve_voice(voice), 4.55),
            "llm": d.sanitize_llm_config_for_report(llm_config) if llm_config else None,
            "llm_settings": _llm_cache_settings(llm_config) if llm_config else None,
            "reflect": two_pass_reflect,
            "glossary_packs": effective_packs,
            "extra_glossary_packs": effective_extra,
        },
        "dubbing": {
            "semantic_review_policy": SEMANTIC_REVIEW_POLICY,
            "timing_policy": FIXED_TEXT_TIMING_POLICY,
            "semantic_llm_settings": _llm_cache_settings(tier2_config)
            if tier2_config
            else None,
            "voice": voice,
            "speaker_voices": style.tts.speaker_voices if style else {},
            "provider": tts_provider,
            "rate": tts_rate,
            "sync": asdict(style.sync) if style else None,
            "tone": asdict(style.tone) if style and runtime.tone_active else None,
            "tier2": d.sanitize_llm_config_for_report(tier2_config)
            if tier2_config
            else None,
            "fallback": d.sanitize_llm_config_for_report(fallback_config)
            if fallback_config
            else None,
            "voice_sps": style.tts.voice_sps if style else 4.55,
        },
        "audio": {
            "mix": asdict(audio_config) if audio_config else None,
            "bgm_mode": bgm_mode,
        },
        "subtitle": {
            "profile": asdict(style.subtitle) if style else None,
            "profile_explicit": runtime.profile_explicit if runtime else False,
            "bilingual": bilingual,
            "both_subs": both_subs,
            "no_sub": no_sub,
            "sub_box": sub_box,
            "term_notes": enable_term_notes,
            "encoder": video_encoder,
        },
    }


def _load_semantic_context(
    job_dir: Path,
    chunk: dict[str, Any],
    *,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    index = int(chunk.get("chunk_index", 0))
    premise, summary, previous_cues = d.load_story_context(
        job_dir / "story_state.json", index
    )
    if index > 0:
        previous_dir = job_dir / "chunks" / f"chunk_{index - 1:03d}"
        for filename in ("synced_cues.json", "polished_cues.json", "translated_cues.json"):
            previous_path = previous_dir / filename
            if previous_path.is_file():
                previous = d.read_json(previous_path)
                previous = previous.get("cues", []) if isinstance(previous, dict) else previous
                if isinstance(previous, list) and previous:
                    start = max(0, len(previous) - 3)
                    while (
                        start > 0
                        and previous[start].get("sentence_id") is not None
                        and previous[start].get("sentence_id")
                        == previous[start - 1].get("sentence_id")
                    ):
                        start -= 1
                    previous_cues = [
                        {
                            key: cue[key]
                            for key in (
                                "id", "sentence_id", "text_en", "en_clean",
                                "zh_initial", "final_zh", "low_conf_words",
                                "exact_identifiers", "confirmed_source_evidence",
                                "source_uncertain",
                            )
                            if key in cue
                        }
                        for cue in previous[start:]
                    ]
                    break
    return {
        "prev_context_cues": previous_cues,
        "video_premise": premise,
        "story_summary": summary,
    }


def _cli_stage_config(
    args: argparse.Namespace,
    chunk: dict[str, Any],
    *,
    llm_config: LLMConfig | None,
    tier2_config: LLMConfig | None,
    fallback_config: LLMConfig | None,
    audio_config: AudioMixConfig,
    effective_mode: str | None,
    full_source_path: Path | None = None,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    job_dir = Path(args.jobs_dir) / args.job
    if effective_mode is None:
        report_path = (
            job_dir
            / "chunks"
            / chunk["chunk_id"]
            / "sync_report.json"
        )
        report = d.read_json(report_path) if report_path.exists() else {}
        effective_mode = report.get("config", {}).get("bgm_mode", audio_config.bgm_mode)
    meta_path = job_dir / "meta.json"
    meta_raw = d.read_json(meta_path) if meta_path.is_file() else {}
    resolve_full_fn = d.resolve_full_source_path or _resolve_full_source_path
    resolved_full = (
        resolve_full_fn(job_dir, full_source_path)
        if not getattr(args, "no_full_source", False)
        else full_source_path
    )
    media_fp = d.compute_chunk_media_fingerprint(
        meta_raw if isinstance(meta_raw, dict) else {},
        chunk,
        full_source_path=resolved_full,
        max_height=args.max_height,
    )["fingerprint"]
    runtime = getattr(args, "_runtime_config", None)
    extra_packs = tuple(getattr(args, "glossary_packs", None) or ())
    config = _production_stage_config(
        runtime=runtime,
        voice=args.voice,
        tts_provider=args.tts_provider,
        tts_rate=args.tts_rate,
        llm_config=llm_config,
        tier2_config=tier2_config,
        fallback_config=fallback_config,
        audio_config=audio_config,
        bgm_mode=effective_mode,
        bilingual=args.bilingual,
        both_subs=args.both_subs,
        no_sub=getattr(args, "no_sub", False),
        sub_box=args.sub_box,
        enable_term_notes=not getattr(args, "no_term_notes", False),
        video_encoder=args.video_encoder,
        two_pass_reflect=getattr(args, "two_pass_reflect", False),
        glossary_packs=runtime.style_profile.glossary_packs if runtime else None,
        extra_glossary_packs=extra_packs,
        deps=d,
    )
    config.update(
        media={"max_height": args.max_height, "chunk": chunk, "media_fp": media_fp},
        extract={"detect_scene_cuts": not args.no_scene_detect},
        asr={
            "engine": args.asr_engine,
            "model": args.asr_model,
            "device": args.asr_device,
        },
        cues={
            "detect_scene_cuts": not args.no_scene_detect,
            "diarizer": getattr(args, "diarizer", None),
        },
    )
    config["dubbing"]["semantic_context"] = _load_semantic_context(job_dir, chunk, deps=d)
    config["cues"]["source_caption_identity"] = caption_identity(job_dir=job_dir)
    return config

def _recompute_auto_status(
    *,
    used_homura: bool,
    homura_direction: str | None,
    applied_tempo: float,
    timing_overflow: bool,
    timing_underflow: bool,
    needs_review: bool = False,
) -> str:
    tempo_fast = applied_tempo > 1.001
    tempo_slow = applied_tempo < 0.99
    if needs_review:
        return "needs_review"
    if timing_overflow:
        return "overflow"
    if timing_underflow:
        return "underflow"
    if used_homura and (tempo_fast or tempo_slow):
        return "homura+tempo"
    if used_homura and homura_direction == "expand":
        return "homura-expand"
    if used_homura:
        return "homura-short"
    if tempo_fast:
        return "tempo-fast"
    if tempo_slow:
        return "tempo-slow"
    return "natural"

def _has_current_semantic_review(chunk_dir: Path) -> bool:
    from ..translation.semantic import SEMANTIC_REVIEW_POLICY
    path = chunk_dir / "semantic_review.json"
    if not path.is_file():
        return False
    try:
        report = read_json(path)
        cues = read_json(chunk_dir / "synced_cues.json")
        return (isinstance(report, dict) and report.get("policy") == SEMANTIC_REVIEW_POLICY
                and isinstance(cues, list) and all(
                    (c.get("semantic_review") or {}).get("status") in ("pass", "corrected", "skipped") for c in cues))
    except (ValueError, OSError):
        return False


def _is_chunk_completed(
    chunk_dir: Path,
    *,
    bilingual: bool,
    both_subs: bool,
    expected_chunk: dict[str, Any] | None = None,
    expected_bgm_mode: str | None = None,
    expected_glossary_fingerprint: str | None = None,
    no_sub: bool = False,
    expected_stage_config: dict[str, Any] | None = None,
    deps: PipelineDependencies | None = None,
) -> bool:
    """Check whether a chunk has valid rendered MP4(s), matching boundaries, glossary fingerprint, and a clean sync_report."""
    d = resolve_deps(deps)
    report_path = chunk_dir / "sync_report.json"
    if not report_path.exists():
        return False
    try:
        rep = d.read_json(report_path)
        if not isinstance(rep, dict):
            return False
        if (expected_stage_config or {}).get("dubbing", {}).get("semantic_review_policy"):
            if not _has_current_semantic_review(chunk_dir):
                return False
            synced = d.read_json(chunk_dir / "synced_cues.json")
            if not isinstance(synced, list) or any(
                (c.get("semantic_review") or {}).get("status")
                not in ("pass", "corrected", "skipped")
                for c in synced
            ):
                return False
        from ..subtitle_variants import chunk_output_for_variant

        variants = (
            ["none"]
            if no_sub
            else ["zh_single", "bilingual"]
            if both_subs
            else ["bilingual" if bilingual else "zh_single"]
        )
        for variant in variants:
            output = chunk_output_for_variant(chunk_dir, variant, rep)
            if output is None or output.stat().st_size <= 50_000:
                return False
        manifest_path = chunk_dir.parent.parent / "job_manifest.json"
        if manifest_path.exists():
            manifest = JobManifest.load(chunk_dir.parent.parent)
            saved_config = saved_chunk_config(manifest, chunk_dir)
            saved_config.update(expected_stage_config or {})
            if (saved_config.get("dubbing") or {}).get("semantic_review_policy") and not _has_current_semantic_review(chunk_dir):
                return False
            specs = chunk_stage_specs(
                manifest.job_dir,
                chunk_dir,
                config=saved_config,
                variants=tuple(variants),
            )
            if not revalidate_cached_chunk(manifest, chunk_dir, specs, saved_config, d):
                return False
            rep = d.read_json(report_path)
        elif (chunk_dir / "synced_cues.json").exists() or (
            chunk_dir / "cues_editable.json"
        ).exists():
            if not all(
                (chunk_dir / name).is_file()
                for name in (
                    "polished_cues.json",
                    "synced_cues.json",
                    "dub_master.wav",
                    "mix_final.wav",
                )
            ):
                return False
        if expected_chunk is not None:
            rep_ch = rep.get("chunk") or {}
            if int(rep_ch.get("source_start_ms", -1)) != int(
                expected_chunk["source_start_ms"]
            ) or int(rep_ch.get("source_end_ms", -1)) != int(
                expected_chunk["source_end_ms"]
            ):
                return False
        if expected_glossary_fingerprint:
            if str(rep.get("glossary_fingerprint") or "") != str(
                expected_glossary_fingerprint
            ):
                return False
        sm = rep.get("sync_metrics")
        if not isinstance(sm, dict):
            return False
        if (
            int(sm.get("overflow_cues", 1)) != 0
            or int(sm.get("truncated_tail_cues", 1)) != 0
            or int(sm.get("term_hard_violations", 0)) != 0
        ):
            return False
        cfg = rep.get("config") or {}
        if expected_bgm_mode is not None and cfg.get("bgm_mode") != expected_bgm_mode:
            return False
        return True
    except Exception:
        return False

@_record_stage_failure
def _dub_mix_and_render(
    *,
    job_dir: Path,
    chunk_dir: Path,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    source_video: Path,
    src_info: dict[str, Any],
    polished_cues: list[dict[str, Any]],
    glossary_data: dict[str, Any],
    bgm_profile: dict[str, Any] | None,
    bgm_mode: str,
    voice: str,
    tts_provider: str,
    tts_rate: str,
    bilingual: bool,
    both_subs: bool,
    sub_box: bool,
    asr_model: str,
    use_editable: bool,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    video_encoder: str = "auto",
    tts_concurrency: int = 3,
    enable_term_notes: bool = True,
    before_render_wait: Callable[[], None] | None = None,
    llm_config: LLMConfig | None = None,
    audio_config: AudioMixConfig | None = None,
    audio_consistency: str = "global",
    effective_bgm_mode_override: str | None = None,
    tier1_term_repairs: list[dict[str, Any]] | None = None,
    no_sub: bool = False,
    runtime_config: RuntimeConfig | None = None,
    reset_human_edits: bool = False,
    force_rerun: bool = False,
    audio_mixer: AudioMixer | None = None,
    subtitle_styler: SubtitleStyler | None = None,
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
    max_height: int | None = None,
    semantic_review_group_ids: set[str] | None = None,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    style = runtime_config.style_profile if runtime_config else None
    d.seed_story_premise(job_dir / "story_state.json", meta=meta,
        glossary_data=d.read_json(job_dir / "glossary.json") if (job_dir / "glossary.json").exists() else None)
    actual_dur_ms = int(source_duration_ms if source_duration_ms is not None else src_info["duration_ms"])
    direct_slice = source_start_ms is not None and source_duration_ms is not None
    direct_mix_kwargs: dict[str, Any] = (
        {"source_start_ms": int(source_start_ms), "source_duration_ms": int(source_duration_ms)}
        if direct_slice
        else {}
    )
    direct_render_kwargs: dict[str, Any] = (
        {
            "source_start_ms": int(source_start_ms),
            "source_duration_ms": int(source_duration_ms),
            "max_height": max_height,
        }
        if direct_slice
        else {}
    )
    direct_verify_kwargs: dict[str, Any] = (
        {"source_info_override": src_info} if direct_slice else {}
    )
    resolved_voice = d.resolve_voice(voice)
    effective_bgm_mode = bgm_mode
    if bgm_mode == "auto":
        effective_bgm_mode = (
            effective_bgm_mode_override if audio_consistency == "global" else None
        ) or d.resolve_job_bgm_mode(
            job_dir,
            bgm_mode=bgm_mode,
            audio_consistency=audio_consistency,
            bgm_profile=bgm_profile,
            full_source_path=Path(meta["source"])
            if meta.get("source_type") == "local"
            else None,
        )
    if (
        effective_bgm_mode == "duck-original"
        and audio_config is not None
        and audio_config.orig_weight <= 0
    ):
        effective_bgm_mode = "none"
    audio_metadata = (
        d.sanitize_audio_config_for_report(audio_config)
        if audio_config is not None
        else None
    )
    manifest = JobManifest.load(job_dir)
    stage_config = _production_stage_config(
        deps=d,
        runtime=runtime_config,
        voice=voice,
        tts_provider=tts_provider,
        tts_rate=tts_rate,
        audio_config=audio_config,
        bgm_mode=effective_bgm_mode,
        bilingual=bilingual,
        both_subs=both_subs,
        no_sub=no_sub,
        sub_box=sub_box,
        enable_term_notes=enable_term_notes,
        video_encoder=video_encoder,
        llm_config=llm_config,
        tier2_config=tier2_config,
        fallback_config=fallback_config,
    )
    semantic_context = _load_semantic_context(job_dir, chunk, deps=d)
    stage_config["dubbing"]["semantic_context"] = semantic_context
    variants = (
        ("none",)
        if no_sub
        else ("zh_single", "bilingual")
        if both_subs
        else ("bilingual",)
        if bilingual
        else ("zh_single",)
    )
    specs = chunk_stage_specs(
        job_dir, chunk_dir, config=stage_config, variants=variants
    )
    if not (force_rerun or reset_human_edits) and semantic_review_group_ids is None:
        cached_config = saved_chunk_config(manifest, chunk_dir)
        cached_config.update({section: stage_config[section] for section in ("dubbing", "audio", "subtitle")})
        cached_specs = chunk_stage_specs(job_dir, chunk_dir, config=cached_config, variants=variants)
        revalidate_cached_chunk(manifest, chunk_dir, cached_specs, cached_config, d)
        repair = manifest.data["stages"].get(chunk_dir.name + ":S7_dub", {}).get("metadata", {})
        if (repair.get("cache_repair")
                and repair.get("cache_repair_glossary_fp") == d.compute_glossary_fingerprint(glossary_data)
                and repair.get("cache_repair_policy") == d.audit_policy_version()
                and repair.get("cache_repair_translation_identity") == cached_specs[4].config["translation_identity"]
                and repair.get("cache_repair_inputs") == input_fingerprint(cached_specs[5].inputs)):
            polished_cues, tier1_term_repairs, semantic_review_group_ids = repair_cached_final_cues(
                d.read_json(chunk_dir / "synced_cues.json"), repair["cache_repair"], glossary_data,
                llm_config=llm_config or d.resolve_llm_config(), tracker=tracker,
                voice_sps=stage_config["translation"]["voice_sps"],
                tone=style.tone if style and runtime_config.tone_active else None,
                previous_cue=(semantic_context.get("prev_context_cues") or [None])[-1], deps=d)
            d.write_json(chunk_dir / "polished_cues.json", {"mode": "cache_targeted_repair", "cues": polished_cues})
            manifest.record_success(cached_specs[4])
            manifest.save()
    dub_spec, mix_spec, render_spec = specs[-3:]
    manifest.configure(
        style_profile=style.name if style else "tech_walkthrough",
        channel=runtime_config.channel.name
        if runtime_config and runtime_config.channel
        else None,
        config=stage_config,
    )
    mixer = audio_mixer or audio_mixer_registry.create(
        "ffmpeg", audio_config=audio_config, mix_fn=d.mix_audio
    )
    styler = subtitle_styler or subtitle_styler_registry.create(
        "strict_single_line_ass",
        subtitle_profile=style.subtitle
        if style
        and (
            runtime_config.profile_explicit or style.subtitle != SubtitleProfileConfig()
        )
        else None,
        generate_fn=d.generate_subtitles,
    )
    editable_path = chunk_dir / "cues_editable.json"
    auto_baseline_path = chunk_dir / "synced_cues_auto.json"
    overrides: dict[int, dict[str, Any]] | None = None
    auto_by_id: dict[int, dict[str, Any]] = {}
    genuinely_manual_ids: set[int] = set()
    manual_group_ids: set[int] = set()
    cues_for_sync: list[dict[str, Any]] = polished_cues

    baseline_path = (
        auto_baseline_path
        if auto_baseline_path.exists()
        else chunk_dir / "synced_cues.json"
    )
    prior_baseline = (
        read_json(baseline_path) if baseline_path.exists() else polished_cues
    )
    protect_human_edits(
        editable_path, prior_baseline, polished_cues, reset=reset_human_edits
    )
    use_editable = not reset_human_edits and (use_editable or editable_path.exists())
    if use_editable:
        raw_overrides = d.load_editable_overrides(editable_path)
        baseline_src = (
            auto_baseline_path
            if auto_baseline_path.exists()
            else (chunk_dir / "synced_cues.json")
        )
        if baseline_src.exists():
            try:
                base_list = d.read_json(baseline_src)
                if isinstance(base_list, list):
                    auto_by_id = {
                        int(c["id"]): c
                        for c in base_list
                        if isinstance(c, dict) and "id" in c
                    }
            except Exception:
                auto_by_id = {}

        polished_by_id = {int(c["id"]): c for c in polished_cues}
        effective_overrides: dict[int, dict[str, Any]] = {}
        for cid, ov in raw_overrides.items():
            ov_zh = str(ov.get("zh") or "").strip()
            ov_locked = bool(ov.get("human_locked") or ov.get("locked", False))
            auto_cue = auto_by_id.get(cid)
            pol_cue = polished_by_id.get(cid, {})
            pol_init = str(
                pol_cue.get("zh_initial") or pol_cue.get("zh_draft") or ""
            ).strip()
            auto_final = str(auto_cue.get("final_zh") or "").strip() if auto_cue else ""

            is_manual = bool(ov_zh) and (
                ov_locked or (ov_zh != auto_final and ov_zh != pol_init)
            )
            if is_manual:
                ov["human_locked"] = True
                genuinely_manual_ids.add(cid)
                effective_overrides[cid] = ov
                ref_c = auto_cue or pol_cue
                if isinstance(ref_c, dict) and ref_c.get("sentence_id") is not None:
                    manual_group_ids.add(int(ref_c["sentence_id"]))
            elif ov_zh and (
                auto_cue is None
                or pol_init == str(auto_cue.get("zh_initial") or "").strip()
            ):
                passthrough = dict(ov)
                passthrough["locked"] = True
                passthrough["_auto_passthrough"] = True
                effective_overrides[cid] = passthrough
        overrides = effective_overrides if effective_overrides else None

        # Preserve prior slid windows on completely untouched sentence_id groups during re-render
        # so restored/untouched groups render with identical slid timing & tempos.
        if auto_by_id:
            seeded_cues: list[dict[str, Any]] = []
            for pc in polished_cues:
                cid = int(pc["id"])
                auto_cue = auto_by_id.get(cid)
                sid = (
                    int(auto_cue["sentence_id"])
                    if (auto_cue and auto_cue.get("sentence_id") is not None)
                    else (
                        int(pc["sentence_id"])
                        if pc.get("sentence_id") is not None
                        else None
                    )
                )
                if (
                    auto_cue is not None
                    and cid not in genuinely_manual_ids
                    and (sid is None or sid not in manual_group_ids)
                    and int(auto_cue.get("boundary_slid_ms", 0)) != 0
                ):
                    cloned = dict(pc)
                    for k in (
                        "start_ms",
                        "end_ms",
                        "base_window_ms",
                        "allowed_window_ms",
                    ):
                        if auto_cue.get(k) is not None:
                            cloned[k] = auto_cue[k]
                    seeded_cues.append(cloned)
                else:
                    seeded_cues.append(pc)
            cues_for_sync = seeded_cues

    from ..quality.repair import apply_repair
    cues_for_sync, overrides, agent_review = apply_repair(
        job_dir, chunk_dir, cues_for_sync, overrides,
        max_slide_ms=style.sync.max_slide_ms if style else 350,
    )
    if agent_review:
        semantic_context = {**semantic_context, "agent_review": agent_review}

    d.log(
        f"Dubbing & bidirectional A/V sync "
        f"(provider={tts_provider}, voice={resolved_voice}, rate={tts_rate}, "
        f"tts_concurrency={tts_concurrency}, use_editable={use_editable}) ..."
    )
    used_cached_dub = (
        not force_rerun
        and not reset_human_edits
        and manifest.is_fresh(dub_spec)
        and _has_current_semantic_review(chunk_dir)
    )
    if used_cached_dub:
        synced_cues = read_json(chunk_dir / "synced_cues.json")
        dub_master = chunk_dir / "dub_master.wav"
    else:
        selective_review_kwargs = {}
        if semantic_review_group_ids is not None:
            from ..dubbing.sync import SyncRewriteHooks

            def review_selected(cues, **kwargs):
                active_groups = kwargs.get("review_group_ids", semantic_review_group_ids)
                result = d.review_cues(cues, **dict(kwargs, review_group_ids=active_groups))
                selected_ids = {int(cid) for group in active_groups for cid in group.split(":")}
                for original, reviewed in zip(cues, result.cues):
                    if original["id"] not in selected_ids and original.get("semantic_review"):
                        reviewed["semantic_review"] = original["semantic_review"]
                return result

            selective_review_kwargs = _supported_kwargs(d.sync_cues_and_assemble,
                {"rewrite_hooks": SyncRewriteHooks(review_cues=review_selected)})
        synced_cues, dub_master = execute_stage(
            manifest,
            dub_spec,
            d.sync_cues_and_assemble,
            cues_for_sync,
            chunk_dir=chunk_dir,
            chunk_duration_ms=actual_dur_ms,
            glossary=glossary_data.get("glossary") or {},
            glossary_data=glossary_data,
            voice=resolved_voice,
            tts_rate=tts_rate,
            tts_provider=tts_provider,
            editable_overrides=overrides,
            tier2_config=tier2_config,
            fallback_config=fallback_config,
            tracker=tracker,
            tts_concurrency=tts_concurrency,
            semantic_context=semantic_context,
            **selective_review_kwargs,
            **(
                {
                    **{
                        name: getattr(style.sync, name)
                        for name in (
                            "min_fill_ratio",
                            "comfort_tempo",
                            "min_tempo",
                            "max_tempo",
                            "max_slide_ms",
                            "timing_rewrite_enabled",
                            "rewrite_call_budget",
                            "rewrite_budget_seconds",
                        )
                    },
                    "voice_sps": style.tts.voice_sps,
                    "speaker_voices": style.tts.speaker_voices,
                    "semantic_tone": style.tone if runtime_config.tone_active else None,
                    "timing_rewriter": timing_rewriter_registry.create(
                        "translator",
                        tone=style.tone if runtime_config.tone_active else None,
                    ),
                }
                if style
                else {}
            ),
        )

    if use_editable and auto_by_id and not used_cached_dub:
        restored_any = False
        _v4_group_keys = (
            "sentence_id",
            "group_index",
            "group_size",
            "group_start_ms",
            "group_end_ms",
            "boundary_movable_after",
        )
        for cue in synced_cues:
            cid = int(cue["id"])
            if cid in genuinely_manual_ids:
                continue
            auto_cue = auto_by_id.get(cid)
            if (
                auto_cue
                and str(cue.get("final_zh") or "").strip()
                == str(auto_cue.get("final_zh") or "").strip()
            ):
                used_homura = bool(auto_cue.get("used_homura", False))
                homura_dir = auto_cue.get("homura_direction")
                cue["manual_override"] = False
                cue["used_homura"] = used_homura
                cue["homura_direction"] = homura_dir
                cue["rewrite_rounds"] = int(auto_cue.get("rewrite_rounds", 0))
                cue["rewrite_history"] = list(auto_cue.get("rewrite_history") or [])
                cue["rewrite_provider"] = auto_cue.get("rewrite_provider")

                for gk in _v4_group_keys:
                    if auto_cue.get(gk) is not None and cue.get(gk) is None:
                        cue[gk] = auto_cue[gk]

                sid = cue.get("sentence_id")
                in_manual_group = sid is not None and int(sid) in manual_group_ids
                if not in_manual_group and not agent_review:
                    if "boundary_slid_ms" in auto_cue:
                        cue["boundary_slid_ms"] = int(
                            auto_cue.get("boundary_slid_ms", 0)
                        )
                    if auto_cue.get("orig_start_ms") is not None:
                        cue["orig_start_ms"] = int(auto_cue["orig_start_ms"])
                    if auto_cue.get("orig_end_ms") is not None:
                        cue["orig_end_ms"] = int(auto_cue["orig_end_ms"])
                    if "group_coherence_ok" in auto_cue:
                        cue["group_coherence_ok"] = bool(auto_cue["group_coherence_ok"])
                    if "group_coherence_issues" in auto_cue:
                        cue["group_coherence_issues"] = list(
                            auto_cue.get("group_coherence_issues") or []
                        )
                    if auto_cue.get("needs_review"):
                        cue["needs_review"] = True
                        cue["infeasible_reason"] = str(
                            auto_cue.get("infeasible_reason") or ""
                        )
                else:
                    # Untouched sibling sharing a group with a locked manual cue: recompute honest
                    # needs_review from actual timing/coherence without fabricating a slide.
                    reasons: list[str] = []
                    if cue.get("timing_overflow"):
                        reasons.append(
                            f"overflow:{cue.get('pre_tempo_ms', 0)}ms>{cue.get('allowed_window_ms', 0)}ms"
                        )
                    if cue.get("timing_underflow"):
                        reasons.append(
                            f"underflow:{float(cue.get('fill_ratio', 0)) * 100:.0f}%(-{cue.get('underflow_ms', 0)}ms)"
                        )
                    if int(cue.get("truncated_tail_ms", 0)) > 0:
                        reasons.append(f"truncated_tail:{cue['truncated_tail_ms']}ms")
                    if cue.get("group_coherence_ok") is False:
                        iss = cue.get("group_coherence_issues") or []
                        reasons.append(f"coherence:{','.join(iss[:3])}")
                    semantic_status = (cue.get("semantic_review") or {}).get("status")
                    if semantic_status in ("source_uncertain", "request_failure"):
                        reasons.append("semantic_review:" + semantic_status)
                    if reasons:
                        cue["needs_review"] = True
                        cue["infeasible_reason"] = "; ".join(reasons)
                    else:
                        cue["needs_review"] = False
                        cue["infeasible_reason"] = ""

                cue["sync_status"] = (d.recompute_auto_status or _recompute_auto_status)(
                    used_homura=used_homura,
                    homura_direction=homura_dir,
                    applied_tempo=float(cue.get("applied_tempo", 1.0)),
                    timing_overflow=bool(cue.get("timing_overflow", False)),
                    timing_underflow=bool(cue.get("timing_underflow", False)),
                    needs_review=bool(cue.get("needs_review", False)),
                )
                restored_any = True
        if restored_any:
            d.write_json(chunk_dir / "synced_cues.json", synced_cues)
    elif not use_editable:
        d.write_json(auto_baseline_path, synced_cues)

    for cue in synced_cues:
        if int(cue["id"]) in genuinely_manual_ids:
            cue["human_locked"] = True
            cue["speaker_id"] = (
                (overrides or {})
                .get(int(cue["id"]), {})
                .get("speaker_id", cue.get("speaker_id"))
            )
    if use_editable and synced_cues:
        write_json(
            auto_baseline_path,
            [
                auto_by_id.get(int(c["id"]), c)
                if int(c["id"]) in genuinely_manual_ids
                else c
                for c in synced_cues
            ],
        )
    if (chunk_dir / "synced_cues.json").exists():
        write_json(chunk_dir / "synced_cues.json", synced_cues)
    if agent_review and editable_path.is_file():
        editable_raw = d.read_json(editable_path)
        editable_items = editable_raw.get("cues", []) if isinstance(editable_raw, dict) else editable_raw
        synced_by_id = {c["id"]: c for c in synced_cues}
        for item in editable_items:
            current = synced_by_id.get(item["id"], {})
            if current.get("agent_repaired") and not item.get("locked") and not item.get("human_locked"):
                item.update(zh=current["final_zh"], en_clean=current["en_clean"])
        d.write_json(editable_path, editable_raw)
    d.write_editable_cues(
        synced_cues,
        editable_path,
        overwrite=not use_editable,
        reset_human_edits=reset_human_edits,
    )
    if all(path.is_file() for path in (*dub_spec.inputs, *dub_spec.outputs)):
        manifest.record_success(dub_spec)
        manifest.save()

    d.log(
        f"Mixing audio (requested={bgm_mode}, effective={effective_bgm_mode}) ..."
    )
    stem_wav = (
        chunk_dir / "bgm_stem.wav" if (chunk_dir / "bgm_stem.wav").exists() else None
    )
    if not force_rerun and manifest.is_fresh(mix_spec):
        mix_wav = chunk_dir / "mix_final.wav"
    else:
        mix_wav = execute_stage(
            manifest,
            mix_spec,
            mixer.mix,
            source_video=source_video,
            dub_master_wav=dub_master,
            out_wav=chunk_dir / "mix_final.wav",
            bgm_mode=effective_bgm_mode,
            stem_wav=stem_wav,
            bgm_profile=bgm_profile,
            audio_config=audio_config,
            **direct_mix_kwargs,
        )

    manifest.set_state(
        chunk_dir.name + ":S7",
        "succeeded",
        substeps={
            "dubbing": manifest.data["stages"].get(dub_spec.key, {}),
            "mix": manifest.data["stages"].get(mix_spec.key, {}),
        },
    )
    manifest.save()
    if not force_rerun and manifest.is_fresh(render_spec):
        previous = read_json(chunk_dir / "sync_report.json")
        from ..subtitle_variants import CHUNK_FILENAMES

        return {
            "ok": True,
            "skipped": True,
            "chunk_id": chunk["chunk_id"],
            "chunk_title": chunk["title"],
            "effective_bgm_mode": effective_bgm_mode,
            "style_profile": style.name if style else "tech_walkthrough",
            "channel": sanitize_channel_for_report(runtime_config.channel)
            if runtime_config and runtime_config.channel
            else None,
            "outputs": {
                "sub_mp4": str(chunk_dir / CHUNK_FILENAMES[variants[0]]),
                "sync_report": str(chunk_dir / "sync_report.json"),
                "review_html": str(chunk_dir / "review.html"),
            },
            "media": previous.get("media"),
            "sync_metrics": previous.get("sync_metrics"),
        }

    bilingual_mp4: Path | None = None
    enc_info = d.resolve_video_encoder(video_encoder)
    encoder_label = f"{enc_info['name']} ({enc_info['codec']})"
    if enc_info.get("fallback_reason"):
        d.log(f"Video encoder: {encoder_label} [fallback from {enc_info['requested']}: {enc_info['fallback_reason']}]")
    else:
        d.log(f"Video encoder: {encoder_label}")
    bilingual_srt: Path | None = None
    bilingual_ass: Path | None = None
    cards_bi: list[dict[str, Any]] | None = None

    llm_usage: dict[str, Any] | None = (
        tracker.summary() if tracker is not None else None
    )
    if llm_usage is None and (chunk_dir / "sync_report.json").exists():
        try:
            prev_rep = d.read_json(chunk_dir / "sync_report.json")
            if isinstance(prev_rep, dict) and isinstance(
                prev_rep.get("llm_usage"), dict
            ):
                llm_usage = prev_rep["llm_usage"]
        except Exception:
            llm_usage = None

    if (
        llm_config is not None
        or tier2_config is not None
        or fallback_config is not None
    ):
        llm_usage = dict(llm_usage or {})
        llm_usage["config"] = {
            name: d.sanitize_llm_config_for_report(cfg)
            if cfg is not None
            else None
            for name, cfg in (
                ("tier1", llm_config),
                ("tier2", tier2_config),
                ("fallback", fallback_config),
            )
        }

    if before_render_wait is not None:
        before_render_wait()

    # Cross-chunk first-occurrence deduplication for visual-only ASS NOTE term annotations
    # (only skip terms already annotated in strictly earlier chunks so re-running a chunk is idempotent)
    annotated_terms_path = job_dir / "annotated_terms.json"
    cur_chunk_idx = int(chunk.get("chunk_index", 0))
    annotated_map: dict[str, int] = {}
    if annotated_terms_path.exists():
        try:
            raw_am = d.read_json(annotated_terms_path)
            if isinstance(raw_am, dict):
                annotated_map = {str(k): int(v) for k, v in raw_am.items()}
        except Exception:
            annotated_map = {}
    prior_annotated_terms = {
        k for k, idx in annotated_map.items() if idx < cur_chunk_idx
    }

    def _persist_annotated_terms(notes_file: Path | None) -> list[dict[str, Any]]:
        nonlocal annotated_map
        notes_list: list[dict[str, Any]] = []
        if notes_file is not None and notes_file.exists():
            try:
                loaded = d.read_json(notes_file)
                if isinstance(loaded, list):
                    notes_list = loaded
            except Exception:
                notes_list = []
        cleaned_map = {
            k: idx for k, idx in annotated_map.items() if idx != cur_chunk_idx
        }
        updated = len(cleaned_map) != len(annotated_map)
        if enable_term_notes and notes_list:
            from ..translator import _norm_term_key

            for ann in notes_list:
                nk = _norm_term_key(str(ann.get("source") or ann.get("term") or ""))
                if nk and (nk not in cleaned_map or cur_chunk_idx < cleaned_map[nk]):
                    cleaned_map[nk] = cur_chunk_idx
                    updated = True
        annotated_map = cleaned_map
        if updated:
            d.write_json(annotated_terms_path, annotated_map)
        return notes_list

    term_notes: list[dict[str, Any]] = []
    manifest.set_state(render_spec.key, "running", input_fp=render_spec.fingerprint())
    manifest.save()

    if no_sub:
        d.log("Rendering clean dubbed chunk MP4 ...")
        srt_path = ass_path = None
        _persist_annotated_terms(None)
        clean_mp4, sub_mp4 = d.render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=None,
            chunk_dir=chunk_dir,
            video_encoder=video_encoder,
            **direct_render_kwargs,
        )
        report, review_path = d.verify_and_build_review_html(
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            synced_cues=synced_cues,
            source_video=source_video,
            clean_mp4=clean_mp4,
            sub_mp4=sub_mp4,
            chunk_dir=chunk_dir,
            bgm_mode=effective_bgm_mode,
            voice=resolved_voice,
            asr_model=asr_model,
            subtitle_cards=[],
            term_annotations=[],
            bgm_profile=bgm_profile,
            llm_usage=llm_usage,
            video_encoder=encoder_label,
            audio_config=audio_metadata,
            tier1_term_repairs=tier1_term_repairs,
            subtitle_variant="none",
            **direct_verify_kwargs,
        )
    elif both_subs:
        d.log(
            "Generating strict 1-line ZH and strict 2-line bilingual subtitles & rendering both MP4s ..."
        )
        srt_path, ass_path, cards_zh = styler.generate(
            synced_cues,
            chunk_dir=chunk_dir,
            video_width=src_info["width"],
            video_height=src_info["height"],
            bilingual=False,
            sub_box=sub_box,
            output_stem="subtitles",
            glossary_data=glossary_data,
            enable_term_notes=enable_term_notes,
            already_annotated_terms=prior_annotated_terms,
            chunk_duration_ms=actual_dur_ms,
        )
        term_notes = _persist_annotated_terms(chunk_dir / "subtitles_notes.json")
        clean_mp4, sub_mp4 = d.render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=ass_path,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_sub.mp4",
            skip_clean=True,
            video_encoder=video_encoder,
            **direct_render_kwargs,
        )
        bilingual_srt, bilingual_ass, cards_bi = styler.generate(
            synced_cues,
            chunk_dir=chunk_dir,
            video_width=src_info["width"],
            video_height=src_info["height"],
            bilingual=True,
            sub_box=sub_box,
            output_stem="subtitles_bilingual",
            glossary_data=glossary_data,
            enable_term_notes=enable_term_notes,
            already_annotated_terms=prior_annotated_terms,
            chunk_duration_ms=actual_dur_ms,
        )
        _, bilingual_mp4 = d.render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=bilingual_ass,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_bilingual.mp4",
            skip_clean=True,
            video_encoder=video_encoder,
            **direct_render_kwargs,
        )
        report, review_path = d.verify_and_build_review_html(
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            synced_cues=synced_cues,
            source_video=source_video,
            clean_mp4=clean_mp4,
            sub_mp4=sub_mp4,
            chunk_dir=chunk_dir,
            bgm_mode=effective_bgm_mode,
            voice=resolved_voice,
            asr_model=asr_model,
            subtitle_cards=cards_zh,
            term_annotations=term_notes,
            bgm_profile=bgm_profile,
            bilingual_mp4=bilingual_mp4,
            bilingual=False,
            llm_usage=llm_usage,
            video_encoder=encoder_label,
            audio_config=audio_metadata,
            tier1_term_repairs=tier1_term_repairs,
            **direct_verify_kwargs,
        )
    else:
        mode_lbl = "strict 2-line bilingual" if bilingual else "strict 1-line ZH"
        d.log(f"Generating {mode_lbl} subtitles & rendering chunk MP4 ...")
        srt_path, ass_path, cards = styler.generate(
            synced_cues,
            chunk_dir=chunk_dir,
            video_width=src_info["width"],
            video_height=src_info["height"],
            bilingual=bilingual,
            sub_box=sub_box,
            output_stem="subtitles_bilingual" if bilingual else "subtitles",
            glossary_data=glossary_data,
            enable_term_notes=enable_term_notes,
            already_annotated_terms=prior_annotated_terms,
            chunk_duration_ms=actual_dur_ms,
        )
        term_notes = _persist_annotated_terms(
            chunk_dir
            / (
                "subtitles_bilingual_notes.json"
                if bilingual
                else "subtitles_notes.json"
            )
        )
        clean_mp4, sub_mp4 = d.render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=ass_path,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_bilingual.mp4"
            if bilingual
            else "output_dub_sub.mp4",
            skip_clean=True,
            video_encoder=video_encoder,
            **direct_render_kwargs,
        )
        report, review_path = d.verify_and_build_review_html(
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            synced_cues=synced_cues,
            source_video=source_video,
            clean_mp4=clean_mp4,
            sub_mp4=sub_mp4,
            chunk_dir=chunk_dir,
            bgm_mode=effective_bgm_mode,
            voice=resolved_voice,
            asr_model=asr_model,
            subtitle_cards=cards,
            term_annotations=term_notes,
            bgm_profile=bgm_profile,
            bilingual_mp4=None,
            bilingual=bilingual,
            llm_usage=llm_usage,
            video_encoder=encoder_label,
            audio_config=audio_metadata,
            tier1_term_repairs=tier1_term_repairs,
            **direct_verify_kwargs,
        )

    review = d.audit_final_cues(synced_cues, glossary_data,
        tone=style.tone if style and runtime_config.tone_active else None,
        previous_cue=(semantic_context.get("prev_context_cues") or [None])[-1])
    if all((chunk_dir / name).is_file() for name in ("synced_cues.json", "cues.json")) and (job_dir / "glossary.json").is_file():
        identities = save_chunk_identities(manifest, chunk_dir, stage_config, d,
            generated=not used_cached_dub,
            audit_passed=not review["hard_violations"] and all(
                (c.get("semantic_review") or {}).get("status") in ("pass", "corrected", "skipped") for c in synced_cues))
        report.update(identities.report(), generation_glossary_fingerprint=manifest.data["chunk_identities"][chunk_dir.name]["generation_glossary_fingerprint"],
                      revalidated_glossary_fingerprint=None)
        report["term_hard_violations"] = review["hard_violations"]
        report["term_soft_warnings"] = review["soft_warnings"]
        report["sync_metrics"].update(term_hard_violations=len(review["hard_violations"]),
                                      term_soft_warnings=len(review["soft_warnings"]))
        d.write_json(chunk_dir / "sync_report.json", report)
    manifest.record_success(
        render_spec,
        needs_review=bool(report.get("sync_metrics", {}).get("needs_review_cues") or review["hard_violations"]),
    )
    manifest.save()
    from ..quality.gate import seal_chunk
    seal_chunk(job_dir, chunk_dir, variants=variants)
    outputs: dict[str, Any] = {
        "source_mp4": str(source_video),
        "clean_mp4": str(clean_mp4),
        "sub_mp4": str(sub_mp4),
        "srt": str(srt_path) if srt_path is not None else None,
        "ass": str(ass_path) if ass_path is not None else None,
        "subtitle_variant": "none"
        if no_sub
        else "bilingual"
        if bilingual and not both_subs
        else "zh_single",
        "cues_editable": str(editable_path),
        "bgm_profile": str(chunk_dir / "bgm_profile.json")
        if bgm_profile is not None
        else None,
        "sync_report": str(chunk_dir / "sync_report.json"),
        "review_html": str(review_path),
        "glossary": str(job_dir / "glossary.json"),
    }
    if bilingual_mp4 is not None:
        outputs["bilingual_mp4"] = str(bilingual_mp4)
        outputs["bilingual_srt"] = str(bilingual_srt)
        outputs["bilingual_ass"] = str(bilingual_ass)
        outputs["bilingual_card_count"] = len(cards_bi or [])

    out: dict[str, Any] = {
        "ok": True,
        "chunk_id": chunk["chunk_id"],
        "chunk_title": chunk["title"],
        "effective_bgm_mode": effective_bgm_mode,
        "voice": resolved_voice,
        "video_encoder": encoder_label,
        "outputs": outputs,
        "media": report["media"],
        "sync_metrics": report["sync_metrics"],
    }
    if llm_usage is not None:
        out["llm_usage"] = llm_usage
    if audio_metadata is not None:
        out["audio_mix"] = audio_metadata
    out["style_profile"] = style.name if style else "tech_walkthrough"
    out["channel"] = (
        sanitize_channel_for_report(runtime_config.channel)
        if runtime_config and runtime_config.channel
        else None
    )
    out["job_manifest"] = str(job_dir / "job_manifest.json")
    return out

@_record_stage_failure
def _prepare_chunk_stage(
    job_dir: Path,
    chunk: dict[str, Any],
    *,
    meta: dict[str, Any],
    asr_engine: str = "auto",
    asr_model: str = "small",
    asr_device: str = "auto",
    max_height: int = 1080,
    detect_scene_cuts: bool = True,
    force_glossary: bool = False,
    full_source_path: Path | None = None,
    diarizer: str | None = None,
    audio_only: bool = False,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    """Steps 1-4 (local media slice, audio/scene extraction, ASR, DP cues, BGM profile).

    When ``audio_only=True`` (used by Pass-0 global glossary pre-scan), slices only 16kHz PCM
    audio from ``full_audio_path`` or ``full_source_path`` and runs/reuses local ASR without
    encoding video or decoding frames for scene cuts, allowing the chunk loop to prefetch
    video/scene preparation in the background behind network LLM/TTS IO.
    """
    d = resolve_deps(deps)
    t0 = time.perf_counter()
    cid = chunk["chunk_id"]
    chunk_dir = d.ensure_dir(job_dir / "chunks" / cid)
    from ..quality.repair import require_current_analysis_source
    require_current_analysis_source(job_dir, chunk_dir)
    resolved_full_source, direct_media_source = _resolve_direct_media_source(
        job_dir, meta, full_source_path, deps=d
    )

    existing_source = chunk_dir / "source.mp4"
    existing_meta = chunk_dir / "source_meta.json"
    expected_fp = d.compute_chunk_media_fingerprint(
        meta,
        chunk,
        full_source_path=resolved_full_source,
        max_height=max_height,
    )
    full_audio_path = Path(meta["full_audio_path"]) if meta.get("full_audio_path") else None
    if full_audio_path and full_audio_path.is_file():
        expected_fp["audio_source_fp"] = input_fingerprint((full_audio_path,))

    def _invalidate_if_boundary_shifted() -> tuple[bool, bool]:
        stale_media = False
        stale_audio = False
        stale_reason = ""
        if existing_meta.exists():
            try:
                saved_fp = d.read_json(existing_meta)
                if saved_fp.get("fingerprint") != expected_fp["fingerprint"]:
                    stale_media = True
                    audio_boundary_same = all(
                        saved_fp.get(k) == expected_fp.get(k)
                        for k in (
                            "source_start_ms",
                            "source_end_ms",
                            "duration_ms",
                            "boundary_policy_version",
                            "source_stat",
                        )
                    )
                    stale_audio = not audio_boundary_same
                    if (
                        "content_digest" not in (saved_fp.get("source_stat") or {})
                        and (saved_fp.get("source_stat") or {}).get("source") == meta.get("source")
                        and saved_fp.get("audio_source_fp")
                        and saved_fp["audio_source_fp"] == expected_fp.get("audio_source_fp")
                        and all(saved_fp.get(k) == expected_fp.get(k) for k in (
                            "source_start_ms", "source_end_ms", "duration_ms", "boundary_policy_version"))
                    ):
                        stale_audio = False
                    stale_reason = (
                        f"max_height changed ({saved_fp.get('max_height')} -> {expected_fp.get('max_height')})"
                        if audio_boundary_same
                        else (
                            f"boundary/source fingerprint changed "
                            f"({saved_fp.get('source_start_ms')}..{saved_fp.get('source_end_ms')} -> "
                            f"{expected_fp['source_start_ms']}..{expected_fp['source_end_ms']})"
                        )
                    )
            except Exception:
                stale_media = True
                stale_audio = True
                stale_reason = "corrupted source_meta.json"
        elif existing_source.exists():
            try:
                old_dur = int(
                    d.ffprobe_media(existing_source).get("duration_ms") or 0
                )
                planned_dur = int(chunk.get("duration_ms") or 0)
                if planned_dur > 0 and abs(old_dur - planned_dur) > 250:
                    stale_media = True
                    stale_audio = True
                    stale_reason = f"legacy source.mp4 duration mismatch ({old_dur}ms vs planned {planned_dur}ms)"
            except Exception:
                stale_media = True
                stale_audio = True
                stale_reason = "unreadable legacy source.mp4"
        if stale_media:
            d.log(
                f"[{cid}]     Stale chunk media detected ({stale_reason}); "
                f"invalidating {'video/scene' if not stale_audio else 'old source/audio/ASR/scene/translation'} artifacts ..."
            )
            unlink_names = (
                ("source.mp4", "source_meta.json", "scenes.json")
                if not stale_audio
                else (
                    "source.mp4",
                    "source_meta.json",
                    "audio_16k.wav",
                    "asr_words.json",
                    "scenes.json",
                    "cues.json",
                    "bgm_profile.json",
                    "translated_cues.json",
                    "polished_cues.json",
                    "synced_cues.json",
                    "synced_cues_auto.json",
                )
            )
            for name in unlink_names:
                (chunk_dir / name).unlink(missing_ok=True)
        return stale_media, stale_audio

    boundary_invalidated, audio_invalidated = _invalidate_if_boundary_shifted()

    manifest = JobManifest.load(job_dir)
    prep_config = {
        "media": {
            "max_height": max_height,
            "chunk": chunk,
            "media_fp": expected_fp["fingerprint"],
        },
        "extract": {"detect_scene_cuts": detect_scene_cuts},
        "asr": {"engine": asr_engine, "model": asr_model, "device": asr_device},
        "cues": {"detect_scene_cuts": detect_scene_cuts, "diarizer": diarizer},
    }
    prep_config["cues"]["source_caption_identity"] = caption_identity(meta, job_dir)
    prep_specs = chunk_stage_specs(job_dir, chunk_dir, config=prep_config)[:4]
    if (
        not audio_only
        and not boundary_invalidated
        and all(manifest.is_fresh(spec) for spec in prep_specs)
    ):
        if existing_source.is_file():
            return {
                "chunk_dir": chunk_dir,
                "source_video": existing_source,
                "src_info": d.ffprobe_media(existing_source),
                "wav_16k": chunk_dir / "audio_16k.wav",
                "scenes": d.read_json(chunk_dir / "scenes.json")
                if (chunk_dir / "scenes.json").exists()
                else [],
                "asr_data": d.read_json(chunk_dir / "asr_words.json"),
                "cues": d.read_json(chunk_dir / "cues.json"),
                "bgm_profile": d.read_json(chunk_dir / "bgm_profile.json"),
                "used_full_source": resolved_full_source is not None,
                "prep_elapsed_s": 0.0,
            }
        if direct_media_source is not None and direct_media_source.is_file():
            src_info, start_ms, dur_ms = _compute_scaled_chunk_src_info(
                d.ffprobe_media(direct_media_source),
                chunk,
                max_height=max_height,
            )
            return {
                "chunk_dir": chunk_dir,
                "source_video": direct_media_source,
                "src_info": src_info,
                "source_start_ms": start_ms,
                "source_duration_ms": dur_ms,
                "max_height": max_height,
                "wav_16k": chunk_dir / "audio_16k.wav",
                "scenes": d.read_json(chunk_dir / "scenes.json")
                if (chunk_dir / "scenes.json").exists()
                else [],
                "asr_data": d.read_json(chunk_dir / "asr_words.json"),
                "cues": d.read_json(chunk_dir / "cues.json"),
                "bgm_profile": d.read_json(chunk_dir / "bgm_profile.json"),
                "used_full_source": resolved_full_source is not None,
                "prep_elapsed_s": 0.0,
            }

    if audio_only:
        wav_out = chunk_dir / "audio_16k.wav"
        full_audio_cand = (
            Path(meta["full_audio_path"])
            if meta.get("full_audio_path")
            else None
        )
        if wav_out.exists() and wav_out.stat().st_size > 1000:
            wav_16k = wav_out
        elif full_audio_cand is not None and full_audio_cand.exists():
            d.log(
                f"[{cid}] [Pass-0 audio] Slicing 16kHz PCM from {full_audio_cand.name} ..."
            )
            wav_16k = d.extract_chunk_audio_from_full(
                full_audio_cand, chunk, wav_out
            )
        elif direct_media_source is not None and direct_media_source.exists():
            d.log(
                f"[{cid}] [Pass-0 audio] Slicing 16kHz PCM from {direct_media_source.name} (no video decode) ..."
            )
            wav_16k = d.extract_chunk_audio_from_full(
                direct_media_source, chunk, wav_out
            )
        elif existing_source.exists():
            wav_16k = d.extract_audio_16k(existing_source, wav_out)
        else:
            src_v = d.prepare_chunk_media(
                meta,
                chunk,
                chunk_dir,
                full_source_path=resolved_full_source,
                max_height=max_height,
            )
            wav_16k = d.extract_audio_16k(src_v, wav_out)
        if not existing_meta.exists():
            d.write_json(existing_meta, expected_fp)

        glossary_path = job_dir / "glossary.json"
        existing_glossary: dict[str, Any] | None = None
        if glossary_path.exists() and not force_glossary:
            try:
                existing_glossary = d.read_json(glossary_path)
            except Exception:
                existing_glossary = None
        asr_words_path = chunk_dir / "asr_words.json"
        audio_asr_spec = _audio_asr_stage_spec(
            cid, wav_16k, asr_words_path, prep_config["asr"]
        )
        cues_path = chunk_dir / "cues.json"
        bgm_path = chunk_dir / "bgm_profile.json"
        asr_fresh_p0 = (not audio_invalidated) and (
            manifest.is_fresh(audio_asr_spec) or manifest.is_fresh(prep_specs[2])
        )
        if asr_fresh_p0:
            asr_data = d.read_json(asr_words_path)
            if not manifest.is_fresh(audio_asr_spec):
                manifest.record_success(audio_asr_spec)
                manifest.save()
        else:
            init_prompt = d.build_asr_initial_prompt(
                meta, chunk, existing_glossary
            )
            d.log(
                f"[{cid}] [Pass-0 ASR] Running ASR (engine={asr_engine}, whisper_model={asr_model}, device={asr_device}) ..."
            )
            asr_data = d.transcribe_chunk_auto(
                wav_16k,
                asr_words_path,
                engine=asr_engine,
                model_size=asr_model,
                language=meta.get("language") or "en",
                initial_prompt=init_prompt,
                device=asr_device,
            )
            cues_path.unlink(missing_ok=True)
            bgm_path.unlink(missing_ok=True)
            manifest.record_success(audio_asr_spec)
            manifest.save()

        planned_dur_ms = max(
            1,
            int(
                chunk.get("duration_ms")
                or (int(chunk["source_end_ms"]) - int(chunk["source_start_ms"]))
            ),
        )
        scenes_path = chunk_dir / "scenes.json"
        known_scenes = (
            d.read_json(scenes_path)
            if (detect_scene_cuts and scenes_path.exists())
            else []
        )
        caption = chunk_caption(meta, chunk, asr_data, chunk_dir)
        if cues_path.exists() and bgm_path.exists() and (manifest.is_fresh(prep_specs[3]) or not meta.get("_caption_snapshot")):
            cues = d.read_json(cues_path)
            bgm_profile = d.read_json(bgm_path)
        else:
            cues = d.build_canonical_cues(
                asr_data,
                chunk_duration_ms=planned_dur_ms,
                scene_cuts_ms=known_scenes,
                wav_16k=wav_16k,
                **_supported_kwargs(d.build_canonical_cues, {"source_caption": caption}),
            )
            speech_spans = [(int(c["start_ms"]), int(c["end_ms"])) for c in cues]
            bgm_profile = d.detect_bgm_profile(wav_16k, speech_spans)
            d.write_json(bgm_path, bgm_profile)
            if not detect_scene_cuts or scenes_path.exists():
                d.write_json(cues_path, cues)
                manifest.record_success(prep_specs[3])
                manifest.save()

        return {
            "chunk_dir": chunk_dir,
            "wav_16k": wav_16k,
            "scenes": known_scenes,
            "asr_data": asr_data,
            "cues": cues,
            "bgm_profile": bgm_profile,
            "used_full_source": resolved_full_source is not None,
            "prep_elapsed_s": round(time.perf_counter() - t0, 3),
            "audio_only": True,
        }

    audio_asr_spec = _audio_asr_stage_spec(
        cid,
        chunk_dir / "audio_16k.wav",
        chunk_dir / "asr_words.json",
        prep_config["asr"],
    )
    pass0_asr_fresh = (not audio_invalidated) and manifest.is_fresh(audio_asr_spec)
    protected_pass0_outputs = (
        {chunk_dir / "audio_16k.wav", chunk_dir / "asr_words.json"}
        if pass0_asr_fresh
        else set()
    )

    stale = set(manifest.stale_stages(prep_specs))
    fresh = [spec.key not in stale for spec in prep_specs]
    if boundary_invalidated:
        fresh = [False] * len(prep_specs)
    for spec in prep_specs:
        previous = manifest.data["stages"].get(spec.key, {})
        if spec.key in stale and previous.get("input_fp") is not None:
            for path in spec.outputs:
                if path in protected_pass0_outputs:
                    continue
                path.unlink(missing_ok=True)
    manifest.set_state(
        prep_specs[0].key, "running", input_fp=prep_specs[0].fingerprint()
    )
    manifest.save()

    use_direct_source = (
        direct_media_source is not None
        and direct_media_source.exists()
        and not existing_source.exists()
    )
    source_start_ms: int | None = None
    source_duration_ms: int | None = None

    if use_direct_source and direct_media_source is not None:
        d.log(
            f"[{cid}] 1/8 Using direct source seek on {direct_media_source.name} (skipping CRF17 intermediate encode) ..."
        )
        source_video = direct_media_source
        src_info, source_start_ms, actual_dur_ms = _compute_scaled_chunk_src_info(
            d.ffprobe_media(direct_media_source),
            chunk,
            max_height=max_height,
        )
        source_duration_ms = actual_dur_ms
        d.write_json(
            existing_meta,
            {
                **expected_fp,
                "mode": "direct_seek",
                "source_path": str(direct_media_source),
                "duration_ms": actual_dur_ms,
                "width": src_info["width"],
                "height": src_info["height"],
                "fps": src_info["fps"],
                "has_audio": src_info.get("has_audio", True),
                "max_height": max_height,
            },
        )
        manifest.record_success(prep_specs[0])
        manifest.set_state(
            prep_specs[1].key, "running", input_fp=prep_specs[1].fingerprint()
        )
        manifest.save()
        d.log(
            f"[{cid}]     direct source ready: {src_info['width']}x{src_info['height']} "
            f"@ {src_info['fps']}fps, {actual_dur_ms}ms (seek={source_start_ms}..{source_start_ms + actual_dur_ms}ms)"
        )
    else:
        if resolved_full_source is not None and full_source_path is None:
            d.log(
                f"[{cid}] 1/8 Auto-reusing cached {resolved_full_source.name} for fast local chunk slicing ..."
            )
        else:
            d.log(f"[{cid}] 1/8 Preparing chunk source media ...")

        source_video = (
            chunk_dir / "source.mp4"
            if fresh[0]
            else d.prepare_chunk_media(
                meta,
                chunk,
                chunk_dir,
                full_source_path=resolved_full_source,
                max_height=max_height,
            )
        )
        manifest.record_success(prep_specs[0])
        manifest.set_state(
            prep_specs[1].key, "running", input_fp=prep_specs[1].fingerprint()
        )
        manifest.save()
        src_info = d.ffprobe_media(source_video)
        actual_dur_ms = int(src_info["duration_ms"])
        d.log(
            f"[{cid}]     source.mp4 ready: {src_info['width']}x{src_info['height']} "
            f"@ {src_info['fps']}fps, {actual_dur_ms}ms"
        )

    # 2. Extract 16k WAV (reusing Pass-0 audio_16k.wav when already sliced) + scene cuts
    d.log(f"[{cid}] 2/8 Extracting audio & detecting scene cuts ...")
    wav_out = chunk_dir / "audio_16k.wav"
    if fresh[1] or pass0_asr_fresh or (wav_out.exists() and wav_out.stat().st_size > 1000):
        wav_16k = wav_out
    elif use_direct_source and meta.get("full_audio_path") and Path(meta["full_audio_path"]).exists():
        wav_16k = d.extract_chunk_audio_from_full(
            Path(meta["full_audio_path"]), chunk, wav_out
        )
    elif use_direct_source and src_info.get("has_audio", True):
        wav_16k = d.extract_chunk_audio_from_full(
            source_video, chunk, wav_out
        )
    elif not use_direct_source and src_info.get("has_audio", True):
        wav_16k = d.extract_audio_16k(source_video, wav_out)
    elif meta.get("full_audio_path") and Path(meta["full_audio_path"]).exists():
        wav_16k = d.extract_chunk_audio_from_full(
            Path(meta["full_audio_path"]), chunk, wav_out
        )
    else:
        raise RuntimeError(
            f"Chunk source video has no audio stream and no full_audio_path available: {source_video}"
        )

    scenes_path = chunk_dir / "scenes.json"
    if detect_scene_cuts:
        if scenes_path.exists():
            scenes = d.read_json(scenes_path)
        elif source_start_ms is not None and source_duration_ms is not None:
            scenes = d.detect_scenes(
                source_video,
                start_ms=source_start_ms,
                duration_ms=source_duration_ms,
            )
            d.write_json(scenes_path, scenes)
        else:
            scenes = d.detect_scenes(source_video)
            d.write_json(scenes_path, scenes)
    else:
        scenes = []
    d.log(f"[{cid}]     Detected {len(scenes)} visual scene cuts")
    manifest.record_success(prep_specs[1])
    manifest.set_state(
        prep_specs[2].key, "running", input_fp=prep_specs[2].fingerprint()
    )
    manifest.save()

    # 3. High-precision word-level ASR (reuses Pass-0 S4_audio result without re-running ASR)
    glossary_path = job_dir / "glossary.json"
    existing_glossary = None
    if glossary_path.exists() and not force_glossary:
        try:
            existing_glossary = d.read_json(glossary_path)
        except Exception:
            existing_glossary = None
    asr_words_path = chunk_dir / "asr_words.json"
    audio_asr_spec = _audio_asr_stage_spec(
        cid, wav_16k, asr_words_path, prep_config["asr"]
    )
    asr_already_fresh = fresh[2] or pass0_asr_fresh or manifest.is_fresh(audio_asr_spec)
    had_cached_asr = asr_words_path.exists()
    init_prompt = d.build_asr_initial_prompt(meta, chunk, existing_glossary)
    d.log(
        f"[{cid}] 3/8 Running ASR (engine={asr_engine}, whisper_model={asr_model}, device={asr_device}) ..."
    )
    asr_data = (
        d.read_json(asr_words_path)
        if asr_already_fresh
        else d.transcribe_chunk_auto(
            wav_16k,
            asr_words_path,
            engine=asr_engine,
            model_size=asr_model,
            language=meta.get("language") or "en",
            initial_prompt=init_prompt,
            device=asr_device,
        )
    )
    manifest.record_success(prep_specs[2])
    manifest.set_state(
        prep_specs[3].key, "running", input_fp=prep_specs[3].fingerprint()
    )
    manifest.save()
    d.log(
        f"[{cid}]     ASR [{asr_data.get('provider')}] done on {asr_data.get('device_used')} "
        f"({asr_data.get('compute_type')}) in {asr_data.get('elapsed_s', '?')}s: "
        f"{len(asr_data.get('words') or [])} words"
    )

    # 4. Global DP semantic-prosodic cues + 10ms acoustic RMS edge tightening + BGM energy profiling
    cues_path = chunk_dir / "cues.json"
    bgm_path = chunk_dir / "bgm_profile.json"
    reused_cues = False
    cues: list[dict[str, Any]] = []
    bgm_profile: dict[str, Any] = {}
    caption = chunk_caption(meta, chunk, asr_data, chunk_dir)
    if (fresh[3] or not meta.get("_caption_snapshot")) and asr_already_fresh and cues_path.exists() and bgm_path.exists():
        try:
            cand_cues = d.read_json(cues_path)
            cand_bgm = d.read_json(bgm_path)
            if (
                isinstance(cand_cues, list)
                and cand_cues
                and isinstance(cand_cues[0], dict)
                and "sentence_id" in cand_cues[0]
                and isinstance(cand_bgm, dict)
            ):
                cues = cand_cues
                bgm_profile = cand_bgm
                reused_cues = True
                d.log(
                    f"[{cid}] 4/8 Reusing cached cues.json ({len(cues)} cues) & bgm_profile.json"
                )
        except Exception:
            reused_cues = False

    if not reused_cues:
        cues = d.build_canonical_cues(
            asr_data,
            chunk_duration_ms=actual_dur_ms,
            scene_cuts_ms=scenes,
            wav_16k=wav_16k,
            **_supported_kwargs(d.build_canonical_cues, {"source_caption": caption}),
        )
        d.write_json(cues_path, cues)
        d.log(
            f"[{cid}] 4/8 Built {len(cues)} DP-segmented semantic cues (acoustic edge tightened + word timestamps)"
        )

        speech_spans = [(int(c["start_ms"]), int(c["end_ms"])) for c in cues]
        bgm_profile = d.detect_bgm_profile(wav_16k, speech_spans)
        d.write_json(bgm_path, bgm_profile)
        d.log(
            f"[{cid}]     BGM profile: bg={bgm_profile.get('bg_rms_db')} dBFS, speech={bgm_profile.get('speech_rms_db')} dBFS, "
            f"ratio={bgm_profile.get('bg_to_speech_db')} dB -> recommended={bgm_profile['recommended_mode']}"
        )

    if diarizer:
        from ..diarization import assign_speakers_to_cues
        from .registries import diarizer_registry
        provider = diarizer_registry.create(diarizer)
        segments = provider.diarize(wav_16k, cues=cues if diarizer == "pause_turn" else None)
        cues = assign_speakers_to_cues(cues, segments)
        d.write_json(cues_path, cues)
    manifest.record_success(prep_specs[3])
    manifest.save()
    out_prep: dict[str, Any] = {
        "chunk_dir": chunk_dir,
        "source_video": source_video,
        "src_info": src_info,
        "wav_16k": wav_16k,
        "scenes": scenes,
        "asr_data": asr_data,
        "cues": cues,
        "bgm_profile": bgm_profile,
        "used_full_source": resolved_full_source is not None,
        "prep_elapsed_s": round(time.perf_counter() - t0, 3),
    }
    if source_start_ms is not None and source_duration_ms is not None:
        out_prep["source_start_ms"] = source_start_ms
        out_prep["source_duration_ms"] = source_duration_ms
        out_prep["max_height"] = max_height
    return out_prep

@_record_stage_failure
def _execute_chunk_stage(
    job_dir: Path,
    chunk: dict[str, Any],
    *,
    meta: dict[str, Any],
    prep: dict[str, Any],
    asr_model: str,
    voice: str,
    tts_provider: str,
    tts_rate: str,
    bgm_mode: str,
    bilingual: bool,
    both_subs: bool,
    sub_box: bool,
    force_glossary: bool = False,
    llm_config: LLMConfig | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    two_pass_reflect: bool = False,
    use_editable: bool = False,
    video_encoder: str = "auto",
    tts_concurrency: int = 3,
    enable_term_notes: bool = True,
    before_render_wait: Callable[[], None] | None = None,
    audio_config: AudioMixConfig | None = None,
    audio_consistency: str = "global",
    effective_bgm_mode_override: str | None = None,
    tier1_term_repairs: list[dict[str, Any]] | None = None,
    no_sub: bool = False,
    runtime_config: RuntimeConfig | None = None,
    reset_human_edits: bool = False,
    force_rerun: bool = False,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] | None = None,
    hermetic: bool = False,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    """Steps 5-8 (glossary + living terms + 2-layer story memory -> sync dub -> mix -> render & review)."""
    d = resolve_deps(deps)
    cid = chunk["chunk_id"]
    chunk_dir: Path = prep["chunk_dir"]
    source_video: Path = prep["source_video"]
    src_info: dict[str, Any] = prep["src_info"]
    asr_data: dict[str, Any] = prep["asr_data"]
    cues: list[dict[str, Any]] = prep["cues"]
    bgm_profile: dict[str, Any] = prep["bgm_profile"]

    editable_path = chunk_dir / "cues_editable.json"
    baseline_path = chunk_dir / "synced_cues_auto.json"
    if not baseline_path.exists():
        baseline_path = chunk_dir / "synced_cues.json"
    baseline = d.read_json(baseline_path) if baseline_path.exists() else []
    locked_edits = protect_human_edits(editable_path, baseline, reset=reset_human_edits)
    style = runtime_config.style_profile if runtime_config else None
    effective_glossary_packs = (
        tuple(glossary_packs)
        if glossary_packs is not None
        else (style.glossary_packs if style is not None else None)
    )
    effective_extra_packs = tuple(extra_glossary_packs or ())
    stage_config = _production_stage_config(
        runtime=runtime_config,
        voice=voice,
        tts_provider=tts_provider,
        tts_rate=tts_rate,
        llm_config=llm_config or d.resolve_llm_config(),
        two_pass_reflect=two_pass_reflect,
        glossary_packs=effective_glossary_packs,
        extra_glossary_packs=effective_extra_packs,
        deps=d,
    )
    manifest = JobManifest.load(job_dir)
    script_spec = chunk_stage_specs(job_dir, chunk_dir, config=stage_config)[4]
    tone_kwargs = {"tone": style.tone} if style and runtime_config.tone_active else {}
    # 5. Economic tiered translation pipeline: living glossary -> two-layer memory -> duration-budgeted Tier-1
    glossary_path = job_dir / "glossary.json"
    cfg = llm_config or d.resolve_llm_config()
    tracker = LLMCallTracker()
    semantic_review_group_ids = None
    repair_metadata = manifest.data["stages"].get(cid + ":S7_dub", {}).get("metadata", {})
    gd_for_repair = d.read_json(glossary_path) if glossary_path.is_file() else {}
    can_repair_cache = (
        not force_rerun and not force_glossary and not reset_human_edits and not locked_edits
        and repair_metadata.get("cache_repair")
        and repair_metadata.get("cache_repair_translation_identity") == script_spec.config["translation_identity"]
        and repair_metadata.get("cache_repair_glossary_fp") == d.compute_glossary_fingerprint(gd_for_repair)
        and repair_metadata.get("cache_repair_policy") == d.audit_policy_version()
        and repair_metadata.get("cache_repair_inputs") == input_fingerprint((chunk_dir / "polished_cues.json", editable_path))
    )
    tier2_desc = "Index-Homura-9B(free)"
    if tier2_config is not None:
        tier2_desc = tier2_config.model
    elif fallback_config is not None:
        tier2_desc = fallback_config.model
    d.log(
        f"[{cid}] 5/8 Glossary + duration-budgeted Tier-1 ({cfg.model}) "
        f"[two_pass_reflect={two_pass_reflect}, tier2={tier2_desc}] ..."
    )
    if can_repair_cache:
        glossary_data = gd_for_repair
        polished_cues, tier1_term_repairs, semantic_review_group_ids = repair_cached_final_cues(
            d.read_json(chunk_dir / "synced_cues.json"), repair_metadata["cache_repair"], glossary_data,
            llm_config=cfg, tracker=tracker, tone=style.tone if style and runtime_config.tone_active else None,
            voice_sps=stage_config["translation"]["voice_sps"],
            previous_cue=(_load_semantic_context(job_dir, chunk, deps=d).get("prev_context_cues") or [None])[-1], deps=d)
        d.write_json(chunk_dir / "polished_cues.json", {"mode": "cache_targeted_repair", "cues": polished_cues})
        manifest.record_success(script_spec)
        manifest.save()
    elif not force_glossary and not force_rerun and manifest.is_fresh(script_spec):
        glossary_data = d.read_json(glossary_path)
        polished_raw = d.read_json(chunk_dir / "polished_cues.json")
        polished_cues = (
            polished_raw.get("cues", [])
            if isinstance(polished_raw, dict)
            else polished_raw
        )
        tier1_term_repairs = []
    else:
        manifest.set_state(
            script_spec.key, "running", input_fp=script_spec.fingerprint()
        )
        manifest.save()
        pack_kwargs = _supported_kwargs(
            d.extract_or_load_glossary,
            {
                "glossary_packs": effective_glossary_packs,
                "extra_glossary_packs": effective_extra_packs,
                "hermetic": bool(hermetic),
            },
        )
        glossary_data = d.extract_or_load_glossary(
            meta,
            cues,
            glossary_path,
            force=force_glossary,
            llm_config=cfg,
            tracker=tracker,
            **tone_kwargs,
            **pack_kwargs,
            **(_supported_kwargs(d.extract_or_load_glossary, {"llm_client": d.llm_transport}) if d.llm_transport is not None else {}),
        )
        d.ensure_glossary_schema(glossary_data)

        # Pre-Block-1 domain term discovery & 4-way classification (skipped when Pass-0 global glossary is frozen)
        if bool(glossary_data.get("frozen")) and not force_glossary:
            d.log(
                f"[{cid}]     Using frozen glossary ({len(glossary_data.get('glossary') or {})} terms, "
                f"scope={glossary_data.get('scope')}); skipping pre-block enrichment"
            )
        else:
            pre_added = d.enrich_chunk_glossary_before_translate(
                cues,
                meta=meta,
                chunk=chunk,
                glossary_data=glossary_data,
                glossary_path=glossary_path,
                llm_config=cfg,
                tracker=tracker,
                **tone_kwargs,
                **(_supported_kwargs(d.enrich_chunk_glossary_before_translate, {"llm_client": d.llm_transport}) if d.llm_transport is not None else {}),
            )
            if pre_added:
                summary_terms = ", ".join(
                    f"{e['source']}->{e['target']}[{e['policy']}]"
                    for e in pre_added[:8]
                )
                d.log(
                    f"[{cid}]     Pre-block glossary locked {len(pre_added)} new term(s): {summary_terms}"
                )

        story_state_path = job_dir / "story_state.json"
        d.seed_story_premise(story_state_path, meta=meta, glossary_data=glossary_data)
        cur_idx = int(chunk.get("chunk_index", 0))
        video_premise, recent_summary, prev_ctx = d.load_story_context(
            story_state_path, cur_idx
        )
        prev_ctx = _load_semantic_context(job_dir, chunk, deps=d).get("prev_context_cues") or prev_ctx
        if not prev_ctx and cur_idx > 0:
            prev_dir = job_dir / "chunks" / f"chunk_{cur_idx - 1:03d}"
            for fname in ("polished_cues.json", "translated_cues.json"):
                prev_file = prev_dir / fname
                if prev_file.exists():
                    try:
                        prev_ctx = (d.read_json(prev_file).get("cues") or [])[
                            -3:
                        ]
                    except Exception:
                        prev_ctx = []
                    break

        voice_sps = (
            style.tts.voice_sps
            if style
            else d.voice_speech_rate_sps.get(
                d.resolve_voice(voice), 4.55
            )
        )
        translated_cues_path = chunk_dir / "translated_cues.json"
        translated_cues = d.translate_cues_in_blocks(
            cues,
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            out_path=translated_cues_path,
            glossary_path=glossary_path,
            prev_context_cues=prev_ctx,
            video_premise=video_premise,
            story_summary=recent_summary,
            story_state_out=story_state_path,
            voice_sps=voice_sps,
            llm_config=cfg,
            tracker=tracker,
            tier2_config=tier2_config,
            **tone_kwargs,
            **(_supported_kwargs(d.translate_cues_in_blocks, {"llm_client": d.llm_transport}) if d.llm_transport is not None else {}),
        )
        tier1_term_repairs: list[dict[str, Any]] = []
        if translated_cues_path.exists():
            try:
                tc_raw = d.read_json(translated_cues_path)
                if isinstance(tc_raw, dict) and isinstance(
                    tc_raw.get("tier1_term_repairs"), list
                ):
                    tier1_term_repairs = list(tc_raw["tier1_term_repairs"])
            except Exception:
                tier1_term_repairs = []
        if tier1_term_repairs:
            accepted_rep = sum(1 for r in tier1_term_repairs if r.get("accepted", True))
            d.log(
                f"[{cid}]     Tier-1 deterministic terminology auto-repair: {accepted_rep}/{len(tier1_term_repairs)} group(s) repaired"
            )
        if two_pass_reflect:
            polished_cues = d.reflect_polish_cues(
                translated_cues,
                meta=meta,
                chunk=chunk,
                glossary_data=glossary_data,
                out_path=chunk_dir / "polished_cues.json",
                **(_supported_kwargs(d.reflect_polish_cues, {"llm_client": d.llm_transport}) if d.llm_transport is not None else {}),
                llm_config=cfg,
                tracker=tracker,
                **tone_kwargs,
            )
        else:
            polished_cues = translated_cues
            d.write_json(
                chunk_dir / "polished_cues.json",
                {
                    "mode": "single_pass_budgeted",
                    "model": cfg.model,
                    "base_url": d.sanitize_llm_config_for_report(cfg)[
                        "base_url"
                    ],
                    "cues": polished_cues,
                },
            )

        if locked_edits:
            for cue in polished_cues:
                edit = locked_edits.get(int(cue["id"]))
                if edit is not None:
                    cue.update(
                        zh_initial=edit.get("zh", ""),
                        human_locked=True,
                        en_clean=edit.get("en_clean", cue.get("en_clean", "")),
                        speaker_id=edit.get("speaker_id", cue.get("speaker_id")),
                    )
            polished_payload = read_json(chunk_dir / "polished_cues.json")
            if isinstance(polished_payload, dict):
                polished_payload["cues"] = polished_cues
            else:
                polished_payload = polished_cues
            write_json(chunk_dir / "polished_cues.json", polished_payload)
        if all(path.is_file() for path in (*script_spec.inputs, *script_spec.outputs)):
            manifest.record_success(script_spec)
            manifest.save()
        from ..quality.repair import retire_superseded_repair
        retire_superseded_repair(job_dir, chunk_dir)
    asr_label = (
        f"{asr_data.get('provider', 'asr')}:{asr_data.get('model_size', asr_model)}"
    )

    # 6-8. Bidirectional sync (batched Tier-2 surgical escalation) -> cues_editable.json -> mix -> strict subs -> render & review
    d.log(
        f"[{cid}] 6-8/8 Running bidirectional sync, audio mix, hardsub render & verification ..."
    )
    res = _call_with_optional_deps(
        d.dub_mix_and_render,
        _dub_mix_and_render,
        d,
        job_dir=job_dir,
        chunk_dir=chunk_dir,
        meta=meta,
        chunk=chunk,
        source_video=source_video,
        src_info=src_info,
        polished_cues=polished_cues,
        glossary_data=glossary_data,
        bgm_profile=bgm_profile,
        bgm_mode=bgm_mode,
        voice=voice,
        tts_provider=tts_provider,
        tts_rate=tts_rate,
        bilingual=bilingual,
        both_subs=both_subs,
        sub_box=sub_box,
        asr_model=asr_label,
        use_editable=use_editable,
        llm_config=cfg,
        tier2_config=tier2_config,
        fallback_config=fallback_config,
        tracker=tracker,
        video_encoder=video_encoder,
        tts_concurrency=tts_concurrency,
        enable_term_notes=enable_term_notes,
        before_render_wait=before_render_wait,
        audio_config=audio_config,
        audio_consistency=audio_consistency,
        effective_bgm_mode_override=effective_bgm_mode_override,
        tier1_term_repairs=tier1_term_repairs,
        no_sub=no_sub,
        runtime_config=runtime_config,
        reset_human_edits=reset_human_edits,
        force_rerun=force_rerun,
        **_supported_kwargs(d.dub_mix_and_render or _dub_mix_and_render,
                            {"semantic_review_group_ids": semantic_review_group_ids}),
        **(
            {
                "source_start_ms": prep["source_start_ms"],
                "source_duration_ms": prep["source_duration_ms"],
                "max_height": prep.get("max_height"),
            }
            if prep.get("source_start_ms") is not None and prep.get("source_duration_ms") is not None
            else {}
        ),
    )
    asr_summary: dict[str, Any] = {
        "provider": asr_data.get("provider"),
        "model_size": asr_data.get("model_size"),
        "device_used": asr_data.get("device_used"),
        "elapsed_s": asr_data.get("elapsed_s"),
        "word_count": len(asr_data.get("words") or []),
    }
    if asr_data.get("seam_stats") is not None:
        asr_summary["seam_stats"] = asr_data["seam_stats"]
    res["asr"] = asr_summary
    res["used_full_source"] = bool(prep.get("used_full_source", False))
    res["prep_elapsed_s"] = prep.get("prep_elapsed_s")
    summarize_job_caption(job_dir, [chunk])
    audit_path = chunk_dir / "source_caption_audit.json"
    if audit_path.exists():
        audit = d.read_json(audit_path)
        res["source_caption"] = {k: audit.get(k) for k in ("status", "reason", "provenance", "raw_digest", "metrics")}
    return res

def _is_hermetic_args(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "config", None) or os.environ.get("YT2BILI_CONFIG"))


def _run_single_chunk(
    job_dir: Path,
    chunk: dict[str, Any],
    *,
    meta: dict[str, Any],
    asr_engine: str = "auto",
    asr_model: str,
    asr_device: str,
    voice: str,
    tts_provider: str,
    tts_rate: str,
    bgm_mode: str,
    bilingual: bool,
    both_subs: bool,
    sub_box: bool,
    max_height: int,
    detect_scene_cuts: bool,
    force_glossary: bool = False,
    llm_config: LLMConfig | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    two_pass_reflect: bool = False,
    use_editable: bool = False,
    full_source_path: Path | None = None,
    video_encoder: str = "auto",
    tts_concurrency: int = 3,
    enable_term_notes: bool = True,
    audio_config: AudioMixConfig | None = None,
    audio_consistency: str = "global",
    effective_bgm_mode_override: str | None = None,
    no_sub: bool = False,
    runtime_config: RuntimeConfig | None = None,
    reset_human_edits: bool = False,
    force_rerun: bool = False,
    diarizer: str | None = None,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] | None = None,
    hermetic: bool = False,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    t0 = time.perf_counter()
    d.log(f"=== Running {chunk['chunk_id']} ({chunk['title']}) ===")
    gd_path = job_dir / "glossary.json"
    d.seed_story_premise(job_dir / "story_state.json", meta=meta,
        glossary_data=d.read_json(gd_path) if gd_path.exists() else None)
    if not (force_rerun or force_glossary or reset_human_edits):
        config = _production_stage_config(runtime=runtime_config, voice=voice,
            tts_provider=tts_provider, tts_rate=tts_rate, audio_config=audio_config,
            bgm_mode=effective_bgm_mode_override or bgm_mode,
            bilingual=bilingual, both_subs=both_subs, no_sub=no_sub, sub_box=sub_box,
            enable_term_notes=enable_term_notes, video_encoder=video_encoder,
            llm_config=llm_config or d.resolve_llm_config(), tier2_config=tier2_config,
            fallback_config=fallback_config, two_pass_reflect=two_pass_reflect, deps=d)
        config["dubbing"]["semantic_context"] = _load_semantic_context(job_dir, chunk, deps=d)
        config.update(media={"max_height": max_height, "chunk": chunk,
            "media_fp": d.compute_chunk_media_fingerprint(meta, chunk,
                full_source_path=(d.resolve_full_source_path or _resolve_full_source_path)(job_dir, full_source_path),
                max_height=max_height)["fingerprint"]},
            extract={"detect_scene_cuts": detect_scene_cuts},
            asr={"engine": asr_engine, "model": asr_model, "device": asr_device},
            cues={"detect_scene_cuts": detect_scene_cuts, "diarizer": diarizer,
                  "source_caption_identity": caption_identity(meta, job_dir)})
        directory = job_dir / "chunks" / chunk["chunk_id"]
        if _is_chunk_completed(directory, bilingual=bilingual, both_subs=both_subs,
                               no_sub=no_sub, expected_chunk=chunk, expected_stage_config=config, deps=d):
            report = d.read_json(directory / "sync_report.json")
            from ..subtitle_variants import CHUNK_FILENAMES
            variant = "none" if no_sub else "bilingual" if bilingual and not both_subs else "zh_single"
            return {"ok": True, "skipped": True, "chunk_id": chunk["chunk_id"],
                    "chunk_title": chunk["title"], "media": report.get("media"),
                    "sync_metrics": report.get("sync_metrics"), "elapsed_s": round(time.perf_counter() - t0, 3),
                    "effective_bgm_mode": report.get("config", {}).get("bgm_mode"),
                    "style_profile": runtime_config.style_profile.name if runtime_config else "tech_walkthrough",
                    "channel": sanitize_channel_for_report(runtime_config.channel) if runtime_config and runtime_config.channel else None,
                    "outputs": {"sub_mp4": str(directory / CHUNK_FILENAMES[variant]),
                                "sync_report": str(directory / "sync_report.json"),
                                "review_html": str(directory / "review.html")}}
    prep = _call_with_optional_deps(
        d.prepare_chunk_stage,
        _prepare_chunk_stage,
        d,
        job_dir,
        chunk,
        meta=meta,
        asr_engine=asr_engine,
        asr_model=asr_model,
        asr_device=asr_device,
        diarizer=diarizer,
        max_height=max_height,
        detect_scene_cuts=detect_scene_cuts,
        force_glossary=force_glossary,
        full_source_path=full_source_path,
    )
    if effective_bgm_mode_override is None:
        effective_bgm_mode_override = d.resolve_job_bgm_mode(
            job_dir,
            bgm_mode=bgm_mode,
            audio_consistency=audio_consistency,
            bgm_profile=prep.get("bgm_profile"),
            full_source_path=full_source_path
            or (Path(meta["source"]) if meta.get("source_type") == "local" else None),
        )
    exec_target = d.execute_chunk_stage or _execute_chunk_stage
    pack_kwargs = _supported_kwargs(
        exec_target,
        {
            "glossary_packs": glossary_packs,
            "extra_glossary_packs": tuple(extra_glossary_packs or ()),
            "hermetic": bool(hermetic),
        },
    )
    res = _call_with_optional_deps(
        d.execute_chunk_stage,
        _execute_chunk_stage,
        d,
        job_dir,
        chunk,
        meta=meta,
        prep=prep,
        asr_model=asr_model,
        voice=voice,
        tts_provider=tts_provider,
        tts_rate=tts_rate,
        bgm_mode=bgm_mode,
        bilingual=bilingual,
        both_subs=both_subs,
        no_sub=no_sub,
        runtime_config=runtime_config,
        reset_human_edits=reset_human_edits,
        force_rerun=force_rerun,
        sub_box=sub_box,
        force_glossary=force_glossary,
        llm_config=llm_config,
        tier2_config=tier2_config,
        fallback_config=fallback_config,
        two_pass_reflect=two_pass_reflect,
        use_editable=use_editable,
        video_encoder=video_encoder,
        tts_concurrency=tts_concurrency,
        enable_term_notes=enable_term_notes,
        audio_config=audio_config,
        audio_consistency=audio_consistency,
        effective_bgm_mode_override=effective_bgm_mode_override,
        **pack_kwargs,
    )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def cmd_run_chunk(
    args: argparse.Namespace,
    *,
    audio_config: AudioMixConfig | None = None,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    llm_cfg, tier2_cfg, fallback_cfg = _call_with_optional_deps(
        d.resolve_cli_llm_configs, _resolve_cli_llm_configs, d, args
    )
    audio_cfg = audio_config or _call_with_optional_deps(
        d.resolve_cli_audio_config, _resolve_cli_audio_config, d, args
    )
    runtime_config = getattr(args, "_runtime_config", None) or _resolve_cli_runtime(
        args, deps=d
    )
    args = _with_runtime_args(args, runtime_config)
    job_dir = Path(args.jobs_dir) / args.job
    meta = d.read_json(job_dir / "meta.json")
    meta = acquire_job_caption(job_dir, meta, args, d)
    chunks = d.read_json(job_dir / "chunks.json")
    chunk = _call_with_optional_deps(
        d.resolve_chunk_target,
        _resolve_chunk_target,
        d,
        chunks,
        args.chunk,
        args.range,
    )
    glossary_packs = runtime_config.style_profile.glossary_packs
    extra_glossary_packs = tuple(getattr(args, "glossary_packs", None) or ())
    hermetic = _is_hermetic_args(args)

    run_target = d.run_single_chunk or _run_single_chunk
    pack_kwargs = _supported_kwargs(
        run_target,
        {
            "glossary_packs": glossary_packs,
            "extra_glossary_packs": extra_glossary_packs,
            "hermetic": hermetic,
        },
    )
    return _call_with_optional_deps(
        d.run_single_chunk,
        _run_single_chunk,
        d,
        job_dir,
        chunk,
        meta=meta,
        asr_engine=args.asr_engine,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
        diarizer=getattr(args, "diarizer", None),
        voice=args.voice,
        tts_provider=args.tts_provider,
        tts_rate=args.tts_rate,
        bgm_mode=audio_cfg.bgm_mode,
        audio_consistency=getattr(args, "audio_consistency", "global"),
        bilingual=args.bilingual,
        both_subs=args.both_subs,
        no_sub=getattr(args, "no_sub", False),
        sub_box=args.sub_box,
        max_height=args.max_height,
        detect_scene_cuts=not args.no_scene_detect,
        force_glossary=args.force_glossary,
        llm_config=llm_cfg,
        tier2_config=tier2_cfg,
        fallback_config=fallback_cfg,
        two_pass_reflect=args.two_pass_reflect,
        use_editable=False,
        runtime_config=runtime_config,
        reset_human_edits=getattr(args, "reset_human_edits", False),
        force_rerun=getattr(args, "force_rerun", False),
        video_encoder=args.video_encoder,
        tts_concurrency=args.tts_concurrency,
        enable_term_notes=not getattr(args, "no_term_notes", False),
        audio_config=audio_cfg,
        **pack_kwargs,
    )


def cmd_run_all(
    args: argparse.Namespace,
    *,
    audio_config: AudioMixConfig | None = None,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    llm_cfg, tier2_cfg, fallback_cfg = _call_with_optional_deps(
        d.resolve_cli_llm_configs, _resolve_cli_llm_configs, d, args
    )
    audio_cfg = audio_config or _call_with_optional_deps(
        d.resolve_cli_audio_config, _resolve_cli_audio_config, d, args
    )
    runtime_config = getattr(args, "_runtime_config", None) or _resolve_cli_runtime(
        args, deps=d
    )
    args = _with_runtime_args(args, runtime_config)
    t_total = time.perf_counter()
    job_dir = Path(args.jobs_dir) / args.job
    meta = d.read_json(job_dir / "meta.json")
    meta = acquire_job_caption(job_dir, meta, args, d)
    gd_path = job_dir / "glossary.json"
    d.seed_story_premise(job_dir / "story_state.json", meta=meta,
        glossary_data=d.read_json(gd_path) if gd_path.exists() else None)
    chunks = d.read_json(job_dir / "chunks.json")
    start = args.from_chunk
    end = args.to_chunk if args.to_chunk is not None else len(chunks) - 1
    target_chunks = chunks[start : end + 1]
    audio_consistency = getattr(args, "audio_consistency", "global")
    requested_bgm_mode = audio_cfg.bgm_mode
    glossary_packs = runtime_config.style_profile.glossary_packs
    extra_glossary_packs = tuple(getattr(args, "glossary_packs", None) or ())
    hermetic = _is_hermetic_args(args)

    effective_bgm_mode_override: str | None = None
    if requested_bgm_mode != "auto":
        effective_bgm_mode_override = (
            "none"
            if (requested_bgm_mode == "duck-original" and audio_cfg.orig_weight <= 0)
            else requested_bgm_mode
        )
    elif audio_consistency == "global" and (job_dir / "bgm_decision.json").exists():
        effective_bgm_mode_override = d.resolve_job_bgm_mode(job_dir)
        if (
            effective_bgm_mode_override == "duck-original"
            and audio_cfg.orig_weight <= 0
        ):
            effective_bgm_mode_override = "none"

    def _bound_prepare(*p_args: Any, **p_kwargs: Any) -> dict[str, Any]:
        return _call_with_optional_deps(
            d.prepare_chunk_stage, _prepare_chunk_stage, d, *p_args, **p_kwargs
        )

    def _bound_is_completed(*c_args: Any, **c_kwargs: Any) -> bool:
        return bool(
            _call_with_optional_deps(
                d.is_chunk_completed, _is_chunk_completed, d, *c_args, **c_kwargs
            )
        )

    def _bound_stage_config(*s_args: Any, **s_kwargs: Any) -> dict[str, Any]:
        return _cli_stage_config(*s_args, **s_kwargs, deps=d)

    prelim = resolve_pass0_prelim_state(
        job_dir,
        target_chunks,
        no_global_glossary_pass=bool(getattr(args, "no_global_glossary_pass", False)),
        force_glossary=bool(args.force_glossary),
        glossary_packs=glossary_packs,
        extra_glossary_packs=extra_glossary_packs,
        deps=d,
    )

    skip_flags: list[bool] = [
        (not args.force_rerun and not getattr(args, "reset_human_edits", False))
        and (prelim.prelim_fp != "__pending_glossary_rebuild__")
        and _bound_is_completed(
            job_dir / "chunks" / ch["chunk_id"],
            bilingual=args.bilingual,
            both_subs=args.both_subs,
            no_sub=getattr(args, "no_sub", False),
            expected_chunk=ch,
            expected_stage_config=_bound_stage_config(
                args,
                ch,
                llm_config=llm_cfg,
                tier2_config=tier2_cfg,
                fallback_config=fallback_cfg,
                audio_config=audio_cfg,
                effective_mode=effective_bgm_mode_override,
            ),
            expected_bgm_mode=effective_bgm_mode_override,
            expected_glossary_fingerprint=prelim.prelim_fp,
        )
        for ch in target_chunks
    ]
    any_pending = any(not sk for sk in skip_flags)

    # The download worker owns staging; only the coordinator publishes at the video join.
    full_source_path: Path | None = None
    pass0_will_run = (
        prelim.use_global_pass0
        and not (prelim.existing_frozen_covers and prelim.existing_gd is not None)
        and (any_pending or bool(args.force_glossary))
    )
    audio_path = Path(meta["full_audio_path"]) if meta.get("full_audio_path") else None
    download = FullSourceDownload(meta, job_dir, max_height=args.max_height,
        enabled=not args.no_full_source and any_pending,
        parallel=bool(pass0_will_run and audio_path and audio_path.is_file() and audio_path.stat().st_size > 1000),
        deps=d)
    if not any_pending and not args.no_full_source:
        download.path = (d.resolve_full_source_path or _resolve_full_source_path)(job_dir, None)
    with download:
        full_source_path = download.path
        if (
            audio_consistency == "global"
            and effective_bgm_mode_override is None
            and not pass0_will_run
        ):
            mode = d.resolve_job_bgm_mode(
                job_dir,
                bgm_mode=requested_bgm_mode,
                audio_consistency=audio_consistency,
                full_source_path=full_source_path
                or (Path(meta["source"]) if meta.get("source_type") == "local" else None),
            )
            if (job_dir / "bgm_decision.json").exists():
                effective_bgm_mode_override = (
                    "none"
                    if (mode == "duck-original" and audio_cfg.orig_weight <= 0)
                    else mode
                )
                skip_flags = [
                    sk
                    and _bound_is_completed(
                        job_dir / "chunks" / ch["chunk_id"],
                        bilingual=args.bilingual,
                        both_subs=args.both_subs,
                        no_sub=getattr(args, "no_sub", False),
                        expected_chunk=ch,
                        expected_stage_config=_bound_stage_config(
                            args,
                            ch,
                            llm_config=llm_cfg,
                            tier2_config=tier2_cfg,
                            fallback_config=fallback_cfg,
                            audio_config=audio_cfg,
                            effective_mode=effective_bgm_mode_override,
                            full_source_path=full_source_path,
                        ),
                        expected_bgm_mode=effective_bgm_mode_override,
                        expected_glossary_fingerprint=prelim.prelim_fp,
                    )
                    for ch, sk in zip(target_chunks, skip_flags)
                ]
                any_pending = any(not sk for sk in skip_flags)

        (
            prepped_by_pos,
            pass0_summary,
            pass0_active,
            _active_glossary_fp,
            effective_bgm_mode_override,
            skip_flags,
        ) = run_pass0_global_blueprint(
            job_dir,
            target_chunks,
            start=start,
            end=end,
            meta=meta,
            args=args,
            runtime_config=runtime_config,
            llm_cfg=llm_cfg,
            tier2_cfg=tier2_cfg,
            fallback_cfg=fallback_cfg,
            audio_cfg=audio_cfg,
            requested_bgm_mode=requested_bgm_mode,
            audio_consistency=audio_consistency,
            effective_bgm_mode_override=effective_bgm_mode_override,
            full_source_path=full_source_path,
            any_pending=any_pending,
            prelim=prelim,
            skip_flags=skip_flags,
            prepare_chunk_fn=_bound_prepare,
            is_completed_fn=_bound_is_completed,
            cli_stage_config_fn=_bound_stage_config,
            glossary_packs=glossary_packs,
            extra_glossary_packs=extra_glossary_packs,
            hermetic=hermetic,
            deps=d,
            before_video=download.join,
        )

        full_source_path = download.join()

    t_chunks = time.perf_counter()
    results: list[dict[str, Any]] = []
    skipped_count = 0
    executed_count = 0

    exec_target = d.execute_chunk_stage or _execute_chunk_stage
    exec_pack_kwargs = _supported_kwargs(
        exec_target,
        {
            "glossary_packs": glossary_packs,
            "extra_glossary_packs": extra_glossary_packs,
            "hermetic": hermetic,
        },
    )

    with ChunkPrefetcher(
        enabled=not args.no_prefetch,
        target_chunks=target_chunks,
        skip_flags=skip_flags,
        prepped_by_pos=prepped_by_pos,
        prepare_chunk_fn=_bound_prepare,
        deps=d,
    ) as prefetcher:
        for pos, ch in enumerate(target_chunks):
            cid = ch["chunk_id"]
            chunk_dir = job_dir / "chunks" / cid
            if skip_flags[pos]:
                rep_metrics: dict[str, Any] | None = None
                rep_usage: dict[str, Any] | None = None
                try:
                    rep_data = d.read_json(chunk_dir / "sync_report.json")
                    if isinstance(rep_data, dict):
                        rep_metrics = rep_data.get("sync_metrics")
                        rep_usage = rep_data.get("llm_usage")
                except Exception:
                    pass
                nr_cnt = int((rep_metrics or {}).get("needs_review_cues", 0))
                if nr_cnt > 0:
                    d.log(
                        f"[SKIP resumed WARNING] {cid} ({ch['title']}) completed with "
                        f"{nr_cnt} needs_review cue(s); inspect review.html or re-run with --force-rerun"
                    )
                else:
                    d.log(
                        f"[SKIP resumed] {cid} ({ch['title']}) already completed cleanly"
                    )
                entry: dict[str, Any] = {
                    "ok": True,
                    "chunk_id": cid,
                    "chunk_title": ch["title"],
                    "skipped": True,
                    "sync_metrics": rep_metrics,
                }
                if nr_cnt > 0:
                    entry["needs_review_warning"] = (
                        f"{nr_cnt} cue(s) marked needs_review"
                    )
                if rep_usage is not None:
                    entry["llm_usage"] = rep_usage
                results.append(entry)
                skipped_count += 1
                continue

            t_ch = time.perf_counter()
            is_first_exec = executed_count == 0
            chunk_force_glossary = bool(
                args.force_glossary and is_first_exec and not pass0_active
            )

            d.log(f"=== Running {cid} ({ch['title']}) ===")
            prep, was_prefetched, prefetch_wait_s = prefetcher.resolve_or_prepare(
                pos,
                job_dir=job_dir,
                chunk=ch,
                meta=meta,
                args=args,
                force_glossary=chunk_force_glossary,
                full_source_path=full_source_path,
            )

            if effective_bgm_mode_override is None or audio_consistency == "per-chunk":
                resolved_chunk_mode = d.resolve_job_bgm_mode(
                    job_dir,
                    bgm_mode=requested_bgm_mode,
                    audio_consistency=audio_consistency,
                    bgm_profile=prep.get("bgm_profile"),
                    full_source_path=full_source_path
                    or (
                        Path(meta["source"])
                        if meta.get("source_type") == "local"
                        else None
                    ),
                )
                if (
                    resolved_chunk_mode == "duck-original"
                    and audio_cfg.orig_weight <= 0
                ):
                    resolved_chunk_mode = "none"
                effective_bgm_mode_override = resolved_chunk_mode

            drain_prefetch = prefetcher.schedule_next(
                pos,
                current_cid=cid,
                job_dir=job_dir,
                meta=meta,
                args=args,
                full_source_path=full_source_path,
            )

            res = _call_with_optional_deps(
                d.execute_chunk_stage,
                _execute_chunk_stage,
                d,
                job_dir,
                ch,
                meta=meta,
                prep=prep,
                asr_model=args.asr_model,
                voice=args.voice,
                tts_provider=args.tts_provider,
                tts_rate=args.tts_rate,
                bgm_mode=requested_bgm_mode,
                audio_consistency=audio_consistency,
                effective_bgm_mode_override=effective_bgm_mode_override,
                bilingual=args.bilingual,
                both_subs=args.both_subs,
                no_sub=getattr(args, "no_sub", False),
                sub_box=args.sub_box,
                force_glossary=chunk_force_glossary,
                llm_config=llm_cfg,
                tier2_config=tier2_cfg,
                fallback_config=fallback_cfg,
                two_pass_reflect=args.two_pass_reflect,
                use_editable=False,
                runtime_config=runtime_config,
                reset_human_edits=getattr(args, "reset_human_edits", False),
                force_rerun=getattr(args, "force_rerun", False),
                video_encoder=args.video_encoder,
                tts_concurrency=args.tts_concurrency,
                enable_term_notes=not getattr(args, "no_term_notes", False),
                before_render_wait=drain_prefetch,
                audio_config=audio_cfg,
                **exec_pack_kwargs,
            )
            res["skipped"] = False
            res["prefetched"] = was_prefetched
            res["prefetch_wait_s"] = prefetch_wait_s
            res["elapsed_s"] = round(time.perf_counter() - t_ch, 3)
            results.append(res)
            executed_count += 1

    chunks_elapsed_s = round(time.perf_counter() - t_chunks, 3)
    total_elapsed_s = round(time.perf_counter() - t_total, 3)
    out_payload: dict[str, Any] = {
        "ok": True,
        "command": "run-all",
        "source_caption_audit": str(job_dir / "source_caption_audit.json"),
        "completed": len(results),
        "executed": executed_count,
        "skipped": skipped_count,
        "full_source_path": str(full_source_path) if full_source_path else None,
        "full_source_elapsed_s": round(download.elapsed_s, 3),
        "full_source_wait_s": round(download.wait_s, 3),
        "full_source_hidden_wait_s": round(download.hidden_wait_s, 3),
        "chunks_elapsed_s": chunks_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "results": results,
    }
    if pass0_summary is not None:
        out_payload["glossary_pass0"] = pass0_summary
    summarize_job_caption(job_dir, target_chunks)
    return out_payload


def cmd_re_render(
    args: argparse.Namespace,
    *,
    audio_config: AudioMixConfig | None = None,
    deps: PipelineDependencies | None = None,
) -> dict[str, Any]:
    d = resolve_deps(deps)
    llm_cfg, tier2_cfg, fallback_cfg = _call_with_optional_deps(
        d.resolve_cli_llm_configs, _resolve_cli_llm_configs, d, args
    )
    audio_cfg = audio_config or _call_with_optional_deps(
        d.resolve_cli_audio_config, _resolve_cli_audio_config, d, args
    )
    runtime_config = getattr(args, "_runtime_config", None) or _resolve_cli_runtime(
        args, deps=d
    )
    args = _with_runtime_args(args, runtime_config)
    job_dir = Path(args.jobs_dir) / args.job
    meta = d.read_json(job_dir / "meta.json")
    chunks = d.read_json(job_dir / "chunks.json")
    chunk = _call_with_optional_deps(
        d.resolve_chunk_target,
        _resolve_chunk_target,
        d,
        chunks,
        args.chunk,
        args.range,
    )
    chunk_dir = job_dir / "chunks" / chunk["chunk_id"]
    from ..quality.repair import require_current_analysis_source, require_current_caption_source
    require_current_analysis_source(job_dir, chunk_dir)
    require_current_caption_source(job_dir, chunk_dir)

    source_video = chunk_dir / "source.mp4"
    rr_direct_kwargs: dict[str, Any] = {}
    if source_video.exists():
        src_info = d.ffprobe_media(source_video)
    else:
        saved_meta: dict[str, Any] = {}
        if (chunk_dir / "source_meta.json").exists():
            try:
                raw_sm = d.read_json(chunk_dir / "source_meta.json")
                if isinstance(raw_sm, dict):
                    saved_meta = raw_sm
            except Exception:
                saved_meta = {}
        direct_cand: Path | None = None
        if saved_meta.get("source_path") and Path(saved_meta["source_path"]).exists():
            direct_cand = Path(saved_meta["source_path"])
        if direct_cand is None:
            _, direct_cand = _resolve_direct_media_source(job_dir, meta, deps=d)
        if direct_cand is None or not direct_cand.exists():
            raise FileNotFoundError(
                f"Chunk source video not found for re-render: {source_video}"
            )
        source_video = direct_cand
        max_h = int(
            saved_meta.get("max_height") or getattr(args, "max_height", 1080) or 1080
        )
        src_info, rr_start_ms, rr_dur_ms = _compute_scaled_chunk_src_info(
            d.ffprobe_media(source_video),
            chunk,
            max_height=max_h,
        )
        rr_direct_kwargs = {
            "source_start_ms": rr_start_ms,
            "source_duration_ms": rr_dur_ms,
            "max_height": max_h,
        }

    polished_path = chunk_dir / "polished_cues.json"
    translated_path = chunk_dir / "translated_cues.json"
    if polished_path.exists():
        raw_cues = d.read_json(polished_path)
    elif translated_path.exists():
        raw_cues = d.read_json(translated_path)
    else:
        raise FileNotFoundError(
            f"Neither polished_cues.json nor translated_cues.json exists in {chunk_dir}; run run-chunk first."
        )
    polished_cues = raw_cues.get("cues") if isinstance(raw_cues, dict) else raw_cues
    if not isinstance(polished_cues, list):
        raise ValueError(f"Invalid cues payload in {chunk_dir}")

    glossary_path = job_dir / "glossary.json"
    glossary_data = (
        d.read_json(glossary_path)
        if glossary_path.exists()
        else {"glossary": {}, "style": "自然口语化中文讲解"}
    )

    bgm_profile_path = chunk_dir / "bgm_profile.json"
    bgm_profile: dict[str, Any] | None = None
    if bgm_profile_path.exists():
        bgm_profile = d.read_json(bgm_profile_path)
    elif (chunk_dir / "audio_16k.wav").exists():
        speech_spans = [(int(c["start_ms"]), int(c["end_ms"])) for c in polished_cues]
        bgm_profile = d.detect_bgm_profile(chunk_dir / "audio_16k.wav", speech_spans)
        d.write_json(bgm_profile_path, bgm_profile)

    asr_model = "cached"
    asr_path = chunk_dir / "asr_words.json"
    if asr_path.exists():
        asr_raw = d.read_json(asr_path)
        prov = str(asr_raw.get("provider") or "").strip()
        msz = str(asr_raw.get("model_size") or "cached")
        asr_model = f"{prov}:{msz}" if prov else msz

    tier1_term_repairs_rr: list[dict[str, Any]] = []
    if translated_path.exists():
        try:
            tc_raw = d.read_json(translated_path)
            if isinstance(tc_raw, dict) and isinstance(
                tc_raw.get("tier1_term_repairs"), list
            ):
                tier1_term_repairs_rr = list(tc_raw["tier1_term_repairs"])
        except Exception:
            tier1_term_repairs_rr = []

    d.log(
        f"=== Re-rendering {chunk['chunk_id']} ({chunk['title']}) from cues_editable.json ==="
    )
    audio_consistency = getattr(args, "audio_consistency", "global")
    effective_bgm_mode = d.resolve_job_bgm_mode(
        job_dir,
        bgm_mode=audio_cfg.bgm_mode,
        audio_consistency=audio_consistency,
        bgm_profile=bgm_profile,
        full_source_path=Path(meta["source"])
        if meta.get("source_type") == "local"
        else None,
    )
    res = _call_with_optional_deps(
        d.dub_mix_and_render,
        _dub_mix_and_render,
        d,
        job_dir=job_dir,
        chunk_dir=chunk_dir,
        meta=meta,
        chunk=chunk,
        source_video=source_video,
        src_info=src_info,
        polished_cues=polished_cues,
        glossary_data=glossary_data,
        bgm_profile=bgm_profile,
        bgm_mode=audio_cfg.bgm_mode,
        audio_consistency=audio_consistency,
        effective_bgm_mode_override=effective_bgm_mode,
        voice=args.voice,
        tts_provider=args.tts_provider,
        tts_rate=args.tts_rate,
        bilingual=args.bilingual,
        both_subs=args.both_subs,
        no_sub=getattr(args, "no_sub", False),
        sub_box=args.sub_box,
        asr_model=asr_model,
        use_editable=True,
        runtime_config=runtime_config,
        reset_human_edits=getattr(args, "reset_human_edits", False),
        llm_config=llm_cfg,
        tier2_config=tier2_cfg,
        fallback_config=fallback_cfg,
        video_encoder=args.video_encoder,
        tts_concurrency=args.tts_concurrency,
        enable_term_notes=not getattr(args, "no_term_notes", False),
        audio_config=audio_cfg,
        tier1_term_repairs=tier1_term_repairs_rr,
        **rr_direct_kwargs,
    )
    res["command"] = "re-render"
    return res
