"""CLI entry point for yt2bili-proto: plan, run-chunk, run-all, re-render, stitch."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from typing import Any

from .config import (
    AUDIO_BGM_MODES, AUDIO_PRESETS, AUDIO_PRESET_ALIASES, AudioMixConfig,
    THINKING_LEVELS, THINKING_PROTOCOLS,
    AppConfig, StageLLMParams, load_app_config, resolve_app_llm_configs,
    resolve_audio_mix_config, sanitize_audio_config_for_report, sanitize_llm_config_for_report,
)
from .asr import build_asr_initial_prompt, build_canonical_cues, transcribe_chunk_auto
from .dubber import VOICE_PRESETS, resolve_voice, sync_cues_and_assemble
from .media import (
    compute_chunk_media_fingerprint,
    detect_bgm_profile,
    detect_scenes,
    detect_silences,
    download_full_audio,
    download_full_source,
    extract_audio_16k,
    extract_chunk_audio_from_full,
    fetch_source_metadata,
    plan_chunks,
    prepare_chunk_media,
    refine_chunk_boundaries_with_asr,
    resolve_job_bgm_mode,
    stitch_chunks,
)
from .render import (
    generate_subtitles,
    load_editable_overrides,
    mix_audio,
    render_chunk_outputs,
    resolve_video_encoder,
    verify_and_build_review_html,
    write_editable_cues,
)
from .translator import (
    LLMCallTracker,
    LLMConfig,
    VOICE_SPEECH_RATE_SPS,
    build_global_pass0_glossary,
    compute_glossary_fingerprint,
    enrich_chunk_glossary_before_translate,
    ensure_glossary_schema,
    extract_or_load_glossary,
    is_glossary_frozen_for_range,
    load_story_context,
    reflect_polish_cues,
    resolve_llm_config,
    resolve_tier2_config,
    translate_cues_in_blocks,
)
from .utils import ensure_dir, ffprobe_media, ms_to_hms, parse_timestamp_to_ms, read_json, write_json

DEFAULT_JOBS_ROOT = Path(__file__).resolve().parents[2] / "jobs"


def _log(msg: str) -> None:
    print(f"[yt2bili-proto] {msg}", file=sys.stderr, flush=True)


def _resolve_cli_llm_configs(args: argparse.Namespace) -> tuple[LLMConfig, LLMConfig | None, LLMConfig]:
    app = load_app_config(getattr(args, "config", None))
    overrides: dict[str, dict[str, Any]] = {}
    names = {f.name for f in fields(StageLLMParams)} | {
        "base_url", "model", "api_key_env", "timeout", "user_agent",
        "supports_temperature", "enable_thinking_false", "thinking_protocol", "enabled",
    }
    for role, prefix in (("tier1", "llm"), ("tier2", "tier2"), ("fallback", "fallback")):
        overrides[role] = {name: getattr(args, f"{prefix}_{name}", None) for name in names}
    return resolve_app_llm_configs(app, overrides)


def _resolve_cli_audio_config(args: argparse.Namespace) -> AudioMixConfig:
    app = load_app_config(getattr(args, "config", None))
    overrides = {
        f.name: getattr(args, "audio_preset" if f.name == "preset" else f.name, None)
        for f in fields(AudioMixConfig) if f.name != "bgm_mode"
    }
    explicit = getattr(args, "_explicit_bgm_mode", None)
    if explicit is True or (explicit is None and getattr(args, "bgm_mode", None) not in (None, "auto")):
        overrides["bgm_mode"] = args.bgm_mode
    return resolve_audio_mix_config(app_config=app, **overrides)


def _resolve_cli_llm_config(
    *,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key_env: str | None = None,
    app_config: AppConfig | None = None,
) -> LLMConfig:
    api_key: str | None = None
    if llm_api_key_env:
        api_key = os.environ.get(llm_api_key_env, "").strip()
        if not api_key:
            _log(f"WARNING: --llm-api-key-env '{llm_api_key_env}' is unset or empty")
    return resolve_llm_config(
        base_url=llm_base_url,
        api_key=api_key,
        model=llm_model,
        app_config=app_config,
    )


def _resolve_cli_tier2_config(
    *,
    tier2_base_url: str | None = None,
    tier2_model: str | None = None,
    tier2_api_key_env: str | None = None,
    fallback_cfg: LLMConfig | None = None,
    app_config: AppConfig | None = None,
) -> LLMConfig | None:
    api_key: str | None = None
    if tier2_api_key_env:
        api_key = os.environ.get(tier2_api_key_env, "").strip()
        if not api_key:
            _log(f"WARNING: --tier2-api-key-env '{tier2_api_key_env}' is unset or empty")
    return resolve_tier2_config(
        tier2_base_url=tier2_base_url,
        tier2_api_key=api_key,
        tier2_model=tier2_model,
        fallback_base_url=fallback_cfg.base_url if fallback_cfg else None,
        fallback_api_key=fallback_cfg.api_key if fallback_cfg else None,
        app_config=app_config,
    )


def _resolve_chunk_target(
    chunks: list[dict[str, Any]],
    chunk_idx: int,
    custom_range: str | None = None,
) -> dict[str, Any]:
    if custom_range:
        s_str, e_str = custom_range.split("-", 1)
        s_ms = parse_timestamp_to_ms(s_str)
        e_ms = parse_timestamp_to_ms(e_str)
        return {
            "chunk_index": 999,
            "chunk_id": f"custom_{s_ms}_{e_ms}",
            "title": f"Custom {custom_range}",
            "source_start_ms": s_ms,
            "source_end_ms": e_ms,
            "duration_ms": e_ms - s_ms,
            "strategy": "custom-range",
            "snapped_to_silence": False,
        }
    if chunk_idx < 0 or chunk_idx >= len(chunks):
        raise IndexError(f"chunk index {chunk_idx} out of range (0..{len(chunks) - 1})")
    return chunks[chunk_idx]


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


def _resolve_full_source_path(job_dir: Path, explicit_path: Path | None = None) -> Path | None:
    """Return explicit full_source_path or auto-reuse cached job_dir/full_source.mp4 (>100KB)."""
    if explicit_path is not None:
        return explicit_path
    candidate = job_dir / "full_source.mp4"
    if candidate.exists() and candidate.stat().st_size > 100_000:
        return candidate
    return None


def _is_chunk_completed(
    chunk_dir: Path,
    *,
    bilingual: bool,
    both_subs: bool,
    expected_chunk: dict[str, Any] | None = None,
    expected_bgm_mode: str | None = None,
    expected_glossary_fingerprint: str | None = None,
    no_sub: bool = False,
) -> bool:
    """Check whether a chunk has valid rendered MP4(s), matching boundaries, glossary fingerprint, and a clean sync_report."""
    report_path = chunk_dir / "sync_report.json"
    if not report_path.exists():
        return False
    try:
        rep = read_json(report_path)
        if not isinstance(rep, dict):
            return False
        from .subtitle_variants import chunk_output_for_variant

        variants = (["none"] if no_sub else ["zh_single", "bilingual"] if both_subs
                    else ["bilingual" if bilingual else "zh_single"])
        for variant in variants:
            output = chunk_output_for_variant(chunk_dir, variant, rep)
            if output is None or output.stat().st_size <= 50_000:
                return False
        if expected_chunk is not None:
            rep_ch = rep.get("chunk") or {}
            if (
                int(rep_ch.get("source_start_ms", -1)) != int(expected_chunk["source_start_ms"])
                or int(rep_ch.get("source_end_ms", -1)) != int(expected_chunk["source_end_ms"])
            ):
                return False
        if expected_glossary_fingerprint:
            if str(rep.get("glossary_fingerprint") or "") != str(expected_glossary_fingerprint):
                return False
        sm = rep.get("sync_metrics")
        if not isinstance(sm, dict):
            return False
        if int(sm.get("overflow_cues", 1)) != 0 or int(sm.get("truncated_tail_cues", 1)) != 0:
            return False
        cfg = rep.get("config") or {}
        if expected_bgm_mode is not None and cfg.get("bgm_mode") != expected_bgm_mode:
            return False
        return True
    except Exception:
        return False


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    job_dir = ensure_dir(Path(args.jobs_dir) / args.job)
    _log(f"Probing metadata for {args.source} ...")
    meta = fetch_source_metadata(args.source)
    write_json(job_dir / "meta.json", meta)

    silences: list[dict[str, int]] | None = None
    full_audio_path: Path | None = None
    if not args.no_full_audio:
        _log("Downloading/reusing full audio for silence-snapped lossless chunk planning ...")
        full_audio_path = download_full_audio(meta, job_dir)
        meta["full_audio_path"] = str(full_audio_path)
        write_json(job_dir / "meta.json", meta)
        _log(f"Detecting silences in {full_audio_path.name} (noise=-32dB, min_dur=0.35s) ...")
        silences = detect_silences(full_audio_path, noise_db="-32dB", min_dur_s=0.35)
        _log(f"Detected {len(silences)} silence spans")

    chunks = plan_chunks(
        meta,
        target_chunk_sec=args.target_chunk_sec,
        max_chunk_sec=args.max_chunk_sec,
        silences=silences,
    )

    boundary_report: list[dict[str, Any]] = []
    boundary_report_path = job_dir / "boundary_report.json"
    if (
        full_audio_path is not None
        and full_audio_path.exists()
        and not getattr(args, "no_asr_boundary_snap", False)
        and len(chunks) > 1
    ):
        resolved_full_source = _resolve_full_source_path(job_dir, None)
        _log(
            f"Refining {len(chunks) - 1} internal chunk boundaries on continuous audio "
            f"(ASR + RMS trough{' + visual cuts' if resolved_full_source else ''}) ..."
        )
        chunks, boundary_report = refine_chunk_boundaries_with_asr(
            chunks,
            full_audio_path=full_audio_path,
            job_dir=job_dir,
            full_source_path=resolved_full_source,
            language=meta.get("language") or "en",
        )
        write_json(boundary_report_path, boundary_report)
        safe_b = sum(1 for b in boundary_report if b.get("status") != "needs_review")
        rev_b = sum(1 for b in boundary_report if b.get("status") == "needs_review")
        _log(f"Boundary refinement complete: {safe_b}/{len(boundary_report)} safe, {rev_b} needs_review")

    write_json(job_dir / "chunks.json", chunks)
    snapped_count = sum(1 for c in chunks if c.get("snapped_to_silence"))

    return {
        "ok": True,
        "command": "plan",
        "job_dir": str(job_dir),
        "title": meta["title"],
        "duration_ms": meta["duration_ms"],
        "duration_hms": ms_to_hms(meta["duration_ms"]),
        "has_manual_subtitles": meta["has_manual_subtitles"],
        "full_audio_path": str(full_audio_path) if full_audio_path else None,
        "silences_detected": len(silences) if silences is not None else 0,
        "chunk_count": len(chunks),
        "snapped_to_silence": snapped_count,
        "boundary_report": str(boundary_report_path) if boundary_report else None,
        "boundary_summary": {
            "total": len(boundary_report),
            "safe": sum(1 for b in boundary_report if b.get("status") != "needs_review"),
            "needs_review": sum(1 for b in boundary_report if b.get("status") == "needs_review"),
            "visual_cut_aligned": sum(1 for b in boundary_report if b.get("visual_cut_aligned")),
            "stage2_expanded": sum(1 for b in boundary_report if b.get("search_stage") == 2),
        }
        if boundary_report
        else None,
        "chunks_preview": [
            {
                "index": c["chunk_index"],
                "id": c["chunk_id"],
                "title": c["title"],
                "range": f"{ms_to_hms(c['source_start_ms'])} - {ms_to_hms(c['source_end_ms'])}",
                "sec": round(c["duration_ms"] / 1000.0, 1),
                "strategy": c.get("strategy", ""),
                "snapped_to_silence": bool(c.get("snapped_to_silence", False)),
            }
            for c in chunks
        ],
    }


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
) -> dict[str, Any]:
    actual_dur_ms = int(src_info["duration_ms"])
    resolved_voice = resolve_voice(voice)
    effective_bgm_mode = bgm_mode
    if bgm_mode == "auto":
        effective_bgm_mode = (
            effective_bgm_mode_override if audio_consistency == "global" else None
        ) or resolve_job_bgm_mode(
            job_dir,
            bgm_mode=bgm_mode,
            audio_consistency=audio_consistency,
            bgm_profile=bgm_profile,
            full_source_path=Path(meta["source"]) if meta.get("source_type") == "local" else None,
        )
    if effective_bgm_mode == "duck-original" and audio_config is not None and audio_config.orig_weight <= 0:
        effective_bgm_mode = "none"
    audio_metadata = sanitize_audio_config_for_report(audio_config) if audio_config is not None else None
    enc_info = resolve_video_encoder(video_encoder)
    encoder_label = f"{enc_info['name']} ({enc_info['codec']})"
    if enc_info.get("fallback_reason"):
        _log(f"Video encoder: {encoder_label} [fallback from {enc_info['requested']}: {enc_info['fallback_reason']}]")
    else:
        _log(f"Video encoder: {encoder_label}")

    editable_path = chunk_dir / "cues_editable.json"
    auto_baseline_path = chunk_dir / "synced_cues_auto.json"
    overrides: dict[int, dict[str, Any]] | None = None
    auto_by_id: dict[int, dict[str, Any]] = {}
    genuinely_manual_ids: set[int] = set()
    manual_group_ids: set[int] = set()
    cues_for_sync: list[dict[str, Any]] = polished_cues

    if use_editable:
        raw_overrides = load_editable_overrides(editable_path)
        baseline_src = auto_baseline_path if auto_baseline_path.exists() else (chunk_dir / "synced_cues.json")
        if baseline_src.exists():
            try:
                base_list = read_json(baseline_src)
                if isinstance(base_list, list):
                    auto_by_id = {int(c["id"]): c for c in base_list if isinstance(c, dict) and "id" in c}
            except Exception:
                auto_by_id = {}

        polished_by_id = {int(c["id"]): c for c in polished_cues}
        effective_overrides: dict[int, dict[str, Any]] = {}
        for cid, ov in raw_overrides.items():
            ov_zh = str(ov.get("zh") or "").strip()
            ov_locked = bool(ov.get("locked", False))
            auto_cue = auto_by_id.get(cid)
            pol_cue = polished_by_id.get(cid, {})
            pol_init = str(pol_cue.get("zh_initial") or pol_cue.get("zh_draft") or "").strip()
            auto_final = str(auto_cue.get("final_zh") or "").strip() if auto_cue else ""

            is_manual = bool(ov_zh) and (
                ov_locked or (ov_zh != auto_final and ov_zh != pol_init)
            )
            if is_manual:
                genuinely_manual_ids.add(cid)
                effective_overrides[cid] = ov
                ref_c = auto_cue or pol_cue
                if isinstance(ref_c, dict) and ref_c.get("sentence_id") is not None:
                    manual_group_ids.add(int(ref_c["sentence_id"]))
            elif ov_zh:
                # Untouched cue from cues_editable.json: pass locked=True internally so dubber
                # skips Homura API calls and hits TTS cache; restore auto provenance right after.
                passthrough = dict(ov)
                passthrough["locked"] = True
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
                    else (int(pc["sentence_id"]) if pc.get("sentence_id") is not None else None)
                )
                if (
                    auto_cue is not None
                    and cid not in genuinely_manual_ids
                    and (sid is None or sid not in manual_group_ids)
                    and int(auto_cue.get("boundary_slid_ms", 0)) != 0
                ):
                    cloned = dict(pc)
                    for k in ("start_ms", "end_ms", "base_window_ms", "allowed_window_ms"):
                        if auto_cue.get(k) is not None:
                            cloned[k] = auto_cue[k]
                    seeded_cues.append(cloned)
                else:
                    seeded_cues.append(pc)
            cues_for_sync = seeded_cues

    _log(
        f"Dubbing & bidirectional A/V sync "
        f"(provider={tts_provider}, voice={resolved_voice}, rate={tts_rate}, "
        f"tts_concurrency={tts_concurrency}, use_editable={use_editable}) ..."
    )
    synced_cues, dub_master = sync_cues_and_assemble(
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
    )

    if use_editable and auto_by_id:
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
            if auto_cue and str(cue.get("final_zh") or "").strip() == str(auto_cue.get("final_zh") or "").strip():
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
                if not in_manual_group:
                    if "boundary_slid_ms" in auto_cue:
                        cue["boundary_slid_ms"] = int(auto_cue.get("boundary_slid_ms", 0))
                    if auto_cue.get("orig_start_ms") is not None:
                        cue["orig_start_ms"] = int(auto_cue["orig_start_ms"])
                    if auto_cue.get("orig_end_ms") is not None:
                        cue["orig_end_ms"] = int(auto_cue["orig_end_ms"])
                    if "group_coherence_ok" in auto_cue:
                        cue["group_coherence_ok"] = bool(auto_cue["group_coherence_ok"])
                    if "group_coherence_issues" in auto_cue:
                        cue["group_coherence_issues"] = list(auto_cue.get("group_coherence_issues") or [])
                    if auto_cue.get("needs_review"):
                        cue["needs_review"] = True
                        cue["infeasible_reason"] = str(auto_cue.get("infeasible_reason") or "")
                else:
                    # Untouched sibling sharing a group with a locked manual cue: recompute honest
                    # needs_review from actual timing/coherence without fabricating a slide.
                    reasons: list[str] = []
                    if cue.get("timing_overflow"):
                        reasons.append(f"overflow:{cue.get('pre_tempo_ms', 0)}ms>{cue.get('allowed_window_ms', 0)}ms")
                    if cue.get("timing_underflow"):
                        reasons.append(f"underflow:{float(cue.get('fill_ratio', 0)) * 100:.0f}%(-{cue.get('underflow_ms', 0)}ms)")
                    if int(cue.get("truncated_tail_ms", 0)) > 0:
                        reasons.append(f"truncated_tail:{cue['truncated_tail_ms']}ms")
                    if cue.get("group_coherence_ok") is False:
                        iss = cue.get("group_coherence_issues") or []
                        reasons.append(f"coherence:{','.join(iss[:3])}")
                    if reasons:
                        cue["needs_review"] = True
                        cue["infeasible_reason"] = "; ".join(reasons)
                    else:
                        cue["needs_review"] = False
                        cue["infeasible_reason"] = ""

                cue["sync_status"] = _recompute_auto_status(
                    used_homura=used_homura,
                    homura_direction=homura_dir,
                    applied_tempo=float(cue.get("applied_tempo", 1.0)),
                    timing_overflow=bool(cue.get("timing_overflow", False)),
                    timing_underflow=bool(cue.get("timing_underflow", False)),
                    needs_review=bool(cue.get("needs_review", False)),
                )
                restored_any = True
        if restored_any:
            write_json(chunk_dir / "synced_cues.json", synced_cues)
    elif not use_editable:
        write_json(auto_baseline_path, synced_cues)

    write_editable_cues(synced_cues, editable_path, overwrite=not use_editable)

    _log(f"Mixing audio (requested={bgm_mode}, effective={effective_bgm_mode}) ...")
    stem_wav = chunk_dir / "bgm_stem.wav" if (chunk_dir / "bgm_stem.wav").exists() else None
    mix_wav = mix_audio(
        source_video=source_video,
        dub_master_wav=dub_master,
        out_wav=chunk_dir / "mix_final.wav",
        bgm_mode=effective_bgm_mode,
        stem_wav=stem_wav,
        bgm_profile=bgm_profile,
        audio_config=audio_config,
    )

    bilingual_mp4: Path | None = None
    bilingual_srt: Path | None = None
    bilingual_ass: Path | None = None
    cards_bi: list[dict[str, Any]] | None = None

    llm_usage: dict[str, Any] | None = tracker.summary() if tracker is not None else None
    if llm_usage is None and (chunk_dir / "sync_report.json").exists():
        try:
            prev_rep = read_json(chunk_dir / "sync_report.json")
            if isinstance(prev_rep, dict) and isinstance(prev_rep.get("llm_usage"), dict):
                llm_usage = prev_rep["llm_usage"]
        except Exception:
            llm_usage = None

    if llm_config is not None or tier2_config is not None or fallback_config is not None:
        llm_usage = dict(llm_usage or {})
        llm_usage["config"] = {
            name: sanitize_llm_config_for_report(cfg) if cfg is not None else None
            for name, cfg in (("tier1", llm_config), ("tier2", tier2_config), ("fallback", fallback_config))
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
            raw_am = read_json(annotated_terms_path)
            if isinstance(raw_am, dict):
                annotated_map = {str(k): int(v) for k, v in raw_am.items()}
        except Exception:
            annotated_map = {}
    prior_annotated_terms = {k for k, idx in annotated_map.items() if idx < cur_chunk_idx}

    def _persist_annotated_terms(notes_file: Path | None) -> list[dict[str, Any]]:
        nonlocal annotated_map
        notes_list: list[dict[str, Any]] = []
        if notes_file is not None and notes_file.exists():
            try:
                loaded = read_json(notes_file)
                if isinstance(loaded, list):
                    notes_list = loaded
            except Exception:
                notes_list = []
        cleaned_map = {k: idx for k, idx in annotated_map.items() if idx != cur_chunk_idx}
        updated = len(cleaned_map) != len(annotated_map)
        if enable_term_notes and notes_list:
            from .translator import _norm_term_key

            for ann in notes_list:
                nk = _norm_term_key(str(ann.get("source") or ann.get("term") or ""))
                if nk and (nk not in cleaned_map or cur_chunk_idx < cleaned_map[nk]):
                    cleaned_map[nk] = cur_chunk_idx
                    updated = True
        annotated_map = cleaned_map
        if updated:
            write_json(annotated_terms_path, annotated_map)
        return notes_list

    term_notes: list[dict[str, Any]] = []

    if no_sub:
        _log("Rendering clean dubbed chunk MP4 ...")
        srt_path = ass_path = None
        _persist_annotated_terms(None)
        clean_mp4, sub_mp4 = render_chunk_outputs(
            source_video=source_video, mix_wav=mix_wav, ass_path=None,
            chunk_dir=chunk_dir, video_encoder=video_encoder,
        )
        report, review_path = verify_and_build_review_html(
            meta=meta, chunk=chunk, glossary_data=glossary_data, synced_cues=synced_cues,
            source_video=source_video, clean_mp4=clean_mp4, sub_mp4=sub_mp4,
            chunk_dir=chunk_dir, bgm_mode=effective_bgm_mode, voice=resolved_voice,
            asr_model=asr_model, subtitle_cards=[], term_annotations=[], bgm_profile=bgm_profile,
            llm_usage=llm_usage, video_encoder=encoder_label, audio_config=audio_metadata,
            tier1_term_repairs=tier1_term_repairs, subtitle_variant="none",
        )
    elif both_subs:
        _log("Generating strict 1-line ZH and strict 2-line bilingual subtitles & rendering both MP4s ...")
        srt_path, ass_path, cards_zh = generate_subtitles(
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
        clean_mp4, sub_mp4 = render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=ass_path,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_sub.mp4",
            skip_clean=False,
            video_encoder=video_encoder,
        )
        bilingual_srt, bilingual_ass, cards_bi = generate_subtitles(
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
        _, bilingual_mp4 = render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=bilingual_ass,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_bilingual.mp4",
            skip_clean=True,
            video_encoder=video_encoder,
        )
        report, review_path = verify_and_build_review_html(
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
        )
    else:
        mode_lbl = "strict 2-line bilingual" if bilingual else "strict 1-line ZH"
        _log(f"Generating {mode_lbl} subtitles & rendering chunk MP4 ...")
        srt_path, ass_path, cards = generate_subtitles(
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
        term_notes = _persist_annotated_terms(chunk_dir / ("subtitles_bilingual_notes.json" if bilingual else "subtitles_notes.json"))
        clean_mp4, sub_mp4 = render_chunk_outputs(
            source_video=source_video,
            mix_wav=mix_wav,
            ass_path=ass_path,
            chunk_dir=chunk_dir,
            sub_filename="output_dub_bilingual.mp4" if bilingual else "output_dub_sub.mp4",
            skip_clean=False,
            video_encoder=video_encoder,
        )
        report, review_path = verify_and_build_review_html(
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
        )

    outputs: dict[str, Any] = {
        "source_mp4": str(source_video),
        "clean_mp4": str(clean_mp4),
        "sub_mp4": str(sub_mp4),
        "srt": str(srt_path) if srt_path is not None else None,
        "ass": str(ass_path) if ass_path is not None else None,
        "subtitle_variant": "none" if no_sub else "bilingual" if bilingual and not both_subs else "zh_single",
        "cues_editable": str(editable_path),
        "bgm_profile": str(chunk_dir / "bgm_profile.json") if bgm_profile is not None else None,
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
    return out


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
) -> dict[str, Any]:
    """Steps 1-4 (local media slice, audio/scene extraction, ASR, DP cues, BGM profile).

    Thread-safe for background prefetching into a distinct chunk_dir while a prior chunk
    runs network-bound LLM/TTS IO.
    """
    t0 = time.perf_counter()
    cid = chunk["chunk_id"]
    chunk_dir = ensure_dir(job_dir / "chunks" / cid)
    resolved_full_source = _resolve_full_source_path(job_dir, full_source_path)

    # 1. Media slice (invalidate stale source.mp4 if planned duration shifted by > 1000ms)
    if resolved_full_source is not None and full_source_path is None:
        _log(f"[{cid}] 1/8 Auto-reusing cached {resolved_full_source.name} for fast local chunk slicing ...")
    else:
        _log(f"[{cid}] 1/8 Preparing chunk source media ...")

    existing_source = chunk_dir / "source.mp4"
    existing_meta = chunk_dir / "source_meta.json"
    expected_fp = compute_chunk_media_fingerprint(
        meta,
        chunk,
        full_source_path=resolved_full_source,
        max_height=max_height,
    )
    if existing_source.exists():
        stale = False
        stale_reason = ""
        if existing_meta.exists():
            try:
                saved_fp = read_json(existing_meta)
                if saved_fp.get("fingerprint") != expected_fp["fingerprint"]:
                    stale = True
                    stale_reason = (
                        f"boundary/source fingerprint changed "
                        f"({saved_fp.get('source_start_ms')}..{saved_fp.get('source_end_ms')} -> "
                        f"{expected_fp['source_start_ms']}..{expected_fp['source_end_ms']})"
                    )
            except Exception:
                stale = True
                stale_reason = "corrupted source_meta.json"
        else:
            try:
                old_dur = int(ffprobe_media(existing_source).get("duration_ms") or 0)
                planned_dur = int(chunk.get("duration_ms") or 0)
                if planned_dur > 0 and abs(old_dur - planned_dur) > 250:
                    stale = True
                    stale_reason = f"legacy source.mp4 duration mismatch ({old_dur}ms vs planned {planned_dur}ms)"
            except Exception:
                stale = True
                stale_reason = "unreadable legacy source.mp4"
        if stale:
            _log(
                f"[{cid}]     Stale chunk media detected ({stale_reason}); "
                "invalidating old source/audio/ASR/scene/translation artifacts ..."
            )
            for name in (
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
            ):
                (chunk_dir / name).unlink(missing_ok=True)

    source_video = prepare_chunk_media(
        meta, chunk, chunk_dir, full_source_path=resolved_full_source, max_height=max_height
    )
    src_info = ffprobe_media(source_video)
    actual_dur_ms = int(src_info["duration_ms"])
    _log(
        f"[{cid}]     source.mp4 ready: {src_info['width']}x{src_info['height']} "
        f"@ {src_info['fps']}fps, {actual_dur_ms}ms"
    )

    # 2. Extract 16k WAV (clock-locked to source.mp4) + scene cuts
    _log(f"[{cid}] 2/8 Extracting audio & detecting scene cuts ...")
    wav_out = chunk_dir / "audio_16k.wav"
    if src_info.get("has_audio", True):
        wav_16k = extract_audio_16k(source_video, wav_out)
    elif meta.get("full_audio_path") and Path(meta["full_audio_path"]).exists():
        wav_16k = extract_chunk_audio_from_full(Path(meta["full_audio_path"]), chunk, wav_out)
    else:
        raise RuntimeError(f"Chunk source video has no audio stream and no full_audio_path available: {source_video}")

    scenes_path = chunk_dir / "scenes.json"
    if detect_scene_cuts:
        if scenes_path.exists():
            scenes = read_json(scenes_path)
        else:
            scenes = detect_scenes(source_video)
            write_json(scenes_path, scenes)
    else:
        scenes = []
    _log(f"[{cid}]     Detected {len(scenes)} visual scene cuts")

    # 3. High-precision word-level ASR (Parakeet-TDT ONNX + faster-whisper dual-engine router)
    glossary_path = job_dir / "glossary.json"
    existing_glossary: dict[str, Any] | None = None
    if glossary_path.exists() and not force_glossary:
        try:
            existing_glossary = read_json(glossary_path)
        except Exception:
            existing_glossary = None
    asr_words_path = chunk_dir / "asr_words.json"
    had_cached_asr = asr_words_path.exists()
    init_prompt = build_asr_initial_prompt(meta, chunk, existing_glossary)
    _log(f"[{cid}] 3/8 Running ASR (engine={asr_engine}, whisper_model={asr_model}, device={asr_device}) ...")
    asr_data = transcribe_chunk_auto(
        wav_16k,
        asr_words_path,
        engine=asr_engine,
        model_size=asr_model,
        language=meta.get("language") or "en",
        initial_prompt=init_prompt,
        device=asr_device,
    )
    _log(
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
    if had_cached_asr and cues_path.exists() and bgm_path.exists():
        try:
            cand_cues = read_json(cues_path)
            cand_bgm = read_json(bgm_path)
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
                _log(f"[{cid}] 4/8 Reusing cached cues.json ({len(cues)} cues) & bgm_profile.json")
        except Exception:
            reused_cues = False

    if not reused_cues:
        cues = build_canonical_cues(
            asr_data,
            chunk_duration_ms=actual_dur_ms,
            scene_cuts_ms=scenes,
            wav_16k=wav_16k,
        )
        write_json(cues_path, cues)
        _log(f"[{cid}] 4/8 Built {len(cues)} DP-segmented semantic cues (acoustic edge tightened + word timestamps)")

        speech_spans = [(int(c["start_ms"]), int(c["end_ms"])) for c in cues]
        bgm_profile = detect_bgm_profile(wav_16k, speech_spans)
        write_json(bgm_path, bgm_profile)
        _log(
            f"[{cid}]     BGM profile: bg={bgm_profile['bg_rms_db']} dBFS, speech={bgm_profile['speech_rms_db']} dBFS, "
            f"ratio={bgm_profile['bg_to_speech_db']} dB -> recommended={bgm_profile['recommended_mode']}"
        )

    return {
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
) -> dict[str, Any]:
    """Steps 5-8 (glossary + living terms + 2-layer story memory -> sync dub -> mix -> render & review)."""
    cid = chunk["chunk_id"]
    chunk_dir: Path = prep["chunk_dir"]
    source_video: Path = prep["source_video"]
    src_info: dict[str, Any] = prep["src_info"]
    asr_data: dict[str, Any] = prep["asr_data"]
    cues: list[dict[str, Any]] = prep["cues"]
    bgm_profile: dict[str, Any] = prep["bgm_profile"]

    # 5. Economic tiered translation pipeline: living glossary -> two-layer memory -> duration-budgeted Tier-1
    glossary_path = job_dir / "glossary.json"
    cfg = llm_config or resolve_llm_config()
    tracker = LLMCallTracker()
    tier2_desc = "Index-Homura-9B(free)"
    if tier2_config is not None:
        tier2_desc = tier2_config.model
    elif fallback_config is not None:
        tier2_desc = fallback_config.model
    _log(
        f"[{cid}] 5/8 Glossary + duration-budgeted Tier-1 ({cfg.model}) "
        f"[two_pass_reflect={two_pass_reflect}, tier2={tier2_desc}] ..."
    )
    glossary_data = extract_or_load_glossary(
        meta,
        cues,
        glossary_path,
        force=force_glossary,
        llm_config=cfg,
        tracker=tracker,
    )
    ensure_glossary_schema(glossary_data)

    # Pre-Block-1 domain term discovery & 4-way classification (skipped when Pass-0 global glossary is frozen)
    if bool(glossary_data.get("frozen")) and not force_glossary:
        _log(
            f"[{cid}]     Using frozen glossary ({len(glossary_data.get('glossary') or {})} terms, "
            f"scope={glossary_data.get('scope')}); skipping pre-block enrichment"
        )
    else:
        pre_added = enrich_chunk_glossary_before_translate(
            cues,
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            glossary_path=glossary_path,
            llm_config=cfg,
            tracker=tracker,
        )
        if pre_added:
            summary_terms = ", ".join(
                f"{e['source']}->{e['target']}[{e['policy']}]" for e in pre_added[:8]
            )
            _log(f"[{cid}]     Pre-block glossary locked {len(pre_added)} new term(s): {summary_terms}")

    story_state_path = job_dir / "story_state.json"
    cur_idx = int(chunk.get("chunk_index", 0))
    video_premise, recent_summary, prev_ctx = load_story_context(story_state_path, cur_idx)
    if not prev_ctx and cur_idx > 0:
        prev_dir = job_dir / "chunks" / f"chunk_{cur_idx - 1:03d}"
        for fname in ("polished_cues.json", "translated_cues.json"):
            prev_file = prev_dir / fname
            if prev_file.exists():
                try:
                    prev_ctx = (read_json(prev_file).get("cues") or [])[-3:]
                except Exception:
                    prev_ctx = []
                break

    voice_sps = VOICE_SPEECH_RATE_SPS.get(resolve_voice(voice), 4.55)
    translated_cues_path = chunk_dir / "translated_cues.json"
    translated_cues = translate_cues_in_blocks(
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
    )
    tier1_term_repairs: list[dict[str, Any]] = []
    if translated_cues_path.exists():
        try:
            tc_raw = read_json(translated_cues_path)
            if isinstance(tc_raw, dict) and isinstance(tc_raw.get("tier1_term_repairs"), list):
                tier1_term_repairs = list(tc_raw["tier1_term_repairs"])
        except Exception:
            tier1_term_repairs = []
    if tier1_term_repairs:
        accepted_rep = sum(1 for r in tier1_term_repairs if r.get("accepted", True))
        _log(f"[{cid}]     Tier-1 deterministic terminology auto-repair: {accepted_rep}/{len(tier1_term_repairs)} group(s) repaired")
    if two_pass_reflect:
        polished_cues = reflect_polish_cues(
            translated_cues,
            meta=meta,
            chunk=chunk,
            glossary_data=glossary_data,
            out_path=chunk_dir / "polished_cues.json",
            llm_config=cfg,
            tracker=tracker,
        )
    else:
        polished_cues = translated_cues
        write_json(
            chunk_dir / "polished_cues.json",
            {
                "mode": "single_pass_budgeted",
                "model": cfg.model,
                "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
                "cues": polished_cues,
            },
        )

    asr_label = f"{asr_data.get('provider', 'asr')}:{asr_data.get('model_size', asr_model)}"

    # 6-8. Bidirectional sync (batched Tier-2 surgical escalation) -> cues_editable.json -> mix -> strict subs -> render & review
    _log(f"[{cid}] 6-8/8 Running bidirectional sync, audio mix, hardsub render & verification ...")
    res = _dub_mix_and_render(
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
    return res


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
) -> dict[str, Any]:
    t0 = time.perf_counter()
    _log(f"=== Running {chunk['chunk_id']} ({chunk['title']}) ===")
    prep = _prepare_chunk_stage(
        job_dir,
        chunk,
        meta=meta,
        asr_engine=asr_engine,
        asr_model=asr_model,
        asr_device=asr_device,
        max_height=max_height,
        detect_scene_cuts=detect_scene_cuts,
        force_glossary=force_glossary,
        full_source_path=full_source_path,
    )
    if effective_bgm_mode_override is None:
        effective_bgm_mode_override = resolve_job_bgm_mode(
            job_dir,
            bgm_mode=bgm_mode,
            audio_consistency=audio_consistency,
            bgm_profile=prep.get("bgm_profile"),
            full_source_path=full_source_path or (
                Path(meta["source"]) if meta.get("source_type") == "local" else None
            ),
        )
    res = _execute_chunk_stage(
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
    )
    res["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return res


def cmd_run_chunk(args: argparse.Namespace, *, audio_config: AudioMixConfig | None = None) -> dict[str, Any]:
    llm_cfg, tier2_cfg, fallback_cfg = _resolve_cli_llm_configs(args)
    audio_cfg = audio_config or _resolve_cli_audio_config(args)
    job_dir = Path(args.jobs_dir) / args.job
    meta = read_json(job_dir / "meta.json")
    chunks = read_json(job_dir / "chunks.json")
    chunk = _resolve_chunk_target(chunks, args.chunk, args.range)

    return _run_single_chunk(
        job_dir,
        chunk,
        meta=meta,
        asr_engine=args.asr_engine,
        asr_model=args.asr_model,
        asr_device=args.asr_device,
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
        video_encoder=args.video_encoder,
        tts_concurrency=args.tts_concurrency,
        enable_term_notes=not getattr(args, "no_term_notes", False),
        audio_config=audio_cfg,
    )


def cmd_run_all(args: argparse.Namespace, *, audio_config: AudioMixConfig | None = None) -> dict[str, Any]:
    llm_cfg, tier2_cfg, fallback_cfg = _resolve_cli_llm_configs(args)
    audio_cfg = audio_config or _resolve_cli_audio_config(args)
    t_total = time.perf_counter()
    job_dir = Path(args.jobs_dir) / args.job
    meta = read_json(job_dir / "meta.json")
    chunks = read_json(job_dir / "chunks.json")
    start = args.from_chunk
    end = args.to_chunk if args.to_chunk is not None else len(chunks) - 1
    target_chunks = chunks[start : end + 1]
    audio_consistency = getattr(args, "audio_consistency", "global")
    requested_bgm_mode = audio_cfg.bgm_mode
    effective_bgm_mode_override: str | None = None
    if requested_bgm_mode != "auto":
        effective_bgm_mode_override = (
            "none" if (requested_bgm_mode == "duck-original" and audio_cfg.orig_weight <= 0)
            else requested_bgm_mode
        )
    elif audio_consistency == "global" and (job_dir / "bgm_decision.json").exists():
        effective_bgm_mode_override = resolve_job_bgm_mode(job_dir)
        if effective_bgm_mode_override == "duck-original" and audio_cfg.orig_weight <= 0:
            effective_bgm_mode_override = "none"

    # Two-Phase Pass-0 Global Glossary Blueprint (default-on for multi-chunk runs unless --no-global-glossary-pass)
    use_global_pass0 = (not getattr(args, "no_global_glossary_pass", False)) and len(target_chunks) > 1
    glossary_path = job_dir / "glossary.json"
    existing_gd: dict[str, Any] | None = None
    if glossary_path.exists():
        try:
            existing_gd = ensure_glossary_schema(read_json(glossary_path))
        except Exception:
            existing_gd = None

    prev_glossary_fp = compute_glossary_fingerprint(existing_gd) if existing_gd is not None else None
    prev_frozen_range = existing_gd.get("frozen_range") if existing_gd is not None else None
    existing_frozen_covers = (
        existing_gd is not None
        and is_glossary_frozen_for_range(existing_gd, target_chunks)
        and not args.force_glossary
    )

    if use_global_pass0 and existing_frozen_covers:
        prelim_fp: str | None = prev_glossary_fp
    elif not use_global_pass0 and not args.force_glossary and existing_gd is not None and bool(existing_gd.get("frozen")):
        prelim_fp = prev_glossary_fp
    elif args.force_glossary or use_global_pass0:
        prelim_fp = "__pending_glossary_rebuild__"
    else:
        prelim_fp = None

    skip_flags: list[bool] = [
        (not args.force_rerun)
        and (prelim_fp != "__pending_glossary_rebuild__")
        and _is_chunk_completed(
            job_dir / "chunks" / ch["chunk_id"],
            bilingual=args.bilingual,
            both_subs=args.both_subs,
            no_sub=getattr(args, "no_sub", False),
            expected_chunk=ch,
            expected_bgm_mode=effective_bgm_mode_override,
            expected_glossary_fingerprint=prelim_fp,
        )
        for ch in target_chunks
    ]
    any_pending = any(not sk for sk in skip_flags)

    # Download/cache full source video ONCE before the chunk loop (unless --no-full-source or all chunks resumed)
    full_source_path: Path | None = None
    full_source_elapsed_s = 0.0
    if not args.no_full_source:
        if any_pending:
            t_dl = time.perf_counter()
            _log(f"Ensuring single cached full_source.mp4 (max_height={args.max_height}) before chunk loop ...")
            full_source_path = download_full_source(meta, job_dir, max_height=args.max_height)
            full_source_elapsed_s = round(time.perf_counter() - t_dl, 3)
            size_mb = full_source_path.stat().st_size / (1024 * 1024)
            _log(
                f"Full source ready: {full_source_path.name} ({size_mb:.1f} MB) in {full_source_elapsed_s}s"
            )
        else:
            full_source_path = _resolve_full_source_path(job_dir, None)

    if audio_consistency == "global" and effective_bgm_mode_override is None:
        mode = resolve_job_bgm_mode(
            job_dir,
            bgm_mode=requested_bgm_mode,
            audio_consistency=audio_consistency,
            full_source_path=full_source_path or (
                Path(meta["source"]) if meta.get("source_type") == "local" else None
            ),
        )
        if (job_dir / "bgm_decision.json").exists():
            effective_bgm_mode_override = (
                "none" if (mode == "duck-original" and audio_cfg.orig_weight <= 0) else mode
            )
            # Legacy completed chunks must match the new lock before auto-resume
            # can skip them, otherwise an old mixed output would survive the fix.
            skip_flags = [
                sk and _is_chunk_completed(
                    job_dir / "chunks" / ch["chunk_id"],
                    bilingual=args.bilingual,
                    both_subs=args.both_subs,
                    no_sub=getattr(args, "no_sub", False),
                    expected_chunk=ch,
                    expected_bgm_mode=effective_bgm_mode_override,
                    expected_glossary_fingerprint=prelim_fp,
                )
                for ch, sk in zip(target_chunks, skip_flags)
            ]
            any_pending = any(not sk for sk in skip_flags)

    prepped_by_pos: dict[int, dict[str, Any]] = {}
    pass0_summary: dict[str, Any] | None = None
    pass0_active = False
    active_glossary_fp: str | None = prelim_fp if prelim_fp != "__pending_glossary_rebuild__" else None

    if use_global_pass0:
        if existing_frozen_covers and existing_gd is not None:
            pass0_active = True
            active_glossary_fp = prev_glossary_fp
            _log(
                f"[Pass-0] Reusing frozen global glossary ({len(existing_gd.get('glossary') or {})} terms, "
                f"scope={existing_gd.get('scope')}, fp={active_glossary_fp})"
            )
            pass0_summary = {
                "ran": False,
                "reused_frozen": True,
                "scope": existing_gd.get("scope"),
                "frozen": bool(existing_gd.get("frozen")),
                "term_count": len(existing_gd.get("glossary") or {}),
                "frozen_range": existing_gd.get("frozen_range"),
                "glossary_fingerprint": active_glossary_fp,
            }
        elif any_pending or args.force_glossary:
            _log(
                f"[Pass-0 Phase 1/2] Preparing media & local ASR across {len(target_chunks)} target chunk(s) "
                f"(chunks {start}..{end}) ..."
            )
            for pos, ch in enumerate(target_chunks):
                prepped_by_pos[pos] = _prepare_chunk_stage(
                    job_dir,
                    ch,
                    meta=meta,
                    asr_engine=args.asr_engine,
                    asr_model=args.asr_model,
                    asr_device=args.asr_device,
                    max_height=args.max_height,
                    detect_scene_cuts=not args.no_scene_detect,
                    force_glossary=bool(args.force_glossary),
                    full_source_path=full_source_path,
                )

            _log("[Pass-0 Phase 2/2] Global statistical recall + LLM 4-way classification & freeze ...")
            pass0_tracker = LLMCallTracker()
            pass0_gd = build_global_pass0_glossary(
                [(ch, prepped_by_pos[pos]["cues"]) for pos, ch in enumerate(target_chunks)],
                meta=meta,
                glossary_path=glossary_path,
                force=bool(args.force_glossary),
                llm_config=llm_cfg,
                tracker=pass0_tracker,
                from_chunk=start,
                to_chunk=end,
            )
            pass0_active = True
            active_glossary_fp = compute_glossary_fingerprint(pass0_gd)
            pass0_usage = pass0_tracker.summary()
            _log(
                f"[Pass-0] Froze glossary.json ({len(pass0_gd.get('glossary') or {})} terms, "
                f"scope={pass0_gd.get('scope')}, fp={active_glossary_fp}, calls={pass0_usage['total_calls']})"
            )
            pass0_summary = {
                "ran": True,
                "reused_frozen": False,
                "scope": pass0_gd.get("scope"),
                "frozen": bool(pass0_gd.get("frozen")),
                "term_count": len(pass0_gd.get("glossary") or {}),
                "frozen_range": pass0_gd.get("frozen_range"),
                "glossary_fingerprint": active_glossary_fp,
                "llm_usage": pass0_usage,
            }

            # Refresh skip_flags AFTER active global glossary fingerprint is finalized
            skip_flags = [
                (not args.force_rerun)
                and _is_chunk_completed(
                    job_dir / "chunks" / ch["chunk_id"],
                    bilingual=args.bilingual,
                    both_subs=args.both_subs,
                    no_sub=getattr(args, "no_sub", False),
                    expected_chunk=ch,
                    expected_glossary_fingerprint=active_glossary_fp,
                    expected_bgm_mode=effective_bgm_mode_override,
                )
                for ch in target_chunks
            ]

            # Clean stale annotated_terms.json ownership when Pass-0 rebuilt/changed glossary
            glossary_changed = (prev_glossary_fp != active_glossary_fp) or (
                prev_frozen_range != pass0_gd.get("frozen_range")
            )
            annotated_terms_path = job_dir / "annotated_terms.json"
            if glossary_changed and annotated_terms_path.exists():
                try:
                    raw_am = read_json(annotated_terms_path)
                    if isinstance(raw_am, dict):
                        rerun_indices = {
                            int(ch.get("chunk_index", start + p_idx))
                            for p_idx, ch in enumerate(target_chunks)
                            if not skip_flags[p_idx]
                        }
                        cleaned_am = {
                            str(k): int(v)
                            for k, v in raw_am.items()
                            if int(v) not in rerun_indices
                        }
                        if cleaned_am != raw_am:
                            write_json(annotated_terms_path, cleaned_am)
                            _log(
                                f"[Pass-0] Cleaned stale annotated_terms.json entries for rerun chunks {sorted(rerun_indices)} "
                                f"({len(raw_am)} -> {len(cleaned_am)})"
                            )
                except Exception:
                    pass

    t_chunks = time.perf_counter()
    results: list[dict[str, Any]] = []
    skipped_count = 0
    executed_count = 0
    use_prefetch = not args.no_prefetch

    # Precompute next non-skipped index after each position for staggered IO/CPU prefetch
    next_pending_after: list[int | None] = [None] * len(target_chunks)
    nxt: int | None = None
    for i in range(len(target_chunks) - 1, -1, -1):
        next_pending_after[i] = nxt
        if not skip_flags[i]:
            nxt = i

    need_bg_prefetch = use_prefetch and any(
        (not skip_flags[i]) and (i not in prepped_by_pos) for i in range(len(target_chunks))
    )
    executor: ThreadPoolExecutor | None = ThreadPoolExecutor(max_workers=1) if need_bg_prefetch else None
    prefetched_futures: dict[int, Future[dict[str, Any]]] = {}

    try:
        for pos, ch in enumerate(target_chunks):
            cid = ch["chunk_id"]
            chunk_dir = job_dir / "chunks" / cid
            if skip_flags[pos]:
                rep_metrics: dict[str, Any] | None = None
                rep_usage: dict[str, Any] | None = None
                try:
                    rep_data = read_json(chunk_dir / "sync_report.json")
                    if isinstance(rep_data, dict):
                        rep_metrics = rep_data.get("sync_metrics")
                        rep_usage = rep_data.get("llm_usage")
                except Exception:
                    pass
                nr_cnt = int((rep_metrics or {}).get("needs_review_cues", 0))
                if nr_cnt > 0:
                    _log(
                        f"[SKIP resumed WARNING] {cid} ({ch['title']}) completed with "
                        f"{nr_cnt} needs_review cue(s); inspect review.html or re-run with --force-rerun"
                    )
                else:
                    _log(f"[SKIP resumed] {cid} ({ch['title']}) already completed cleanly")
                entry: dict[str, Any] = {
                    "ok": True,
                    "chunk_id": cid,
                    "chunk_title": ch["title"],
                    "skipped": True,
                    "sync_metrics": rep_metrics,
                }
                if nr_cnt > 0:
                    entry["needs_review_warning"] = f"{nr_cnt} cue(s) marked needs_review"
                if rep_usage is not None:
                    entry["llm_usage"] = rep_usage
                results.append(entry)
                skipped_count += 1
                continue

            t_ch = time.perf_counter()
            is_first_exec = executed_count == 0
            chunk_force_glossary = bool(args.force_glossary and is_first_exec and not pass0_active)

            _log(f"=== Running {cid} ({ch['title']}) ===")
            if pos in prepped_by_pos:
                was_prefetched = False
                prefetch_wait_s = 0.0
                prep = prepped_by_pos.pop(pos)
            elif pos in prefetched_futures:
                was_prefetched = True
                fut = prefetched_futures.pop(pos)
                t_wait = time.perf_counter()
                prep = fut.result()
                prefetch_wait_s = round(time.perf_counter() - t_wait, 3)
                _log(
                    f"[{cid}] Joined prefetched prep (wait={prefetch_wait_s}s, bg_prep={prep['prep_elapsed_s']}s)"
                )
            else:
                was_prefetched = False
                prefetch_wait_s = 0.0
                prep = _prepare_chunk_stage(
                    job_dir,
                    ch,
                    meta=meta,
                    asr_engine=args.asr_engine,
                    asr_model=args.asr_model,
                    asr_device=args.asr_device,
                    max_height=args.max_height,
                    detect_scene_cuts=not args.no_scene_detect,
                    force_glossary=chunk_force_glossary,
                    full_source_path=full_source_path,
                )

            if effective_bgm_mode_override is None or audio_consistency == "per-chunk":
                resolved_chunk_mode = resolve_job_bgm_mode(
                    job_dir,
                    bgm_mode=requested_bgm_mode,
                    audio_consistency=audio_consistency,
                    bgm_profile=prep.get("bgm_profile"),
                    full_source_path=full_source_path or (
                        Path(meta["source"]) if meta.get("source_type") == "local" else None
                    ),
                )
                if resolved_chunk_mode == "duck-original" and audio_cfg.orig_weight <= 0:
                    resolved_chunk_mode = "none"
                effective_bgm_mode_override = resolved_chunk_mode

            # Right before chunk k starts network IO (Step 5 LLM + Step 6 Edge-TTS),
            # submit chunk k+1's local slice + CPU ASR prefetch to the single background thread.
            next_pos = next_pending_after[pos]
            next_fut: Future[dict[str, Any]] | None = None
            if (
                executor is not None
                and next_pos is not None
                and next_pos not in prepped_by_pos
                and next_pos not in prefetched_futures
            ):
                next_ch = target_chunks[next_pos]
                _log(
                    f"[prefetch] Scheduling background prepare (slice + ASR) for {next_ch['chunk_id']} "
                    f"while {cid} runs LLM/TTS IO ..."
                )
                next_fut = executor.submit(
                    _prepare_chunk_stage,
                    job_dir,
                    next_ch,
                    meta=meta,
                    asr_engine=args.asr_engine,
                    asr_model=args.asr_model,
                    asr_device=args.asr_device,
                    max_height=args.max_height,
                    detect_scene_cuts=not args.no_scene_detect,
                    force_glossary=False,
                    full_source_path=full_source_path,
                )
                prefetched_futures[next_pos] = next_fut

            def _drain_prefetch_before_render(f: Future[dict[str, Any]] | None = next_fut) -> None:
                if f is not None and not f.done():
                    t_drain = time.perf_counter()
                    concurrent.futures.wait([f])
                    _log(
                        f"[{cid}] Waited {round(time.perf_counter() - t_drain, 3)}s for background prep "
                        "to avoid CPU contention during FFmpeg render"
                    )

            res = _execute_chunk_stage(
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
                video_encoder=args.video_encoder,
                tts_concurrency=args.tts_concurrency,
                enable_term_notes=not getattr(args, "no_term_notes", False),
                before_render_wait=_drain_prefetch_before_render if next_fut is not None else None,
                audio_config=audio_cfg,
            )
            res["skipped"] = False
            res["prefetched"] = was_prefetched
            res["prefetch_wait_s"] = prefetch_wait_s
            res["elapsed_s"] = round(time.perf_counter() - t_ch, 3)
            results.append(res)
            executed_count += 1
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)

    chunks_elapsed_s = round(time.perf_counter() - t_chunks, 3)
    total_elapsed_s = round(time.perf_counter() - t_total, 3)
    out_payload: dict[str, Any] = {
        "ok": True,
        "command": "run-all",
        "completed": len(results),
        "executed": executed_count,
        "skipped": skipped_count,
        "full_source_path": str(full_source_path) if full_source_path else None,
        "full_source_elapsed_s": full_source_elapsed_s,
        "chunks_elapsed_s": chunks_elapsed_s,
        "total_elapsed_s": total_elapsed_s,
        "results": results,
    }
    if pass0_summary is not None:
        out_payload["glossary_pass0"] = pass0_summary
    return out_payload


def cmd_re_render(args: argparse.Namespace, *, audio_config: AudioMixConfig | None = None) -> dict[str, Any]:
    llm_cfg, tier2_cfg, fallback_cfg = _resolve_cli_llm_configs(args)
    audio_cfg = audio_config or _resolve_cli_audio_config(args)
    job_dir = Path(args.jobs_dir) / args.job
    meta = read_json(job_dir / "meta.json")
    chunks = read_json(job_dir / "chunks.json")
    chunk = _resolve_chunk_target(chunks, args.chunk, args.range)
    chunk_dir = job_dir / "chunks" / chunk["chunk_id"]

    source_video = chunk_dir / "source.mp4"
    if not source_video.exists():
        raise FileNotFoundError(f"Chunk source video not found for re-render: {source_video}")
    src_info = ffprobe_media(source_video)

    polished_path = chunk_dir / "polished_cues.json"
    translated_path = chunk_dir / "translated_cues.json"
    if polished_path.exists():
        raw_cues = read_json(polished_path)
    elif translated_path.exists():
        raw_cues = read_json(translated_path)
    else:
        raise FileNotFoundError(
            f"Neither polished_cues.json nor translated_cues.json exists in {chunk_dir}; run run-chunk first."
        )
    polished_cues = raw_cues.get("cues") if isinstance(raw_cues, dict) else raw_cues
    if not isinstance(polished_cues, list):
        raise ValueError(f"Invalid cues payload in {chunk_dir}")

    glossary_path = job_dir / "glossary.json"
    glossary_data = (
        read_json(glossary_path)
        if glossary_path.exists()
        else {"glossary": {}, "style": "自然口语化中文讲解"}
    )

    bgm_profile_path = chunk_dir / "bgm_profile.json"
    bgm_profile: dict[str, Any] | None = None
    if bgm_profile_path.exists():
        bgm_profile = read_json(bgm_profile_path)
    elif (chunk_dir / "audio_16k.wav").exists():
        speech_spans = [(int(c["start_ms"]), int(c["end_ms"])) for c in polished_cues]
        bgm_profile = detect_bgm_profile(chunk_dir / "audio_16k.wav", speech_spans)
        write_json(bgm_profile_path, bgm_profile)

    asr_model = "cached"
    asr_path = chunk_dir / "asr_words.json"
    if asr_path.exists():
        asr_raw = read_json(asr_path)
        prov = str(asr_raw.get("provider") or "").strip()
        msz = str(asr_raw.get("model_size") or "cached")
        asr_model = f"{prov}:{msz}" if prov else msz

    tier1_term_repairs_rr: list[dict[str, Any]] = []
    if translated_path.exists():
        try:
            tc_raw = read_json(translated_path)
            if isinstance(tc_raw, dict) and isinstance(tc_raw.get("tier1_term_repairs"), list):
                tier1_term_repairs_rr = list(tc_raw["tier1_term_repairs"])
        except Exception:
            tier1_term_repairs_rr = []

    _log(f"=== Re-rendering {chunk['chunk_id']} ({chunk['title']}) from cues_editable.json ===")
    audio_consistency = getattr(args, "audio_consistency", "global")
    effective_bgm_mode = resolve_job_bgm_mode(
        job_dir,
        bgm_mode=audio_cfg.bgm_mode,
        audio_consistency=audio_consistency,
        bgm_profile=bgm_profile,
        full_source_path=Path(meta["source"]) if meta.get("source_type") == "local" else None,
    )
    res = _dub_mix_and_render(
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
        llm_config=llm_cfg,
        tier2_config=tier2_cfg,
        fallback_config=fallback_cfg,
        video_encoder=args.video_encoder,
        tts_concurrency=args.tts_concurrency,
        enable_term_notes=not getattr(args, "no_term_notes", False),
        audio_config=audio_cfg,
        tier1_term_repairs=tier1_term_repairs_rr,
    )
    res["command"] = "re-render"
    return res


def cmd_stitch(args: argparse.Namespace) -> dict[str, Any]:
    job_dir = Path(args.jobs_dir) / args.job
    out = stitch_chunks(job_dir, hardsub=not args.clean, bilingual=args.bilingual)
    report_path = job_dir / "stitch_report.json"
    report = read_json(report_path) if report_path.exists() else {}
    return {
        "ok": True,
        "command": "stitch",
        "output": str(out),
        "stitch_report": str(report_path),
        "audio_stitch_mode": report.get("audio_stitch_mode"),
        "bilingual": report.get("bilingual"),
        "subtitle_variant": report.get("subtitle_variant"),
        "av_delta_ms": report.get("av_delta_ms"),
        "stitched_chunks": report.get("stitched_chunks"),
        "missing_chunks": report.get("missing_chunks"),
        "media_info": report.get("media_info"),
        "bgm_modes_seen": report.get("bgm_modes_seen"),
        "bgm_mode_consistent": report.get("bgm_mode_consistent"),
        "bgm_consistency_warning": report.get("bgm_consistency_warning"),
        "publish_package": report.get("publish_package"),
        "publish_consistent": report.get("publish_consistent"),
        "publish_validation_complete": report.get("publish_validation_complete"),
    }


class _ExplicitBgmModeAction(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        setattr(namespace, self.dest, values)
        namespace._explicit_bgm_mode = True


def _add_audio_mix_flags(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("audio mix overrides")
    group.add_argument(
        "--audio-preset", default=None,
        choices=[*AUDIO_PRESETS, *AUDIO_PRESET_ALIASES],
        help="Mix style (default: wilderness; discovery and dub-only are aliases)",
    )
    for name in (
        "orig-weight", "dub-weight", "bgm-weight", "duck-threshold", "duck-ratio",
        "duck-attack-ms", "duck-release-ms", "duck-knee", "orig-vocal-cut-db", "target-lufs",
    ):
        group.add_argument(f"--{name}", type=float, default=None)
    p.set_defaults(_explicit_bgm_mode=False)
    group.add_argument(
        "--bgm-mode", default="auto", action=_ExplicitBgmModeAction, choices=AUDIO_BGM_MODES,
        help="BGM handling (default: config/environment, otherwise job-wide auto detection)",
    )
    group.add_argument(
        "--audio-consistency",
        choices=["global", "per-chunk"],
        default="global",
        help="Auto BGM policy: lock one mode per job or detect per chunk (default: global)",
    )


def _add_dub_render_flags(p: argparse.ArgumentParser) -> None:
    _add_audio_mix_flags(p)
    presets_txt = "/".join(VOICE_PRESETS.keys())
    p.add_argument(
        "--voice",
        default="tech",
        help=f"Voice preset ({presets_txt}) or full Edge-TTS voice ID (default: tech)",
    )
    p.add_argument("--tts-provider", default="edge", help="Pluggable TTS adapter provider (default: edge)")
    p.add_argument("--tts-rate", default="+0%", help="Base TTS speaking rate (e.g. +0%%, +5%%)")
    p.add_argument(
        "--tts-concurrency",
        type=int,
        default=3,
        help="Max concurrent async TTS synthesis requests (default: 3)",
    )
    subtitle_group = p.add_argument_group("subtitle outputs")
    subtitle_group.add_argument("--bilingual", action="store_true", help="Render strict 2-line ZH+EN bilingual hardsubs")
    subtitle_group.add_argument(
        "--both-subs",
        action="store_true",
        help="Render BOTH strict 1-line output_dub_sub.mp4 and strict 2-line output_dub_bilingual.mp4",
    )
    subtitle_group.add_argument("--no-sub", action="store_true", help="Render only output_dub_clean.mp4 without subtitles")
    p.add_argument("--sub-box", action="store_true", help="Use semi-opaque dark box behind subtitles")
    p.add_argument(
        "--no-term-notes",
        action="store_true",
        help="Disable visual-only ASS NOTE overlays for retained English domain terms",
    )
    p.add_argument(
        "--video-encoder",
        default="auto",
        choices=["auto", "nvenc", "qsv", "mf", "x264", "x264-medium"],
        help="H.264 encoder for hardsub rendering (default: auto -> probes NVENC then x264 veryfast)",
    )


def _add_llm_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Hermetic TOML path (otherwise YT2BILI_CONFIG or ./yt2bili.toml + ./yt2bili.local.toml)")
    for prefix in ("llm", "tier2", "fallback"):
        group = p.add_argument_group(f"{prefix} LLM overrides")
        for name in ("base-url", "model", "api-key-env", "user-agent"):
            group.add_argument(f"--{prefix}-{name}", default=None)
        for name in ("timeout", "temperature"):
            group.add_argument(f"--{prefix}-{name}", type=float, default=None)
        for name in ("max-tokens", "max-tokens-per-cue", "max-tokens-offset", "max-tokens-cap", "retries", "max-batch-size", "max-cues-per-batch"):
            group.add_argument(f"--{prefix}-{name}", type=int, default=None)
        for name in ("supports-temperature", "enable-thinking-false"):
            group.add_argument(f"--{prefix}-{name}", action=argparse.BooleanOptionalAction, default=None)
        group.add_argument(
            f"--{prefix}-thinking-level",
            default=None,
            choices=list(THINKING_LEVELS),
            help="Managed thinking level (auto|off|on|minimal|low|medium|high|xhigh|max)",
        )
        group.add_argument(
            f"--{prefix}-thinking-protocol",
            default=None,
            choices=list(THINKING_PROTOCOLS),
            help="Wire protocol for thinking_level (auto|openai_effort|openrouter|chat_template|deepseek_thinking|none)",
        )
    p.add_argument("--tier2-enabled", action=argparse.BooleanOptionalAction, default=None)


def _add_render_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--asr-engine",
        default="auto",
        choices=["auto", "parakeet", "whisper"],
        help="ASR engine: auto (Parakeet-TDT ONNX for EN/EU, faster-whisper for CJK/other), parakeet, or whisper",
    )
    p.add_argument(
        "--asr-model",
        default="small",
        help="faster-whisper fallback/CJK model (tiny|base|small|medium|turbo|large-v3-turbo)",
    )
    p.add_argument("--asr-device", default="auto", choices=["auto", "cpu", "cuda"])
    _add_dub_render_flags(p)
    p.add_argument("--max-height", type=int, default=1080)
    p.add_argument("--no-scene-detect", action="store_true")
    p.add_argument("--force-glossary", action="store_true", help="Regenerate job glossary.json even if cached")
    _add_llm_flags(p)
    p.add_argument(
        "--two-pass-reflect",
        action="store_true",
        help="Run an extra dedicated reflection polish pass after Tier-1 translation (disabled by default for speed/economy)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="yt2bili-proto",
        description="Batch YouTube-to-Chinese dubbing, bidirectional A/V sync, and strict single-line hardsub prototype",
    )
    parser.add_argument("--jobs-dir", default=str(DEFAULT_JOBS_ROOT))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Probe metadata, detect full-audio silences, and generate lossless chunk plan")
    p_plan.add_argument("source", help="YouTube URL or local video path")
    p_plan.add_argument("--job", required=True)
    p_plan.add_argument("--target-chunk-sec", type=int, default=180)
    p_plan.add_argument("--max-chunk-sec", type=int, default=300)
    p_plan.add_argument(
        "--no-full-audio",
        action="store_true",
        help="Skip downloading full audio and silence-snapped boundary detection",
    )
    p_plan.add_argument(
        "--no-asr-boundary-snap",
        action="store_true",
        help="Skip local continuous-audio ASR + RMS boundary refinement before chunk slicing",
    )

    p_rc = sub.add_parser("run-chunk", help="Run full ASR -> 4-step translate -> sync dub -> hardsub pipeline on one batch")
    p_rc.add_argument("--job", required=True)
    p_rc.add_argument("--chunk", type=int, default=0)
    p_rc.add_argument("--range", default=None, help="Optional custom range e.g. 40:15-42:28")
    _add_render_flags(p_rc)

    p_ra = sub.add_parser(
        "run-all",
        help="Run multiple batches sequentially with single-download fast-cut, auto-resume, staggered prefetch & living context",
    )
    p_ra.add_argument("--job", required=True)
    p_ra.add_argument("--from-chunk", type=int, default=0)
    p_ra.add_argument("--to-chunk", type=int, default=None)
    p_ra.add_argument(
        "--no-full-source",
        action="store_true",
        help="Disable one-time full_source.mp4 download (fall back to per-chunk yt-dlp downloads)",
    )
    p_ra.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore auto-resume checks and re-run chunks even if already completed cleanly",
    )
    p_ra.add_argument(
        "--no-prefetch",
        action="store_true",
        help="Disable background IO/CPU staggered prefetch of next chunk's slice + ASR",
    )
    p_ra.add_argument(
        "--no-global-glossary-pass",
        action="store_true",
        help="Disable Pass-0 full-range ASR pre-scan and global frozen glossary blueprint",
    )
    _add_render_flags(p_ra)

    p_rr = sub.add_parser(
        "re-render",
        help="Fast incremental re-dub and re-render from cues_editable.json without re-running ASR/translation",
    )
    p_rr.add_argument("--job", required=True)
    p_rr.add_argument("--chunk", type=int, default=0)
    p_rr.add_argument("--range", default=None, help="Optional custom range matching an existing custom chunk dir")
    _add_dub_render_flags(p_rr)
    _add_llm_flags(p_rr)

    p_st = sub.add_parser("stitch", help="Concatenate completed batches back into a zero-drift full video")
    p_st.add_argument("--job", required=True)
    p_st.add_argument("--clean", action="store_true", help="Stitch clean (no-hardsub) outputs instead")
    p_st.add_argument("--bilingual", action="store_true", help="Stitch bilingual hardsub outputs (output_dub_bilingual.mp4)")

    args = parser.parse_args()
    if args.cmd == "plan":
        out = cmd_plan(args)
    elif args.cmd == "run-chunk":
        out = cmd_run_chunk(args)
    elif args.cmd == "run-all":
        out = cmd_run_all(args)
    elif args.cmd == "re-render":
        out = cmd_re_render(args)
    elif args.cmd == "stitch":
        out = cmd_stitch(args)
    else:
        raise ValueError(args.cmd)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
