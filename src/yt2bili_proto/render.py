"""Compatibility facade forwarding to ``yt2bili_proto.rendering`` submodules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import AudioMixConfig
from .rendering import ass_writer as _ass_writer
from .rendering import audio_mix as _audio_mix
from .rendering import encoder as _encoder
from .rendering import review_report as _review_report
from .rendering.ass_writer import _escape_ass, build_term_annotations, generate_subtitles
from .rendering.audio_mix import build_audio_mix_filtergraph
from .rendering.encoder import (
    VIDEO_ENCODER_PRESETS,
    _ENCODER_PROBE_CACHE,
    _ENCODER_RESOLVE_CACHE,
    _HW_PROBE_CACHE,
    _VIDEO_ENCODER_PRESETS,
    clear_encoder_caches,
)
from .rendering.review_report import (
    REVIEW_TEMPLATE_PATH,
    _cue_base_window_ms,
    _cue_boundary_slid_ms,
    _cue_fill_ratio,
    _cue_is_underflow,
    _cue_needs_review,
    load_editable_overrides,
    load_review_template,
    render_review_html,
    write_editable_cues,
)
from .rendering.subtitle_cards import (
    _align_en_tokens_with_asr_words,
    _assign_segment_timings,
    _build_zh_pos_info,
    _char_width,
    _clean_en_card_text,
    _clean_zh_card_text,
    _en_width,
    _get_jieba_posseg,
    _is_forbidden_zh_cut,
    _is_non_final_group_cue,
    _match_word_boundaries_to_text,
    _normalize_word_boundaries,
    _split_en_for_cards,
    _split_en_proportional_dp,
    _split_zh_segments,
    _strip_unwarranted_continuation_ellipsis,
    _text_width,
    _zh_cut_cost,
    build_subtitle_cards,
    split_cue_to_single_line_cards,
    wrap_zh_subtitle,
)
from .utils import (
    ensure_dir,
    escape_ffmpeg_filter_path,
    ffprobe_media,
    ms_to_ass_time,
    ms_to_hms,
    ms_to_srt_time,
    read_json,
    run_cmd,
    write_json,
)

_DEFAULT_RUN_CMD = run_cmd


def mix_audio(
    *,
    source_video: Path,
    dub_master_wav: Path,
    out_wav: Path,
    bgm_mode: str = "none",
    stem_wav: Path | None = None,
    bgm_profile: dict[str, Any] | None = None,
    audio_config: AudioMixConfig | None = None,
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
) -> Path:
    """Mix dubbed voice track via ``rendering.audio_mix``, honoring ``render.run_cmd`` patches."""
    return _audio_mix.mix_audio(
        source_video=source_video,
        dub_master_wav=dub_master_wav,
        out_wav=out_wav,
        bgm_mode=bgm_mode,
        stem_wav=stem_wav,
        bgm_profile=bgm_profile,
        audio_config=audio_config,
        source_start_ms=source_start_ms,
        source_duration_ms=source_duration_ms,
        run_cmd_fn=run_cmd,
    )


def _probe_hw_encoder(preset_name: str) -> tuple[bool, str | None]:
    """Probe hardware H.264 encoder via ``rendering.encoder``, honoring ``render.run_cmd`` patches."""
    if run_cmd is not _DEFAULT_RUN_CMD:
        return _encoder._probe_hw_encoder(preset_name, run_cmd_fn=run_cmd, use_cache=False)
    return _encoder._probe_hw_encoder(preset_name)


_DEFAULT_FACADE_PROBE = _probe_hw_encoder


def resolve_video_encoder(requested: str = "auto") -> dict[str, Any]:
    """Resolve H.264 encoder via ``rendering.encoder``, honoring ``render._probe_hw_encoder``/``run_cmd`` patches."""
    if _probe_hw_encoder is not _DEFAULT_FACADE_PROBE:
        return _encoder.resolve_video_encoder(requested, probe_fn=_probe_hw_encoder)
    if run_cmd is not _DEFAULT_RUN_CMD:
        return _encoder.resolve_video_encoder(
            requested,
            probe_fn=lambda name: _encoder._probe_hw_encoder(name, run_cmd_fn=run_cmd, use_cache=False),
        )
    return _encoder.resolve_video_encoder(requested)


def render_chunk_outputs(
    *,
    source_video: Path,
    mix_wav: Path,
    ass_path: Path | None,
    chunk_dir: Path,
    sub_filename: str = "output_dub_sub.mp4",
    skip_clean: bool = False,
    video_encoder: str = "auto",
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
    max_height: int | None = None,
) -> tuple[Path, Path]:
    """Render Chunk outputs via ``rendering.encoder``, honoring ``render.run_cmd``/``resolve_video_encoder`` patches."""
    return _encoder.render_chunk_outputs(
        source_video=source_video,
        mix_wav=mix_wav,
        ass_path=ass_path,
        chunk_dir=chunk_dir,
        sub_filename=sub_filename,
        skip_clean=skip_clean,
        video_encoder=video_encoder,
        source_start_ms=source_start_ms,
        source_duration_ms=source_duration_ms,
        max_height=max_height,
        run_cmd_fn=run_cmd,
        resolve_encoder_fn=resolve_video_encoder,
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
) -> tuple[dict[str, Any], Path]:
    """Build sync report and review HTML via ``rendering.review_report``, honoring ``render.ffprobe_media`` patches."""
    return _review_report.verify_and_build_review_html(
        meta=meta,
        chunk=chunk,
        glossary_data=glossary_data,
        synced_cues=synced_cues,
        source_video=source_video,
        clean_mp4=clean_mp4,
        sub_mp4=sub_mp4,
        chunk_dir=chunk_dir,
        bgm_mode=bgm_mode,
        voice=voice,
        asr_model=asr_model,
        subtitle_cards=subtitle_cards,
        term_annotations=term_annotations,
        bgm_profile=bgm_profile,
        bilingual_mp4=bilingual_mp4,
        bilingual=bilingual,
        llm_usage=llm_usage,
        video_encoder=video_encoder,
        audio_config=audio_config,
        tier1_term_repairs=tier1_term_repairs,
        subtitle_variant=subtitle_variant,
        source_info_override=source_info_override,
        ffprobe_fn=ffprobe_media,
    )


__all__ = [
    "REVIEW_TEMPLATE_PATH",
    "VIDEO_ENCODER_PRESETS",
    "_ENCODER_PROBE_CACHE",
    "_ENCODER_RESOLVE_CACHE",
    "_HW_PROBE_CACHE",
    "_VIDEO_ENCODER_PRESETS",
    "_align_en_tokens_with_asr_words",
    "_ass_writer",
    "_assign_segment_timings",
    "_audio_mix",
    "_build_zh_pos_info",
    "_char_width",
    "_clean_en_card_text",
    "_clean_zh_card_text",
    "_cue_base_window_ms",
    "_cue_boundary_slid_ms",
    "_cue_fill_ratio",
    "_cue_is_underflow",
    "_cue_needs_review",
    "_en_width",
    "_encoder",
    "_escape_ass",
    "_get_jieba_posseg",
    "_is_forbidden_zh_cut",
    "_is_non_final_group_cue",
    "_match_word_boundaries_to_text",
    "_normalize_word_boundaries",
    "_probe_hw_encoder",
    "_review_report",
    "_split_en_for_cards",
    "_split_en_proportional_dp",
    "_split_zh_segments",
    "_strip_unwarranted_continuation_ellipsis",
    "_text_width",
    "_zh_cut_cost",
    "build_audio_mix_filtergraph",
    "build_subtitle_cards",
    "build_term_annotations",
    "clear_encoder_caches",
    "ensure_dir",
    "escape_ffmpeg_filter_path",
    "ffprobe_media",
    "generate_subtitles",
    "load_editable_overrides",
    "load_review_template",
    "mix_audio",
    "ms_to_ass_time",
    "ms_to_hms",
    "ms_to_srt_time",
    "read_json",
    "render_chunk_outputs",
    "render_review_html",
    "resolve_video_encoder",
    "run_cmd",
    "split_cue_to_single_line_cards",
    "verify_and_build_review_html",
    "wrap_zh_subtitle",
    "write_editable_cues",
    "write_json",
]
