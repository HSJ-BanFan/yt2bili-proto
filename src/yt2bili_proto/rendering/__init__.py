"""Deep rendering subpackage: audio mix, subtitle cards, ASS writer, video encoder, and review report."""

from __future__ import annotations

from .ass_writer import build_term_annotations, generate_subtitles
from .audio_mix import build_audio_mix_filtergraph, mix_audio
from .encoder import (
    VIDEO_ENCODER_PRESETS,
    clear_encoder_caches,
    render_chunk_outputs,
    resolve_video_encoder,
)
from .review_report import (
    REVIEW_TEMPLATE_PATH,
    load_editable_overrides,
    load_review_template,
    render_review_html,
    verify_and_build_review_html,
    write_editable_cues,
)
from .subtitle_cards import (
    build_subtitle_cards,
    split_cue_to_single_line_cards,
    wrap_zh_subtitle,
)

__all__ = [
    "REVIEW_TEMPLATE_PATH",
    "VIDEO_ENCODER_PRESETS",
    "build_audio_mix_filtergraph",
    "build_subtitle_cards",
    "build_term_annotations",
    "clear_encoder_caches",
    "generate_subtitles",
    "load_editable_overrides",
    "load_review_template",
    "mix_audio",
    "render_chunk_outputs",
    "render_review_html",
    "resolve_video_encoder",
    "split_cue_to_single_line_cards",
    "verify_and_build_review_html",
    "wrap_zh_subtitle",
    "write_editable_cues",
]
