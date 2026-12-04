"""Cohesive ASR subpackage: model engines, Soft-VAD seam governance, DP Cue segmentation, and Chunk boundary probing."""

from __future__ import annotations

from .boundary import (
    compute_rms_envelope_10ms,
    probe_boundary_window,
    select_best_boundary_cut,
)
from .engines import (
    ASR_SCHEMA_V,
    VAD_PROFILE,
    _ASR_CACHE_LOCK,
    _PARAKEET_CACHE,
    _PARAKEET_V3_LANGS,
    _SILERO_VAD_CACHE,
    _WHISPER_CACHE,
    _build_ort_session_options,
    _get_parakeet_model,
    _get_silero_vad,
    _get_whisper_model,
    _normalize_whisper_lang,
    _select_device,
    build_asr_initial_prompt,
    clear_asr_model_caches,
    transcribe_chunk_auto,
    transcribe_chunk_parakeet,
    transcribe_chunk_whisper,
)
from .segmentation import (
    _assign_sentence_groups,
    _build_protected_cuts,
    _is_protected_period_token,
    _is_trusted_strong_end,
    _join_words,
    _norm_token,
    _recompute_cue_windows,
    build_canonical_cues,
    tighten_cue_acoustic_edges,
)
from .vad_seams import (
    _dedup_overlap_seam,
    _downgrade_forced_edge_punct,
    _find_left_anchor,
    _find_right_anchor,
    _is_broken_lexical_seam,
    _local_re_asr_seam,
    _read_wav_16k_f32,
    _segment_speech_soft_vad,
    _tokens_to_words,
)

__all__ = [
    "ASR_SCHEMA_V",
    "VAD_PROFILE",
    "build_asr_initial_prompt",
    "build_canonical_cues",
    "clear_asr_model_caches",
    "compute_rms_envelope_10ms",
    "probe_boundary_window",
    "select_best_boundary_cut",
    "tighten_cue_acoustic_edges",
    "transcribe_chunk_auto",
    "transcribe_chunk_parakeet",
    "transcribe_chunk_whisper",
]
