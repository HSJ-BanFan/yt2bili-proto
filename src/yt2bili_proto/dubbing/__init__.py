"""Deep dubbing subpackage: TTS adapters, 48 kHz audio ops, 1D DP boundary slider, and A/V sync."""

from __future__ import annotations

from .adapters import (
    VOICE_PRESETS,
    EdgeTTSAdapter,
    FishAudioTTSAdapter,
    TTSAdapter,
    TTSResult,
    get_tts_adapter,
    resolve_voice,
    synthesize_tts_trimmed_wav,
)
from .audio_ops import (
    SAMPLE_RATE,
    _read_mono_f32,
    _scale_word_boundaries,
    _trim_dead_air_numpy,
    _write_mono_s16,
    _write_stereo_s16,
    apply_rubberband_tempo,
)
from .slider import (
    _compute_cue_target_syl,
    _min_shorten_syllables,
    _slide_group_boundaries,
    _sync_fit_rank,
    slide_group_boundaries,
)
from .sync import SyncRewriteHooks, sync_cues_and_assemble

__all__ = [
    "SAMPLE_RATE",
    "VOICE_PRESETS",
    "resolve_voice",
    "TTSResult",
    "TTSAdapter",
    "EdgeTTSAdapter",
    "FishAudioTTSAdapter",
    "get_tts_adapter",
    "synthesize_tts_trimmed_wav",
    "_read_mono_f32",
    "_write_mono_s16",
    "_write_stereo_s16",
    "_trim_dead_air_numpy",
    "apply_rubberband_tempo",
    "_scale_word_boundaries",
    "_slide_group_boundaries",
    "slide_group_boundaries",
    "_min_shorten_syllables",
    "_sync_fit_rank",
    "_compute_cue_target_syl",
    "SyncRewriteHooks",
    "sync_cues_and_assemble",
]
