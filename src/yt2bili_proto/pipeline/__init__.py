"""Public contracts for modular Job execution and Timeline Maps."""

from .manifest import JobManifest, StageSpec, StageState, input_fingerprint
from .timeline import map_source_ms_to_stitched_ms, synthesize_timeline_map_from_job
from .registries import (
    PluginRegistry,
    TTSProvider,
    AudioMixer,
    SubtitleStyler,
    TimingRewriter,
    tts_registry,
    audio_mixer_registry,
    subtitle_styler_registry,
    timing_rewriter_registry,
)

__all__ = [
    "JobManifest",
    "StageSpec",
    "StageState",
    "input_fingerprint",
    "map_source_ms_to_stitched_ms",
    "synthesize_timeline_map_from_job",
]
__all__ += [
    "PluginRegistry",
    "TTSProvider",
    "AudioMixer",
    "SubtitleStyler",
    "TimingRewriter",
    "tts_registry",
    "audio_mixer_registry",
    "subtitle_styler_registry",
    "timing_rewriter_registry",
]
