"""Public contracts for modular Job execution and Timeline Maps."""

from .manifest import JobManifest, StageSpec, StageState, input_fingerprint
from .timeline import map_source_ms_to_stitched_ms, synthesize_timeline_map_from_job
from .publish_flow import build_agent_context_pack, publish_prepare, publish_validate, publish, post_publish
from .registries import (
    PluginRegistry,
    TTSProvider,
    SpeakerDiarizer,
    diarizer_registry,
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
    "build_agent_context_pack",
    "publish_prepare",
    "publish_validate",
    "publish",
    "post_publish",
]
__all__ += [
    "PluginRegistry",
    "TTSProvider",
    "SpeakerDiarizer",
    "diarizer_registry",
    "AudioMixer",
    "SubtitleStyler",
    "TimingRewriter",
    "tts_registry",
    "audio_mixer_registry",
    "subtitle_styler_registry",
    "timing_rewriter_registry",
]
