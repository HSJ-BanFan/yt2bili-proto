"""Public contracts for modular Job execution, explicit dependencies, and Timeline Maps."""

from __future__ import annotations

from importlib import import_module
from typing import Any

from .manifest import JobManifest, StageSpec, StageState, input_fingerprint
from .publish_flow import (
    build_agent_context_pack,
    post_publish,
    publish,
    publish_prepare,
    publish_validate,
)
from .registries import (
    AudioMixer,
    PluginRegistry,
    SpeakerDiarizer,
    SubtitleStyler,
    TTSProvider,
    TimingRewriter,
    audio_mixer_registry,
    diarizer_registry,
    subtitle_styler_registry,
    timing_rewriter_registry,
    tts_registry,
)
from .timeline import map_source_ms_to_stitched_ms, synthesize_timeline_map_from_job

# Lazy flow exports keep `pipeline.registries` importable from `dubbing`/`rendering`
# without introducing a circular import back into `pipeline.deps`.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_DEPS": (".deps", "DEFAULT_DEPS"),
    "PipelineDependencies": (".deps", "PipelineDependencies"),
    "cmd_plan": (".plan_flow", "cmd_plan"),
    "cmd_run_chunk": (".chunk_flow", "cmd_run_chunk"),
    "cmd_run_all": (".chunk_flow", "cmd_run_all"),
    "cmd_re_render": (".chunk_flow", "cmd_re_render"),
    "cmd_stitch": (".stitch_flow", "cmd_stitch"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        return getattr(import_module(mod_name, __name__), attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_DEPS",
    "PipelineDependencies",
    "cmd_plan",
    "cmd_run_chunk",
    "cmd_run_all",
    "cmd_re_render",
    "cmd_stitch",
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
