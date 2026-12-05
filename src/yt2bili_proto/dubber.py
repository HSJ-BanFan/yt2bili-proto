"""Thin backward-compatibility facade re-exporting ``yt2bili_proto.dubbing``."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from .config import LLMConfig
from .profiles import ToneCardConfig
from .dubbing.adapters import (
    VOICE_PRESETS,
    EdgeTTSAdapter,
    FishAudioTTSAdapter,
    TTSAdapter,
    TTSResult,
    _detect_edge_proxy,
    _stream_edge_tts,
    get_tts_adapter,
    resolve_voice,
    synthesize_tts_trimmed_wav,
)
from .dubbing.audio_ops import (
    SAMPLE_RATE,
    _read_mono_f32,
    _scale_word_boundaries,
    _trim_dead_air_numpy,
    _write_mono_s16,
    _write_stereo_s16,
    apply_rubberband_tempo,
)
from .dubbing.slider import _slide_group_boundaries, slide_group_boundaries
from .dubbing.sync import SyncRewriteHooks, sync_cues_and_assemble as _sync_cues_and_assemble
from .pipeline.registries import TimingRewriter
from .utils import wav_duration_ms

if TYPE_CHECKING:
    from .translator import LLMCallTracker


def _lazy_translator_call(name: str) -> Callable[..., Any]:
    def _wrapper(*args: Any, **kwargs: Any) -> Any:
        from . import translator

        return getattr(translator, name)(*args, **kwargs)

    _wrapper.__name__ = name
    return _wrapper


audit_group_terminology = _lazy_translator_call("audit_group_terminology")
batch_rewrite_cues_tier2 = _lazy_translator_call("batch_rewrite_cues_tier2")
batch_rewrite_groups_tier2 = _lazy_translator_call("batch_rewrite_groups_tier2")
check_adjacent_cue_coherence = _lazy_translator_call("check_adjacent_cue_coherence")
check_group_coherence = _lazy_translator_call("check_group_coherence")
check_semantic_integrity = _lazy_translator_call("check_semantic_integrity")
rewrite_cue_for_timing = _lazy_translator_call("rewrite_cue_for_timing")


def sync_cues_and_assemble(
    translated_cues: list[dict[str, Any]],
    *,
    chunk_dir: Path,
    chunk_duration_ms: int,
    glossary: dict[str, str],
    glossary_data: dict[str, Any] | None = None,
    voice: str = "zh-CN-YunxiNeural",
    tts_rate: str = "+0%",
    tts_provider: str = "edge",
    tts_concurrency: int = 3,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
    min_tempo: float = 0.88,
    max_tempo: float = 1.18,
    max_rewrites: int = 2,
    timing_rewrite_enabled: bool = False,
    rewrite_call_budget: int = 2,
    rewrite_budget_seconds: float = 30.0,
    max_slide_ms: int = 350,
    voice_sps: float = 4.55,
    timing_rewriter: TimingRewriter | None = None,
    rewrite_hooks: SyncRewriteHooks | None = None,
    rubberband_fn: Callable[[Path, Path, float], tuple[Path, int]] | None = None,
    tts_adapter: TTSAdapter | None = None,
    speaker_voices: dict[str, str] | None = None,
    tts_adapter_factory: Callable[[str], TTSAdapter] | None = None,
    editable_overrides: dict[int, dict[str, Any]] | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    semantic_tone: ToneCardConfig | None = None,
    semantic_context: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Compatibility wrapper forwarding ``dubber``-scoped overrides into ``dubbing.sync``."""
    resolved_voice = resolve_voice(voice)
    eff_adapter = (
        tts_adapter
        if tts_adapter is not None
        else get_tts_adapter(provider=tts_provider, voice=resolved_voice, rate=tts_rate)
    )
    eff_factory = (
        tts_adapter_factory
        if tts_adapter_factory is not None
        else (
            lambda selected_voice: get_tts_adapter(
                provider=tts_provider, voice=selected_voice, rate=tts_rate
            )
        )
    )
    hooks = rewrite_hooks or SyncRewriteHooks()
    eff_hooks = SyncRewriteHooks(
        rewrite_groups=hooks.rewrite_groups or batch_rewrite_groups_tier2,
        rewrite_single=hooks.rewrite_single or rewrite_cue_for_timing,
        check_group_coherence=hooks.check_group_coherence or check_group_coherence,
        check_adjacent_cue_coherence=hooks.check_adjacent_cue_coherence or check_adjacent_cue_coherence,
        check_semantic_integrity=hooks.check_semantic_integrity or check_semantic_integrity,
        audit_group_terminology=hooks.audit_group_terminology or audit_group_terminology,
        review_cues=hooks.review_cues,
    )
    return _sync_cues_and_assemble(
        translated_cues,
        chunk_dir=chunk_dir,
        chunk_duration_ms=chunk_duration_ms,
        glossary=glossary,
        glossary_data=glossary_data,
        voice=resolved_voice,
        tts_rate=tts_rate,
        tts_provider=tts_provider,
        tts_concurrency=tts_concurrency,
        min_fill_ratio=min_fill_ratio,
        comfort_tempo=comfort_tempo,
        min_tempo=min_tempo,
        max_tempo=max_tempo,
        max_rewrites=max_rewrites,
        timing_rewrite_enabled=timing_rewrite_enabled,
        rewrite_call_budget=rewrite_call_budget,
        rewrite_budget_seconds=rewrite_budget_seconds,
        max_slide_ms=max_slide_ms,
        voice_sps=voice_sps,
        timing_rewriter=timing_rewriter,
        rewrite_hooks=eff_hooks,
        rubberband_fn=rubberband_fn or apply_rubberband_tempo,
        tts_adapter=eff_adapter,
        speaker_voices=speaker_voices,
        tts_adapter_factory=eff_factory,
        editable_overrides=editable_overrides,
        tier2_config=tier2_config,
        fallback_config=fallback_config,
        tracker=tracker,
        semantic_tone=semantic_tone,
        semantic_context=semantic_context,
    )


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
    "SyncRewriteHooks",
    "sync_cues_and_assemble",
    "wav_duration_ms",
]
