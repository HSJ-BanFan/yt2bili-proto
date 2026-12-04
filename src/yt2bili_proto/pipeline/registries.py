"""Typed extension points with lazily constructed built-in providers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Generic, Protocol, TypeVar, runtime_checkable, TYPE_CHECKING

if TYPE_CHECKING:
    from ..diarization import SpeakerSegment

T = TypeVar("T")


class PluginRegistry(Generic[T]):
    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., T]] = {}

    def register(
        self, name: str, factory: Callable[..., T], *, replace: bool = False
    ) -> None:
        if not name or not callable(factory):
            raise ValueError("Plugin name and callable factory are required")
        if name in self._factories and not replace:
            raise ValueError(f"Plugin already registered: {name}")
        self._factories[name] = factory

    def create(self, name: str, **kwargs: Any) -> T:
        if name not in self._factories:
            raise ValueError(
                f"Unknown plugin {name!r}; available: {', '.join(self.names())}"
            )
        return self._factories[name](**kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


@runtime_checkable
class TTSProvider(Protocol):
    provider_name: str

    def synthesize(self, text: str, cache_dir: Path) -> Any: ...
    def synthesize_batch(
        self, texts: list[str], cache_dir: Path, max_concurrency: int = 3
    ) -> dict[str, Any]: ...


@runtime_checkable
class SpeakerDiarizer(Protocol):
    def diarize(self, audio_path: Path, *, cues: list[dict] | None = None) -> list[SpeakerSegment]: ...


@runtime_checkable
class AudioMixer(Protocol):
    def mix(self, **kwargs: Any) -> Path: ...


@runtime_checkable
class SubtitleStyler(Protocol):
    def generate(
        self, cues: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[Path, Path, list[dict[str, Any]]]: ...


@runtime_checkable
class TimingRewriter(Protocol):
    def rewrite_groups(
        self, groups: list[dict[str, Any]], **kwargs: Any
    ) -> dict[int, str]: ...
    def rewrite_single(self, **kwargs: Any) -> str: ...


class FFmpegAudioMixer:
    def __init__(
        self, audio_config: Any = None, mix_fn: Callable | None = None
    ) -> None:
        self.audio_config = audio_config
        self.mix_fn = mix_fn

    def mix(self, **kwargs: Any) -> Path:
        from ..render import mix_audio

        kwargs.setdefault("audio_config", self.audio_config)
        return (self.mix_fn or mix_audio)(**kwargs)


class StrictSingleLineAssStyler:
    def __init__(
        self, subtitle_profile: Any = None, generate_fn: Callable | None = None
    ) -> None:
        self.subtitle_profile = subtitle_profile
        self.generate_fn = generate_fn

    def generate(
        self, cues: list[dict[str, Any]], **kwargs: Any
    ) -> tuple[Path, Path, list[dict[str, Any]]]:
        from ..render import generate_subtitles

        kwargs.setdefault("subtitle_profile", self.subtitle_profile)
        return (self.generate_fn or generate_subtitles)(cues, **kwargs)


class TranslatorTimingRewriter:
    def __init__(self, tone: Any = None) -> None:
        self.tone = tone

    def rewrite_groups(
        self, groups: list[dict[str, Any]], **kwargs: Any
    ) -> dict[int, str]:
        from ..translator import batch_rewrite_groups_tier2

        if self.tone is not None:
            kwargs["tone"] = self.tone
        return batch_rewrite_groups_tier2(groups, **kwargs)

    def rewrite_single(self, **kwargs: Any) -> str:
        from ..translator import rewrite_cue_for_timing

        if self.tone is not None:
            kwargs["tone"] = self.tone
        return rewrite_cue_for_timing(**kwargs)


def _edge_factory(**kwargs: Any) -> TTSProvider:
    from ..dubber import EdgeTTSAdapter

    return EdgeTTSAdapter(**kwargs)


def _fish_factory(**kwargs: Any) -> TTSProvider:
    from ..dubber import FishAudioTTSAdapter
    return FishAudioTTSAdapter(**kwargs)


def _pause_turn_factory(**kwargs: Any) -> SpeakerDiarizer:
    from ..diarization import PauseTurnDiarizer
    return PauseTurnDiarizer(**kwargs)


def _pyannote_factory(**kwargs: Any) -> SpeakerDiarizer:
    from ..diarization import PyannoteDiarizer
    return PyannoteDiarizer(**kwargs)


tts_registry: PluginRegistry[TTSProvider] = PluginRegistry()
diarizer_registry: PluginRegistry[SpeakerDiarizer] = PluginRegistry()
audio_mixer_registry: PluginRegistry[AudioMixer] = PluginRegistry()
subtitle_styler_registry: PluginRegistry[SubtitleStyler] = PluginRegistry()
timing_rewriter_registry: PluginRegistry[TimingRewriter] = PluginRegistry()
tts_registry.register("edge", _edge_factory)
tts_registry.register("fish-audio", _fish_factory)
tts_registry.register("fish_audio", _fish_factory)
diarizer_registry.register("pause_turn", _pause_turn_factory)
diarizer_registry.register("pyannote", _pyannote_factory)
audio_mixer_registry.register("ffmpeg", FFmpegAudioMixer)
subtitle_styler_registry.register("strict_single_line_ass", StrictSingleLineAssStyler)
timing_rewriter_registry.register("translator", TranslatorTimingRewriter)
