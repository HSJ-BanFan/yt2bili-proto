"""Pluggable TTS adapter, exact WordBoundary extraction, bidirectional A/V sync dubbing, and absolute-clock canvas."""

from __future__ import annotations

import asyncio
import io
import json
import math
import os
import re
import time
import tempfile
import urllib.request
import wave
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, TYPE_CHECKING

import edge_tts
import numpy as np

from .config import ConfigError, HOMURA_MODEL, INDEX_API_URL, LLMConfig, LLMRequestRejectedError
from .pipeline.registries import TimingRewriter, tts_registry
from .utils import (
    count_spoken_syllables,
    ensure_dir,
    read_json,
    run_cmd,
    sha256_text,
    wav_duration_ms,
    write_json,
)

if TYPE_CHECKING:
    from .translator import LLMCallTracker

def audit_group_terminology(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.audit_group_terminology(*args, **kwargs)

def batch_rewrite_cues_tier2(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.batch_rewrite_cues_tier2(*args, **kwargs)

def batch_rewrite_groups_tier2(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.batch_rewrite_groups_tier2(*args, **kwargs)

def check_adjacent_cue_coherence(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.check_adjacent_cue_coherence(*args, **kwargs)

def check_group_coherence(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.check_group_coherence(*args, **kwargs)

def check_semantic_integrity(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.check_semantic_integrity(*args, **kwargs)

def rewrite_cue_for_timing(*args: Any, **kwargs: Any) -> Any:
    from . import translator
    return translator.rewrite_cue_for_timing(*args, **kwargs)


SAMPLE_RATE = 48000

VOICE_PRESETS: dict[str, str] = {
    "tech": "zh-CN-YunxiNeural",
    "news": "zh-CN-YunyangNeural",
    "lively": "zh-CN-YunjianNeural",
    "female": "zh-CN-XiaoxiaoNeural",
}


def resolve_voice(voice: str) -> str:
    """Resolve short voice preset aliases ('tech', 'news', 'lively', 'female') or pass through full voice name."""
    key = (voice or "").strip()
    if not key:
        return VOICE_PRESETS["tech"]
    return VOICE_PRESETS.get(key.lower(), key)


@dataclass
class TTSResult:
    """Synthesized speech artifact with sample-accurate leading trim offset and relative WordBoundary events."""

    wav_path: Path
    duration_ms: int
    leading_trim_ms: int
    word_boundaries: list[dict[str, Any]] = field(default_factory=list)


class TTSAdapter(ABC):
    """Abstract pluggable TTS backend interface.

    Extension hooks for additional backends:
    - ``azure-f0``: Azure Speech SDK (F0 free tier) with SSML prosody + native WordBoundary events.
    - ``fish-audio``: Fish Audio zero-shot voice cloning HTTP API (empty word_boundaries triggers proportional fallback).
    - ``indextts-2.5``: IndexTTS-2.5 duration-controllable zero-shot expressive voice cloning.
    """

    provider_name: str = "base"

    @abstractmethod
    def synthesize(self, text: str, cache_dir: Path) -> TTSResult:
        """Synthesize text into a trimmed 48kHz mono PCM WAV and return a TTSResult."""

    def synthesize_batch(
        self,
        texts: list[str],
        cache_dir: Path,
        max_concurrency: int = 3,
    ) -> dict[str, TTSResult]:
        """Synthesize deduplicated texts and return {text: TTSResult}. Subclasses may override with concurrency."""
        out: dict[str, TTSResult] = {}
        for text in dict.fromkeys(texts):
            out[text] = self.synthesize(text, cache_dir)
        return out


def _detect_edge_proxy() -> str | None:
    """Resolve optional HTTP/HTTPS proxy from env or OS settings for Edge-TTS."""
    for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    sys_proxies = urllib.request.getproxies()
    return sys_proxies.get("https") or sys_proxies.get("http") or None


async def _stream_edge_tts(text: str, voice: str, rate: str) -> tuple[bytes, list[dict[str, Any]]]:
    """Stream MP3 audio bytes and exact WordBoundary events from Edge-TTS in a single request."""
    comm = edge_tts.Communicate(
        text=text,
        voice=voice,
        rate=rate,
        boundary="WordBoundary",
        proxy=_detect_edge_proxy(),
    )
    audio_chunks: list[bytes] = []
    raw_boundaries: list[dict[str, Any]] = []
    async for chunk in comm.stream():
        ctype = chunk.get("type")
        if ctype == "audio":
            data = chunk.get("data")
            if data:
                audio_chunks.append(data)
        elif ctype == "WordBoundary":
            offset_ms = int(chunk.get("offset", 0)) // 10000
            dur_ms = int(chunk.get("duration", 0)) // 10000
            raw_boundaries.append(
                {
                    "text": str(chunk.get("text", "")),
                    "start_ms": offset_ms,
                    "end_ms": offset_ms + dur_ms,
                    "duration_ms": dur_ms,
                }
            )
    return b"".join(audio_chunks), raw_boundaries


def _read_mono_f32(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        assert wf.getnchannels() == 1 and wf.getframerate() == SAMPLE_RATE
        raw = wf.readframes(wf.getnframes())
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def _write_mono_s16(path: Path, mono_f32: np.ndarray) -> None:
    ensure_dir(path.parent)
    clipped = np.clip(mono_f32, -0.98, 0.98)
    s16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(s16.tobytes())


def _write_stereo_s16(path: Path, mono_f32: np.ndarray) -> None:
    ensure_dir(path.parent)
    clipped = np.clip(mono_f32, -0.98, 0.98)
    s16 = (clipped * 32767.0).astype(np.int16)
    stereo = np.column_stack((s16, s16)).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(stereo.tobytes())


def _trim_dead_air_numpy(
    samples: np.ndarray,
    *,
    threshold: float = 0.004,
    lead_pad_ms: int = 15,
    trail_pad_ms: int = 25,
) -> tuple[np.ndarray, int]:
    """Sample-exact leading/trailing dead-air trim preserving internal pauses; returns (trimmed, leading_trim_ms)."""
    if len(samples) == 0:
        return samples, 0

    lead_pad = int(round(lead_pad_ms * SAMPLE_RATE / 1000.0))
    trail_pad = int(round(trail_pad_ms * SAMPLE_RATE / 1000.0))

    active = np.flatnonzero(np.abs(samples) >= threshold)
    if len(active) == 0:
        return samples, 0

    first_active = int(active[0])
    last_active = int(active[-1]) + 1
    trim_start = max(0, first_active - lead_pad)
    trim_end = min(len(samples), last_active + trail_pad)
    trimmed = samples[trim_start:trim_end]

    extra_trail = (last_active + trail_pad) - len(samples)
    if extra_trail > 0:
        trimmed = np.concatenate([trimmed, np.zeros(extra_trail, dtype=np.float32)])

    leading_trim_ms = int(round(trim_start * 1000.0 / SAMPLE_RATE))
    return trimmed, leading_trim_ms


class EdgeTTSAdapter(TTSAdapter):
    """Microsoft Edge neural TTS adapter capturing exact WordBoundary events and sample-exact numpy trim."""

    provider_name = "edge"
    _BACKOFF_SCHEDULE = (1.5, 3.0, 5.0, 8.0, 12.0, 15.0)

    def __init__(
        self,
        voice: str = "zh-CN-YunxiNeural",
        rate: str = "+0%",
        retries: int = 6,
    ) -> None:
        self.voice = resolve_voice(voice)
        self.rate = rate
        self.retries = retries

    def _cache_paths(self, text: str, cache_dir: Path) -> tuple[Path, Path, Path, Path]:
        key = sha256_text(f"edge_wb_v1|{self.voice}|{self.rate}|{text}")
        return (
            cache_dir / f"{key}.mp3",
            cache_dir / f"{key}_raw48k.wav",
            cache_dir / f"{key}_48k.wav",
            cache_dir / f"{key}_meta.json",
        )

    def _load_cached(self, text: str, cache_dir: Path) -> TTSResult | None:
        _, _, wav_path, meta_path = self._cache_paths(text, cache_dir)
        if wav_path.exists() and wav_path.stat().st_size > 1000 and meta_path.exists():
            meta = read_json(meta_path)
            return TTSResult(
                wav_path=wav_path,
                duration_ms=int(meta.get("duration_ms") or wav_duration_ms(wav_path)),
                leading_trim_ms=int(meta.get("leading_trim_ms", 0)),
                word_boundaries=list(meta.get("word_boundaries") or []),
            )
        return None

    def _cleanup_partial(self, text: str, cache_dir: Path) -> None:
        mp3_path, raw_wav_path, wav_path, meta_path = self._cache_paths(text, cache_dir)
        mp3_path.unlink(missing_ok=True)
        raw_wav_path.unlink(missing_ok=True)
        wav_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)

    def _decode_and_finalize(
        self,
        text: str,
        audio_bytes: bytes,
        raw_boundaries: list[dict[str, Any]],
        cache_dir: Path,
    ) -> TTSResult:
        mp3_path, raw_wav_path, wav_path, meta_path = self._cache_paths(text, cache_dir)
        mp3_path.write_bytes(audio_bytes)

        # Decode MP3 directly to 48kHz mono PCM WAV (no FFmpeg silenceremove black box!)
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-i",
                str(mp3_path),
                "-ac",
                "1",
                "-ar",
                str(SAMPLE_RATE),
                "-c:a",
                "pcm_s16le",
                str(raw_wav_path),
            ]
        )

        raw_samples = _read_mono_f32(raw_wav_path)
        trimmed_samples, leading_trim_ms = _trim_dead_air_numpy(
            raw_samples,
            threshold=0.004,
            lead_pad_ms=15,
            trail_pad_ms=25,
        )
        _write_mono_s16(wav_path, trimmed_samples)
        raw_wav_path.unlink(missing_ok=True)

        duration_ms = wav_duration_ms(wav_path)
        if duration_ms <= 0:
            raise RuntimeError("Trimmed WAV has zero duration")

        shifted_boundaries: list[dict[str, Any]] = []
        for wb in raw_boundaries:
            s_ms = max(0, min(duration_ms, int(wb["start_ms"]) - leading_trim_ms))
            e_ms = max(s_ms, min(duration_ms, int(wb["end_ms"]) - leading_trim_ms))
            shifted_boundaries.append(
                {
                    "text": wb["text"],
                    "start_ms": s_ms,
                    "end_ms": e_ms,
                    "duration_ms": max(0, e_ms - s_ms),
                }
            )

        write_json(
            meta_path,
            {
                "provider": self.provider_name,
                "voice": self.voice,
                "rate": self.rate,
                "text": text,
                "duration_ms": duration_ms,
                "leading_trim_ms": leading_trim_ms,
                "word_boundaries": shifted_boundaries,
            },
        )
        return TTSResult(
            wav_path=wav_path,
            duration_ms=duration_ms,
            leading_trim_ms=leading_trim_ms,
            word_boundaries=shifted_boundaries,
        )

    def synthesize(self, text: str, cache_dir: Path) -> TTSResult:
        ensure_dir(cache_dir)
        cached = self._load_cached(text, cache_dir)
        if cached is not None:
            return cached
        return self.synthesize_batch([text], cache_dir, max_concurrency=1)[text]

    def synthesize_batch(
        self,
        texts: list[str],
        cache_dir: Path,
        max_concurrency: int = 3,
    ) -> dict[str, TTSResult]:
        """Deduplicated bounded-concurrency Edge-TTS synthesis with parallel FFmpeg/numpy decode."""
        ensure_dir(cache_dir)
        unique_texts = list(dict.fromkeys(texts))
        if not unique_texts:
            return {}

        results: dict[str, TTSResult] = {}
        uncached: list[str] = []
        for text in unique_texts:
            cached = self._load_cached(text, cache_dir)
            if cached is not None:
                results[text] = cached
            else:
                uncached.append(text)

        if not uncached:
            return results

        concurrency = max(1, int(max_concurrency))
        decode_workers = min(4, os.cpu_count() or 2)
        backoff_schedule = self._BACKOFF_SCHEDULE

        async def _run_batch() -> dict[str, TTSResult]:
            sem = asyncio.Semaphore(concurrency)
            loop = asyncio.get_running_loop()
            batch_out: dict[str, TTSResult] = {}

            with ThreadPoolExecutor(max_workers=decode_workers) as executor:

                async def _synth_one(idx: int, text: str) -> tuple[str, TTSResult]:
                    # Stagger initial wave gently to avoid simultaneous Bing TLS handshake bursts
                    if 0 < idx < concurrency:
                        await asyncio.sleep(0.15 * idx)

                    last_err: Exception | None = None
                    for attempt in range(self.retries):
                        try:
                            async with sem:
                                audio_bytes, raw_boundaries = await _stream_edge_tts(
                                    text, self.voice, self.rate
                                )
                                if len(audio_bytes) < 100:
                                    raise RuntimeError("Edge-TTS returned empty audio payload")
                                # Gentle pacing before releasing WebSocket slot
                                await asyncio.sleep(0.15)

                            # Offload FFmpeg decode + numpy dead-air trim outside network semaphore
                            res = await loop.run_in_executor(
                                executor,
                                self._decode_and_finalize,
                                text,
                                audio_bytes,
                                raw_boundaries,
                                cache_dir,
                            )
                            return text, res
                        except Exception as exc:
                            last_err = exc
                            self._cleanup_partial(text, cache_dir)
                            if attempt < self.retries - 1:
                                await asyncio.sleep(
                                    backoff_schedule[min(attempt, len(backoff_schedule) - 1)]
                                )
                    raise RuntimeError(
                        f"Edge-TTS synthesis failed after {self.retries} attempts for '{text[:40]}': {last_err}"
                    )

                tasks = [asyncio.create_task(_synth_one(i, t)) for i, t in enumerate(uncached)]
                pairs = await asyncio.gather(*tasks)
                for t, r in pairs:
                    batch_out[t] = r
            return batch_out

        fresh = asyncio.run(_run_batch())
        results.update(fresh)
        return results


class FishAudioTTSAdapter(TTSAdapter):
    """Fish Audio HTTP TTS with a content-addressed 48 kHz mono WAV cache.

    ``transport(Request, timeout=...)`` may return bytes or a readable response.
    ``audio_decoder(bytes)`` may return 48 kHz mono float samples for custom
    response formats. The built-in decoder handles 16-bit PCM WAV or raw PCM.
    See https://docs.fish.audio/features/text-to-speech for the wire contract.
    """

    provider_name = "fish-audio"

    def __init__(self, voice: str = "", rate: str = "+0%", *, transport=None,
                 audio_decoder=None, model: str = "s2-pro", audio_format: str = "wav",
                 sample_rate: int = 44100, timeout_sec: float = 60):
        self.voice, self.rate, self.model = voice, rate, model
        self.transport, self.audio_decoder = transport, audio_decoder
        self.audio_format, self.sample_rate, self.timeout_sec = audio_format, sample_rate, timeout_sec
        if not isinstance(rate, str) or not re.fullmatch(r"[+-]\d+%", rate):
            raise ConfigError("Fish Audio rate must be a signed integer percentage.")
        try:
            self.speed = 1 + int(rate.removesuffix("%")) / 100
        except (ValueError, TypeError, AttributeError):
            raise ConfigError("Fish Audio rate must be a signed integer percentage.") from None
        if audio_format not in {"wav", "pcm"} or sample_rate <= 0 or timeout_sec <= 0 or not 0 < self.speed <= 2:
            raise ConfigError("Fish Audio requires WAV/PCM, positive sample rate and timeout, and a rate above -100% up to +100%.")

    def _decode(self, audio: bytes) -> np.ndarray:
        if self.audio_decoder is not None:
            return np.asarray(self.audio_decoder(audio), dtype=np.float32)
        rate, channels = self.sample_rate, 1
        if self.audio_format == "wav":
            with wave.open(io.BytesIO(audio), "rb") as stream:
                if stream.getsampwidth() != 2:
                    raise ValueError("Expected 16-bit PCM WAV audio.")
                rate, channels = stream.getframerate(), stream.getnchannels()
                audio = stream.readframes(stream.getnframes())
        samples = np.frombuffer(audio, dtype="<i2").reshape(-1, channels).astype(np.float32).mean(axis=1) / 32768
        if len(samples) and rate != SAMPLE_RATE:
            count = round(len(samples) * SAMPLE_RATE / rate)
            samples = np.interp(np.arange(count) * rate / SAMPLE_RATE, np.arange(len(samples)), samples).astype(np.float32)
        return samples

    def synthesize(self, text: str, cache_dir: Path) -> TTSResult:
        from .bilibili.catalog import atomic_save_json

        cache_dir = ensure_dir(Path(cache_dir))
        payload = {"text": text, "format": self.audio_format, "sample_rate": self.sample_rate,
                   "prosody": {"speed": self.speed}}
        if self.voice:
            payload["reference_id"] = self.voice
        key = sha256_text("fish_v1|" + self.model + "|" + json.dumps(payload, sort_keys=True, ensure_ascii=True))
        wav_path, meta_path = cache_dir / f"{key}_48k.wav", cache_dir / f"{key}_meta.json"
        try:
            if wav_path.is_file() and meta_path.is_file():
                meta = read_json(meta_path)
                duration = wav_duration_ms(wav_path)
                if duration > 0 and duration == meta["duration_ms"]:
                    return TTSResult(wav_path, duration, meta["leading_trim_ms"])
        except (OSError, ValueError, KeyError, wave.Error, EOFError):
            pass
        api_key = os.environ.get("FISH_AUDIO_API_KEY")
        if not api_key:
            raise ConfigError("Set FISH_AUDIO_API_KEY before live Fish Audio synthesis.")
        request = urllib.request.Request(
            "https://api.fish.audio/v1/tts", data=json.dumps(payload).encode("utf-8"), method="POST",
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json", "model": self.model})
        temporary = None
        try:
            response = (self.transport or urllib.request.urlopen)(request, timeout=self.timeout_sec)
            if isinstance(response, bytes):
                audio = response
            else:
                try:
                    audio = response.read()
                finally:
                    response.close()
            samples = self._decode(audio)
            if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
                raise ValueError("Invalid audio samples.")
            samples, trim_ms = _trim_dead_air_numpy(samples)
            with tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".wav", delete=False) as stream:
                temporary = Path(stream.name)
            _write_mono_s16(temporary, samples)
            duration = wav_duration_ms(temporary)
            if duration <= 0:
                raise ValueError("Empty synthesized audio.")
            temporary.replace(wav_path)
            atomic_save_json(meta_path, {"provider": self.provider_name, "duration_ms": duration,
                                        "leading_trim_ms": trim_ms, "word_boundaries": []})
            return TTSResult(wav_path, duration, trim_ms)
        except Exception:
            raise RuntimeError("Fish Audio synthesis failed; check service availability, voice ID, and audio format.") from None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def get_tts_adapter(
    provider: str = "edge",
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "+0%",
) -> TTSAdapter:
    """Factory returning a pluggable TTSAdapter instance.

    Supported providers:
    - ``edge``: Free Microsoft Edge neural TTS via ``edge-tts`` with exact WordBoundary timestamps.

    Documented extension hooks (implement ``TTSAdapter`` subclass to enable):
    - ``azure-f0``: Azure Speech SDK free tier with SSML prosody + WordBoundary events.
    - ``indextts-2.5``: IndexTTS-2.5 duration-controlled expressive voice cloning.
    """
    p = (provider or "edge").strip().lower()
    resolved_voice = resolve_voice(voice)
    if p in ("edge", "edge-tts", "edgetts"):
        return tts_registry.create("edge", voice=resolved_voice, rate=rate)
    if p in tts_registry.names():
        return tts_registry.create(p, voice=resolved_voice, rate=rate)
    if p in ("azure-f0", "indextts-2.5"):
        raise NotImplementedError(
            f"TTS provider '{p}' is a documented extension hook not yet implemented. "
            "Add a TTSAdapter subclass and register it in get_tts_adapter()."
        )
    raise ValueError(
        f"Unsupported tts_provider '{provider}'. Supported: 'edge' "
        "(extension hooks: 'azure-f0', 'fish-audio', 'indextts-2.5')."
    )


def synthesize_tts_trimmed_wav(
    text: str,
    *,
    voice: str,
    rate: str,
    cache_dir: Path,
    retries: int = 3,
) -> tuple[Path, int]:
    """Backward-compatible wrapper around EdgeTTSAdapter returning (wav_path, duration_ms)."""
    res = EdgeTTSAdapter(voice=voice, rate=rate, retries=retries).synthesize(text, cache_dir)
    return res.wav_path, res.duration_ms


def apply_rubberband_tempo(in_wav: Path, out_wav: Path, tempo: float) -> tuple[Path, int]:
    """Apply pitch-preserving FFmpeg rubberband speed adjustment (tempo > 1.0 speeds up, < 1.0 slows down)."""
    ensure_dir(out_wav.parent)
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-i",
            str(in_wav),
            "-af",
            f"rubberband=tempo={tempo:.4f}:pitch=1.0:transients=crisp:formant=preserved",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
    )
    return out_wav, wav_duration_ms(out_wav)


def _scale_word_boundaries(
    boundaries: list[dict[str, Any]],
    tempo: float,
    final_duration_ms: int,
) -> list[dict[str, Any]]:
    if not boundaries:
        return []
    scale = 1.0 / tempo if tempo > 0 else 1.0
    out: list[dict[str, Any]] = []
    for wb in boundaries:
        s_ms = max(0, min(final_duration_ms, int(round(int(wb["start_ms"]) * scale))))
        e_ms = max(s_ms, min(final_duration_ms, int(round(int(wb["end_ms"]) * scale))))
        out.append(
            {
                "text": wb["text"],
                "start_ms": s_ms,
                "end_ms": e_ms,
                "duration_ms": max(0, e_ms - s_ms),
            }
        )
    return out


def _slide_group_boundaries(
    group_states: list[dict[str, Any]],
    max_slide_ms: int = 350,
    *,
    min_window_ms: int = 400,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
    min_tempo: float = 0.88,
    max_tempo: float = 1.18,
    step_ms: int = 10,
) -> list[int]:
    """Zero-LLM optimal internal boundary sliding within a sentence_id group.

    Invariants:
    - Outer group bounds `[group_start_ms, group_end_ms]` are strictly immutable.
    - Any boundary touching a `manual_override`/`locked` cue OR where `boundary_movable_after`
      is False stays fixed (`delta == 0`).
    - All slides are measured relative to original immutable coordinates (`orig_start_ms`, `orig_end_ms`)
      so repeated calls never drift cumulatively beyond `[-max_slide_ms, +max_slide_ms]`.
    """
    k = len(group_states)
    if k == 0:
        return []

    orig_starts: list[int] = []
    orig_ends: list[int] = []
    orig_bases: list[int] = []
    orig_allows: list[int] = []
    orig_slacks: list[int] = []
    best_ms_list: list[int] = []

    for st in group_states:
        s0 = int(st.setdefault("orig_start_ms", int(st["start_ms"])))
        e0 = int(st.setdefault("orig_end_ms", int(st["end_ms"])))
        b0 = int(st.setdefault("orig_base_window_ms", max(250, int(st.get("base_window_ms") or (e0 - s0)))))
        raw_allow = st.get("allowed_ms") if st.get("allowed_ms") is not None else st.get("allowed_window_ms")
        a0 = int(st.setdefault("orig_allowed_ms", max(b0, int(raw_allow or b0))))
        orig_starts.append(s0)
        orig_ends.append(e0)
        orig_bases.append(b0)
        orig_allows.append(a0)
        orig_slacks.append(max(0, a0 - b0))
        best_ms_list.append(max(1, int(st.get("best_ms") or b0)))

    def _apply_deltas(deltas: list[int]) -> list[int]:
        slid_out: list[int] = []
        for idx, st in enumerate(group_states):
            d_left = deltas[idx - 1] if idx > 0 else 0
            d_right = deltas[idx] if idx < k - 1 else 0
            new_s = orig_starts[idx] + d_left
            new_e = orig_ends[idx] + d_right
            new_base = max(1, new_e - new_s)
            if idx == k - 1:
                slack = orig_slacks[idx]
            else:
                # Internal gap (orig_starts[idx + 1] - orig_ends[idx]) is preserved because both shift by d_right
                slack = min(orig_slacks[idx], max(0, orig_starts[idx + 1] - orig_ends[idx]))
            new_allow = new_base + slack
            base_delta = new_base - orig_bases[idx]
            slid_ms = base_delta if base_delta != 0 else (new_s - orig_starts[idx])
            st["start_ms"] = new_s
            st["end_ms"] = new_e
            st["base_window_ms"] = new_base
            st["allowed_ms"] = new_allow
            st["allowed_window_ms"] = new_allow
            st["boundary_slid_ms"] = slid_ms
            slid_out.append(slid_ms)
        return slid_out

    if k == 1 or max_slide_ms <= 0:
        return _apply_deltas([0] * max(0, k - 1))

    movable_flags: list[bool] = []
    for b in range(k - 1):
        locked_l = bool(group_states[b].get("manual_override") or group_states[b].get("locked"))
        locked_r = bool(group_states[b + 1].get("manual_override") or group_states[b + 1].get("locked"))
        can_move = bool(group_states[b].get("boundary_movable_after", False)) and (not locked_l) and (not locked_r)
        movable_flags.append(can_move)

    if not any(movable_flags):
        return _apply_deltas([0] * (k - 1))

    # Avoid unnecessary boundary fidgeting if every cue is already cleanly in the natural sweet spot
    all_sweet = all(
        orig_bases[i] * 0.90 <= best_ms_list[i] <= orig_allows[i] * 1.00
        for i in range(k)
    )
    if all_sweet:
        return _apply_deltas([0] * (k - 1))

    step = max(5, int(step_ms))
    base_grid = sorted(set(range(-max_slide_ms, max_slide_ms + 1, step)) | {-max_slide_ms, 0, max_slide_ms})
    grids = [base_grid if movable_flags[b] else [0] for b in range(k - 1)]
    min_wins = [min(min_window_ms, orig_bases[i]) for i in range(k)]
    internal_slacks = [
        (orig_slacks[i] if i == k - 1 else min(orig_slacks[i], max(0, orig_starts[i + 1] - orig_ends[i])))
        for i in range(k)
    ]

    def _cue_cost(t_ms: int, b_w: int, a_w: int) -> float:
        t = float(max(1, t_ms))
        b = float(max(1, b_w))
        a = float(max(b_w, a_w))
        if t > a:
            r = min(t / a, max_tempo)
            d = t / r
        elif t < b * 0.88:
            target_slow = min(a, b * 0.93)
            r = max(min_tempo, min(0.99, t / max(1.0, target_slow)))
            d = t / r
        else:
            r = 1.0
            d = t
        fill = d / b
        cost = 0.0
        if t > a * max_tempo:
            cost += 10000.0 * (t / a - max_tempo) + 500.0
        elif t > a * comfort_tempo:
            cost += 400.0 * (t / a - comfort_tempo) + 20.0
        if fill < 0.82 and (b - d) > 500.0:
            cost += 4000.0 * (0.82 - fill) + 200.0
        elif t < b * min_fill_ratio and (b - t) >= 420.0:
            cost += 250.0 * (min_fill_ratio - t / b) + 10.0
        cost += 25.0 * (math.log(max(r, 0.5)) ** 2) + 15.0 * (math.log(t / (b * 0.96)) ** 2)
        return cost

    def _reg(d_val: int) -> float:
        return 0.02 * ((d_val / float(max_slide_ms)) ** 2)

    INF = float("inf")
    dp: list[list[float]] = []
    back: list[list[int]] = []

    # Boundary 0 (determines cue 0's end; cue 0's start is immutable)
    dp0: list[float] = []
    for d0 in grids[0]:
        new_base0 = (orig_ends[0] + d0) - orig_starts[0]
        if new_base0 < min_wins[0]:
            dp0.append(INF)
        else:
            dp0.append(_cue_cost(best_ms_list[0], new_base0, new_base0 + internal_slacks[0]) + _reg(d0))
    dp.append(dp0)
    back.append([-1] * len(grids[0]))

    # Intermediate boundaries b = 1 .. k - 2 (each transition evaluates cue b)
    for b in range(1, k - 1):
        prev_grid = grids[b - 1]
        cur_grid = grids[b]
        prev_dp = dp[b - 1]
        cur_dp = [INF] * len(cur_grid)
        cur_bk = [-1] * len(cur_grid)
        for j, d_cur in enumerate(cur_grid):
            reg_c = _reg(d_cur)
            best_val = INF
            best_p = -1
            end_b = orig_ends[b] + d_cur
            for p_idx, d_prev in enumerate(prev_grid):
                pv = prev_dp[p_idx]
                if pv == INF:
                    continue
                new_base_b = end_b - (orig_starts[b] + d_prev)
                if new_base_b < min_wins[b]:
                    continue
                val = pv + _cue_cost(best_ms_list[b], new_base_b, new_base_b + internal_slacks[b]) + reg_c
                if val < best_val:
                    best_val = val
                    best_p = p_idx
            cur_dp[j] = best_val
            cur_bk[j] = best_p
        dp.append(cur_dp)
        back.append(cur_bk)

    # Final cue k - 1 (its end is immutable; start shifted by d_{k-2})
    last_grid = grids[k - 2]
    last_dp = dp[k - 2]
    best_total = INF
    best_last_idx = -1
    for j, d_last in enumerate(last_grid):
        pv = last_dp[j]
        if pv == INF:
            continue
        new_base_last = orig_ends[k - 1] - (orig_starts[k - 1] + d_last)
        if new_base_last < min_wins[k - 1]:
            continue
        tot = pv + _cue_cost(best_ms_list[k - 1], new_base_last, new_base_last + internal_slacks[k - 1])
        if tot < best_total:
            best_total = tot
            best_last_idx = j

    if best_last_idx < 0:
        return _apply_deltas([0] * (k - 1))

    chosen_deltas = [0] * (k - 1)
    cur_idx = best_last_idx
    for b in range(k - 2, -1, -1):
        chosen_deltas[b] = grids[b][cur_idx]
        cur_idx = back[b][cur_idx]

    return _apply_deltas(chosen_deltas)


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
    max_slide_ms: int = 350,
    voice_sps: float = 4.55,
    timing_rewriter: TimingRewriter | None = None,
    tts_adapter: TTSAdapter | None = None,
    speaker_voices: dict[str, str] | None = None,
    tts_adapter_factory: Callable[[str], TTSAdapter] | None = None,
    editable_overrides: dict[int, dict[str, Any]] | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Group-aware bidirectional A/V sync: Concurrent TTS -> Zero-LLM Boundary Sliding -> Whole-Group Tier-2 (or Homura fallback) -> Parallel Rubberband -> Honest `needs_review` canvas."""
    cache_dir = ensure_dir(chunk_dir / "tts_cache")
    synced_dir = ensure_dir(chunk_dir / "tts_synced")
    eff_glossary_data: dict[str, Any] = glossary_data if glossary_data is not None else glossary

    resolved_voice = resolve_voice(voice)
    adapter = tts_adapter or get_tts_adapter(provider=tts_provider, voice=resolved_voice, rate=tts_rate)
    voice_adapters = {None: adapter}

    def cue_route(cue):
        speaker = cue.get("speaker_id")
        return resolve_voice(speaker_voices[speaker]) if speaker and speaker_voices and speaker in speaker_voices else None

    def cue_voice(cue):
        return cue_route(cue) or resolved_voice

    def cue_adapter(cue):
        selected_voice = cue_route(cue)
        if selected_voice not in voice_adapters:
            voice_adapters[selected_voice] = (
                tts_adapter_factory(selected_voice) if tts_adapter_factory else
                get_tts_adapter(provider=tts_provider, voice=selected_voice, rate=tts_rate))
        return voice_adapters[selected_voice]

    def synthesize_for_cues(pairs):
        batches: dict[str | None, list[str]] = {}
        for cue, text in pairs:
            selected_voice = cue_route(cue)
            cue_adapter(cue)
            batches.setdefault(selected_voice, []).append(text)
        return {(selected_voice, text): result for selected_voice, texts in batches.items()
                for text, result in voice_adapters[selected_voice].synthesize_batch(
                    texts, cache_dir, max_concurrency=tts_concurrency).items()}
    rewrite_groups = timing_rewriter.rewrite_groups if timing_rewriter else batch_rewrite_groups_tier2
    rewrite_single = timing_rewriter.rewrite_single if timing_rewriter else rewrite_cue_for_timing

    # Phase 1: Resolve overrides & synthesize initial TTS for ALL cues concurrently via synthesize_batch
    prepared: list[dict[str, Any]] = []
    for cue in translated_cues:
        cid = int(cue["id"])
        start_ms = int(cue["start_ms"])
        end_ms = int(cue["end_ms"])
        base_window_ms = max(250, int(cue.get("base_window_ms") or (end_ms - start_ms)))
        allowed_ms = max(base_window_ms, int(cue.get("allowed_window_ms") or base_window_ms))

        raw_sid = cue.get("sentence_id")
        try:
            sentence_id = int(raw_sid) if raw_sid is not None else cid
        except (ValueError, TypeError):
            sentence_id = cid

        text_en = str(cue.get("text_en") or "")
        en_clean = str(cue.get("en_clean") or text_en)
        zh_draft = str(cue.get("zh_draft") or cue.get("zh_initial") or "")
        zh_initial = str(cue.get("zh_initial") or zh_draft)

        override: dict[str, Any] | None = None
        if editable_overrides:
            ov = editable_overrides.get(cid)
            if ov is None:
                ov = editable_overrides.get(str(cid))  # type: ignore[arg-type]
            if isinstance(ov, dict):
                override = ov

        manual_override = False
        seed_zh = zh_initial
        if override is not None:
            ov_en = str(override.get("en_clean") or "").strip()
            if ov_en:
                en_clean = ov_en
            ov_zh = str(override.get("zh") or "").strip()
            ov_locked = bool(override.get("human_locked") or override.get("locked", False))
            if ov_zh and (ov_locked or ov_zh != zh_initial):
                manual_override = True
                seed_zh = ov_zh
        elif bool(cue.get("human_locked") or cue.get("locked") or cue.get("manual_override")):
            manual_override = True

        prepared.append(
            {
                "cue": cue,
                "cid": cid,
                "sentence_id": sentence_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "base_window_ms": base_window_ms,
                "allowed_ms": allowed_ms,
                "boundary_movable_after": bool(cue.get("boundary_movable_after", False)),
                "text_en": text_en,
                "en_clean": en_clean,
                "zh_draft": zh_draft,
                "zh_initial": zh_initial,
                "manual_override": manual_override,
                "seed_zh": seed_zh,
            }
        )

    init_tts_map = synthesize_for_cues([(p["cue"], p["seed_zh"]) for p in prepared])

    states: list[dict[str, Any]] = []
    for p in prepared:
        init_res = init_tts_map[(cue_route(p["cue"]), p["seed_zh"])]
        states.append(
            {
                "cue": p["cue"],
                "cid": p["cid"],
                "sentence_id": p["sentence_id"],
                "group_index": 0,
                "group_size": 1,
                "group_start_ms": p["start_ms"],
                "group_end_ms": p["end_ms"],
                "boundary_movable_after": p["boundary_movable_after"],
                "orig_start_ms": p["start_ms"],
                "orig_end_ms": p["end_ms"],
                "orig_base_window_ms": p["base_window_ms"],
                "orig_allowed_ms": p["allowed_ms"],
                "start_ms": p["start_ms"],
                "end_ms": p["end_ms"],
                "base_window_ms": p["base_window_ms"],
                "allowed_ms": p["allowed_ms"],
                "allowed_window_ms": p["allowed_ms"],
                "boundary_slid_ms": 0,
                "text_en": p["text_en"],
                "en_clean": p["en_clean"],
                "zh_draft": p["zh_draft"],
                "zh_initial": p["zh_initial"],
                "manual_override": p["manual_override"],
                "locked": p["manual_override"],
                "init_ms": init_res.duration_ms,
                "best_zh": p["seed_zh"],
                "best_res": init_res,
                "best_ms": init_res.duration_ms,
                "rewrite_history": [],
                "used_homura": False,
                "homura_direction": None,
                "rewrite_provider": None,
            }
        )

    # Group contiguous cues by sentence_id preserving exact chunk order
    groups: list[list[dict[str, Any]]] = []
    group_idx_by_cid: dict[int, tuple[int, int]] = {}
    for st in states:
        if groups and groups[-1][0]["sentence_id"] == st["sentence_id"]:
            groups[-1].append(st)
        else:
            groups.append([st])

    for g_idx, g_states in enumerate(groups):
        g_size = len(g_states)
        g_start = int(g_states[0]["cue"].get("group_start_ms") or g_states[0]["orig_start_ms"])
        g_end = int(g_states[-1]["cue"].get("group_end_ms") or g_states[-1]["orig_end_ms"])
        for pos, st in enumerate(g_states):
            st["group_index"] = pos
            st["group_size"] = g_size
            st["group_start_ms"] = g_start
            st["group_end_ms"] = g_end
            if pos == g_size - 1:
                st["boundary_movable_after"] = False
            group_idx_by_cid[st["cid"]] = (g_idx, pos)

    def _min_shorten_syllables(allow_w: int) -> int:
        """Dynamic minimum syllable target for shortening so ultra-short slots (<1.5s) aren't forced to overflow."""
        if allow_w < 1100:
            return 2
        if allow_w < 1500:
            return 3
        return 5

    def _sync_fit_rank(ms: int, base_w: int, allow_w: int) -> tuple[int, float]:
        """Unified post-rubberband sync fitness ranking (higher is strictly better)."""
        min_g = base_w * min_fill_ratio
        max_g = allow_w * comfort_tempo
        # Tier 5 (Gold): fits naturally or within comfort_tempo (<=1.08x), zero underflow/overflow
        if min_g <= ms <= max_g:
            return (5, -abs(ms - base_w * 0.95))
        # Tier 4 (Good slowdown): gentle 0.88x~0.96x rubberband lands cleanly >= 88% fill
        if base_w * 0.78 <= ms < min_g:
            return (4, float(ms))
        # Tier 3 (Good speedup): clean 1.08x~1.18x rubberband lands cleanly at 100% fill, zero overflow
        if max_g < ms <= allow_w * max_tempo:
            return (3, -float(ms))
        # Tier 2 (Mild underflow): close to 82% after 0.88x slowdown
        if base_w * 0.72 <= ms < base_w * 0.78:
            return (2, float(ms))
        # Tier 1 (Severe underflow): noticeable mouth-moving silence even after 0.88x slowdown
        if ms < base_w * 0.72:
            return (1, float(ms))
        # Tier 0 (Overflow): exceeds max_tempo
        return (0, -float(ms))

    def _group_min_syls(g_states: list[dict[str, Any]]) -> list[int]:
        out: list[int] = []
        for s in g_states:
            init_s = count_spoken_syllables(s["zh_initial"])
            floor_s = 2 if s["orig_allowed_ms"] < 1100 else 3
            out.append(max(2, min(init_s, floor_s)))
        return out

    def _check_group(g_states: list[dict[str, Any]], zhs: list[str] | None = None, *, use_ref: bool = False) -> tuple[bool, list[str]]:
        en_list = [s["en_clean"] for s in g_states]
        zh_list = zhs if zhs is not None else [s["best_zh"] for s in g_states]
        ref_list = [s["zh_initial"] for s in g_states] if use_ref else None
        ok, issues = check_group_coherence(
            en_list,
            zh_list,
            min_syl_per_cue=_group_min_syls(g_states),
            ref_zh_list=ref_list,
            glossary_data=eff_glossary_data,
        )
        g_idx, _ = group_idx_by_cid[g_states[0]["cid"]]
        adjacent_en = list(en_list)
        adjacent_zh = list(zh_list)
        if g_idx > 0:
            neighbor = groups[g_idx - 1][-1]
            adjacent_en.insert(0, neighbor["text_en"] or neighbor["en_clean"])
            adjacent_zh.insert(0, neighbor["best_zh"])
        if g_idx + 1 < len(groups):
            neighbor = groups[g_idx + 1][0]
            adjacent_en.append(neighbor["text_en"] or neighbor["en_clean"])
            adjacent_zh.append(neighbor["best_zh"])
        _, adjacent_issues = check_adjacent_cue_coherence(adjacent_en, adjacent_zh)
        issues = list(dict.fromkeys([*issues, *adjacent_issues]))
        ok = not issues
        # Guard against introducing a dangling trailing comma on the final cue of a group
        if zh_list and g_states:
            last_cand = zh_list[-1].strip()
            last_init = g_states[-1]["zh_initial"].strip()
            if last_cand.endswith(("，", "、", ",", "：", ":")) and not last_init.endswith(("，", "、", ",")):
                ok = False
                issues = list(issues) + ["dangling_group_tail_comma"]
        return ok, issues

    def _group_fit_score(g_states: list[dict[str, Any]]) -> tuple[int, int, int, int, float]:
        """Lexicographic group fitness: coherence > fewest infeasible > worst cue tier > sum tiers > proximity."""
        coh_ok, _ = _check_group(g_states, use_ref=False)
        ranks = [_sync_fit_rank(s["best_ms"], s["base_window_ms"], s["allowed_ms"]) for s in g_states]
        infeasible = sum(1 for r in ranks if r[0] <= 1)
        min_tier = min(r[0] for r in ranks) if ranks else 5
        sum_tier = sum(r[0] for r in ranks)
        tie = sum(r[1] for r in ranks)
        return (1 if coh_ok else 0, -infeasible, min_tier, sum_tier, tie)

    def _compute_cue_target_syl(st: dict[str, Any], direction: str, batch_round: int) -> int | None:
        b_ms = st["best_ms"]
        base_w = st["base_window_ms"]
        allow_w = st["allowed_ms"]
        syl_now = count_spoken_syllables(st["best_zh"])
        raw_rate = syl_now / max(0.3, b_ms / 1000.0)
        init_syl = count_spoken_syllables(st["zh_initial"])

        if direction == "shorten":
            target_ms = allow_w * (0.95 if batch_round == 0 else 0.90)
            min_floor = _min_shorten_syllables(allow_w)
            rate_sps = max(4.1 * voice_sps / 4.55, min(5.4 * voice_sps / 4.55, raw_rate))
            raw_target = rate_sps * (target_ms / 1000.0)
            calc_syl = int(math.floor(raw_target)) if allow_w < 750 else int(round(raw_target))
            target_syl = max(min_floor, calc_syl)
            if target_syl >= syl_now:
                if syl_now > min_floor:
                    step = 1 if syl_now <= 4 else 2
                    target_syl = max(min_floor, syl_now - step)
                else:
                    target_syl = syl_now
            return target_syl
        if direction == "expand":
            rate_cap = (5.6 if batch_round == 0 else 6.6) * voice_sps / 4.55
            target_ms = base_w * (0.90 if batch_round == 0 else 0.95)
            rate_sps = max(3.5, min(rate_cap, raw_rate))
            target_syl = max(syl_now + 2, int(round(rate_sps * (target_ms / 1000.0))))
            if st["init_ms"] > allow_w * comfort_tempo:
                cap_syl = max(syl_now + 2, init_syl - 1)
                target_syl = min(cap_syl, target_syl)
            else:
                win_upper = max(init_syl + 2, int(round(6.6 * (base_w * 0.98 / 1000.0))) + 2)
                ratio_cap = max(init_syl + 3, int(math.ceil(init_syl * 2.6)))
                max_exp = min(win_upper, max(int(math.floor(init_syl * 1.65)), ratio_cap))
                target_syl = min(max_exp, target_syl)
            return target_syl if target_syl > syl_now else None
        # "ok" or "coherence": keep natural target syllable count matching window
        if base_w * min_fill_ratio <= b_ms <= allow_w * comfort_tempo:
            return syl_now
        rate_sps = max(3.8, min(5.2, raw_rate))
        return max(_min_shorten_syllables(allow_w), int(round(rate_sps * (base_w * 0.94 / 1000.0))))

    # Phase 1.5: Zero-LLM internal boundary sliding across every sentence_id group
    for g_states in groups:
        _slide_group_boundaries(
            g_states,
            max_slide_ms=max_slide_ms,
            min_fill_ratio=min_fill_ratio,
            comfort_tempo=comfort_tempo,
            min_tempo=min_tempo,
            max_tempo=max_tempo,
        )

    # Rubberband-safe natural deadband thresholds to prevent unnecessary LLM+TTS churn
    soft_shorten_tempo = min(max_tempo, comfort_tempo + 0.04)
    round2_shorten_tempo = min(max_tempo, comfort_tempo + 0.07)
    expand_slowdown_floor = min(min_fill_ratio, max(0.78, min_fill_ratio * min_tempo + 0.04))

    def _cue_needs_shorten(b_ms: int, allow_w: int, syl_now: int, coh_ok: bool, batch_round: int) -> bool:
        if b_ms <= allow_w * comfort_tempo:
            return False
        min_floor = _min_shorten_syllables(allow_w)
        if syl_now <= min_floor and (b_ms <= allow_w * max_tempo or batch_round > 0) and coh_ok:
            return False
        if coh_ok and b_ms <= allow_w * soft_shorten_tempo and (b_ms - allow_w * comfort_tempo) <= 160:
            return False
        return True

    def _cue_needs_expand(st: dict[str, Any], b_ms: int, base_w: int, coh_ok: bool, batch_round: int) -> bool:
        if b_ms >= base_w * min_fill_ratio or (base_w - b_ms) < 460:
            return False
        if coh_ok and b_ms >= base_w * expand_slowdown_floor:
            return False
        return _compute_cue_target_syl(st, "expand", batch_round) is not None

    # Phase 2A: Whole-Group Joint Tier-2 Escalation (up to 2 rounds; Round 2 gated to high-risk defects)
    if tier2_config is not None and max_rewrites > 0:
        for batch_round in range(min(2, max_rewrites)):
            flagged_groups: list[dict[str, Any]] = []
            flagged_group_refs: list[tuple[dict[str, Any], list[dict[str, Any]], bool]] = []

            for g_idx, g_states in enumerate(groups):
                if all(st["manual_override"] for st in g_states):
                    continue
                coh_ok, coh_issues = _check_group(g_states, use_ref=False)
                if batch_round > 0 and coh_ok:
                    has_round2_defect = False
                    for st in g_states:
                        if st["manual_override"]:
                            continue
                        b_ms = st["best_ms"]
                        base_w = st["base_window_ms"]
                        allow_w = st["allowed_ms"]
                        fit_tier = _sync_fit_rank(b_ms, base_w, allow_w)[0]
                        if (
                            b_ms > allow_w * max_tempo
                            or (b_ms > allow_w * round2_shorten_tempo and (b_ms - allow_w * comfort_tempo) > 220)
                            or fit_tier <= 2
                        ):
                            has_round2_defect = True
                            break
                    if not has_round2_defect:
                        continue

                cue_payloads: list[dict[str, Any]] = []
                group_needs_action = not coh_ok

                for st in g_states:
                    b_ms = st["best_ms"]
                    base_w = st["base_window_ms"]
                    allow_w = st["allowed_ms"]
                    syl_now = count_spoken_syllables(st["best_zh"])
                    direction = "ok"
                    if not st["manual_override"]:
                        if _cue_needs_shorten(b_ms, allow_w, syl_now, coh_ok, batch_round):
                            direction = "shorten"
                            group_needs_action = True
                        elif _cue_needs_expand(st, b_ms, base_w, coh_ok, batch_round):
                            direction = "expand"
                            group_needs_action = True
                        elif not coh_ok:
                            direction = "coherence"

                    t_syl = _compute_cue_target_syl(st, direction, batch_round)
                    if t_syl is None:
                        t_syl = syl_now
                    cue_payloads.append(
                        {
                            "id": st["cid"],
                            "en_clean": st["en_clean"],
                            "zh_current": st["best_zh"],
                            "locked": bool(st["manual_override"]),
                            "direction": direction,
                            "measured_ms": b_ms,
                            "base_ms": base_w,
                            "allowed_ms": allow_w,
                            "target_syl": t_syl,
                        }
                    )

                if not group_needs_action:
                    continue

                prev_group_zh = " ".join(s["best_zh"] for s in groups[g_idx - 1]) if g_idx > 0 else ""
                next_group_zh = " ".join(s["best_zh"] for s in groups[g_idx + 1]) if g_idx + 1 < len(groups) else ""
                g_req = {
                    "sentence_id": g_states[0]["sentence_id"],
                    "prev_group_zh": prev_group_zh,
                    "next_group_zh": next_group_zh,
                    "prev_group_en": (groups[g_idx - 1][-1]["text_en"] if g_idx > 0 else ""),
                    "next_group_en": (groups[g_idx + 1][0]["text_en"] if g_idx + 1 < len(groups) else ""),
                    "coherence_issues": coh_issues,
                    "cues": cue_payloads,
                }
                flagged_groups.append(g_req)
                flagged_group_refs.append((g_req, g_states, coh_ok))

            if not flagged_groups:
                break

            has_custom_low_risk_fallback = (
                fallback_config is not None
                and (fallback_config.model != HOMURA_MODEL or fallback_config.base_url != INDEX_API_URL)
            )
            low_risk_kwargs: dict[str, Any] = (
                {"low_risk_config": fallback_config} if has_custom_low_risk_fallback else {}
            )
            try:
                rewrites = rewrite_groups(
                    flagged_groups,
                    glossary=glossary,
                    glossary_data=eff_glossary_data,
                    tier2_config=tier2_config,
                    tracker=tracker,
                    **low_risk_kwargs,
                )
            except (ConfigError, LLMRequestRejectedError):
                raise
            except Exception as exc:
                for g_req, g_states, _ in flagged_group_refs:
                    for c_req, st in zip(g_req["cues"], g_states):
                        if c_req["direction"] != "ok" and not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": "",
                                    "accepted": False,
                                    "reason": f"tier2_error:{str(exc)[:180]}",
                                }
                            )
                break

            valid_group_cands: list[tuple[dict[str, Any], list[dict[str, Any]], list[str]]] = []
            texts_to_synth: list[tuple[dict, str]] = []

            for g_req, g_states, orig_coh_ok in flagged_group_refs:
                locked_violated = False
                cand_zhs: list[str] = []
                for st in g_states:
                    cid = st["cid"]
                    ret_zh = rewrites.get(cid)
                    if st["manual_override"]:
                        if ret_zh is not None and ret_zh != st["best_zh"]:
                            locked_violated = True
                            break
                        cand_zhs.append(st["best_zh"])
                    else:
                        cand_zhs.append(ret_zh if ret_zh else st["best_zh"])

                if locked_violated:
                    for c_req, st in zip(g_req["cues"], g_states):
                        if not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": rewrites.get(st["cid"], ""),
                                    "accepted": False,
                                    "reason": "locked_cue_altered",
                                }
                            )
                    continue

                if not any(st["cid"] in rewrites for st in g_states if not st["manual_override"]):
                    for c_req, st in zip(g_req["cues"], g_states):
                        if not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": "",
                                    "accepted": False,
                                    "reason": "tier2_no_rewrite_returned",
                                }
                            )
                    continue

                if all(cz == st["best_zh"] for cz, st in zip(cand_zhs, g_states)):
                    continue

                # Pre-TTS syllable feasibility gate: reject candidates moving in the wrong syllable direction
                if orig_coh_ok:
                    changed_dirs = {
                        str(c_req["direction"])
                        for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs)
                        if not st["manual_override"] and (cz != st["best_zh"] or c_req["direction"] != "ok")
                    } - {"ok"}
                    if changed_dirs in ({"shorten"}, {"expand"}):
                        sole_dir = next(iter(changed_dirs))
                        cur_total_syl = sum(
                            count_spoken_syllables(st["best_zh"])
                            for st in g_states
                            if not st["manual_override"]
                        )
                        cand_total_syl = sum(
                            count_spoken_syllables(cz)
                            for cz, st in zip(cand_zhs, g_states)
                            if not st["manual_override"]
                        )
                        wrong_dir = (
                            (sole_dir == "shorten" and cand_total_syl > cur_total_syl)
                            or (sole_dir == "expand" and cand_total_syl < cur_total_syl)
                        )
                        if wrong_dir:
                            for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs):
                                if not st["manual_override"] and (cz != st["best_zh"] or c_req["direction"] != "ok"):
                                    st["rewrite_history"].append(
                                        {
                                            "round": batch_round + 1,
                                            "provider": f"tier2:{tier2_config.model}",
                                            "direction": c_req["direction"],
                                            "target_syllables": c_req["target_syl"],
                                            "candidate_zh": cz,
                                            "accepted": False,
                                            "reason": "candidate_syllable_regression",
                                        }
                                    )
                            continue

                coh_ok, coh_issues = _check_group(g_states, cand_zhs, use_ref=True)
                if not coh_ok:
                    for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs):
                        if cz != st["best_zh"] or c_req["direction"] != "ok":
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": cz,
                                    "accepted": False,
                                    "reason": ",".join(coh_issues),
                                }
                            )
                    continue

                valid_group_cands.append((g_req, g_states, cand_zhs))
                for cz, st in zip(cand_zhs, g_states):
                    if cz != st["best_zh"]:
                        texts_to_synth.append((st["cue"], cz))

            cand_tts_map = (
                synthesize_for_cues(texts_to_synth)
                if texts_to_synth
                else {}
            )

            for g_req, g_states, cand_zhs in valid_group_cands:
                cur_score = _group_fit_score(g_states)
                cand_states: list[dict[str, Any]] = []
                for st, cz in zip(g_states, cand_zhs):
                    cloned = dict(st)
                    if cz != st["best_zh"]:
                        c_res = cand_tts_map[(cue_route(st["cue"]), cz)]
                        cloned["best_zh"] = cz
                        cloned["best_res"] = c_res
                        cloned["best_ms"] = c_res.duration_ms
                    cand_states.append(cloned)

                _slide_group_boundaries(
                    cand_states,
                    max_slide_ms=max_slide_ms,
                    min_fill_ratio=min_fill_ratio,
                    comfort_tempo=comfort_tempo,
                    min_tempo=min_tempo,
                    max_tempo=max_tempo,
                )
                cand_score = _group_fit_score(cand_states)
                accepted_group = cand_score > cur_score

                for c_req, st, cl in zip(g_req["cues"], g_states, cand_states):
                    changed = cl["best_zh"] != st["best_zh"]
                    if changed or c_req["direction"] != "ok":
                        st["rewrite_history"].append(
                            {
                                "round": batch_round + 1,
                                "provider": f"tier2:{tier2_config.model}",
                                "direction": c_req["direction"],
                                "target_syllables": c_req["target_syl"],
                                "candidate_zh": cl["best_zh"],
                                "measured_ms": cl["best_ms"],
                                "ratio": round(cl["best_ms"] / max(1, cl["allowed_ms"]), 3),
                                "fill_ratio": round(cl["best_ms"] / max(1, cl["base_window_ms"]), 3),
                                "accepted": accepted_group,
                                **({} if accepted_group else {"reason": "no_group_improvement"}),
                            }
                        )

                if accepted_group:
                    for c_req, st, cl in zip(g_req["cues"], g_states, cand_states):
                        changed = cl["best_zh"] != st["best_zh"]
                        st["start_ms"] = cl["start_ms"]
                        st["end_ms"] = cl["end_ms"]
                        st["base_window_ms"] = cl["base_window_ms"]
                        st["allowed_ms"] = cl["allowed_ms"]
                        st["allowed_window_ms"] = cl["allowed_window_ms"]
                        st["boundary_slid_ms"] = cl["boundary_slid_ms"]
                        if changed:
                            st["best_zh"] = cl["best_zh"]
                            st["best_res"] = cl["best_res"]
                            st["best_ms"] = cl["best_ms"]
                            st["used_homura"] = True
                            st["homura_direction"] = c_req["direction"]
                            st["rewrite_provider"] = f"tier2:{tier2_config.model}"

    fallback_provider = "homura-9b"
    if fallback_config is not None and (fallback_config.model != HOMURA_MODEL or fallback_config.base_url != INDEX_API_URL):
        fallback_provider = f"fallback:{fallback_config.model}"

    # Phase 2B: Free Index-Homura-9B fallback (only when Tier-2 wasn't configured, or for any stubborn cue still > max_tempo)
    for flat_idx, st in enumerate(states):
        if st["manual_override"] or max_rewrites <= 0:
            continue
        g_idx, pos_in_group = group_idx_by_cid[st["cid"]]
        g_states = groups[g_idx]
        base_w = st["base_window_ms"]
        allow_w = st["allowed_ms"]
        coh_ok_fb, _ = _check_group(g_states, use_ref=False)
        syl_now_fb = count_spoken_syllables(st["best_zh"])
        is_underflow_fallback = _cue_needs_expand(
            st, st["best_ms"], base_w, coh_ok_fb, 1
        )
        is_shorten_fallback_no_t2 = _cue_needs_shorten(
            st["best_ms"], allow_w, syl_now_fb, coh_ok_fb, 0
        )
        need_fallback = (
            (tier2_config is None and (is_shorten_fallback_no_t2 or is_underflow_fallback))
            or (tier2_config is not None and (st["best_ms"] > allow_w * max_tempo or is_underflow_fallback))
        )
        if not need_fallback:
            continue

        prev_zh = states[flat_idx - 1]["best_zh"] if flat_idx > 0 else ""
        next_zh = states[flat_idx + 1]["best_zh"] if flat_idx + 1 < len(states) else ""

        def _try_commit_homura(cand_zh: str, direction: str, target_syl: int) -> tuple[bool, int]:
            if len(g_states) == 1:
                ok_sem, sem_issues = check_semantic_integrity(
                    st["en_clean"],
                    st["zh_initial"],
                    cand_zh,
                    target_syllables=target_syl,
                    direction=direction,
                    glossary_data=eff_glossary_data,
                )
                if not ok_sem:
                    st["rewrite_history"].append(
                        {"round": len(st["rewrite_history"]) + 1, "provider": fallback_provider, "direction": direction, "target_syllables": target_syl, "candidate_zh": cand_zh, "accepted": False, "reason": ",".join(sem_issues)}
                    )
                    return False, st["best_ms"]
            cand_group_zhs = [cand_zh if i == pos_in_group else s["best_zh"] for i, s in enumerate(g_states)]
            ok_coh, coh_issues = _check_group(g_states, cand_group_zhs, use_ref=True)
            if not ok_coh:
                st["rewrite_history"].append(
                    {"round": len(st["rewrite_history"]) + 1, "provider": fallback_provider, "direction": direction, "target_syllables": target_syl, "candidate_zh": cand_zh, "accepted": False, "reason": ",".join(coh_issues)}
                )
                return False, st["best_ms"]

            cand_res = cue_adapter(st["cue"]).synthesize(cand_zh, cache_dir)
            cand_ms = cand_res.duration_ms
            cur_score = _group_fit_score(g_states)
            cand_states = [dict(s) for s in g_states]
            cand_states[pos_in_group]["best_zh"] = cand_zh
            cand_states[pos_in_group]["best_res"] = cand_res
            cand_states[pos_in_group]["best_ms"] = cand_ms
            _slide_group_boundaries(
                cand_states,
                max_slide_ms=max_slide_ms,
                min_fill_ratio=min_fill_ratio,
                comfort_tempo=comfort_tempo,
                min_tempo=min_tempo,
                max_tempo=max_tempo,
            )
            improved = _group_fit_score(cand_states) > cur_score
            st["rewrite_history"].append(
                {
                    "round": len(st["rewrite_history"]) + 1,
                    "provider": fallback_provider,
                    "direction": direction,
                    "target_syllables": target_syl,
                    "candidate_zh": cand_zh,
                    "measured_ms": cand_ms,
                    "ratio": round(cand_ms / max(1, cand_states[pos_in_group]["allowed_ms"]), 3),
                    "fill_ratio": round(cand_ms / max(1, cand_states[pos_in_group]["base_window_ms"]), 3),
                    "accepted": improved,
                }
            )
            if improved:
                for orig_s, cl_s in zip(g_states, cand_states):
                    orig_s["start_ms"] = cl_s["start_ms"]
                    orig_s["end_ms"] = cl_s["end_ms"]
                    orig_s["base_window_ms"] = cl_s["base_window_ms"]
                    orig_s["allowed_ms"] = cl_s["allowed_ms"]
                    orig_s["allowed_window_ms"] = cl_s["allowed_window_ms"]
                    orig_s["boundary_slid_ms"] = cl_s["boundary_slid_ms"]
                st["best_zh"] = cand_zh
                st["best_res"] = cand_res
                st["best_ms"] = cand_ms
                st["used_homura"] = True
                st["homura_direction"] = direction
                st["rewrite_provider"] = fallback_provider
            return improved, cand_ms

        if st["best_ms"] > allow_w * comfort_tempo:
            cur_zh = st["best_zh"]
            cur_ms = st["best_ms"]
            min_good_ms = base_w * min_fill_ratio
            max_good_ms = allow_w * comfort_tempo
            rounds = 1 if tier2_config is not None else max_rewrites
            factors = [0.94, 0.86]
            for r_idx in range(rounds):
                syl_now = count_spoken_syllables(cur_zh)
                min_floor = _min_shorten_syllables(allow_w)
                if syl_now <= min_floor and (cur_ms <= allow_w * max_tempo or r_idx > 0):
                    break
                rate_sps = max(2.5, syl_now / max(0.3, cur_ms / 1000.0))
                target_ms = allow_w * (factors[min(r_idx, len(factors) - 1)] if cur_ms >= min_good_ms else 0.94)
                raw_target = rate_sps * (target_ms / 1000.0)
                calc_syl = int(math.floor(raw_target)) if allow_w < 750 else int(round(raw_target))
                target_syl = max(min_floor, calc_syl)
                if cur_ms > max_good_ms and target_syl >= syl_now:
                    if syl_now > min_floor:
                        step = 1 if syl_now <= 4 else 2
                        target_syl = max(min_floor, syl_now - step)
                    else:
                        target_syl = syl_now

                cand_zh = rewrite_single(
                    text_en=st["en_clean"],
                    zh_initial=st["zh_initial"],
                    target_syllables=target_syl,
                    glossary=glossary,
                    glossary_data=eff_glossary_data,
                    direction="shorten",
                    fallback_config=fallback_config,
                    prev_zh=prev_zh,
                    next_zh=next_zh,
                    tracker=tracker,
                )
                _, cand_ms = _try_commit_homura(cand_zh, "shorten", target_syl)
                cur_zh, cur_ms = cand_zh, cand_ms
                base_w = st["base_window_ms"]
                allow_w = st["allowed_ms"]
                if base_w * min_fill_ratio <= st["best_ms"] <= allow_w * comfort_tempo:
                    break
        elif st["best_ms"] < base_w * min_fill_ratio and (base_w - st["best_ms"]) >= 450:
            init_syl = count_spoken_syllables(st["zh_initial"])
            win_upper = max(init_syl + 2, int(round(6.6 * (base_w * 0.98 / 1000.0))) + 2)
            ratio_cap = max(init_syl + 3, int(math.ceil(init_syl * 2.6)))
            max_exp = min(win_upper, max(int(math.floor(init_syl * 1.65)), ratio_cap))
            cur_zh = st["best_zh"]
            cur_ms = st["best_ms"]
            for r_idx in range(min(2, max_rewrites)):
                syl_now = count_spoken_syllables(cur_zh)
                raw_rate = syl_now / max(0.3, cur_ms / 1000.0)
                rate_sps = max(3.5, min(6.2 if r_idx == 0 else 6.8, raw_rate))
                target_ms = base_w * (0.93 if r_idx == 0 else 0.96)
                target_syl = max(syl_now + 2, min(max_exp, int(round(rate_sps * (target_ms / 1000.0)))))
                if target_syl <= syl_now:
                    break
                cand_zh = rewrite_single(
                    text_en=st["en_clean"],
                    zh_initial=st["zh_initial"],
                    target_syllables=target_syl,
                    glossary=glossary,
                    glossary_data=eff_glossary_data,
                    direction="expand",
                    fallback_config=fallback_config,
                    prev_zh=prev_zh,
                    next_zh=next_zh,
                    tracker=tracker,
                )
                _, cand_ms = _try_commit_homura(cand_zh, "expand", target_syl)
                cur_zh, cur_ms = cand_zh, cand_ms
                base_w = st["base_window_ms"]
                allow_w = st["allowed_ms"]
                if base_w * min_fill_ratio <= st["best_ms"] <= allow_w * 1.04:
                    break

    # Final group coherence & tiered terminology audit (used for honest needs_review + soft warnings)
    final_group_coherence: dict[int, tuple[bool, list[str]]] = {}
    final_group_soft_warnings: dict[int, list[dict[str, Any]]] = {}
    for g_idx, g_states in enumerate(groups):
        final_group_coherence[g_idx] = _check_group(g_states, use_ref=False)
        t_audit = audit_group_terminology(
            [s["en_clean"] for s in g_states],
            [s["best_zh"] for s in g_states],
            eff_glossary_data,
        )
        final_group_soft_warnings[g_idx] = list(t_audit.get("soft_warning_details") or [])

    # Phase 3: Parallel pitch-preserving FFmpeg rubberband (0.88x ~ 1.18x) & finalize cue metadata in exact order
    phase3_plans: list[dict[str, Any]] = []
    rb_jobs: list[tuple[int, Path, Path, float]] = []

    for idx, st in enumerate(states):
        cid = st["cid"]
        base_window_ms = st["base_window_ms"]
        allowed_ms = st["allowed_ms"]
        best_res = st["best_res"]
        best_ms = st["best_ms"]

        applied_tempo = 1.0
        needs_rb = False
        final_wav = synced_dir / f"cue_{cid:04d}.wav"

        if best_ms > allowed_ms:
            rb_pad_ms = min(10, max(4, int(round(allowed_ms * 0.002))))
            target_fit_ms = max(1, allowed_ms - rb_pad_ms)
            needed = max(1.002, best_ms / target_fit_ms)
            cand_tempo = min(needed, max_tempo)
            if cand_tempo > 1.001:
                applied_tempo = cand_tempo
                needs_rb = True
        elif best_ms > 0 and best_ms < base_window_ms * 0.88:
            target_slow_ms = min(float(allowed_ms), base_window_ms * 0.93)
            needed_slow = best_ms / max(1.0, target_slow_ms)
            cand_tempo = max(min_tempo, min(0.99, needed_slow))
            if cand_tempo < 0.99:
                applied_tempo = cand_tempo
                needs_rb = True

        if needs_rb:
            rb_jobs.append((idx, best_res.wav_path, final_wav, applied_tempo))
        else:
            final_wav.write_bytes(best_res.wav_path.read_bytes())

        phase3_plans.append(
            {
                "st": st,
                "final_wav": final_wav,
                "applied_tempo": applied_tempo,
                "needs_rb": needs_rb,
            }
        )

    rb_durations: dict[int, int] = {}
    if rb_jobs:
        rb_workers = min(4, os.cpu_count() or 2)

        def _run_rb_job(job: tuple[int, Path, Path, float]) -> tuple[int, int]:
            j_idx, in_w, out_w, tempo = job
            _, out_ms = apply_rubberband_tempo(in_w, out_w, tempo)
            return j_idx, out_ms

        with ThreadPoolExecutor(max_workers=rb_workers) as rb_exec:
            for j_idx, out_ms in rb_exec.map(_run_rb_job, rb_jobs):
                rb_durations[j_idx] = out_ms

    synced_cues: list[dict[str, Any]] = []
    for idx, plan in enumerate(phase3_plans):
        st = plan["st"]
        cue = st["cue"]
        base_window_ms = st["base_window_ms"]
        allowed_ms = st["allowed_ms"]
        en_clean = st["en_clean"]
        zh_draft = st["zh_draft"]
        zh_initial = st["zh_initial"]
        best_zh = st["best_zh"]
        best_res = st["best_res"]
        best_ms = st["best_ms"]
        init_ms = st["init_ms"]
        manual_override = st["manual_override"]
        used_homura = st["used_homura"]
        homura_direction = st["homura_direction"]
        rewrite_history = st["rewrite_history"]
        final_wav = plan["final_wav"]
        applied_tempo = plan["applied_tempo"]

        if plan["needs_rb"]:
            final_ms = rb_durations[idx]
            rel_boundaries = _scale_word_boundaries(best_res.word_boundaries, applied_tempo, final_ms)
        else:
            final_ms = best_ms
            rel_boundaries = list(best_res.word_boundaries)

        g_idx, _ = group_idx_by_cid[st["cid"]]
        grp_coh_ok, grp_coh_issues = final_group_coherence[g_idx]
        grp_soft_warnings = list(final_group_soft_warnings.get(g_idx) or [])

        fill_ratio = round(final_ms / max(1, base_window_ms), 3)
        underflow_ms = max(0, base_window_ms - final_ms)
        timing_underflow = bool(fill_ratio < 0.82 and underflow_ms > 500)
        timing_overflow = bool(
            final_ms > allowed_ms + 80 or (best_ms / max(1, allowed_ms)) > max_tempo + 0.02
        )

        tempo_fast = applied_tempo > 1.001
        tempo_slow = applied_tempo < 0.99
        if manual_override:
            status = "manual"
        elif timing_overflow:
            status = "overflow"
        elif timing_underflow:
            status = "underflow"
        elif used_homura and (tempo_fast or tempo_slow):
            status = "homura+tempo"
        elif used_homura and homura_direction == "expand":
            status = "homura-expand"
        elif used_homura:
            status = "homura-short"
        elif tempo_fast:
            status = "tempo-fast"
        elif tempo_slow:
            status = "tempo-slow"
        else:
            status = "natural"

        item = dict(cue)
        item.update(
            {
                "start_ms": st["start_ms"],
                "end_ms": st["end_ms"],
                "orig_start_ms": st["orig_start_ms"],
                "orig_end_ms": st["orig_end_ms"],
                "base_window_ms": base_window_ms,
                "allowed_window_ms": allowed_ms,
                "sentence_id": st["sentence_id"],
                "group_index": st["group_index"],
                "group_size": st["group_size"],
                "group_start_ms": st["group_start_ms"],
                "group_end_ms": st["group_end_ms"],
                "boundary_movable_after": st["boundary_movable_after"],
                "boundary_slid_ms": st["boundary_slid_ms"],
                "en_clean": en_clean,
                "zh_draft": zh_draft,
                "zh_initial": zh_initial,
                "final_zh": best_zh,
                "initial_tts_ms": init_ms,
                "pre_tempo_ms": best_ms,
                "applied_tempo": round(applied_tempo, 3),
                "final_tts_ms": final_ms,
                "sync_ratio": round(final_ms / max(1, allowed_ms), 3),
                "fill_ratio": fill_ratio,
                "underflow_ms": underflow_ms,
                "used_homura": used_homura,
                "homura_direction": homura_direction,
                "rewrite_provider": st["rewrite_provider"],
                "manual_override": manual_override,
                "human_locked": bool(cue.get("human_locked") or (editable_overrides or {}).get(st["cid"], {}).get("human_locked")),
                "speaker_id": cue.get("speaker_id"),
                "rewrite_rounds": len(rewrite_history),
                "rewrite_history": rewrite_history,
                "timing_underflow": timing_underflow,
                "timing_overflow": timing_overflow,
                "group_coherence_ok": grp_coh_ok,
                "group_coherence_issues": list(grp_coh_issues),
                "term_soft_warnings": grp_soft_warnings,
                "needs_review": False,
                "infeasible_reason": "",
                "sync_status": status,
                "leading_trim_ms": best_res.leading_trim_ms,
                "tts_provider": cue_adapter(cue).provider_name,
                "tts_voice": cue_voice(cue),
                "final_wav": str(final_wav),
                "_rel_word_boundaries": rel_boundaries,
            }
        )
        synced_cues.append(item)

    # 4. Assemble absolute-clock master WAV with center-bias placement & chunk-absolute WordBoundaries
    total_samples = int(round(chunk_duration_ms * SAMPLE_RATE / 1000.0))
    canvas = np.zeros(total_samples, dtype=np.float32)
    fade_samples = int(round(0.006 * SAMPLE_RATE))  # 6ms anti-click fade

    prev_actual_end_ms = 0
    for i, cue in enumerate(synced_cues):
        samples = _read_mono_f32(Path(cue["final_wav"]))
        if len(samples) > fade_samples * 2:
            ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            samples[:fade_samples] *= ramp
            samples[-fade_samples:] *= ramp[::-1]

        base_start_ms = int(cue["start_ms"])
        base_window_ms = int(cue["base_window_ms"])
        final_tts_ms = int(cue["final_tts_ms"])
        next_start = int(synced_cues[i + 1]["start_ms"]) if i + 1 < len(synced_cues) else chunk_duration_ms

        # Center-bias placement for residual underflow so margin doesn't all dump at mouth-moving end
        center_offset_ms = 0
        if final_tts_ms < base_window_ms:
            raw_offset = min(int((base_window_ms - final_tts_ms) * 0.35), 260)
            max_safe_offset = max(0, min(next_start - 60, chunk_duration_ms) - (base_start_ms + final_tts_ms))
            center_offset_ms = max(0, min(raw_offset, max_safe_offset))

        desired_start_ms = base_start_ms + center_offset_ms
        micro_shift_ms = 0
        overlap_ms = 0

        # Collision guard if previous cue ran past this cue's start
        min_clean_start = prev_actual_end_ms + 50
        if i > 0 and desired_start_ms < min_clean_start:
            gap_needed = min_clean_start - desired_start_ms
            headroom = max(0, next_start - (desired_start_ms + final_tts_ms) - 60)
            shift = min(gap_needed, headroom, 250)
            if shift > 0:
                micro_shift_ms = shift
                desired_start_ms += shift
            if desired_start_ms < prev_actual_end_ms:
                hard_needed = prev_actual_end_ms - desired_start_ms
                hard_headroom = max(0, next_start - (desired_start_ms + final_tts_ms) - 10)
                hard_shift = min(hard_needed, hard_headroom, max(0, 250 - micro_shift_ms))
                if hard_shift > 0:
                    micro_shift_ms += hard_shift
                    desired_start_ms += hard_shift
            if desired_start_ms < prev_actual_end_ms:
                overlap_ms = prev_actual_end_ms - desired_start_ms

        start_idx = int(round(desired_start_ms * SAMPLE_RATE / 1000.0))
        end_idx = start_idx + len(samples)
        limit_idx = (
            total_samples
            if i + 1 >= len(synced_cues)
            else min(total_samples, int(round(next_start * SAMPLE_RATE / 1000.0)))
        )
        if end_idx > limit_idx:
            # Pull back into unused silence before desired_start_ms (keeping >=50ms gap from prev cue)
            min_safe_start_ms = (prev_actual_end_ms + 50) if i > 0 else 0
            min_safe_start_idx = int(math.ceil(min_safe_start_ms * SAMPLE_RATE / 1000.0))
            max_pullback_samples = int(round(350 * SAMPLE_RATE / 1000.0))
            avail_pullback_samples = max(0, min(start_idx - min_safe_start_idx, max_pullback_samples))
            needed_pullback_samples = end_idx - limit_idx
            pullback_samples = min(needed_pullback_samples, avail_pullback_samples)
            if pullback_samples > 0:
                start_idx -= pullback_samples
                end_idx -= pullback_samples
                pullback_ms = int(round(pullback_samples * 1000.0 / SAMPLE_RATE))
                desired_start_ms = int(round(start_idx * 1000.0 / SAMPLE_RATE))
                micro_shift_ms -= pullback_ms

        truncated_tail_ms = 0
        if end_idx > total_samples:
            truncated_tail_ms = int(round((end_idx - total_samples) * 1000.0 / SAMPLE_RATE))
            end_idx = total_samples
            samples = samples[: max(0, end_idx - start_idx)]
            if len(samples) > fade_samples:
                samples[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, dtype=np.float32)

        if start_idx < total_samples and len(samples) > 0:
            canvas[start_idx:end_idx] += samples

        actual_end_ms = int(round(end_idx * 1000.0 / SAMPLE_RATE))

        rel_wbs = cue.pop("_rel_word_boundaries", [])
        abs_wbs: list[dict[str, Any]] = []
        for wb in rel_wbs:
            wb_s = max(desired_start_ms, min(actual_end_ms, desired_start_ms + int(wb["start_ms"])))
            wb_e = max(wb_s, min(actual_end_ms, desired_start_ms + int(wb["end_ms"])))
            abs_wbs.append(
                {
                    "text": wb["text"],
                    "start_ms": wb_s,
                    "end_ms": wb_e,
                    "duration_ms": max(0, wb_e - wb_s),
                }
            )

        cue["word_boundaries"] = abs_wbs
        cue["actual_start_ms"] = desired_start_ms
        cue["actual_end_ms"] = actual_end_ms
        cue["center_offset_ms"] = center_offset_ms
        cue["micro_shift_ms"] = micro_shift_ms
        cue["overlap_ms"] = overlap_ms
        cue["truncated_tail_ms"] = truncated_tail_ms

        # Honest needs_review signaling (never fake green via >max_tempo speedup or silent clipping)
        reasons: list[str] = []
        if cue["timing_overflow"]:
            reasons.append(f"overflow:{cue['pre_tempo_ms']}ms>{cue['allowed_window_ms']}ms@{max_tempo:.2f}x")
        if cue["timing_underflow"]:
            reasons.append(f"underflow:{cue['fill_ratio'] * 100:.0f}%(-{cue['underflow_ms']}ms)")
        if truncated_tail_ms > 0:
            reasons.append(f"truncated_tail:{truncated_tail_ms}ms")
        if not cue["group_coherence_ok"]:
            issues = cue.get("group_coherence_issues") or []
            reasons.append(f"coherence:{','.join(issues[:3])}")
        needs_review = bool((not cue["manual_override"]) and len(reasons) > 0)
        cue["needs_review"] = needs_review
        cue["infeasible_reason"] = "; ".join(reasons) if needs_review else ""
        if needs_review:
            cue["sync_status"] = "needs_review"

        prev_actual_end_ms = max(prev_actual_end_ms, actual_end_ms)

    # Soft peak safety if any two cues overlapped
    peak = float(np.max(np.abs(canvas))) if len(canvas) else 0.0
    if peak > 0.95:
        canvas = canvas * (0.95 / peak)

    master_wav = chunk_dir / "dub_master.wav"
    _write_stereo_s16(master_wav, canvas)
    write_json(chunk_dir / "synced_cues.json", synced_cues)
    return synced_cues, master_wav
