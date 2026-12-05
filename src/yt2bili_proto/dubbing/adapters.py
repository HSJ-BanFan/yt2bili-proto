"""Pluggable TTS adapters, voice presets, and registry-backed adapter resolution."""

from __future__ import annotations

import asyncio
import io
import json
import os
import re
import tempfile
import urllib.request
import wave
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import edge_tts
import numpy as np

from ..config import ConfigError
from ..pipeline.registries import tts_registry
from ..utils import (
    ensure_dir,
    read_json,
    run_cmd,
    sha256_text,
    wav_duration_ms,
    write_json,
)
from .audio_ops import (
    SAMPLE_RATE,
    _read_mono_f32,
    _trim_dead_air_numpy,
    _write_mono_s16,
)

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
        from ..bilibili.catalog import atomic_save_json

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


__all__ = [
    "VOICE_PRESETS",
    "resolve_voice",
    "TTSResult",
    "TTSAdapter",
    "EdgeTTSAdapter",
    "FishAudioTTSAdapter",
    "get_tts_adapter",
    "synthesize_tts_trimmed_wav",
]
