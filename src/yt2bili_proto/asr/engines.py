"""Thread-safe ASR/VAD model caches and Parakeet-TDT ONNX / faster-whisper chunk transcription adapters."""

from __future__ import annotations

import os
import re
import threading
import time
from pathlib import Path
from typing import Any

from ..utils import read_json, write_json
from .segmentation import (
    _STRONG_END_RE,
    _VAD_LOWERCASE_OK,
    _is_trusted_strong_end,
    _lowercase_if_safe,
    _norm_token,
)
from .vad_seams import (
    _dedup_overlap_seam,
    _downgrade_forced_edge_punct,
    _is_broken_lexical_seam,
    _local_re_asr_seam,
    _read_wav_16k_f32,
    _segment_speech_soft_vad,
    _tokens_to_words,
)

ASR_SCHEMA_V = 2
VAD_PROFILE = "soft_seam_v1"

_ASR_CACHE_LOCK = threading.Lock()
_PARAKEET_CACHE: dict[tuple[str, str], Any] = {}
_SILERO_VAD_CACHE: dict[str, Any] = {}
_WHISPER_CACHE: dict[tuple[str, str, str, int], Any] = {}

# 25 European languages natively supported by NVIDIA Parakeet-TDT-0.6B-v3
_PARAKEET_V3_LANGS = {
    "en",
    "de",
    "fr",
    "es",
    "it",
    "pt",
    "nl",
    "pl",
    "ru",
    "uk",
    "cs",
    "sk",
    "bg",
    "hr",
    "da",
    "et",
    "fi",
    "el",
    "hu",
    "lv",
    "lt",
    "mt",
    "ro",
    "sl",
    "sv",
}


def build_asr_initial_prompt(meta: dict[str, Any], chunk: dict[str, Any], glossary: dict[str, Any] | None = None) -> str:
    """Build a concise domain prompt for Whisper from video metadata + glossary terms."""
    parts: list[str] = []
    if meta.get("title"):
        parts.append(f"Video: {meta['title']}.")
    if chunk.get("title") and chunk["title"] != meta.get("title"):
        parts.append(f"Section: {chunk['title']}.")
    terms: list[str] = []
    if glossary and isinstance(glossary.get("glossary"), dict):
        terms.extend(list(glossary["glossary"].keys())[:25])
    else:
        for ch in (meta.get("chapters") or [])[:12]:
            t = ch.get("title", "").strip()
            if t:
                terms.append(t)
    if terms:
        parts.append("Terms: " + ", ".join(terms[:20]) + ".")
    prompt = " ".join(parts)
    return prompt[:600]


def _select_device(requested: str) -> tuple[str, str]:
    """Select fastest reliable CTranslate2 device; fallback safely to CPU int8."""
    if requested == "cpu":
        return "cpu", "int8"
    if requested in ("auto", "cuda"):
        try:
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                return "cuda", "int8_float16"
        except Exception:
            pass
    return "cpu", "int8"


def _normalize_whisper_lang(language: str | None) -> str | None:
    if not language or language.lower() == "auto":
        return None
    base = re.split(r"[-_]", language.strip().lower())[0]
    return base if len(base) in (2, 3) and base.isalpha() else None


def _build_ort_session_options() -> Any:
    """Build bounded ONNX Runtime SessionOptions (default 3 intra-op threads per benchmark knee)."""
    import onnxruntime as ort

    raw_threads = os.environ.get("YT2BILI_ASR_THREADS", "").strip()
    try:
        intra_threads = max(1, int(raw_threads)) if raw_threads else 3
    except ValueError:
        intra_threads = 3
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_threads
    opts.inter_op_num_threads = 1
    return opts


def _get_silero_vad(name: str = "silero") -> Any:
    """Load and cache Silero VAD once per process (thread-safe)."""
    with _ASR_CACHE_LOCK:
        vad = _SILERO_VAD_CACHE.get(name)
        if vad is not None:
            return vad
        import onnx_asr

        vad = onnx_asr.load_vad(name, sess_options=_build_ort_session_options())
        _SILERO_VAD_CACHE[name] = vad
        return vad


def _get_parakeet_model(
    model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
) -> Any:
    """Load and cache Parakeet-TDT ONNX model once per process with enc_mel 80->128 guard (thread-safe)."""
    key = (model_name, quantization)
    with _ASR_CACHE_LOCK:
        m = _PARAKEET_CACHE.get(key)
        if m is not None:
            return m
        import onnx_asr
        from onnx_asr.preprocessors.numpy_preprocessor import NemoPreprocessorNumpy

        m = onnx_asr.load_model(
            model_name,
            quantization=quantization,
            sess_options=_build_ort_session_options(),
        )
        # Guard against empty cached config.json defaulting features_size to 80 when encoder requires 128
        enc_mel = m.asr._encoder.get_inputs()[0].shape[1]
        if isinstance(enc_mel, int) and enc_mel != m.asr.config.get("features_size", 80):
            m.asr.config["features_size"] = enc_mel
            m.asr._preprocessor = NemoPreprocessorNumpy(f"nemo{enc_mel}")
        _PARAKEET_CACHE[key] = m
        return m


def _get_whisper_model(
    model_size: str,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    """Load and cache faster-whisper WhisperModel once per process (thread-safe)."""
    key = (model_size, device, compute_type, cpu_threads)
    with _ASR_CACHE_LOCK:
        model = _WHISPER_CACHE.get(key)
        if model is not None:
            return model
        from faster_whisper import WhisperModel

        model = WhisperModel(model_size, device=device, compute_type=compute_type, cpu_threads=cpu_threads)
        _WHISPER_CACHE[key] = model
        return model


def clear_asr_model_caches() -> None:
    """Release cached in-process ASR / VAD models."""
    with _ASR_CACHE_LOCK:
        _PARAKEET_CACHE.clear()
        _SILERO_VAD_CACHE.clear()
        _WHISPER_CACHE.clear()


def transcribe_chunk_parakeet(
    wav_16k: Path,
    out_json: Path,
    *,
    model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
    language: str | None = None,
) -> dict[str, Any]:
    """Run local ONNX NVIDIA Parakeet-TDT-0.6B-v3 + Hybrid Soft-Dip Silero VAD with seam governance."""
    cache_tag = f"{model_name}:{quantization}"
    if out_json.exists():
        cached = read_json(out_json)
        if (
            cached.get("provider") == "onnx-asr-parakeet"
            and cached.get("model_size") == cache_tag
            and cached.get("asr_schema_v") == ASR_SCHEMA_V
            and cached.get("vad_profile") == VAD_PROFILE
            and cached.get("words")
        ):
            return cached

    from onnx_asr.utils import pad_list

    t0 = time.time()
    audio_f32, dur_ms = _read_wav_16k_f32(wav_16k)
    vad = _get_silero_vad("silero")
    m = _get_parakeet_model(model_name=model_name, quantization=quantization)

    seg_plan = _segment_speech_soft_vad(audio_f32, vad, sample_rate=16000)

    # Batch-recognize speech segments (batch size 8 matches onnx-asr throughput ~6x RT)
    batch_size = 8
    raw_segments: list[dict[str, Any]] = []
    seg_word_lists: list[list[dict[str, Any]]] = []

    for b_start in range(0, len(seg_plan), batch_size):
        batch_meta = seg_plan[b_start : b_start + batch_size]
        slices = [audio_f32[sm["start_samp"] : sm["end_samp"]] for sm in batch_meta]
        results = list(m.asr.recognize_batch(*pad_list(slices), need_logprobs="yes"))
        for sm, res in zip(batch_meta, results, strict=True):
            seg_id = int(sm["asr_segment_id"])
            seg_text = (res.text or "").strip()
            raw_segments.append(
                {
                    "asr_segment_id": seg_id,
                    "start_ms": int(sm["start_ms"]),
                    "end_ms": int(sm["end_ms"]),
                    "core_start_ms": int(sm["core_start_ms"]),
                    "core_end_ms": int(sm["core_end_ms"]),
                    "cut_reason": str(sm["cut_reason"]),
                    "left_cut_reason": str(sm["left_cut_reason"]),
                    "text": seg_text,
                }
            )
            seg_words = _tokens_to_words(
                list(res.tokens or []),
                list(res.timestamps or []),
                list(res.logprobs) if res.logprobs is not None else None,
                seg_start_s=sm["start_samp"] / 16000.0,
                seg_end_ms=int(sm["end_ms"]),
                asr_segment_id=seg_id,
            )
            seg_word_lists.append(seg_words)

    # Collect mid-sentence capitalized proper nouns across this chunk to protect them from lowercasing
    seen_proper_mid: set[str] = set()
    for sw_list in seg_word_lists:
        for idx in range(1, len(sw_list)):
            w_str = str(sw_list[idx]["word"])
            prev_str = str(sw_list[idx - 1]["word"])
            if w_str and w_str[0].isupper() and not _STRONG_END_RE.search(prev_str):
                bare = _norm_token(w_str)
                if bare and bare not in _VAD_LOWERCASE_OK and bare != "a":
                    seen_proper_mid.add(bare)

    # Seam governance pass across consecutive non-empty segments:
    # (1) Overlap dedup -> (2) Forced-edge fake '.' downgrade -> (3) Targeted +-2.5s Re-ASR on broken seams -> (4) VAD cap fix
    overlap_dedup_count = 0
    revocable_punct_count = 0
    local_re_asr_count = 0
    max_re_asr_per_chunk = 6

    non_empty_indices = [idx for idx, wl in enumerate(seg_word_lists) if wl]
    for pos in range(len(non_empty_indices) - 1):
        s_left = non_empty_indices[pos]
        s_right = non_empty_indices[pos + 1]
        left_w = seg_word_lists[s_left]
        right_w = seg_word_lists[s_right]
        meta_left = raw_segments[s_left]
        meta_right = raw_segments[s_right]
        if not left_w or not right_w:
            continue

        # Step 1: Same-audio overlap word deduplication
        removed = _dedup_overlap_seam(
            left_w,
            right_w,
            prev_seg_end_ms=int(meta_left["end_ms"]),
            next_seg_start_ms=int(meta_right["start_ms"]),
        )
        overlap_dedup_count += removed
        if not right_w:
            continue

        # Step 2: Forced-edge / soft-dip fake trailing '.' downgrade
        if _downgrade_forced_edge_punct(
            left_w,
            right_w,
            cut_reason=str(meta_left["cut_reason"]),
            seen_proper_mid=seen_proper_mid,
        ):
            revocable_punct_count += 1

        # Step 3: Targeted 5s local Re-ASR ONLY on still-broken lexical/grammatical seams
        if local_re_asr_count < max_re_asr_per_chunk:
            broken, broken_reason = _is_broken_lexical_seam(left_w, right_w, meta_left, meta_right)
            if broken:
                new_left, new_right, applied = _local_re_asr_seam(
                    audio_f32,
                    m,
                    left_w,
                    right_w,
                    meta_left,
                    meta_right,
                    sample_rate=16000,
                )
                if applied:
                    seg_word_lists[s_left] = new_left
                    seg_word_lists[s_right] = new_right
                    left_w = new_left
                    right_w = new_right
                    meta_left["re_asr_applied"] = True
                    meta_left["re_asr_reason"] = broken_reason
                    local_re_asr_count += 1

        # Step 4: Fix accidental mid-sentence capitalization on non-strong VAD seams
        if left_w and right_w:
            prev_trusted_strong = _is_trusted_strong_end(left_w[-1], right_w[0])
            gap_ms = int(right_w[0]["start_ms"]) - int(left_w[-1]["end_ms"])
            if not prev_trusted_strong and gap_ms <= 700:
                first_w = str(right_w[0]["word"])
                bare = _norm_token(first_w)
                is_soft_or_forced = meta_left.get("cut_reason") in ("soft_dip", "forced_edge")
                if first_w and first_w[0].isupper() and (is_soft_or_forced or bare in _VAD_LOWERCASE_OK):
                    right_w[0]["word"] = _lowercase_if_safe(first_w, seen_proper_mid)

    # Flatten words and ensure strictly monotonic word boundaries
    words: list[dict[str, Any]] = []
    for wl in seg_word_lists:
        words.extend(wl)

    for idx in range(1, len(words)):
        if words[idx]["start_ms"] < words[idx - 1]["end_ms"]:
            mid = (words[idx]["start_ms"] + words[idx - 1]["end_ms"]) // 2
            words[idx - 1]["end_ms"] = max(words[idx - 1]["start_ms"] + 30, mid)
            words[idx]["start_ms"] = words[idx - 1]["end_ms"]
            if words[idx]["end_ms"] <= words[idx]["start_ms"]:
                words[idx]["end_ms"] = words[idx]["start_ms"] + 40

    elapsed_s = round(time.time() - t0, 2)
    cut_counts: dict[str, int] = {}
    for seg in raw_segments:
        cr = str(seg.get("cut_reason") or "unknown")
        cut_counts[cr] = cut_counts.get(cr, 0) + 1

    result = {
        "asr_schema_v": ASR_SCHEMA_V,
        "vad_profile": VAD_PROFILE,
        "provider": "onnx-asr-parakeet",
        "model_size": cache_tag,
        "detected_language": _normalize_whisper_lang(language) or "en",
        "language_probability": 1.0,
        "duration_ms": dur_ms,
        "device_used": "cpu",
        "compute_type": f"onnx-{quantization}",
        "elapsed_s": elapsed_s,
        "seam_stats": {
            "segment_count": len(raw_segments),
            "cut_reasons": cut_counts,
            "overlap_dedup_words": overlap_dedup_count,
            "revocable_punct_downgrades": revocable_punct_count,
            "local_re_asr_splices": local_re_asr_count,
        },
        "raw_segments": raw_segments,
        "words": words,
    }
    write_json(out_json, result)
    return result


def transcribe_chunk_whisper(
    wav_16k: Path,
    out_json: Path,
    *,
    model_size: str = "small",
    language: str | None = None,
    initial_prompt: str = "",
    device: str = "auto",
) -> dict[str, Any]:
    """Run local faster-whisper with VAD + word-level timestamps."""
    if out_json.exists():
        cached = read_json(out_json)
        if (
            cached.get("provider") == "faster-whisper"
            and cached.get("model_size") == model_size
            and cached.get("asr_schema_v") == ASR_SCHEMA_V
            and cached.get("words")
        ):
            return cached

    audio_f32, _ = _read_wav_16k_f32(wav_16k)

    dev, compute_type = _select_device(device)
    cpu_threads = max(2, min(8, (os.cpu_count() or 4) - 2))

    def _run_on(d: str, ct: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        t0 = time.time()
        model = _get_whisper_model(model_size, d, ct, cpu_threads)
        lang_arg = _normalize_whisper_lang(language)
        segments, info = model.transcribe(
            audio_f32,
            language=lang_arg,
            initial_prompt=initial_prompt or None,
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 300},
            word_timestamps=True,
            condition_on_previous_text=True,
        )
        words: list[dict[str, Any]] = []
        raw_segments: list[dict[str, Any]] = []
        for seg_idx, seg in enumerate(segments):
            s_seg_ms = int(round(seg.start * 1000))
            e_seg_ms = int(round(seg.end * 1000))
            raw_segments.append(
                {
                    "asr_segment_id": seg_idx,
                    "start_ms": s_seg_ms,
                    "end_ms": e_seg_ms,
                    "core_start_ms": s_seg_ms,
                    "core_end_ms": e_seg_ms,
                    "cut_reason": "natural_silence",
                    "left_cut_reason": "start" if seg_idx == 0 else "natural_silence",
                    "text": seg.text.strip(),
                }
            )
            if seg.words:
                for w in seg.words:
                    token = (w.word or "").strip()
                    if not token:
                        continue
                    s_ms = int(round(w.start * 1000))
                    e_ms = max(s_ms + 20, int(round(w.end * 1000)))
                    words.append(
                        {
                            "word": token,
                            "start_ms": s_ms,
                            "end_ms": e_ms,
                            "prob": round(float(getattr(w, "probability", 1.0)), 3),
                            "asr_segment_id": seg_idx,
                            "edge_flags": [],
                        }
                    )
        if raw_segments:
            raw_segments[-1]["cut_reason"] = "eof"
        meta_info = {
            "detected_language": getattr(info, "language", lang_arg or "en"),
            "language_probability": round(float(getattr(info, "language_probability", 1.0)), 3),
            "duration_ms": int(round(float(getattr(info, "duration", 0.0)) * 1000)),
            "device_used": d,
            "compute_type": ct,
            "elapsed_s": round(time.time() - t0, 2),
            "raw_segments": raw_segments,
        }
        return words, meta_info

    try:
        words, meta_info = _run_on(dev, compute_type)
    except Exception as exc:
        if dev == "cuda":
            with _ASR_CACHE_LOCK:
                _WHISPER_CACHE.pop((model_size, dev, compute_type, cpu_threads), None)
            words, meta_info = _run_on("cpu", "int8")
            meta_info["cuda_fallback_reason"] = str(exc)[:300]
        else:
            raise

    result = {
        "asr_schema_v": ASR_SCHEMA_V,
        "vad_profile": "whisper_silero_v1",
        "provider": "faster-whisper",
        "model_size": model_size,
        "initial_prompt": initial_prompt,
        **meta_info,
        "words": words,
    }
    write_json(out_json, result)
    return result


def transcribe_chunk_auto(
    wav_16k: Path,
    out_json: Path,
    *,
    engine: str = "auto",
    model_size: str = "turbo",
    language: str | None = None,
    initial_prompt: str = "",
    device: str = "auto",
) -> dict[str, Any]:
    """Dual-engine ASR router: Parakeet-TDT ONNX (fast, crisp TDT timestamps) for EN/EU, faster-whisper for CJK/other."""
    norm_lang = _normalize_whisper_lang(language)
    use_parakeet = engine == "parakeet" or (
        engine == "auto" and (norm_lang is None or norm_lang in _PARAKEET_V3_LANGS)
    )
    if use_parakeet:
        try:
            return transcribe_chunk_parakeet(wav_16k, out_json, language=norm_lang)
        except Exception as exc:
            if engine == "parakeet":
                raise
            # Graceful fallback to faster-whisper when auto-routing
            res = transcribe_chunk_whisper(
                wav_16k,
                out_json,
                model_size=model_size,
                language=language,
                initial_prompt=initial_prompt,
                device=device,
            )
            res["parakeet_fallback_reason"] = str(exc)[:300]
            write_json(out_json, res)
            return res

    return transcribe_chunk_whisper(
        wav_16k,
        out_json,
        model_size=model_size,
        language=language,
        initial_prompt=initial_prompt,
        device=device,
    )
