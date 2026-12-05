"""Continuous-audio Chunk boundary probing and RMS/syntactic/visual cut selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .engines import (
    _PARAKEET_V3_LANGS,
    _get_parakeet_model,
    _normalize_whisper_lang,
    transcribe_chunk_whisper,
)
from .segmentation import (
    _CLAUSE_END_RE,
    _NEW_SENTENCE_DISCOURSE_STARTERS,
    _STRICT_INCOMPLETE_TAILS,
    _build_protected_cuts,
    _is_trusted_strong_end,
    _join_words,
    _norm_token,
)
from .vad_seams import (
    _read_wav_16k_f32,
    _tokens_to_words,
)


def compute_rms_envelope_10ms(audio_f32: np.ndarray, sample_rate: int = 16000) -> list[float]:
    """Return 10ms-frame RMS energy in dBFS (clamped at -80.0 dB)."""
    hop = max(1, int(sample_rate * 0.01))
    n = int(len(audio_f32))
    if n <= 0:
        return []
    out: list[float] = []
    for pos in range(0, n, hop):
        frame = audio_f32[pos : pos + hop]
        if len(frame) == 0:
            break
        rms = float(np.sqrt(float(np.mean(frame * frame)) + 1e-12))
        db = max(-80.0, 20.0 * float(np.log10(max(rms, 1e-4))))
        out.append(round(db, 2))
    return out


def probe_boundary_window(
    wav_16k: Path,
    *,
    engine: str = "auto",
    language: str | None = None,
    model_size: str = "turbo",
    device: str = "auto",
    parakeet_model_name: str = "nemo-parakeet-tdt-0.6b-v3",
    quantization: str = "int8",
) -> dict[str, Any]:
    """Run continuous single-pass word-level ASR + 10ms RMS envelope on a short (~9-12s) boundary audio window.

    Because the window is continuous (no VAD slicing inside the window), words straddling the
    nominal chapter hint timestamp stay intact and receive accurate punctuation and timestamps.
    """
    audio_f32, dur_ms = _read_wav_16k_f32(wav_16k)
    rms_db_10ms = compute_rms_envelope_10ms(audio_f32, sample_rate=16000)

    norm_lang = _normalize_whisper_lang(language)
    use_parakeet = engine == "parakeet" or (
        engine == "auto" and (norm_lang is None or norm_lang in _PARAKEET_V3_LANGS)
    )
    words: list[dict[str, Any]] = []
    used_engine = "parakeet"
    fallback_reason: str | None = None

    if use_parakeet:
        try:
            from onnx_asr.utils import pad_list

            m = _get_parakeet_model(model_name=parakeet_model_name, quantization=quantization)
            results = list(m.asr.recognize_batch(*pad_list([audio_f32]), need_logprobs="yes"))
            if results:
                res = results[0]
                words = _tokens_to_words(
                    list(res.tokens or []),
                    list(res.timestamps or []),
                    list(res.logprobs) if res.logprobs is not None else None,
                    seg_start_s=0.0,
                    seg_end_ms=dur_ms,
                    asr_segment_id=0,
                )
        except Exception as exc:
            if engine == "parakeet":
                raise
            fallback_reason = str(exc)[:240]
            use_parakeet = False

    if not use_parakeet:
        used_engine = "whisper"
        tmp_json = wav_16k.with_suffix(".probe.json")
        wres = transcribe_chunk_whisper(
            wav_16k,
            tmp_json,
            model_size=model_size,
            language=language,
            device=device,
        )
        words = list(wres.get("words") or [])
        try:
            tmp_json.unlink(missing_ok=True)
        except Exception:
            pass

    # Ensure monotonic timestamps
    for idx in range(1, len(words)):
        if int(words[idx]["start_ms"]) < int(words[idx - 1]["end_ms"]):
            mid = (int(words[idx - 1]["end_ms"]) + int(words[idx]["start_ms"])) // 2
            words[idx - 1]["end_ms"] = max(int(words[idx - 1]["start_ms"]), mid)
            words[idx]["start_ms"] = words[idx - 1]["end_ms"]

    protected = _build_protected_cuts(words)
    return {
        "engine": used_engine,
        "fallback_reason": fallback_reason,
        "duration_ms": dur_ms,
        "words": words,
        "protected_cuts": sorted(protected),
        "rms_db_10ms": rms_db_10ms,
    }


def select_best_boundary_cut(
    words: list[dict[str, Any]],
    *,
    rms_db_10ms: list[float],
    window_start_ms: int,
    hint_ms: int,
    lo_ms: int,
    hi_ms: int,
    max_shift_ms: int = 3800,
    visual_cuts_ms: list[int] | None = None,
    protected_cuts: set[int] | None = None,
) -> dict[str, Any]:
    """Select the safest legal word-gap boundary near ``hint_ms`` using ASR + RMS trough + optional visual cuts.

    Guarantees:
    - Never cuts inside a spoken word (only between words or before first / after last word).
    - Respects ``_build_protected_cuts`` (phrasal verbs, determiner+noun, aux+verb, etc.).
    - Prioritizes trusted sentence-ending punctuation with low acoustic energy trough
      (and rewards alignment with an original video hard cut when available).
    - Explicitly marks ``status='needs_review'`` if no clean sentence-end or pause exists.
    """
    n = len(words)
    if n == 0:
        return {
            "selected_ms": hint_ms,
            "delta_ms": 0,
            "status": "needs_review",
            "reason": "no_asr_words_in_window",
            "left_words": "",
            "right_words": "",
            "gap_ms": None,
            "gap_min_rms_db": None,
            "visual_cut_aligned": False,
        }

    prot = protected_cuts if protected_cuts is not None else _build_protected_cuts(words)
    vcuts = sorted(int(v) for v in (visual_cuts_ms or []))

    def _window_rms_trough(abs_a_ms: int, abs_b_ms: int) -> tuple[int, float]:
        """Find the timestamp (abs ms) and dBFS of the minimum 10ms RMS energy in [abs_a_ms, abs_b_ms]."""
        if not rms_db_10ms:
            return (abs_a_ms + abs_b_ms) // 2, -40.0
        rel_a = max(0, (abs_a_ms - window_start_ms) // 10)
        rel_b = min(len(rms_db_10ms) - 1, max(rel_a, (abs_b_ms - window_start_ms) // 10))
        best_idx = rel_a
        best_db = rms_db_10ms[rel_a]
        for idx in range(rel_a, rel_b + 1):
            db = rms_db_10ms[idx]
            if db < best_db:
                best_db = db
                best_idx = idx
        t_ms = window_start_ms + best_idx * 10 + 5
        t_ms = max(abs_a_ms, min(abs_b_ms, t_ms))
        return t_ms, float(best_db)

    def _nearest_visual_cut(t_ms: int) -> int | None:
        if not vcuts:
            return None
        best_v = min(vcuts, key=lambda v: abs(v - t_ms))
        return best_v if abs(best_v - t_ms) <= 220 else None

    eff_lo = max(lo_ms, hint_ms - max_shift_ms)
    eff_hi = min(hi_ms, hint_ms + max_shift_ms)

    candidates: list[dict[str, Any]] = []
    for j in range(1, n):
        left_w = words[j - 1]
        right_w = words[j]
        left_end_abs = window_start_ms + int(left_w["end_ms"])
        right_start_abs = window_start_ms + int(right_w["start_ms"])
        gap_ms = max(0, right_start_abs - left_end_abs)

        # Search for RMS trough inside the inter-word gap (with ±120ms tolerance on zero/tiny ASR gaps
        # to accommodate Parakeet-TDT's 80ms acoustic frame quantization and locate the true silence valley).
        search_a = min(left_end_abs, right_start_abs)
        search_b = max(left_end_abs, right_start_abs)
        if search_b - search_a < 20:
            trough_ms, min_db = _window_rms_trough(search_a - 120, search_b + 120)
            # Only slide cut_ms to the true acoustic valley when it is genuinely quiet (<= -35 dBFS)
            # and stays within the neighboring word bounds.
            if min_db <= -35.0:
                cut_ms = trough_ms
            else:
                cut_ms = (left_end_abs + right_start_abs) // 2
        else:
            trough_ms, min_db = _window_rms_trough(search_a, search_b)
            cut_ms = trough_ms

        if cut_ms < eff_lo or cut_ms > eff_hi:
            continue

        is_prot = j in prot
        is_strong_end = _is_trusted_strong_end(left_w, right_w)
        left_str = str(left_w.get("word") or "")
        right_str = str(right_w.get("word") or "")
        left_tok = _norm_token(left_str)
        right_tok = _norm_token(right_str)
        is_clause_end = bool(_CLAUSE_END_RE.search(left_str))
        is_dangling_tail = (left_tok in _STRICT_INCOMPLETE_TAILS) and not is_strong_end
        is_discourse_start = right_tok in _NEW_SENTENCE_DISCOURSE_STARTERS

        near_vcut = _nearest_visual_cut(cut_ms)
        # If an original hard visual cut falls cleanly inside a non-protected gap — or within Parakeet's
        # quantization tolerance (±140ms) while sitting in a quiet acoustic trough (<= -32 dBFS) —
        # snap directly to the visual cut timestamp so the next chunk has 0 leftover tail frames!
        if near_vcut is not None and not is_prot and eff_lo <= near_vcut <= eff_hi:
            in_tight_gap = (left_end_abs - 60) <= near_vcut <= (right_start_abs + 60)
            in_quant_window = (left_end_abs - 120) <= near_vcut <= (right_start_abs + 140)
            if in_tight_gap:
                cut_ms = near_vcut
            elif in_quant_window:
                _, vcut_db = _window_rms_trough(near_vcut - 20, near_vcut + 20)
                if vcut_db <= -32.0:
                    cut_ms = near_vcut
                    min_db = min(min_db, vcut_db)

        dist_ms = abs(cut_ms - hint_ms)
        is_deep_trough = min_db <= -36.0
        is_quiet_trough = min_db <= -28.0

        # Tier classification (lower tier = strongly preferred):
        # 0: Trusted strong sentence end + (quiet/deep trough OR pause >= 120ms OR aligned visual cut)
        # 1: Trusted strong sentence end (even fast breath transition)
        # 2: Clear pause (>= 280ms) or deep trough (<= -38dB) at non-protected, non-dangling boundary
        # 3: Clause punctuation (comma/semicolon) + pause >= 150ms or deep trough, non-protected
        # 4: Non-protected, non-dangling word gap
        # 5: Fallback (dangling/protected) -> needs_review
        if is_strong_end and not is_prot and (is_quiet_trough or gap_ms >= 120 or near_vcut is not None):
            tier = 0
            status = "safe_sentence_end"
        elif is_strong_end and not is_prot:
            tier = 1
            status = "safe_sentence_end"
        elif not is_prot and not is_dangling_tail and (gap_ms >= 280 or (is_deep_trough and gap_ms >= 80) or (near_vcut is not None and is_quiet_trough)):
            tier = 2
            status = "safe_pause"
        elif not is_prot and not is_dangling_tail and is_clause_end and (gap_ms >= 150 or is_deep_trough):
            tier = 3
            status = "safe_clause_pause"
        elif not is_prot and not is_dangling_tail:
            tier = 4
            status = "needs_review"
        else:
            tier = 5
            status = "needs_review"

        # Penalty score inside each tier (lower is better)
        score = float(dist_ms)
        if near_vcut is not None:
            score -= 650.0
        if is_deep_trough:
            score -= 320.0
        elif is_quiet_trough:
            score -= 140.0
        if gap_ms >= 250:
            score -= min(400.0, gap_ms * 0.5)
        if is_discourse_start and is_strong_end:
            score -= 180.0
        # Slight penalty for shifting more than 2.2s away when closer safe cut exists
        if dist_ms > 2200:
            score += (dist_ms - 2200) * 0.4

        left_ctx = " ".join(str(w.get("word") or "") for w in words[max(0, j - 5) : j])
        right_ctx = " ".join(str(w.get("word") or "") for w in words[j : min(n, j + 6)])
        candidates.append(
            {
                "j": j,
                "tier": tier,
                "score": round(score, 2),
                "selected_ms": int(cut_ms),
                "delta_ms": int(cut_ms - hint_ms),
                "status": status,
                "is_strong_end": is_strong_end,
                "is_protected": is_prot,
                "gap_ms": int(gap_ms),
                "gap_min_rms_db": round(min_db, 2),
                "visual_cut_aligned": near_vcut is not None,
                "visual_cut_ms": near_vcut,
                "left_words": left_ctx,
                "right_words": right_ctx,
            }
        )

    if not candidates:
        return {
            "selected_ms": hint_ms,
            "delta_ms": 0,
            "status": "needs_review",
            "reason": "no_legal_word_gap_in_window",
            "left_words": _join_words(words[-5:]),
            "right_words": "",
            "gap_ms": None,
            "gap_min_rms_db": None,
            "visual_cut_aligned": False,
        }

    candidates.sort(key=lambda c: (c["tier"], c["score"], abs(c["delta_ms"])))
    best = candidates[0]
    reason_parts = [best["status"]]
    if best["is_strong_end"]:
        reason_parts.append("terminal_punct")
    if best["visual_cut_aligned"]:
        reason_parts.append(f"visual_cut@{best['visual_cut_ms']}ms")
    reason_parts.append(f"gap={best['gap_ms']}ms")
    reason_parts.append(f"rms={best['gap_min_rms_db']}dB")

    return {
        "selected_ms": best["selected_ms"],
        "delta_ms": best["delta_ms"],
        "status": best["status"],
        "reason": ",".join(reason_parts),
        "left_words": best["left_words"],
        "right_words": best["right_words"],
        "gap_ms": best["gap_ms"],
        "gap_min_rms_db": best["gap_min_rms_db"],
        "visual_cut_aligned": best["visual_cut_aligned"],
        "visual_cut_ms": best["visual_cut_ms"],
        "candidate_count": len(candidates),
    }
