"""16kHz WAV reader, subword-to-word mapping, hybrid Soft-VAD speech segmentation, and broken-seam governance."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

from .segmentation import (
    _NEW_SENTENCE_DISCOURSE_STARTERS,
    _RIGHT_CONTINUATION_WORDS,
    _STRICT_INCOMPLETE_TAILS,
    _append_edge_flag,
    _is_protected_period_token,
    _is_unclosed_subject_np,
    _lowercase_if_safe,
    _norm_token,
)

_SEAM_REPEAT_AUX = {
    "can",
    "could",
    "will",
    "would",
    "should",
    "is",
    "are",
    "was",
    "were",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "to",
}

# Bare non-participle base verbs that are ungrammatical right after is/are/was/were/be/been/being
# (deliberately excludes adjectives/identical irregular participles like open, complete, cut, put, set, read, run, split, hit, let, fit, shut, cost, cast, spread)
_BARE_PASSIVE_VERBS = {
    "film",
    "record",
    "edit",
    "build",
    "create",
    "save",
    "load",
    "write",
    "call",
    "send",
    "merge",
    "sync",
    "render",
    "export",
    "install",
    "deploy",
    "design",
    "check",
    "parse",
    "store",
    "show",
    "use",
    "make",
    "take",
    "give",
    "find",
    "keep",
    "move",
    "add",
    "update",
    "delete",
    "change",
    "start",
    "stop",
    "finish",
    "define",
    "describe",
    "generate",
    "format",
    "translate",
    "transcribe",
    "publish",
    "upload",
    "download",
    "compile",
    "execute",
    "trigger",
    "pass",
    "return",
    "assign",
    "apply",
    "connect",
    "attach",
    "inject",
    "wrap",
    "strip",
    "trim",
    "slice",
    "bake",
    "pack",
    "fix",
    "solve",
    "handle",
    "catch",
    "throw",
    "print",
    "watch",
    "play",
    "hear",
    "see",
    "ask",
    "tell",
    "say",
    "think",
    "know",
    "feel",
    "break",
    "speak",
    "choose",
    "prove",
    "teach",
    "bring",
    "buy",
    "hold",
    "leave",
    "lose",
    "pay",
    "sell",
    "spend",
    "win",
    "grow",
    "draw",
    "drive",
    "eat",
    "fall",
    "fly",
    "forget",
    "forgive",
    "freeze",
    "hide",
    "ride",
    "ring",
    "rise",
    "shake",
    "sing",
    "sink",
    "steal",
    "swear",
    "swim",
    "tear",
    "wake",
    "wear",
}

_TINY_VALID_FUNCTION_WORDS = {
    "a",
    "i",
    "to",
    "in",
    "on",
    "of",
    "is",
    "at",
    "by",
    "or",
    "as",
    "so",
    "we",
    "he",
    "it",
    "be",
    "do",
    "go",
    "no",
    "up",
    "if",
    "my",
    "an",
    "us",
    "me",
    "am",
}

def _read_wav_16k_f32(wav_16k: Path) -> tuple[np.ndarray, int]:
    """Read 16kHz PCM WAV via stdlib wave into contiguous float32 mono waveform and duration_ms."""
    with wave.open(str(wav_16k), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        sw = wf.getsampwidth()
        if sr != 16000:
            raise ValueError(f"Expected 16kHz WAV for ASR, got {nch}ch @ {sr}Hz")
        if sw != 2:
            raise ValueError(f"Expected 16-bit PCM WAV for ASR, got {sw * 8}-bit")
        raw_pcm = wf.readframes(nframes)
    pcm = np.frombuffer(raw_pcm, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    audio_f32 = np.ascontiguousarray(pcm, dtype=np.float32)
    dur_ms = int(round(nframes * 1000.0 / max(1, sr)))
    return audio_f32, dur_ms


def _tokens_to_words(
    tokens: list[str],
    timestamps: list[float],
    logprobs: list[float] | None,
    *,
    seg_start_s: float,
    seg_end_ms: int,
    asr_segment_id: int,
) -> list[dict[str, Any]]:
    """Merge SentencePiece subword tokens into whole words with exact ms timestamps, prob, and provenance."""
    if not tokens or len(tokens) != len(timestamps):
        return []
    seg_words: list[dict[str, Any]] = []
    pending_space = True
    for idx, (tok, rel_ts) in enumerate(zip(tokens, timestamps)):
        if not tok:
            continue
        abs_ms = int(round((seg_start_s + float(rel_ts)) * 1000))
        starts_new = pending_space or tok[0].isspace() or tok[0] == "\u2581"
        piece = tok.lstrip(" \u2581")
        if not piece:
            pending_space = True
            continue
        pending_space = tok[-1].isspace() or tok[-1] == "\u2581"
        lp_val = float(logprobs[idx]) if (logprobs is not None and idx < len(logprobs)) else None
        if not seg_words or starts_new:
            seg_words.append(
                {
                    "word": piece,
                    "start_ms": abs_ms,
                    "last_tok_ms": abs_ms,
                    "logprobs": [lp_val] if lp_val is not None else [],
                }
            )
        else:
            seg_words[-1]["word"] += piece
            seg_words[-1]["last_tok_ms"] = abs_ms
            if lp_val is not None:
                seg_words[-1]["logprobs"].append(lp_val)

    out_words: list[dict[str, Any]] = []
    for idx, sw in enumerate(seg_words):
        if idx + 1 < len(seg_words):
            nxt_start = seg_words[idx + 1]["start_ms"]
            # Cap single word trailing span to 240ms past its last subword token
            # so inter-word pauses inside a VAD chunk stay visible to the DP segmenter.
            est_end = min(nxt_start, max(sw["start_ms"] + 60, sw["last_tok_ms"] + 240))
        else:
            est_end = min(seg_end_ms, max(sw["start_ms"] + 80, sw["last_tok_ms"] + 320))
        lps = sw["logprobs"]
        if lps:
            prob = round(float(np.clip(np.exp(float(np.mean(lps))), 0.0, 1.0)), 3)
        else:
            prob = 1.0
        out_words.append(
            {
                "word": sw["word"],
                "start_ms": sw["start_ms"],
                "end_ms": max(sw["start_ms"] + 40, est_end),
                "prob": prob,
                "asr_segment_id": asr_segment_id,
                "edge_flags": [],
            }
        )
    return out_words


def _segment_speech_soft_vad(
    audio_f32: np.ndarray,
    vad: Any,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    neg_threshold: float = 0.35,
    min_speech_duration_ms: int = 250,
    max_speech_duration_s: float = 20.0,
    dip_window_min_s: float = 17.5,
    dip_window_max_s: float = 20.0,
    natural_silence_ms: int = 160,
    speech_pad_ms: int = 30,
) -> list[dict[str, Any]]:
    """Hybrid Silero VAD + 10ms RMS soft-dip segmenter with explicit seam cut provenance.

    Avoids onnx-asr's mechanical mid-word chopping by:
    1) Merging raw Silero blobs across silences < natural_silence_ms into true continuous runs.
    2) For any run > ~19.94s, searching [17.5s, 20.0s] for the deepest energy + VAD trough
       (tagged 'soft_dip' if a genuine dip/pause exists, else 'forced_edge').
    """
    n_samples = int(len(audio_f32))
    hop_vad = 512 if sample_rate == 16000 else 256
    ctx_vad = 64 if sample_rate == 16000 else 32
    if n_samples < hop_vad + ctx_vad:
        return []

    wf_2d = np.ascontiguousarray(audio_f32[None, :], dtype=np.float32)
    probs_list = [float(p[0]) for p in vad._encode(wf_2d, sample_rate, hop_vad, ctx_vad)]
    if not probs_list:
        return []
    probs = np.asarray(probs_list, dtype=np.float32)
    raw_blobs = [
        (max(0, min(n_samples, int(s))), max(0, min(n_samples, int(e))))
        for s, e in vad._find_segments(probs, hop_vad, threshold=threshold, neg_threshold=neg_threshold)
        if e > s
    ]
    if not raw_blobs:
        return []

    # 10ms RMS energy curve smoothed over 40ms
    hop_10ms = max(1, sample_rate // 100)
    n_10ms = max(1, n_samples // hop_10ms)
    frames_10ms = audio_f32[: n_10ms * hop_10ms].reshape(n_10ms, hop_10ms)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(frames_10ms**2, axis=1)) + 1e-8)
    if n_10ms >= 4:
        smooth_db = np.convolve(rms_db, np.full(4, 0.25, dtype=np.float32), mode="same")
    else:
        smooth_db = rms_db

    # Stage A: Merge raw Silero blobs across short silences (< natural_silence_ms)
    min_sil_samples = int(natural_silence_ms * sample_rate // 1000)
    min_speech_samples = int(min_speech_duration_ms * sample_rate // 1000)
    runs: list[list[int]] = []
    for s, e in raw_blobs:
        if runs and (s - runs[-1][1]) < min_sil_samples:
            runs[-1][1] = max(runs[-1][1], e)
        else:
            runs.append([s, e])
    filtered_runs = [(s, e) for s, e in runs if (e - s) >= min_speech_samples]
    if not filtered_runs:
        filtered_runs = [(s, e) for s, e in runs if e > s]
    if not filtered_runs:
        return []

    # Stage B: Split runs > max_core_samples by searching [17.5s, 20.0s] for lowest energy/VAD trough
    pad_samples = int(speech_pad_ms * sample_rate // 1000)
    max_core_samples = max(int(5.0 * sample_rate), int(round(max_speech_duration_s * sample_rate)) - 2 * pad_samples)
    min_dip_samples = int(round(dip_window_min_s * sample_rate))
    max_dip_samples = min(
        max_core_samples,
        int(round(dip_window_max_s * sample_rate)) - 2 * pad_samples,
    )
    min_tail_samples = int(round(0.8 * sample_rate))

    core_segs: list[dict[str, Any]] = []
    for r_idx, (run_start, run_end) in enumerate(filtered_runs):
        cur = run_start
        left_reason = "start" if r_idx == 0 else "natural_silence"
        while (run_end - cur) > max_core_samples:
            win_s = cur + min_dip_samples
            win_e = min(cur + max_dip_samples, run_end - min_tail_samples)
            if win_e <= win_s:
                win_s = max(cur + int(14.0 * sample_rate), win_e - int(2.0 * sample_rate))
            f_s = max(0, min(n_10ms - 1, win_s // hop_10ms))
            f_e = max(f_s + 1, min(n_10ms, win_e // hop_10ms + 1))

            # Reference speech energy in current run window
            ref_s = max(0, min(n_10ms - 1, cur // hop_10ms))
            ref_e = max(ref_s + 1, min(n_10ms, (cur + max_core_samples) // hop_10ms))
            ref_p75 = float(np.percentile(smooth_db[ref_s:ref_e], 75))

            cand_frames = np.arange(f_s, f_e, dtype=np.int64)
            cand_samps = cand_frames * hop_10ms
            vad_idx = np.clip(cand_samps // hop_vad, 0, len(probs) - 1)
            cand_p = probs[vad_idx]
            cand_db = smooth_db[cand_frames]

            db_norm = np.clip((cand_db - (ref_p75 - 28.0)) / 28.0, 0.0, 1.0)
            frame_score = 0.62 * db_norm + 0.38 * cand_p
            if len(frame_score) >= 3:
                trough_score = np.convolve(frame_score, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode="same")
            else:
                trough_score = frame_score

            best_local = int(np.argmin(trough_score))
            best_f = int(cand_frames[best_local])
            best_db = float(cand_db[best_local])
            best_p = float(cand_p[best_local])
            cut_sample = max(cur + hop_10ms, min(run_end - hop_10ms, best_f * hop_10ms))

            is_soft_dip = (
                (best_p < 0.35 and best_db <= max(-34.0, ref_p75 - 10.0))
                or (best_db <= max(-38.0, ref_p75 - 15.0))
            )
            reason = "soft_dip" if is_soft_dip else "forced_edge"
            core_segs.append(
                {
                    "core_start": cur,
                    "core_end": cut_sample,
                    "cut_reason": reason,
                    "left_cut_reason": left_reason,
                }
            )
            cur = cut_sample
            left_reason = reason

        if run_end > cur:
            core_segs.append(
                {
                    "core_start": cur,
                    "core_end": run_end,
                    "cut_reason": "natural_silence",
                    "left_cut_reason": left_reason,
                }
            )

    if not core_segs:
        return []
    core_segs[-1]["cut_reason"] = "eof"

    # Stage C: Apply 30ms padding and convert to segment metadata
    out: list[dict[str, Any]] = []
    for k, seg in enumerate(core_segs):
        s_samp = max(0, seg["core_start"] - pad_samples)
        e_samp = min(n_samples, seg["core_end"] + pad_samples)
        if e_samp <= s_samp:
            continue
        out.append(
            {
                "asr_segment_id": len(out),
                "start_samp": s_samp,
                "end_samp": e_samp,
                "start_ms": int(round(s_samp * 1000.0 / sample_rate)),
                "end_ms": int(round(e_samp * 1000.0 / sample_rate)),
                "core_start_ms": int(round(seg["core_start"] * 1000.0 / sample_rate)),
                "core_end_ms": int(round(seg["core_end"] * 1000.0 / sample_rate)),
                "cut_reason": seg["cut_reason"],
                "left_cut_reason": seg["left_cut_reason"],
            }
        )
    if out:
        out[-1]["cut_reason"] = "eof"
    return out


def _dedup_overlap_seam(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    prev_seg_end_ms: int,
    next_seg_start_ms: int,
    *,
    overlap_margin_ms: int = 80,
    max_word_delta_ms: int = 180,
) -> int:
    """Delete duplicated words at same-audio overlap seams ONLY when tokens match AND timestamps overlap.

    Never deletes distinct-timestamp emphatic repeats (e.g. 'really' @ 19700ms + 'really' @ 20050ms).
    Returns number of duplicate words removed from right_words.
    """
    if not left_words or not right_words:
        return 0
    if prev_seg_end_ms < next_seg_start_ms - overlap_margin_ms:
        return 0

    max_k = min(3, len(left_words), len(right_words))
    for k in range(max_k, 0, -1):
        left_slice = left_words[-k:]
        right_slice = right_words[:k]
        matched = True
        for lw, rw in zip(left_slice, right_slice):
            lt = _norm_token(lw["word"])
            rt = _norm_token(rw["word"])
            if not lt or lt != rt:
                matched = False
                break
            # Require timestamps to fall in the same overlapping audio span (<= 180ms apart)
            if abs(int(rw["start_ms"]) - int(lw["start_ms"])) > max_word_delta_ms:
                matched = False
                break
            if int(lw["end_ms"]) < next_seg_start_ms - max_word_delta_ms:
                matched = False
                break
            if int(rw["start_ms"]) > prev_seg_end_ms + max_word_delta_ms:
                matched = False
                break
        if matched:
            last_lw = left_words[-1]
            last_rw = right_slice[-1]
            # If the right duplicate didn't have a trailing period while the forced-edge left word did,
            # remove the spurious edge period on left_words[-1] too.
            if (
                last_lw["word"].endswith(".")
                and not last_rw["word"].endswith(".")
                and not _is_protected_period_token(last_lw["word"])
            ):
                last_lw["word"] = last_lw["word"][:-1]
                _append_edge_flag(last_lw, "revocable_punct")
            last_lw["end_ms"] = max(int(last_lw["end_ms"]), int(last_rw["end_ms"]))
            _append_edge_flag(last_lw, "overlap_dedup")
            del right_words[:k]
            return k
    return 0


def _downgrade_forced_edge_punct(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    *,
    cut_reason: str,
    seen_proper_mid: set[str] | None = None,
    max_gap_ms: int = 280,
) -> bool:
    """Precision-first downgrade of fake trailing '.' on forced_edge/soft_dip seams.

    Protects decimals (3.5), abbreviations (U.S., Dr., etc.), filenames (glossary.md), ellipses (...),
    and genuine sentence boundaries. Tags downgraded left word with 'revocable_punct' and lowercases
    spurious capitalized continuation words (protecting 'I', acronyms, and proper nouns).
    """
    if cut_reason not in ("forced_edge", "soft_dip"):
        return False
    if not left_words or not right_words:
        return False

    lw = left_words[-1]
    rw = right_words[0]
    gap_ms = max(0, int(rw["start_ms"]) - int(lw["end_ms"]))
    if gap_ms >= max_gap_ms:
        return False

    lw_raw = str(lw.get("word") or "").strip()
    rw_raw = str(rw.get("word") or "").strip()
    if not lw_raw.endswith(".") or not rw_raw:
        return False
    if _is_protected_period_token(lw_raw):
        return False

    left_bare = _norm_token(lw_raw)
    right_bare = _norm_token(rw_raw)

    cond_a = rw_raw[0].islower() or (right_bare in _RIGHT_CONTINUATION_WORDS)
    cond_b = (left_bare in _STRICT_INCOMPLETE_TAILS) or (
        _is_unclosed_subject_np(left_words) and right_bare not in _NEW_SENTENCE_DISCOURSE_STARTERS
    )

    if not (cond_a or cond_b):
        return False

    lw["word"] = lw_raw[:-1]
    _append_edge_flag(lw, "revocable_punct")

    # Lowercase spurious capitalized continuation word while protecting I, acronyms, and proper nouns
    if rw_raw[0].isupper():
        new_rw = _lowercase_if_safe(rw_raw, seen_proper_mid)
        if new_rw != rw_raw:
            rw["word"] = new_rw
    return True


def _is_broken_lexical_seam(
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    seg_meta_left: dict[str, Any],
    seg_meta_right: dict[str, Any],
) -> tuple[bool, str]:
    """Return (True, reason) ONLY for forced_edge/soft_dip seams still showing a broken lexical/grammatical seam."""
    if seg_meta_left.get("cut_reason") not in ("forced_edge", "soft_dip"):
        return False, ""
    if not left_words or not right_words:
        return False, ""

    lw = left_words[-1]
    rw = right_words[0]
    gap_ms = max(0, int(rw["start_ms"]) - int(lw["end_ms"]))
    if gap_ms >= 280:
        return False, ""

    lw_bare = _norm_token(lw["word"])
    rw_bare = _norm_token(rw["word"])

    # T1: Truncated <80ms edge word or single-char non-word fragment
    lw_dur = int(lw["end_ms"]) - int(lw["start_ms"])
    lw_avail = int(seg_meta_left["end_ms"]) - int(lw["start_ms"])
    rw_dur = int(rw["end_ms"]) - int(rw["start_ms"])
    if (len(lw_bare) == 1 and lw_bare not in {"a", "i"}) or (len(rw_bare) == 1 and rw_bare not in {"a", "i"}):
        return True, "single_char_fragment"
    if (lw_dur < 80 or lw_avail < 80) and lw_bare not in _TINY_VALID_FUNCTION_WORDS:
        return True, f"truncated_left:{lw_bare}"
    if rw_dur < 80 and rw_bare not in _TINY_VALID_FUNCTION_WORDS:
        return True, f"truncated_right:{rw_bare}"

    # T2: Copula/passive 'is/are/was/were/be/been/being' + bare non-participle verb straddling seam (e.g. 'clip | is film')
    window = left_words[-2:] + right_words[:2]
    for a_w, b_w in zip(window, window[1:]):
        a_tok = _norm_token(a_w["word"])
        b_tok = _norm_token(b_w["word"])
        if a_tok in {"is", "are", "was", "were", "be", "been", "being"} and b_tok in _BARE_PASSIVE_VERBS:
            return True, f"bare_passive:{a_tok}_{b_tok}"

    # T3: Repeated modal/auxiliary stutter across seam (e.g. 'options can be | can give')
    left_tail_toks = {_norm_token(w["word"]) for w in left_words[-3:]}
    right_head_toks = {_norm_token(w["word"]) for w in right_words[:2]}
    shared_aux = (left_tail_toks & right_head_toks) & _SEAM_REPEAT_AUX
    if shared_aux:
        return True, f"repeated_aux:{sorted(shared_aux)[0]}"
    if "revocable_punct" in (lw.get("edge_flags") or ()) and (
        lw_bare in {"be", "is", "are", "was", "were", "can", "will", "have", "has", "to"}
        or float(lw.get("prob", 1.0)) < 0.78
        or float(rw.get("prob", 1.0)) < 0.78
    ):
        return True, f"revocable_incomplete:{lw_bare}"

    # T4: Very low confidence edge token at forced/soft cut
    if float(lw.get("prob", 1.0)) < 0.60 or float(rw.get("prob", 1.0)) < 0.60:
        return True, "low_edge_prob"

    return False, ""


def _find_left_anchor(
    left_words: list[dict[str, Any]],
    re_words: list[dict[str, Any]],
    seam_ms: int,
) -> tuple[int, int] | None:
    """Find best clean anchor (left_idx, re_idx) strictly before the broken seam tail."""
    if len(left_words) < 2 or len(re_words) < 3:
        return None
    min_li = max(0, len(left_words) - 10)
    max_li = len(left_words) - 2  # leave at least 1 left edge word inside splice zone

    # Pass 1: 2-word bigram anchor closest to seam (strongest)
    for li in range(max_li, max(min_li, 1) - 1, -1):
        t_prev = _norm_token(left_words[li - 1]["word"])
        t_cur = _norm_token(left_words[li]["word"])
        if not t_prev or not t_cur:
            continue
        ts_cur = int(left_words[li]["start_ms"])
        best_ri: int | None = None
        best_dt = 10**9
        for ri in range(1, len(re_words) - 1):
            if _norm_token(re_words[ri - 1]["word"]) == t_prev and _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 350 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return li, best_ri

    # Pass 2: 1-word anchor with tight timestamp match before seam
    for li in range(max_li, min_li - 1, -1):
        t_cur = _norm_token(left_words[li]["word"])
        ts_cur = int(left_words[li]["start_ms"])
        if not t_cur or ts_cur > seam_ms - 180:
            continue
        best_ri = None
        best_dt = 10**9
        for ri in range(0, len(re_words) - 1):
            if _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 250 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return li, best_ri
    return None


def _find_right_anchor(
    right_words: list[dict[str, Any]],
    re_words: list[dict[str, Any]],
    seam_ms: int,
    min_ri: int,
) -> tuple[int, int] | None:
    """Find best clean anchor (right_idx, re_idx) strictly after the broken seam head."""
    if len(right_words) < 2 or len(re_words) < 3:
        return None
    max_rj = min(len(right_words) - 1, 10)

    # Pass 1: 2-word bigram anchor closest to seam (strongest)
    for rj in range(1, max_rj):
        t_cur = _norm_token(right_words[rj]["word"])
        t_nxt = _norm_token(right_words[rj + 1]["word"])
        if not t_cur or not t_nxt:
            continue
        ts_cur = int(right_words[rj]["start_ms"])
        best_ri: int | None = None
        best_dt = 10**9
        for ri in range(max(min_ri + 1, 1), len(re_words) - 1):
            if _norm_token(re_words[ri]["word"]) == t_cur and _norm_token(re_words[ri + 1]["word"]) == t_nxt:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 350 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return rj, best_ri

    # Pass 2: 1-word anchor with tight timestamp match after seam
    for rj in range(1, min(len(right_words), 10)):
        t_cur = _norm_token(right_words[rj]["word"])
        ts_cur = int(right_words[rj]["start_ms"])
        if not t_cur or ts_cur < seam_ms + 180:
            continue
        best_ri = None
        best_dt = 10**9
        for ri in range(min_ri + 1, len(re_words)):
            if _norm_token(re_words[ri]["word"]) == t_cur:
                dt = abs(int(re_words[ri]["start_ms"]) - ts_cur)
                if dt <= 250 and dt < best_dt:
                    best_dt = dt
                    best_ri = ri
        if best_ri is not None:
            return rj, best_ri
    return None


def _local_re_asr_seam(
    audio_f32: np.ndarray,
    m: Any,
    left_words: list[dict[str, Any]],
    right_words: list[dict[str, Any]],
    seg_meta_left: dict[str, Any],
    seg_meta_right: dict[str, Any],
    *,
    sample_rate: int = 16000,
    half_window_ms: int = 2500,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], bool]:
    """Re-transcribe a +-2.5s (~5s) slice around a broken seam (no VAD) and splice on clean anchors."""
    from onnx_asr.utils import pad_list

    n_samples = len(audio_f32)
    dur_ms = int(round(n_samples * 1000.0 / sample_rate))
    seam_ms = int(seg_meta_left.get("core_end_ms") or ((int(left_words[-1]["end_ms"]) + int(right_words[0]["start_ms"])) // 2))
    slice_start_ms = max(0, seam_ms - half_window_ms)
    slice_end_ms = min(dur_ms, seam_ms + half_window_ms)
    if slice_end_ms - slice_start_ms < 1500:
        return left_words, right_words, False

    s_samp = int(round(slice_start_ms * sample_rate / 1000.0))
    e_samp = min(n_samples, int(round(slice_end_ms * sample_rate / 1000.0)))
    slice_f32 = np.ascontiguousarray(audio_f32[s_samp:e_samp], dtype=np.float32)

    try:
        res = next(m.asr.recognize_batch(*pad_list([slice_f32]), need_logprobs="yes"))
    except Exception:
        return left_words, right_words, False

    re_words = _tokens_to_words(
        list(res.tokens or []),
        list(res.timestamps or []),
        list(res.logprobs) if res.logprobs is not None else None,
        seg_start_s=s_samp / float(sample_rate),
        seg_end_ms=slice_end_ms,
        asr_segment_id=int(seg_meta_left["asr_segment_id"]),
    )
    if len(re_words) < 4:
        return left_words, right_words, False

    left_anchor = _find_left_anchor(left_words, re_words, seam_ms)
    if left_anchor is None:
        return left_words, right_words, False
    li, ri_l = left_anchor

    right_anchor = _find_right_anchor(right_words, re_words, seam_ms, min_ri=ri_l)
    if right_anchor is None:
        return left_words, right_words, False
    rj, ri_r = right_anchor

    if ri_r <= ri_l + 1:
        # Empty replacement bridge only valid if orig_mid was purely a tiny 1-word duplicate
        orig_mid = left_words[li + 1 :] + right_words[:rj]
        if len(orig_mid) > 1:
            return left_words, right_words, False
        new_mid: list[dict[str, Any]] = []
    else:
        orig_mid = left_words[li + 1 :] + right_words[:rj]
        new_mid = re_words[ri_l + 1 : ri_r]

    # Sanity checks so a bad match can NEVER corrupt the transcript
    if len(orig_mid) > 16 or len(new_mid) > max(12, len(orig_mid) + 6):
        return left_words, right_words, False
    if len(orig_mid) >= 6 and len(new_mid) < max(2, int(len(orig_mid) * 0.5)):
        return left_words, right_words, False
    if new_mid:
        if int(new_mid[0]["start_ms"]) < int(left_words[li]["start_ms"]) - 80:
            return left_words, right_words, False
        if int(new_mid[-1]["end_ms"]) > int(right_words[rj]["end_ms"]) + 180:
            return left_words, right_words, False

    left_seg_id = int(seg_meta_left["asr_segment_id"])
    right_seg_id = int(seg_meta_right["asr_segment_id"])
    new_left_bridge: list[dict[str, Any]] = []
    new_right_bridge: list[dict[str, Any]] = []
    for w in new_mid:
        w_copy = dict(w)
        w_copy["edge_flags"] = list(w.get("edge_flags") or [])
        _append_edge_flag(w_copy, "local_re_asr")
        if int(w_copy["start_ms"]) < seam_ms:
            w_copy["asr_segment_id"] = left_seg_id
            new_left_bridge.append(w_copy)
        else:
            w_copy["asr_segment_id"] = right_seg_id
            new_right_bridge.append(w_copy)

    # Keep anchor punctuation/casing consistent if re_asr fixed a stray cap right at the anchor
    new_right_tail = [dict(w) for w in right_words[rj:]]
    if new_right_tail:
        re_anchor_w = str(re_words[ri_r]["word"])
        orig_anchor_w = str(new_right_tail[0]["word"])
        if _norm_token(re_anchor_w) == _norm_token(orig_anchor_w) and re_anchor_w[0].islower() and orig_anchor_w[0].isupper():
            new_right_tail[0]["word"] = re_anchor_w

    spliced_left = left_words[: li + 1] + new_left_bridge
    spliced_right = new_right_bridge + new_right_tail
    return spliced_left, spliced_right, True
