"""BGM mixing, strict single-line/bilingual ASS & SRT generation, FFmpeg render, editable cues, and review HTML."""

from __future__ import annotations

import difflib
import html
import logging
import math
import re
import threading
import warnings
from pathlib import Path
from typing import Any

from .config import AudioMixConfig
from .utils import (
    ensure_dir,
    escape_ffmpeg_filter_path,
    ffmpeg_seek_window_args,
    ffprobe_media,
    ms_to_ass_time,
    ms_to_hms,
    ms_to_srt_time,
    read_json,
    run_cmd,
    write_json,
)

# ---------------------------------------------------------------------------
# Module-level singletons (jieba POS tagger + video encoder probe cache)
# ---------------------------------------------------------------------------

_JIEBA_PSEG: Any = None
_JIEBA_LOCK = threading.Lock()


def _get_jieba_posseg() -> Any:
    """Lazily import & initialize jieba.posseg once per process (thread-safe singleton)."""
    global _JIEBA_PSEG
    if _JIEBA_PSEG is not None:
        return _JIEBA_PSEG
    with _JIEBA_LOCK:
        if _JIEBA_PSEG is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=SyntaxWarning)
                import jieba
                import jieba.posseg as pseg

            jieba.setLogLevel(logging.WARNING)
            jieba.initialize()
            _JIEBA_PSEG = pseg
    return _JIEBA_PSEG

# ---------------------------------------------------------------------------
# Audio mixing (with optional BGM auto-mode resolution via bgm_profile)
# ---------------------------------------------------------------------------


def build_audio_mix_filtergraph(
    effective_mode: str,
    audio_config: AudioMixConfig,
    *,
    trim_duration_s: float | None = None,
) -> str:
    """Build an FFmpeg audio filter graph without filesystem or process effects.

    Dub-only graphs are used with -af and a single dub input. Mixed graphs use
    input 0 for original audio or the instrumental stem and input 1 for the dub.
    """
    cfg = audio_config
    dub_gain = f"volume={cfg.dub_weight}," if cfg.dub_weight != 1.0 else ""
    loudnorm = f"loudnorm=I={cfg.target_lufs}:TP=-1.5:LRA=11"
    if effective_mode == "none" or (effective_mode == "duck-original" and cfg.orig_weight <= 0):
        return dub_gain + loudnorm
    if effective_mode not in ("duck-original", "separate-cpu"):
        raise ValueError(f"Unsupported bgm_mode: {effective_mode}")
    original = effective_mode == "duck-original"
    label = "orig" if original else "bgm"
    weight = cfg.orig_weight if original else cfg.bgm_weight
    trim_chain = (
        f"atrim=0:{trim_duration_s:.6f},asetpts=PTS-STARTPTS,"
        if (original and trim_duration_s is not None and trim_duration_s > 0)
        else ""
    )
    vocal_eq = (
        f"equalizer=f=1800:t=q:w=1.2:g={cfg.orig_vocal_cut_db},"
        if original and cfg.orig_vocal_cut_db < 0 else ""
    )
    return (
        f"[0:a]aresample=48000,{trim_chain}aformat=channel_layouts=stereo,{vocal_eq}volume={weight}[{label}];"
        f"[1:a]{dub_gain}asplit=2[dub_main][dub_det];"
        f"[{label}][dub_det]sidechaincompress=threshold={cfg.duck_threshold}:"
        f"ratio={cfg.duck_ratio}:attack={cfg.duck_attack_ms}:release={cfg.duck_release_ms}:"
        f"knee={cfg.duck_knee}[bg_ducked];"
        f"[bg_ducked][dub_main]amix=inputs=2:duration=first:normalize=0,{loudnorm}[out]"
    )


def mix_audio(
    *,
    source_video: Path,
    dub_master_wav: Path,
    out_wav: Path,
    bgm_mode: str = "none",
    stem_wav: Path | None = None,
    bgm_profile: dict[str, Any] | None = None,
    audio_config: AudioMixConfig | None = None,
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
) -> Path:
    """Mix dubbed voice track with optional BGM/original ducking and broadcast loudnorm."""
    ensure_dir(out_wav.parent)
    cfg = audio_config or AudioMixConfig()

    effective_mode = bgm_mode
    if effective_mode == "auto":
        effective_mode = str((bgm_profile or {}).get("recommended_mode") or "none")

    direct_seek = (
        effective_mode == "duck-original"
        and source_start_ms is not None
        and source_duration_ms is not None
    )
    trim_dur_s = (max(1, int(source_duration_ms)) / 1000.0) if direct_seek else None
    filtergraph = build_audio_mix_filtergraph(
        effective_mode, cfg, trim_duration_s=trim_dur_s
    )
    if effective_mode == "none" or (effective_mode == "duck-original" and cfg.orig_weight <= 0):
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-i",
                str(dub_master_wav),
                "-af",
                filtergraph,
                "-ac",
                "2",
                "-ar",
                "48000",
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ]
        )
        return out_wav

    if effective_mode == "separate-cpu":
        if not stem_wav or not stem_wav.exists():
            raise RuntimeError(
                "bgm_mode='separate-cpu' requires a pre-separated instrumental stem (bgm_stem.wav) "
                "produced by an isolated CPU MDX separator; refusing to silently fake separation."
            )
    input0_args = (
        [
            *ffmpeg_seek_window_args(source_start_ms, source_duration_ms),
            "-vn",
            "-i",
            str(source_video),
        ]
        if direct_seek
        else ["-i", str(stem_wav if effective_mode == "separate-cpu" else source_video)]
    )
    run_cmd(
        [
            "ffmpeg", "-y", "-hide_banner",
            *input0_args,
            "-i", str(dub_master_wav),
            "-filter_complex", filtergraph, "-map", "[out]",
            "-ac", "2", "-ar", "48000", "-c:a", "pcm_s16le", str(out_wav),
        ]
    )
    return out_wav


# ---------------------------------------------------------------------------
# Width measurement & strict single-line subtitle splitting
# ---------------------------------------------------------------------------

_WEAK_TRAIL_PUNCT_RE = re.compile(r"[。，、；：,;\s]+$")
_WEAK_LEAD_PUNCT_RE = re.compile(r"^[，、；,;。\s]+")
_TRAIL_ELLIPSIS_RE = re.compile(r"(?:…+|\.{3,})+\s*$")
_HAS_ELLIPSIS_RE = re.compile(r"(?:…|\.{3,})")
_CLOSING_CHARS = set("，。！？；、：,.;:!?）)】]》”’\"'}")
_OPENING_CHARS = set("（(【[《“‘{")
_ZH_PARTICLE_STARTS = set("的了着过得地们吗呢吧呀啊嘛个")
_ZH_DANGLING_ENDS = set("很太更最都也就还再把被让给向从跟和与或及每几多带将对往")
_ZH_TRANSITIVE_LEAD_VERBS = {
    "带",
    "把",
    "被",
    "将",
    "让",
    "叫",
    "使",
    "给",
    "对",
    "向",
    "往",
    "从",
    "在",
    "进行",
    "成为",
    "提供",
    "展示",
    "拥有",
    "使用",
    "聚焦",
    "回顾",
    "提出",
    "打造",
    "构建",
    "实现",
    "完成",
    "作为",
    "属于",
    "需要",
    "想要",
    "准备",
    "打算",
    "可以",
    "能够",
    "必须",
    "应该",
    "会",
    "要",
    "想",
    "去",
    "来",
    "看",
    "做",
    "写",
    "演示",
    "介绍",
    "讲解",
    "分享",
    "拿下",
    "摸清",
}
_ZH_SUBJECT_PRONOUNS = {"大家", "我们", "你们", "他们", "自己"}
_ZH_CLAUSE_STARTERS = {
    "但是",
    "不过",
    "而且",
    "所以",
    "因为",
    "如果",
    "然后",
    "接着",
    "其实",
    "就是",
    "同时",
    "另外",
    "比如",
    "例如",
    "尤其",
    "特别",
    "顺便",
    "最后",
    "总之",
    "并且",
    "或者",
    "以及",
    "还是",
    "而是",
    "也就",
    "从而",
    "进而",
    "甚至",
    "不然",
    "否则",
    "因此",
    "于是",
    "换句",
    "另外",
    "同时",
}
_ZH_CLAUSE_ENDERS = ("的时候", "之后", "以后", "之前", "以前", "的话", "来说", "而言")
_EN_CONJUNCTIONS = {
    "and",
    "but",
    "so",
    "because",
    "which",
    "that",
    "when",
    "while",
    "where",
    "although",
    "however",
    "then",
    "or",
}
_EN_DANGLING_TAILS = {
    "a",
    "an",
    "the",
    "to",
    "of",
    "in",
    "on",
    "for",
    "with",
    "by",
    "at",
    "from",
    "my",
    "your",
    "our",
    "their",
    "this",
    "these",
    "those",
    "and",
    "or",
    "but",
}


def _char_width(ch: str) -> float:
    return 1.0 if ord(ch) > 127 else 0.55


def _text_width(text: str) -> float:
    return sum(_char_width(c) for c in text)


def _en_width(text: str) -> float:
    """Measure English line width in ASCII-equivalent characters."""
    return sum(1.8 if ord(c) > 127 else 1.0 for c in text)


def _clean_zh_card_text(text: str) -> str:
    """Clean single-line ZH display text: collapse whitespace, strip weak edge punctuation."""
    s = re.sub(r"[\r\n]+", " ", text)
    s = s.replace("\\N", " ").replace("\\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = _WEAK_LEAD_PUNCT_RE.sub("", s)
    s = _WEAK_TRAIL_PUNCT_RE.sub("", s)
    return s.strip()


def _clean_en_card_text(text: str) -> str:
    """Clean single-line EN display text: collapse whitespace, strip embedded line breaks."""
    s = re.sub(r"[\r\n]+", " ", text)
    s = s.replace("\\N", " ").replace("\\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def wrap_zh_subtitle(text: str, max_width: float = 20.0) -> str:
    """Legacy 2-line wrapper retained for backward compatibility; generate_subtitles uses strict single-line cards."""
    s = _clean_zh_card_text(text)
    if _text_width(s) <= max_width:
        return s

    mid = len(s) / 2.0
    best_i = None
    best_score = 1e9
    for i in range(max(2, int(len(s) * 0.25)), min(len(s) - 2, int(len(s) * 0.78))):
        ch = s[i]
        left = s[: i + 1].strip()
        right = s[i + 1 :].strip()
        if not left or not right or len(right) <= 2:
            continue
        if ch in "，、；：！？,;: ":
            dist = abs(i - mid) + abs(_text_width(left) - _text_width(right)) * 0.6
            if dist < best_score:
                best_score = dist
                best_i = i

    if best_i is not None:
        left = s[: best_i + 1].rstrip("，、；：,;: ")
        right = s[best_i + 1 :].strip()
        return f"{left}\\N{right}"

    acc = 0.0
    target = _text_width(s) / 2.0
    split_at = len(s) // 2
    for i, ch in enumerate(s):
        acc += _char_width(ch)
        if acc >= target:
            split_at = i + 1
            break
    while (
        split_at < len(s) - 1
        and s[split_at - 1].isascii()
        and s[split_at - 1].isalnum()
        and s[split_at].isascii()
        and s[split_at].isalnum()
    ):
        split_at += 1
    if split_at >= len(s) - 1:
        split_at = len(s) // 2
    return f"{s[:split_at].strip()}\\N{s[split_at:].strip()}"


def _is_alignable_char(ch: str) -> bool:
    return ch.isalnum() or ("\u4e00" <= ch <= "\u9fff")


def _normalize_word_boundaries(
    raw_wbs: list[dict[str, Any]] | None,
    actual_start_ms: int,
    actual_end_ms: int,
) -> list[dict[str, Any]]:
    """Sanitize chunk-absolute TTS word_boundaries into monotonic entries within the cue span."""
    if not raw_wbs:
        return []
    out: list[dict[str, Any]] = []
    for wb in raw_wbs:
        if not isinstance(wb, dict):
            continue
        tok = str(wb.get("text") or wb.get("word") or "").strip()
        if not tok:
            continue
        if "start_ms" in wb:
            s_ms = int(round(float(wb["start_ms"])))
            e_ms = int(round(float(wb.get("end_ms", s_ms + int(wb.get("duration_ms", 40))))))
        elif "offset_ms" in wb:
            s_ms = int(round(float(wb["offset_ms"])))
            e_ms = s_ms + int(round(float(wb.get("duration_ms", 40))))
        else:
            continue
        s_ms = max(actual_start_ms, min(actual_end_ms, s_ms))
        e_ms = max(s_ms, min(actual_end_ms, e_ms))
        out.append({"text": tok, "start_ms": s_ms, "end_ms": e_ms})
    out.sort(key=lambda x: (x["start_ms"], x["end_ms"]))
    return out


def _match_word_boundaries_to_text(
    text: str,
    word_boundaries: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    """Align TTS word_boundaries sequentially onto character spans in `text`.

    Returns (anchors, coverage_ratio) where each anchor has:
      raw_start, raw_end, start_ms, end_ms, text
    """
    if not text or not word_boundaries:
        return [], 0.0

    norm_chars: list[tuple[int, str]] = [
        (idx, ch.lower()) for idx, ch in enumerate(text) if _is_alignable_char(ch)
    ]
    if not norm_chars:
        return [], 0.0
    norm_str = "".join(ch for _, ch in norm_chars)
    total_norm = len(norm_str)

    anchors: list[dict[str, Any]] = []
    nc_pos = 0
    matched_chars = 0

    for wb in word_boundaries:
        tok = "".join(ch.lower() for ch in wb["text"] if _is_alignable_char(ch))
        if not tok:
            continue
        window_end = min(total_norm, nc_pos + max(24, len(tok) * 4))
        off = norm_str.find(tok, nc_pos, window_end)
        if off == -1:
            # Try matching individual characters if a multi-char token contains minor normalization differences
            if len(tok) >= 2:
                head = norm_str.find(tok[0], nc_pos, min(total_norm, nc_pos + 12))
                if head != -1 and head + len(tok) <= total_norm:
                    # Accept partial match only if >= 50% chars align in order
                    sub = norm_str[head : head + len(tok)]
                    same = sum(1 for a, b in zip(tok, sub) if a == b)
                    if same * 2 >= len(tok):
                        off = head
        if off == -1:
            continue

        match_end_nc = min(total_norm, off + len(tok))
        raw_start = norm_chars[off][0]
        raw_end = norm_chars[match_end_nc - 1][0] + 1
        anchors.append(
            {
                "raw_start": raw_start,
                "raw_end": raw_end,
                "start_ms": wb["start_ms"],
                "end_ms": wb["end_ms"],
                "text": wb["text"],
            }
        )
        matched_chars += match_end_nc - off
        nc_pos = match_end_nc

    coverage = matched_chars / max(1, total_norm)
    return anchors, coverage


def _is_forbidden_zh_cut(s: str, i: int, *, allow_ascii_punct_split: bool = False) -> bool:
    """Check whether index `i` is a disallowed split point inside `s`."""
    if i <= 0 or i >= len(s):
        return True
    prev_ch = s[i - 1]
    next_ch = s[i]
    if next_ch.isspace() or next_ch in _CLOSING_CHARS:
        return True
    if prev_ch in _OPENING_CHARS:
        return True
    # Never cut inside an ASCII alphanumeric word or number
    if prev_ch.isascii() and prev_ch.isalnum() and next_ch.isascii() and next_ch.isalnum():
        return True
    # Keep contractions, decimals, snake_case, and hyphenated identifiers intact unless forced
    connectors = "'." if allow_ascii_punct_split else "'._-/"
    if (
        prev_ch in connectors
        and i >= 2
        and s[i - 2].isascii()
        and s[i - 2].isalnum()
        and next_ch.isascii()
        and next_ch.isalnum()
    ):
        return True
    if (
        next_ch in connectors
        and i + 1 < len(s)
        and prev_ch.isascii()
        and prev_ch.isalnum()
        and s[i + 1].isascii()
        and s[i + 1].isalnum()
    ):
        return True
    return False


def _build_zh_pos_info(s: str) -> dict[str, Any]:
    """Run lightweight jieba POS tagging to expose exact word boundaries & syntactic cohesion."""
    word_ends: set[int] = set()
    left_tok: dict[int, tuple[str, str]] = {}
    right_tok: dict[int, tuple[str, str]] = {}

    cursor = 0
    tokens: list[tuple[int, int, str, str]] = []
    for pair in _get_jieba_posseg().cut(s):
        w = pair.word
        f = pair.flag
        start = cursor
        end = start + len(w)
        cursor = end
        tokens.append((start, end, w, f))
        if not w.isspace():
            word_ends.add(end)

    # Map every cut point i to its nearest non-space left and right POS token
    non_space = [t for t in tokens if not t[2].isspace()]
    for idx, (st, ed, w, f) in enumerate(non_space):
        left_tok[ed] = (w, f)
        right_tok[st] = (w, f)
        if idx + 1 < len(non_space):
            nxt_st, _, nxt_w, nxt_f = non_space[idx + 1]
            # Cover whitespace gap between adjacent tokens
            for pos in range(ed, nxt_st + 1):
                left_tok.setdefault(pos, (w, f))
                right_tok.setdefault(pos, (nxt_w, nxt_f))

    return {"word_ends": word_ends, "left_tok": left_tok, "right_tok": right_tok}


def _zh_cut_cost(
    s: str,
    i: int,
    wb_end_set: set[int],
    wb_pause_set: set[int] | None = None,
    pos_info: dict[str, Any] | None = None,
) -> float:
    """Score syntactic + acoustic quality of splitting `s` at index `i` (lower is better)."""
    left_stripped = s[:i].rstrip()
    prev_ch = left_stripped[-1] if left_stripped else ""
    next_ch = s[i] if i < len(s) else ""
    cost = 0.0

    is_punct = False
    if prev_ch in "。！？!?":
        cost -= 20.0
        is_punct = True
    elif prev_ch in "，；：,;:":
        cost -= 16.0
        is_punct = True
    elif prev_ch == "、":
        cost -= 9.0
        is_punct = True
    elif s[i - 1].isspace():
        cost -= 3.5
    elif prev_ch and next_ch and (prev_ch.isascii() != next_ch.isascii()):
        cost -= 2.5
    else:
        cost += 2.5

    if i in wb_end_set or len(left_stripped) in wb_end_set:
        cost -= 4.5
    if wb_pause_set and (i in wb_pause_set or len(left_stripped) in wb_pause_set):
        cost -= 7.5

    if not is_punct:
        if pos_info:
            word_ends = pos_info["word_ends"]
            if i not in word_ends and len(left_stripped) not in word_ends:
                # Strongly forbid splitting inside a Chinese word (e.g. 开发|流程, 人工|审查)
                cost += 32.0
            lt = pos_info["left_tok"].get(i) or pos_info["left_tok"].get(len(left_stripped))
            rt = pos_info["right_tok"].get(i)
            if lt and rt:
                lw, lf = lt
                rw, rf = rt
                # Prevent splitting verb + direct object / modifier + head (e.g. 带|大家, 长期|使用, 开发|流程, 全球|Star, Star|数, walkthrough|里)
                if lw in _ZH_TRANSITIVE_LEAD_VERBS and (rf.startswith(("n", "r", "v", "eng", "m", "a", "d", "t")) or rw in _ZH_SUBJECT_PRONOUNS):
                    cost += 18.0
                if lf in ("n", "vn", "a", "an", "b", "nz", "ns", "nt", "eng") and (
                    rf in ("n", "vn", "nz", "eng", "x") or (rf == "f" and len(rw) == 1)
                ):
                    cost += 15.0
                if lf in ("p", "c", "b", "u", "uj", "ud", "uv", "uz", "ug"):
                    cost += 16.0
                elif lf == "ul":
                    cost += 3.5
                elif lf in ("m", "q", "mq") and not rf.startswith(("r", "c")):
                    cost += 16.0
                elif lf in ("d", "t", "ad") and rf.startswith(("v", "a", "d")):
                    cost += 15.0
                elif lf == "r" and lw in ("我", "你", "他", "她", "它", "我们", "你们", "他们", "这", "那", "这个", "那个", "这些", "那些", "其") and rf.startswith(("n", "v", "u", "t", "d", "a", "m", "q", "eng")):
                    cost += 16.0
                if rf.startswith(("u", "y")) or rw in _ZH_PARTICLE_STARTS:
                    cost += 22.0
                if lw in ("的", "地", "得"):
                    cost += 9.5
                # Reward natural predicate / complement boundaries (e.g. 展示一下 | 我平时的..., 流程 | 是什么样的)
                if lw in ("一下", "一遍", "一次"):
                    cost -= 4.0
                if rw in ("是", "就是", "才是", "不是", "将会", "能够", "可以") and lf.startswith(("n", "r")):
                    cost -= 5.5
                # Only reward subject pronouns when starting a fresh clause, not right after a verb/prep
                if rw in _ZH_SUBJECT_PRONOUNS and lf not in ("v", "p", "d", "u", "c"):
                    cost -= 2.5

        if next_ch in _ZH_PARTICLE_STARTS:
            cost += 12.0
        if prev_ch in _ZH_DANGLING_ENDS:
            cost += 8.0
        if s[i : i + 2] in _ZH_CLAUSE_STARTERS:
            cost -= 5.0
        if any(left_stripped.endswith(end) for end in _ZH_CLAUSE_ENDERS):
            cost -= 5.5

    return cost


def _split_zh_segments(
    raw_zh: str,
    *,
    max_zh_width: float = 18.5,
    min_zh_width: float = 4.0,
    wb_end_set: set[int] | None = None,
    wb_pause_set: set[int] | None = None,
) -> list[tuple[int, int, str]]:
    """Split normalized ZH string into globally balanced, POS-safe single-line segments.

    Returns list of (char_start, char_end, cleaned_display_text).
    """
    s = re.sub(r"[\r\n]+", " ", raw_zh)
    s = s.replace("\\N", " ").replace("\\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    if not s:
        return []

    full_clean = _clean_zh_card_text(s)
    if not full_clean:
        return []
    total_w = _text_width(full_clean)
    if total_w <= max_zh_width:
        return [(0, len(s), full_clean)]

    wb_ends = wb_end_set or set()
    wb_pauses = wb_pause_set or set()
    pos_info = _build_zh_pos_info(s)
    est_cards = max(2, math.ceil(total_w / min(14.5, max_zh_width)))
    ideal_w = min(max_zh_width - 1.5, max(8.5, total_w / est_cards))
    enforce_min = total_w >= (min_zh_width * 2.0)

    def _run_dp(*, allow_ascii_punct_split: bool, hard_cap: float) -> list[tuple[int, int, str]] | None:
        pts = [0] + [
            i for i in range(1, len(s)) if not _is_forbidden_zh_cut(s, i, allow_ascii_punct_split=allow_ascii_punct_split)
        ] + [len(s)]
        m = len(pts)
        inf = 1e18
        dp = [inf] * m
        prev = [-1] * m
        dp[0] = 0.0

        for b_idx in range(1, m):
            b = pts[b_idx]
            cut_cost = _zh_cut_cost(s, b, wb_ends, wb_pauses, pos_info) if b < len(s) else 0.0
            for a_idx in range(b_idx - 1, -1, -1):
                if dp[a_idx] >= inf * 0.5:
                    continue
                a = pts[a_idx]
                seg_disp = _clean_zh_card_text(s[a:b])
                if not seg_disp:
                    continue
                w = _text_width(seg_disp)
                if w > hard_cap:
                    if w > hard_cap + 2.5:
                        break
                    continue

                seg_cost = 12.0 + 0.06 * ((w - ideal_w) ** 2) + cut_cost
                if enforce_min and w < min_zh_width:
                    seg_cost += 10000.0 + (min_zh_width - w) * 500.0
                elif w < 5.5:
                    seg_cost += (5.5 - w) * 1.5

                cand = dp[a_idx] + seg_cost
                if cand < dp[b_idx]:
                    dp[b_idx] = cand
                    prev[b_idx] = a_idx

        if dp[-1] >= inf * 0.5:
            return None

        spans: list[tuple[int, int, str]] = []
        cur = m - 1
        while cur > 0:
            p = prev[cur]
            a, b = pts[p], pts[cur]
            disp = _clean_zh_card_text(s[a:b])
            if disp:
                spans.append((a, b, disp))
            cur = p
        spans.reverse()
        return spans

    # 1. Strict pass: <= max_zh_width, keeping English/code tokens intact
    res = _run_dp(allow_ascii_punct_split=False, hard_cap=max_zh_width)
    if res:
        return res

    # 2. Relaxed pass: allow breaking very long URLs/identifiers at '/', '-', '_'
    res = _run_dp(allow_ascii_punct_split=True, hard_cap=max_zh_width)
    if res:
        return res

    # 3. Last-resort fallback for an indivisible super-long token: cut cleanly by width
    spans: list[tuple[int, int, str]] = []
    start = 0
    while start < len(s):
        acc = 0.0
        end = start
        while end < len(s):
            cw = _char_width(s[end])
            if end > start and acc + cw > max_zh_width:
                break
            acc += cw
            end += 1
        if end == start:
            end = start + 1
        disp = _clean_zh_card_text(s[start:end])
        if disp:
            spans.append((start, end, disp))
        start = end
    return spans or [(0, len(s), full_clean)]


def _assign_segment_timings(
    segments: list[tuple[int, int, str]],
    *,
    actual_start_ms: int,
    actual_end_ms: int,
    anchors: list[dict[str, Any]],
    anchor_coverage: float,
) -> tuple[list[tuple[int, int]], str]:
    """Map each ZH segment to exact [start_ms, end_ms] via word_boundaries or proportional width fallback."""
    n = len(segments)
    speech_end_ms = max(actual_start_ms + 250, actual_end_ms)
    if n == 1:
        return [(actual_start_ms, speech_end_ms)], (
            "word_boundaries" if anchors and anchor_coverage >= 0.45 else "proportional"
        )

    widths = [max(1.0, _text_width(seg[2])) for seg in segments]

    def _proportional_windows(t_start: int, t_end: int, ws: list[float]) -> list[tuple[int, int]]:
        dur = max(len(ws) * 120, t_end - t_start)
        total = max(1.0, sum(ws))
        acc = 0.0
        out: list[tuple[int, int]] = []
        for idx, w in enumerate(ws):
            s_ms = t_start + int(round(dur * acc / total))
            acc += w
            e_ms = t_end if idx == len(ws) - 1 else t_start + int(round(dur * acc / total))
            out.append((s_ms, max(s_ms + 80, e_ms)))
        return out

    used_wb = False
    raw_windows: list[tuple[int, int]] = []

    if len(anchors) >= 2 and anchor_coverage >= 0.45:
        per_seg: list[list[dict[str, Any]]] = [[] for _ in range(n)]
        for anc in anchors:
            mid = (anc["raw_start"] + anc["raw_end"]) / 2.0
            assigned = n - 1
            for idx, (a, b, _) in enumerate(segments):
                if a <= mid < b:
                    assigned = idx
                    break
            else:
                # Pick closest segment boundary if anchor fell on stripped edge punctuation
                assigned = min(range(n), key=lambda idx: abs(mid - (segments[idx][0] + segments[idx][1]) / 2.0))
            per_seg[assigned].append(anc)

        if sum(1 for grp in per_seg if grp) >= max(2, (n + 1) // 2):
            used_wb = True
            starts: list[int | None] = [None] * n
            ends: list[int | None] = [None] * n

            for idx, grp in enumerate(per_seg):
                if grp:
                    starts[idx] = grp[0]["start_ms"]
                    ends[idx] = grp[-1]["end_ms"]

            starts[0] = actual_start_ms
            ends[-1] = speech_end_ms

            # Interpolate any gap segments that had no directly matched word_boundaries
            idx = 0
            while idx < n:
                if starts[idx] is not None and ends[idx] is not None:
                    idx += 1
                    continue
                run_start = idx
                while idx < n and (starts[idx] is None or ends[idx] is None):
                    idx += 1
                run_end = idx  # exclusive
                t_lo = ends[run_start - 1] if run_start > 0 and ends[run_start - 1] is not None else actual_start_ms
                t_hi = starts[run_end] if run_end < n and starts[run_end] is not None else speech_end_ms
                t_hi = max(t_lo + (run_end - run_start) * 120, t_hi)
                interp = _proportional_windows(t_lo, t_hi, widths[run_start:run_end])
                for offset, (is_ms, ie_ms) in enumerate(interp):
                    k = run_start + offset
                    if starts[k] is None:
                        starts[k] = is_ms
                    if ends[k] is None:
                        ends[k] = ie_ms

            raw_windows = [
                (int(starts[k] if starts[k] is not None else actual_start_ms), int(ends[k] if ends[k] is not None else speech_end_ms))
                for k in range(n)
            ]

    if not used_wb:
        raw_windows = _proportional_windows(actual_start_ms, speech_end_ms, widths)

    # Enforce strict monotonic ordering and >= 30ms separation between consecutive cards within the cue
    fixed: list[list[int]] = [[w[0], w[1]] for w in raw_windows]
    fixed[0][0] = actual_start_ms
    fixed[-1][1] = max(fixed[-1][0] + 120, speech_end_ms)

    for k in range(n - 1):
        s_cur, e_cur = fixed[k]
        s_nxt, e_nxt = fixed[k + 1]
        # Ensure next card starts cleanly after current card start
        min_nxt_start = s_cur + 150
        if s_nxt < min_nxt_start:
            s_nxt = min_nxt_start
        # Clamp within cue speech window so remaining cards still have room
        max_nxt_start = max(min_nxt_start, speech_end_ms - (n - 1 - k) * 150)
        if s_nxt > max_nxt_start:
            s_nxt = max_nxt_start
        fixed[k + 1][0] = s_nxt
        if e_nxt < s_nxt + 120:
            fixed[k + 1][1] = min(speech_end_ms, s_nxt + 120)

        # Card k ends at most 30ms before card k+1 starts (preserving natural pause if already >= 30ms)
        target_end = min(e_cur, s_nxt - 30)
        if target_end < s_cur + 100:
            target_end = max(s_cur + 80, s_nxt - 30)
        fixed[k][1] = min(target_end, s_nxt)

    fixed[-1][1] = max(fixed[-1][0] + 120, speech_end_ms)
    return [(int(a), int(b)) for a, b in fixed], ("word_boundaries" if used_wb else "proportional")


def _norm_en_token(tok: str) -> str:
    return re.sub(r"[^a-z0-9']+", "", tok.lower())


def _align_en_tokens_with_asr_words(
    en_tokens: list[str],
    asr_words: list[dict[str, Any]],
) -> list[tuple[int, int]] | None:
    """Align cleaned EN tokens onto ASR word timestamps using SequenceMatcher.

    Returns per-token (start_ms, end_ms) list when ASR words match `en_clean` well, else None.
    """
    if not en_tokens or not asr_words:
        return None
    asr_norm: list[str] = []
    asr_times: list[tuple[int, int]] = []
    for w in asr_words:
        if not isinstance(w, dict):
            continue
        tok = str(w.get("word") or w.get("text") or "").strip()
        if not tok:
            continue
        s_ms = int(round(float(w.get("start_ms", 0))))
        e_ms = max(s_ms + 20, int(round(float(w.get("end_ms", s_ms + 40)))))
        asr_norm.append(_norm_en_token(tok))
        asr_times.append((s_ms, e_ms))

    if not asr_norm:
        return None

    en_norm = [_norm_en_token(t) for t in en_tokens]
    matcher = difflib.SequenceMatcher(None, en_norm, asr_norm, autojunk=False)
    if matcher.ratio() < 0.70:
        return None

    times: list[tuple[int, int] | None] = [None] * len(en_tokens)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for off in range(i2 - i1):
                times[i1 + off] = asr_times[j1 + off]
        elif tag == "replace" and (i2 - i1) > 0 and (j2 - j1) > 0:
            span_s = asr_times[j1][0]
            span_e = asr_times[j2 - 1][1]
            count = i2 - i1
            for off in range(count):
                ts = span_s + int(round((span_e - span_s) * off / count))
                te = span_s + int(round((span_e - span_s) * (off + 1) / count))
                times[i1 + off] = (ts, max(ts + 20, te))

    # Fill any inserted tokens via neighbor interpolation
    first_t = asr_times[0][0]
    last_t = asr_times[-1][1]
    idx = 0
    while idx < len(times):
        if times[idx] is not None:
            idx += 1
            continue
        run_s = idx
        while idx < len(times) and times[idx] is None:
            idx += 1
        run_e = idx
        lo = times[run_s - 1][1] if run_s > 0 and times[run_s - 1] is not None else first_t
        hi = times[run_e][0] if run_e < len(times) and times[run_e] is not None else last_t
        hi = max(lo + 20 * (run_e - run_s), hi)
        cnt = run_e - run_s
        for off in range(cnt):
            ts = lo + int(round((hi - lo) * off / cnt))
            te = lo + int(round((hi - lo) * (off + 1) / cnt))
            times[run_s + off] = (ts, max(ts + 20, te))

    return [t if t is not None else (first_t, last_t) for t in times]


def _split_en_proportional_dp(
    en_tokens: list[str],
    durations: list[int],
    *,
    max_en_width: float = 62.0,
) -> list[str]:
    """Split `en_tokens` into `len(durations)` clean single-line slices at clause/space boundaries."""
    n_cards = len(durations)
    n_tok = len(en_tokens)
    if n_cards <= 1:
        return [" ".join(en_tokens)]
    if n_tok == 0:
        return [""] * n_cards
    if n_tok <= n_cards:
        out = list(en_tokens) + [""] * (n_cards - n_tok)
        return out

    total_dur = max(1, sum(max(1, d) for d in durations))
    full_en = " ".join(en_tokens)
    total_w = max(1.0, _en_width(full_en))
    targets = [total_w * (max(1, d) / total_dur) for d in durations]

    # Precompute prefix widths
    tok_w = [_en_width(t) for t in en_tokens]
    pref_w = [0.0] * (n_tok + 1)
    for i, w in enumerate(tok_w):
        pref_w[i + 1] = pref_w[i] + w

    def _slice_width(a: int, b: int) -> float:
        if b <= a:
            return 0.0
        return (pref_w[b] - pref_w[a]) + max(0, b - a - 1)

    def _en_cut_bonus(idx: int) -> float:
        if idx <= 0 or idx >= n_tok:
            return 0.0
        prev_t = en_tokens[idx - 1]
        next_t = en_tokens[idx]
        cost = 0.0
        if prev_t.endswith((".", "?", "!")):
            cost -= 12.0
        elif prev_t.endswith((",", ";", ":")):
            cost -= 8.0
        if _norm_en_token(next_t) in _EN_CONJUNCTIONS:
            cost -= 4.0
        if _norm_en_token(prev_t) in _EN_DANGLING_TAILS and not prev_t.endswith((",", ".", ";", "?", "!")):
            cost += 8.0
        return cost

    inf = 1e18
    # dp[k][j] = min cost to split en_tokens[:j] into k slices
    dp = [[inf] * (n_tok + 1) for _ in range(n_cards + 1)]
    parent = [[-1] * (n_tok + 1) for _ in range(n_cards + 1)]
    dp[0][0] = 0.0

    for k in range(1, n_cards + 1):
        target_w = targets[k - 1]
        min_j = k
        max_j = n_tok - (n_cards - k)
        for j in range(min_j, max_j + 1):
            cut_pen = _en_cut_bonus(j) if k < n_cards else 0.0
            for i in range(k - 1, j):
                if dp[k - 1][i] >= inf * 0.5:
                    continue
                sw = _slice_width(i, j)
                seg_cost = abs(sw - target_w) * 1.0 + cut_pen
                if sw > max_en_width:
                    seg_cost += (sw - max_en_width) * 4.5
                cand = dp[k - 1][i] + seg_cost
                if cand < dp[k][j]:
                    dp[k][j] = cand
                    parent[k][j] = i

    cuts = [n_tok]
    cur = n_tok
    for k in range(n_cards, 0, -1):
        p = parent[k][cur]
        if p < 0:
            # Defensive uniform fallback
            step = max(1, n_tok // n_cards)
            return [
                " ".join(en_tokens[idx * step : (n_tok if idx == n_cards - 1 else (idx + 1) * step)])
                for idx in range(n_cards)
            ]
        cuts.append(p)
        cur = p
    cuts.reverse()
    return [" ".join(en_tokens[cuts[k] : cuts[k + 1]]) for k in range(n_cards)]


def _split_en_for_cards(
    en_clean: str,
    card_windows: list[tuple[int, int]],
    *,
    actual_start_ms: int,
    speech_end_ms: int,
    orig_start_ms: int,
    orig_end_ms: int,
    asr_words: list[dict[str, Any]] | None = None,
    max_en_width: float = 62.0,
) -> list[str]:
    """Align `en_clean` into `len(card_windows)` clean single-line EN cards."""
    n = len(card_windows)
    cleaned = _clean_en_card_text(en_clean)
    if n == 0:
        return []
    if n == 1:
        return [cleaned]
    if not cleaned:
        return [""] * n

    en_tokens = cleaned.split()
    if len(en_tokens) <= n:
        return en_tokens + [""] * (n - len(en_tokens))

    # Path 1: Exact time-window slicing using ASR word timestamps when they match `en_clean`
    tok_times = _align_en_tokens_with_asr_words(en_tokens, asr_words or [])
    if tok_times is not None:
        zh_span = max(1.0, float(speech_end_ms - actual_start_ms))
        en_span_s = min(orig_start_ms, tok_times[0][0])
        en_span_e = max(orig_end_ms, tok_times[-1][1])
        en_span = max(1.0, float(en_span_e - en_span_s))

        # Compute mapped EN boundary timestamps between consecutive ZH cards
        boundaries_en: list[float] = []
        for k in range(n - 1):
            t_zh = (card_windows[k][1] + card_windows[k + 1][0]) / 2.0
            rel = max(0.0, min(1.0, (t_zh - actual_start_ms) / zh_span))
            boundaries_en.append(en_span_s + rel * en_span)

        buckets: list[list[str]] = [[] for _ in range(n)]
        for tok, (ts, te) in zip(en_tokens, tok_times):
            mid = (ts + te) / 2.0
            slot = 0
            while slot < n - 1 and mid >= boundaries_en[slot]:
                slot += 1
            buckets[slot].append(tok)

        # Guarantee no empty EN card when enough tokens exist
        for k in range(n):
            if not buckets[k]:
                # Borrow 1 token from the larger neighbor
                if k > 0 and len(buckets[k - 1]) > 1 and (k == n - 1 or len(buckets[k - 1]) >= len(buckets[k + 1])):
                    buckets[k].append(buckets[k - 1].pop())
                elif k + 1 < n and len(buckets[k + 1]) > 1:
                    buckets[k].append(buckets[k + 1].pop(0))

        # Gentle boundary polish: snap 1 token onto clause punctuation or fix overflow without distorting timing
        for k in range(n - 1):
            left, right = buckets[k], buckets[k + 1]
            if not left or not right:
                continue
            # If right[0] finishes a clause right after the cut, pulling it left keeps punctuation clean
            if len(right) > 1 and right[0].endswith((",", ".", ";", "?", "!")):
                cand_left = " ".join(left + [right[0]])
                if _en_width(cand_left) <= max_en_width:
                    left.append(right.pop(0))
                    continue
            # If left ends on a dangling article/preposition, push it right when right has room
            if (
                len(left) > 1
                and _norm_en_token(left[-1]) in _EN_DANGLING_TAILS
                and not left[-1].endswith((",", ".", ";", "?", "!"))
            ):
                cand_right = " ".join([left[-1]] + right)
                if _en_width(cand_right) <= max_en_width:
                    right.insert(0, left.pop())
                    continue
            # If one side exceeds max_en_width while the neighbor has ample room, rebalance by up to 2 tokens
            for _ in range(2):
                lw = _en_width(" ".join(left))
                rw = _en_width(" ".join(right))
                if lw > max_en_width and len(left) > 1 and rw + _en_width(left[-1]) + 1 <= max_en_width:
                    right.insert(0, left.pop())
                elif rw > max_en_width and len(right) > 1 and lw + _en_width(right[0]) + 1 <= max_en_width:
                    left.append(right.pop(0))
                else:
                    break

        return [" ".join(b) for b in buckets]

    # Path 2: Proportional clause/space splitting aligned to ZH card durations
    durations = [max(100, e - s) for s, e in card_windows]
    return _split_en_proportional_dp(en_tokens, durations, max_en_width=max_en_width)


def split_cue_to_single_line_cards(
    cue: dict[str, Any],
    *,
    next_cue_start_ms: int | None = None,
    max_zh_width: float = 18.5,
    max_en_width: float = 62.0,
    min_zh_width: float = 4.0,
    bilingual: bool = False,
) -> list[dict[str, Any]]:
    """Split one synced cue into 1..N strictly single-line display cards with exact TTS timing & mouth-close hold."""
    raw_zh = str(cue.get("final_zh") or cue.get("zh_initial") or "").strip()
    en_clean = str(cue.get("en_clean") or cue.get("text_en") or "").strip()
    if not raw_zh:
        raw_zh = en_clean
    if not raw_zh:
        return []

    cid = int(cue["id"])
    orig_start_ms = int(cue.get("start_ms", cue.get("actual_start_ms", 0)))
    orig_end_ms = int(cue.get("end_ms", cue.get("actual_end_ms", orig_start_ms + 300)))
    actual_start_ms = int(cue.get("actual_start_ms", orig_start_ms))
    actual_end_ms = max(actual_start_ms + 250, int(cue.get("actual_end_ms", orig_end_ms)))

    # Normalize text consistently so anchor indices match DP indices
    norm_zh = re.sub(r"[\r\n]+", " ", raw_zh)
    norm_zh = norm_zh.replace("\\N", " ").replace("\\n", " ")
    norm_zh = re.sub(r"\s+", " ", norm_zh).strip()
    strip_tail_ellipsis = _is_non_final_group_cue(cue)
    if strip_tail_ellipsis:
        norm_zh = _strip_unwarranted_continuation_ellipsis(norm_zh, en_clean)

    wbs = _normalize_word_boundaries(cue.get("word_boundaries"), actual_start_ms, actual_end_ms)
    anchors, coverage = _match_word_boundaries_to_text(norm_zh, wbs)
    wb_end_set = {a["raw_end"] for a in anchors}
    wb_pause_set: set[int] = set()
    for k in range(len(anchors) - 1):
        if anchors[k + 1]["start_ms"] - anchors[k]["end_ms"] >= 70:
            wb_pause_set.add(anchors[k]["raw_end"])

    segments = _split_zh_segments(
        norm_zh,
        max_zh_width=max_zh_width,
        min_zh_width=min_zh_width,
        wb_end_set=wb_end_set,
        wb_pause_set=wb_pause_set,
    )
    if not segments:
        return []

    card_windows, timing_source = _assign_segment_timings(
        segments,
        actual_start_ms=actual_start_ms,
        actual_end_ms=actual_end_ms,
        anchors=anchors,
        anchor_coverage=coverage,
    )

    # Bilingual EN alignment uses pre-hold speech windows so mouth-close hold doesn't skew EN slicing
    if bilingual:
        en_slices = _split_en_for_cards(
            en_clean,
            card_windows,
            actual_start_ms=actual_start_ms,
            speech_end_ms=actual_end_ms,
            orig_start_ms=orig_start_ms,
            orig_end_ms=orig_end_ms,
            asr_words=cue.get("words"),
            max_en_width=max_en_width,
        )
    else:
        en_slices = [""] * len(segments)

    # Mouth-close hold on the last card: prevent subtitle vanishing while speaker's mouth finishes closing
    last_s, last_e = card_windows[-1]
    if last_e < orig_end_ms:
        hold_cap = min(orig_end_ms, actual_end_ms + 600)
        if next_cue_start_ms is not None:
            hold_cap = min(hold_cap, next_cue_start_ms - 40)
        if hold_cap > last_e:
            last_e = hold_cap

    # Enforce strict non-overlap against the following cue (30ms guard where possible)
    if next_cue_start_ms is not None and last_e > next_cue_start_ms - 30:
        last_e = max(last_s + 120, next_cue_start_ms - 30)
        if last_e > next_cue_start_ms:
            last_e = max(last_s + 60, next_cue_start_ms)
    card_windows[-1] = (last_s, last_e)

    cards: list[dict[str, Any]] = []
    part_count = len(segments)
    for idx, ((_, _, zh_disp), (s_ms, e_ms), en_disp) in enumerate(zip(segments, card_windows, en_slices), 1):
        if strip_tail_ellipsis and idx == part_count:
            zh_disp = _strip_unwarranted_continuation_ellipsis(zh_disp, en_clean)
        cards.append(
            {
                "card_index": idx,
                "cue_id": cid,
                "part_index": idx,
                "part_count": part_count,
                "start_ms": int(s_ms),
                "end_ms": int(e_ms),
                "zh": zh_disp,
                "en": en_disp,
                "zh_width": round(_text_width(zh_disp), 2),
                "en_width": round(_en_width(en_disp), 2) if en_disp else 0.0,
                "timing_source": timing_source,
            }
        )
    return cards


def _strip_unwarranted_continuation_ellipsis(zh_text: str, en_text: str) -> str:
    """Strip unwarranted trailing continuation ellipsis (`……`/`...`) when source EN has no ellipsis."""
    if not zh_text or _HAS_ELLIPSIS_RE.search(en_text or ""):
        return zh_text
    if not _TRAIL_ELLIPSIS_RE.search(zh_text):
        return zh_text
    cleaned = _TRAIL_ELLIPSIS_RE.sub("", zh_text).strip()
    cleaned = _WEAK_TRAIL_PUNCT_RE.sub("", cleaned).strip()
    return cleaned if cleaned else zh_text


def _is_non_final_group_cue(cue: dict[str, Any], next_cue: dict[str, Any] | None = None) -> bool:
    """Return True if `cue` is a non-final sibling inside a multi-cue `sentence_id` group."""
    try:
        g_size = int(cue.get("group_size") or 1)
        g_idx = int(cue.get("group_index") or 0)
    except (TypeError, ValueError):
        g_size, g_idx = 1, 0
    if g_size > 1 and g_idx + 1 < g_size:
        return True
    if next_cue is not None:
        sid = cue.get("sentence_id")
        nxt_sid = next_cue.get("sentence_id")
        if sid is not None and nxt_sid is not None and sid == nxt_sid:
            return True
    return False


def build_subtitle_cards(
    synced_cues: list[dict[str, Any]],
    *,
    max_zh_width: float = 18.5,
    max_en_width: float = 62.0,
    min_zh_width: float = 4.0,
    bilingual: bool = False,
) -> list[dict[str, Any]]:
    """Split all synced cues into globally non-overlapping, strictly single-line display cards."""
    all_cards: list[dict[str, Any]] = []
    for i, cue in enumerate(synced_cues):
        nxt = synced_cues[i + 1] if i + 1 < len(synced_cues) else None
        next_start: int | None = None
        if nxt is not None:
            next_start = int(nxt.get("actual_start_ms", nxt.get("start_ms", 0)))
        cue_cards = split_cue_to_single_line_cards(
            cue,
            next_cue_start_ms=next_start,
            max_zh_width=max_zh_width,
            max_en_width=max_en_width,
            min_zh_width=min_zh_width,
            bilingual=bilingual,
        )
        # Strip accidental trailing continuation ellipsis (`……`/`...`) on non-final sibling cards
        if cue_cards and _is_non_final_group_cue(cue, nxt):
            en_src = str(cue.get("en_clean") or cue.get("text_en") or "")
            last_card = cue_cards[-1]
            stripped = _strip_unwarranted_continuation_ellipsis(str(last_card.get("zh") or ""), en_src)
            if stripped != last_card.get("zh"):
                last_card["zh"] = stripped
                last_card["zh_width"] = round(_text_width(stripped), 2)
        all_cards.extend(cue_cards)

    # Global monotonic & strict non-overlap sweep across ALL cards (card[k].end_ms <= card[k+1].start_ms - 30)
    for k in range(len(all_cards) - 1):
        cur = all_cards[k]
        nxt = all_cards[k + 1]
        if nxt["start_ms"] < cur["start_ms"] + 80:
            nxt["start_ms"] = cur["start_ms"] + 80
            if nxt["end_ms"] < nxt["start_ms"] + 80:
                nxt["end_ms"] = nxt["start_ms"] + 80
        desired_end = nxt["start_ms"] - 30
        if cur["end_ms"] > desired_end:
            if desired_end >= cur["start_ms"] + 100:
                cur["end_ms"] = desired_end
            else:
                cur["end_ms"] = max(cur["start_ms"] + 60, min(cur["end_ms"], nxt["start_ms"]))

    for idx, card in enumerate(all_cards, 1):
        card["card_index"] = idx
    return all_cards


# ---------------------------------------------------------------------------
# Strict single-line ASS & SRT subtitle generation
# ---------------------------------------------------------------------------


def _escape_ass(text: str) -> str:
    """Escape ASS override braces and neutralize any literal line-break sequences."""
    s = re.sub(r"[\r\n]+", " ", text)
    s = s.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    s = s.replace("{", "（").replace("}", "）")
    return re.sub(r"\s+", " ", s).strip()


def build_term_annotations(
    synced_cues: list[dict[str, Any]],
    glossary_data: dict[str, Any] | None,
    *,
    already_annotated: set[str] | None = None,
    min_dur_ms: int = 3400,
    max_dur_ms: int = 4600,
    chunk_duration_ms: int | None = None,
    max_concurrent_slots: int = 2,
) -> list[dict[str, Any]]:
    """Build first-occurrence visual-only ASS NOTE annotations for ``keep_with_note`` domain terms.

    - Strictly visual-only (never spoken by TTS, never injected into SRT dialogue lines).
    - Appears only on the first meaningful occurrence of each term (respecting ``already_annotated``
      from prior chunks in multi-chunk runs).
    - Uses independent readable duration (~3.4-4.6s) and 2 non-overlapping top-left vertical slots.
    """
    if not synced_cues or not glossary_data:
        return []

    from .translator import _norm_term_key, _target_present_in_zh, match_terms_in_text

    seen: set[str] = {_norm_term_key(x) for x in (already_annotated or set()) if str(x).strip()}
    slot_free_at: list[int] = [0] * max(1, int(max_concurrent_slots))
    annotations: list[dict[str, Any]] = []

    max_end_cap = int(chunk_duration_ms) if chunk_duration_ms is not None and chunk_duration_ms > 0 else None
    if max_end_cap is None:
        max_end_cap = max(
            (int(c.get("actual_end_ms") or c.get("end_ms") or 0) for c in synced_cues),
            default=0,
        ) + 500

    for cue in synced_cues:
        en_text = str(cue.get("en_clean") or cue.get("text_en") or "").strip()
        zh_text = str(cue.get("final_zh") or cue.get("zh_initial") or cue.get("zh_draft") or "").strip()
        if not en_text or not zh_text:
            continue

        matched = match_terms_in_text(en_text, glossary_data, include_proposed=False)
        if not matched:
            continue

        raw_cs = cue.get("actual_start_ms")
        raw_ce = cue.get("actual_end_ms")
        cue_start = int(raw_cs if raw_cs is not None else cue.get("start_ms", 0))
        cue_end = int(raw_ce if raw_ce is not None else cue.get("end_ms", cue_start + 2000))
        cue_dur = max(400, cue_end - cue_start)

        for ent in matched:
            if ent.get("policy") != "keep_with_note":
                continue
            note = str(ent.get("note") or "").strip()
            if not note:
                continue
            norm_k = _norm_term_key(ent["source"])
            if norm_k in seen:
                continue
            # Only pop a visual note if the retained English term is actually present in the spoken/shown Chinese line
            if not _target_present_in_zh(ent["target"], zh_text):
                continue

            # Pick the earliest-available vertical slot (prefer slot 0 when free)
            best_slot = 0
            for s_idx in range(len(slot_free_at)):
                if slot_free_at[s_idx] <= cue_start:
                    best_slot = s_idx
                    break
            else:
                best_slot = min(range(len(slot_free_at)), key=lambda i: slot_free_at[i])

            start_ms = max(cue_start, slot_free_at[best_slot] + 120) if slot_free_at[best_slot] > cue_start else cue_start
            # Do not queue a note too far after the cue has already passed
            if start_ms > cue_end + 1800:
                continue

            desired_dur = max(min_dur_ms, min(max_dur_ms, max(cue_dur, min_dur_ms)))
            end_ms = start_ms + desired_dur
            if max_end_cap and end_ms > max_end_cap:
                end_ms = max_end_cap
            if end_ms - start_ms < 1400:
                continue

            slot_free_at[best_slot] = end_ms
            seen.add(norm_k)
            annotations.append(
                {
                    "cue_id": int(cue["id"]),
                    "source": ent["source"],
                    "term": ent["target"],
                    "note": note,
                    "status": ent.get("status", "confirmed"),
                    "start_ms": int(start_ms),
                    "end_ms": int(end_ms),
                    "slot": int(best_slot),
                }
            )

    return annotations


def generate_subtitles(
    synced_cues: list[dict[str, Any]],
    *,
    chunk_dir: Path,
    video_width: int = 1920,
    video_height: int = 1080,
    bilingual: bool = False,
    sub_box: bool = False,
    font_name: str = "Microsoft YaHei",
    output_stem: str = "subtitles",
    max_zh_width: float = 18.5,
    max_en_width: float = 62.0,
    glossary_data: dict[str, Any] | None = None,
    enable_term_notes: bool = True,
    already_annotated_terms: set[str] | None = None,
    chunk_duration_ms: int | None = None,
    subtitle_profile: Any = None,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    """Generate strict single-line SRT, styled ASS hardsub (WrapStyle=2 + \\fscx + visual-only NOTE layer), and cards JSON.

    Returns (srt_path, ass_path, cards). Also writes ``{output_stem}_notes.json`` with visual ASS term annotations.
    """
    if subtitle_profile is not None:
        font_name = subtitle_profile.font_family
        max_zh_width, max_en_width = subtitle_profile.max_zh_width, subtitle_profile.max_en_width
        sub_box = subtitle_profile.sub_box
        enable_term_notes = enable_term_notes and subtitle_profile.enable_term_notes and subtitle_profile.note_anchor != "off"
    ensure_dir(chunk_dir)
    srt_path = chunk_dir / f"{output_stem}.srt"
    ass_path = chunk_dir / f"{output_stem}.ass"
    cards_path = chunk_dir / f"{output_stem}_cards.json"
    notes_path = chunk_dir / f"{output_stem}_notes.json"

    cards = build_subtitle_cards(
        synced_cues,
        max_zh_width=max_zh_width,
        max_en_width=max_en_width,
        bilingual=bilingual,
    )
    write_json(cards_path, cards)

    term_notes: list[dict[str, Any]] = []
    if enable_term_notes and glossary_data:
        term_notes = build_term_annotations(
            synced_cues,
            glossary_data,
            already_annotated=already_annotated_terms,
            chunk_duration_ms=chunk_duration_ms,
        )
    write_json(notes_path, term_notes)

    # Write strict single-line SRT (1 line ZH when bilingual=False; 1 line ZH + 1 line EN when bilingual=True)
    # Visual-only term annotations are NEVER written into SRT dialogue lines.
    srt_lines: list[str] = []
    for idx, card in enumerate(cards, 1):
        srt_lines.append(str(idx))
        srt_lines.append(f"{ms_to_srt_time(card['start_ms'])} --> {ms_to_srt_time(card['end_ms'])}")
        srt_lines.append(card["zh"])
        if bilingual and card.get("en"):
            srt_lines.append(card["en"])
        srt_lines.append("")
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8")

    # Styled ASS (1920x1080 virtual canvas scales automatically; WrapStyle=2 disables auto-wrap)
    border_style = 3 if sub_box else 1
    back_colour = "&H68000000" if sub_box else "&H80000000"
    zh_fontsize = 54 if bilingual else 58
    zh_margin_v = 88 if bilingual else 52
    zh_outline = 10 if sub_box else 4.2
    zh_shadow = 0 if sub_box else 2.0

    en_fontsize = 31
    en_margin_v = 30
    en_outline = 10 if sub_box else 2.8
    en_shadow = 0 if sub_box else 1.2
    if subtitle_profile is not None:
        zh_fontsize, en_fontsize = subtitle_profile.zh_fontsize, subtitle_profile.en_fontsize
        zh_margin_v = subtitle_profile.margin_v
        zh_outline = en_outline = subtitle_profile.outline
        zh_shadow = en_shadow = subtitle_profile.shadow
    note_alignment = 9 if subtitle_profile is not None and subtitle_profile.note_anchor == "top_right" else 7
    note_margin_r = subtitle_profile.note_margin_r if subtitle_profile is not None else 540

    # Independent visual-only top-left annotation style (Alignment=7, translucent dark pill box, right margin avoids webcam)
    note_fontsize = 28
    note_slot_margins = (34, 96)

    ass_header = f"""[Script Info]
Title: yt2bili-proto Chinese Dub Subtitles
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: ZH,{font_name},{zh_fontsize},&H00FFFFFF,&H0000FFFF,&H000A0A0A,{back_colour},-1,0,0,0,100,100,1,0,{border_style},{zh_outline},{zh_shadow},2,90,90,{zh_margin_v},1
Style: EN,{font_name},{en_fontsize},&H00DCE6F2,&H0000FFFF,&H000A0A0A,{back_colour},0,0,0,0,100,100,0,0,{border_style},{en_outline},{en_shadow},2,90,90,{en_margin_v},1
Style: NOTE,{font_name},{note_fontsize},&H00F2F4F8,&H0000FFFF,&H0012161E,&H8812161E,0,0,0,0,100,100,0.5,0,3,10,0,{note_alignment},48,{note_margin_r},{note_slot_margins[0]},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events: list[str] = []
    for card in cards:
        st = ms_to_ass_time(card["start_ms"])
        et = ms_to_ass_time(card["end_ms"])

        zh_clean = _escape_ass(card["zh"])
        zh_w = _text_width(card["zh"])
        if zh_w > 19.5:
            scale = max(76, int(round(19.5 / zh_w * 100)))
            zh_payload = f"{{\\fscx{scale}}}{zh_clean}"
        else:
            zh_payload = zh_clean

        events.append(f"Dialogue: 1,{st},{et},ZH,,0,0,{zh_margin_v},,{zh_payload}")

        if bilingual and card.get("en"):
            en_clean = _escape_ass(card["en"])
            en_w = _en_width(card["en"])
            if en_w > 60.0:
                scale = max(74, int(round(60.0 / en_w * 100)))
                en_payload = f"{{\\fscx{scale}}}{en_clean}"
            else:
                en_payload = en_clean
            events.append(f"Dialogue: 0,{st},{et},EN,,0,0,{en_margin_v},,{en_payload}")

    for ann in term_notes:
        st = ms_to_ass_time(ann["start_ms"])
        et = ms_to_ass_time(ann["end_ms"])
        slot = int(ann.get("slot", 0))
        margin_v = note_slot_margins[min(slot, len(note_slot_margins) - 1)]
        term_esc = _escape_ass(str(ann["term"]))
        note_esc = _escape_ass(str(ann["note"]))
        plain_display = f"注 {ann['term']}：{ann['note']}"
        disp_w = _text_width(plain_display)
        scale_tag = ""
        if disp_w > 28.0:
            scale = max(76, int(round(28.0 / disp_w * 100)))
            scale_tag = f"\\fscx{scale}"
        note_payload = (
            f"{{\\fad(180,220){scale_tag}\\b1\\c&H0080D4FF&}}注 {term_esc}"
            f"{{\\b0\\c&H00F2F4F8&}}：{note_esc}"
        )
        events.append(f"Dialogue: 2,{st},{et},NOTE,,48,{note_margin_r},{margin_v},,{note_payload}")

    ass_path.write_text(ass_header + "\n".join(events) + "\n", encoding="utf-8")
    return srt_path, ass_path, cards


# ---------------------------------------------------------------------------
# Adaptive video encoder probe & single-pass FFmpeg render
# ---------------------------------------------------------------------------

_VIDEO_ENCODER_PRESETS: dict[str, dict[str, Any]] = {
    "nvenc": {
        "codec": "h264_nvenc",
        "args": ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-b:v", "0", "-pix_fmt", "yuv420p"],
        "hardware": True,
    },
    "qsv": {
        "codec": "h264_qsv",
        "args": ["-c:v", "h264_qsv", "-preset", "faster", "-global_quality", "20", "-pix_fmt", "nv12"],
        "hardware": True,
    },
    "mf": {
        "codec": "h264_mf",
        "args": ["-c:v", "h264_mf", "-rate_control", "quality", "-quality", "80", "-pix_fmt", "nv12"],
        "hardware": True,
    },
    "x264": {
        "codec": "libx264",
        "args": ["-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p"],
        "hardware": False,
    },
    "x264-medium": {
        "codec": "libx264",
        "args": ["-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p"],
        "hardware": False,
    },
}

_ENCODER_LOCK = threading.Lock()
_HW_PROBE_CACHE: dict[str, tuple[bool, str | None]] = {}
_ENCODER_RESOLVE_CACHE: dict[str, dict[str, Any]] = {}


def _probe_hw_encoder(preset_name: str) -> tuple[bool, str | None]:
    """Run a cached 0.2s FFmpeg smoke test for a hardware H.264 encoder candidate."""
    cached = _HW_PROBE_CACHE.get(preset_name)
    if cached is not None:
        return cached

    spec = _VIDEO_ENCODER_PRESETS[preset_name]
    codec = str(spec["codec"])
    try:
        proc = run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:r=30:d=0.2",
                *spec["args"],
                "-f",
                "null",
                "-",
            ],
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            result = (True, None)
        else:
            err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
            meaningful = [
                ln
                for ln in err_lines
                if not any(
                    noise in ln
                    for noise in ("Nothing was written", "Terminating thread", "Conversion failed")
                )
            ]
            chosen = (meaningful or err_lines)[:2]
            summary = " | ".join(chosen) if chosen else f"exit code {proc.returncode}"
            result = (False, f"{codec} unavailable: {summary[:220]}")
    except Exception as exc:
        result = (False, f"{codec} probe error: {str(exc)[:220]}")

    _HW_PROBE_CACHE[preset_name] = result
    return result


def resolve_video_encoder(requested: str = "auto") -> dict[str, Any]:
    """Resolve and cache H.264 video encoder flags (`auto | nvenc | qsv | mf | x264 | x264-medium`).

    Returns dict `{name, codec, args, requested, fallback_reason}`.
    In `auto` mode, probes `h264_nvenc` first and falls back silently to `x264` (`libx264 veryfast crf 19`).
    """
    req = (requested or "auto").strip().lower()
    if req != "auto" and req not in _VIDEO_ENCODER_PRESETS:
        raise ValueError(
            f"Unsupported video_encoder '{requested}'; expected one of: auto, nvenc, qsv, mf, x264, x264-medium"
        )

    with _ENCODER_LOCK:
        cached = _ENCODER_RESOLVE_CACHE.get(req)
        if cached is not None:
            return {**cached, "args": list(cached["args"])}

        fallback_reason: str | None = None
        if req == "auto":
            ok, reason = _probe_hw_encoder("nvenc")
            if ok:
                selected = "nvenc"
            else:
                selected = "x264"
                fallback_reason = reason
        elif _VIDEO_ENCODER_PRESETS[req]["hardware"]:
            ok, reason = _probe_hw_encoder(req)
            if ok:
                selected = req
            else:
                selected = "x264"
                fallback_reason = reason
        else:
            selected = req

        spec = _VIDEO_ENCODER_PRESETS[selected]
        resolved: dict[str, Any] = {
            "name": selected,
            "codec": spec["codec"],
            "args": list(spec["args"]),
            "requested": req,
            "fallback_reason": fallback_reason,
        }
        _ENCODER_RESOLVE_CACHE[req] = resolved
        return {**resolved, "args": list(resolved["args"])}


def render_chunk_outputs(
    *,
    source_video: Path,
    mix_wav: Path,
    ass_path: Path | None,
    chunk_dir: Path,
    sub_filename: str = "output_dub_sub.mp4",
    skip_clean: bool = False,
    video_encoder: str = "auto",
    source_start_ms: int | None = None,
    source_duration_ms: int | None = None,
    max_height: int | None = None,
) -> tuple[Path, Path]:
    """Produce optional clean dubbed archive and single-stage ASS hardsub final MP4."""
    if ass_path is None and skip_clean:
        raise ValueError("A clean-only render cannot skip the clean output")
    ensure_dir(chunk_dir)
    clean_mp4 = chunk_dir / "output_dub_clean.mp4"
    sub_mp4 = chunk_dir / sub_filename
    direct_seek = source_start_ms is not None and source_duration_ms is not None
    seek_args = ffmpeg_seek_window_args(source_start_ms, source_duration_ms)
    scale_filter = (
        f"scale='if(gt(ih,{int(max_height)}),-2,iw)':'if(gt(ih,{int(max_height)}),{int(max_height)},ih)',setsar=1"
        if (direct_seek and max_height is not None and int(max_height) > 0)
        else ("setsar=1" if direct_seek else "")
    )

    def _run_encoded_video_cmd(out_mp4: Path, vf_chain: str) -> None:
        enc = resolve_video_encoder(video_encoder)

        def _cmd(encoder_spec: dict[str, Any]) -> list[str]:
            return [
                "ffmpeg",
                "-y",
                "-hide_banner",
                *seek_args,
                "-i",
                str(source_video),
                "-i",
                str(mix_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-vf",
                vf_chain,
                *encoder_spec["args"],
                "-video_track_timescale",
                "90000",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ]

        try:
            run_cmd(_cmd(enc), timeout=900)
        except RuntimeError:
            if enc["name"] != "x264" and (video_encoder or "auto").strip().lower() == "auto":
                run_cmd(_cmd(resolve_video_encoder("x264")), timeout=900)
            else:
                raise

    # 1. Clean dubbed video (zero re-encoding when pre-sliced; single-stage encode on direct source)
    if skip_clean:
        clean_mp4.unlink(missing_ok=True)
    elif direct_seek:
        clean_vf = ",".join(p for p in (scale_filter, "setpts=PTS-STARTPTS") if p)
        _run_encoded_video_cmd(clean_mp4, clean_vf)
    else:
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-i",
                str(source_video),
                "-i",
                str(mix_wav),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(clean_mp4),
            ]
        )

    if ass_path is None:
        return clean_mp4, clean_mp4

    # 2. Single-pass hardsubbed MP4 with PTS normalized to 0 before libass and uniform 90kHz timescale
    escaped_ass = escape_ffmpeg_filter_path(ass_path)
    vf_parts = [
        p
        for p in (
            scale_filter,
            "setpts=PTS-STARTPTS" if direct_seek else "",
            f"ass='{escaped_ass}'",
        )
        if p
    ]
    _run_encoded_video_cmd(sub_mp4, ",".join(vf_parts))
    return clean_mp4, sub_mp4


# ---------------------------------------------------------------------------
# Human / Agent editable cues export & override loader (Consensus Q8)
# ---------------------------------------------------------------------------


def write_editable_cues(
    synced_cues: list[dict[str, Any]],
    path: Path,
    *,
    overwrite: bool = False,
    reset_human_edits: bool = False,
) -> Path:
    """Write clean editable cues JSON for human/Agent review; preserve existing file unless overwrite=True."""
    from .pipeline.runner import merge_editable_cues
    return merge_editable_cues(synced_cues, path, overwrite=overwrite,
                               reset_human_edits=reset_human_edits)


def load_editable_overrides(path: Path) -> dict[int, dict[str, Any]]:
    """Load editable cues JSON into `{cue_id: item}` mapping for dubber.py overrides."""
    if not path.exists():
        return {}
    raw = read_json(path)
    entries = raw.get("cues") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return {}

    overrides: dict[int, dict[str, Any]] = {}
    for item in entries:
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            cid = int(item["id"])
        except (TypeError, ValueError):
            continue
        cleaned = dict(item)
        cleaned["id"] = cid
        cleaned["zh"] = str(item.get("zh") or "").strip()
        cleaned["human_locked"] = bool(item.get("human_locked", False))
        cleaned["locked"] = bool(item.get("human_locked") or item.get("locked", False))
        overrides[cid] = cleaned
    return overrides


# ---------------------------------------------------------------------------
# Quantitative sync report & upgraded self-contained review.html (Consensus Q7)
# ---------------------------------------------------------------------------


def _cue_base_window_ms(c: dict[str, Any]) -> int:
    if c.get("base_window_ms") is not None:
        return max(1, int(c["base_window_ms"]))
    return max(1, int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)))


def _cue_fill_ratio(c: dict[str, Any]) -> float:
    if c.get("fill_ratio") is not None:
        return float(c["fill_ratio"])
    base = _cue_base_window_ms(c)
    tts = int(c.get("final_tts_ms") or max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0))))
    return round(tts / max(1, base), 3)


def _cue_is_underflow(c: dict[str, Any]) -> bool:
    if "timing_underflow" in c:
        return bool(c["timing_underflow"])
    if c.get("sync_status") == "underflow":
        return True
    base = _cue_base_window_ms(c)
    tts = int(c.get("final_tts_ms") or max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0))))
    underflow_ms = int(c.get("underflow_ms", max(0, base - tts)))
    return _cue_fill_ratio(c) < 0.82 and underflow_ms > 500


def _cue_needs_review(c: dict[str, Any]) -> bool:
    return bool(c.get("needs_review")) or str(c.get("sync_status") or "") == "needs_review"


def _cue_boundary_slid_ms(c: dict[str, Any]) -> int:
    try:
        return int(c.get("boundary_slid_ms") or 0)
    except (TypeError, ValueError):
        return 0


def verify_and_build_review_html(
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    synced_cues: list[dict[str, Any]],
    source_video: Path,
    clean_mp4: Path,
    sub_mp4: Path,
    chunk_dir: Path,
    bgm_mode: str,
    voice: str,
    asr_model: str,
    subtitle_cards: list[dict[str, Any]] | None = None,
    term_annotations: list[dict[str, Any]] | None = None,
    bgm_profile: dict[str, Any] | None = None,
    bilingual_mp4: Path | None = None,
    bilingual: bool = False,
    llm_usage: dict[str, Any] | None = None,
    video_encoder: str | None = None,
    audio_config: dict[str, Any] | None = None,
    tier1_term_repairs: list[dict[str, Any]] | None = None,
    subtitle_variant: str | None = None,
    source_info_override: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path]:
    """Compute quantitative A/V sync report and generate upgraded self-contained browser review.html."""
    from .subtitle_variants import CHUNK_FILENAMES

    variant = subtitle_variant or ("bilingual" if bilingual else "zh_single")
    if variant not in CHUNK_FILENAMES:
        raise ValueError(f"Invalid subtitle_variant: {variant!r}")
    ensure_dir(chunk_dir)
    src_info = dict(source_info_override) if source_info_override is not None else ffprobe_media(source_video)
    if (
        source_info_override is None
        and source_video.name != "source.mp4"
        and chunk.get("source_start_ms") is not None
        and chunk.get("source_end_ms") is not None
    ):
        planned_chunk_ms = max(1, int(chunk["source_end_ms"]) - int(chunk["source_start_ms"]))
        if int(src_info.get("duration_ms") or 0) > planned_chunk_ms + 250:
            src_info["duration_ms"] = planned_chunk_ms
    clean_info = ffprobe_media(clean_mp4) if clean_mp4.exists() else src_info
    sub_info = ffprobe_media(sub_mp4)
    has_bilingual_mp4 = bool(bilingual_mp4 and bilingual_mp4.exists())
    bilingual_info = ffprobe_media(bilingual_mp4) if has_bilingual_mp4 and bilingual_mp4 is not None else None

    cards = (
        list(subtitle_cards)
        if subtitle_cards is not None
        else ([] if variant == "none" else build_subtitle_cards(synced_cues, bilingual=bilingual))
    )

    n = max(1, len(synced_cues))
    tempos = [float(c.get("applied_tempo", 1.0)) for c in synced_cues]
    fill_pcts = [round(_cue_fill_ratio(c) * 100.0, 1) for c in synced_cues]
    natural_cnt = sum(1 for c in synced_cues if float(c.get("applied_tempo", 1.0)) <= 1.01)
    comfort_cnt = sum(1 for c in synced_cues if float(c.get("applied_tempo", 1.0)) <= 1.15)
    homura_cnt = sum(1 for c in synced_cues if c.get("used_homura"))
    overflow_cnt = sum(1 for c in synced_cues if c.get("timing_overflow"))
    underflow_cnt = sum(1 for c in synced_cues if _cue_is_underflow(c))
    overlap_cnt = sum(1 for c in synced_cues if int(c.get("overlap_ms", 0)) > 0)
    trunc_cnt = sum(1 for c in synced_cues if int(c.get("truncated_tail_ms", 0)) > 0)
    needs_review_cnt = sum(1 for c in synced_cues if _cue_needs_review(c))
    boundary_slid_cnt = sum(1 for c in synced_cues if abs(_cue_boundary_slid_ms(c)) > 0)

    avg_fill_pct = round(sum(fill_pcts) / len(fill_pcts), 1) if fill_pcts else 0.0
    min_fill_pct = round(min(fill_pcts), 1) if fill_pcts else 0.0
    max_zh_card_width = round(
        max((float(card.get("zh_width", _text_width(str(card.get("zh", ""))))) for card in cards), default=0.0),
        2,
    )

    av_delta_ms = abs(
        (sub_info["video_duration_ms"] or sub_info["duration_ms"])
        - (sub_info["audio_duration_ms"] or sub_info["duration_ms"])
    )
    src_delta_ms = abs(sub_info["duration_ms"] - src_info["duration_ms"])

    media_summary: dict[str, Any] = {
        "source_duration_ms": src_info["duration_ms"],
        "clean_duration_ms": clean_info["duration_ms"],
        "sub_duration_ms": sub_info["duration_ms"],
        "sub_av_delta_ms": av_delta_ms,
        "source_vs_output_delta_ms": src_delta_ms,
        "resolution": f"{sub_info['width']}x{sub_info['height']}",
        "fps": sub_info["fps"],
    }
    if bilingual_info is not None:
        media_summary["bilingual_duration_ms"] = bilingual_info["duration_ms"]

    term_notes_list = list(term_annotations or [])
    term_conflicts_list = list(glossary_data.get("term_conflicts") or [])
    tier1_repairs_list = list(tier1_term_repairs or [])
    tier1_repair_cnt = sum(1 for r in tier1_repairs_list if r.get("accepted", True))

    glossary_scope = str(glossary_data.get("scope") or "chunk_local")
    glossary_frozen = bool(glossary_data.get("frozen", False))

    term_soft_warnings_list: list[dict[str, Any]] = []
    term_hard_violations_list: list[dict[str, Any]] = []
    glossary_fingerprint = ""
    if glossary_data:
        from .translator import audit_group_terminology, compute_glossary_fingerprint

        glossary_fingerprint = compute_glossary_fingerprint(glossary_data)
        grouped_cues: list[list[dict[str, Any]]] = []
        for c in synced_cues:
            sid = c.get("sentence_id") if c.get("sentence_id") is not None else c.get("id")
            if grouped_cues and (grouped_cues[-1][0].get("sentence_id") if grouped_cues[-1][0].get("sentence_id") is not None else grouped_cues[-1][0].get("id")) == sid:
                grouped_cues[-1].append(c)
            else:
                grouped_cues.append([c])
        for g_cues in grouped_cues:
            sid = g_cues[0].get("sentence_id") if g_cues[0].get("sentence_id") is not None else g_cues[0].get("id")
            g_en = [str(c.get("en_clean") or c.get("text_en") or "") for c in g_cues]
            g_zh = [str(c.get("final_zh") or c.get("zh_initial") or c.get("zh_draft") or "") for c in g_cues]
            audit = audit_group_terminology(g_en, g_zh, glossary_data)
            cue_ids = [int(c["id"]) for c in g_cues if "id" in c]
            for h_iss in audit.get("hard_issues") or []:
                term_hard_violations_list.append(
                    {
                        "sentence_id": sid,
                        "cue_ids": cue_ids,
                        "reason": h_iss,
                    }
                )
            for det in audit.get("soft_warning_details") or []:
                term_soft_warnings_list.append(
                    {
                        "sentence_id": sid,
                        "cue_ids": cue_ids,
                        "source": det["source"],
                        "target": det["target"],
                        "reason": det["reason"],
                    }
                )
    else:
        from .translator import compute_glossary_fingerprint

        glossary_fingerprint = compute_glossary_fingerprint(None)

    report: dict[str, Any] = {
        "video_title": meta.get("title"),
        "chunk": chunk,
        "subtitle_variant": variant,
        "subtitle_variants": [variant, "bilingual"] if has_bilingual_mp4 and variant == "zh_single" else [variant],
        "config": {
            "asr_model": asr_model,
            "voice": voice,
            "bgm_mode": bgm_mode,
            "bilingual": bilingual,
            "subtitle_variant": variant,
            "has_bilingual_mp4": has_bilingual_mp4,
            "video_encoder": video_encoder,
        },
        "media": media_summary,
        "bgm_profile": bgm_profile,
        "llm_usage": llm_usage,
        "glossary_scope": glossary_scope,
        "glossary_frozen": glossary_frozen,
        "glossary_fingerprint": glossary_fingerprint,
        "tier1_term_repairs": tier1_repairs_list,
        "term_hard_violations": term_hard_violations_list,
        "term_soft_warnings": term_soft_warnings_list,
        "sync_metrics": {
            "cue_count": len(synced_cues),
            "avg_tempo": round(sum(tempos) / n, 3),
            "max_tempo": round(max(tempos) if tempos else 1.0, 3),
            "min_tempo": round(min(tempos) if tempos else 1.0, 3),
            "pct_no_speedup": round(natural_cnt * 100.0 / n, 1),
            "pct_within_1_15x": round(comfort_cnt * 100.0 / n, 1),
            "avg_fill_pct": avg_fill_pct,
            "min_fill_pct": min_fill_pct,
            "underflow_cues": underflow_cnt,
            "homura_rewritten_cues": homura_cnt,
            "overflow_cues": overflow_cnt,
            "overlap_cues": overlap_cnt,
            "truncated_tail_cues": trunc_cnt,
            "needs_review_cues": needs_review_cnt,
            "boundary_slid_cues": boundary_slid_cnt,
            "single_line_card_count": len(cards),
            "max_zh_card_width": max_zh_card_width,
            "term_note_count": len(term_notes_list),
            "term_conflict_count": len(term_conflicts_list),
            "tier1_term_repairs": tier1_repair_cnt,
            "term_hard_violations": len(term_hard_violations_list),
            "term_soft_warnings": len(term_soft_warnings_list),
            "glossary_scope": glossary_scope,
            "bgm_profile": bgm_profile,
        },
        "term_annotations": term_notes_list,
        "term_conflicts": term_conflicts_list,
        "subtitle_cards": cards,
        "cues": synced_cues,
    }
    if audio_config is not None:
        report["config"]["audio_mix"] = dict(audio_config)
    from .pipeline.runner import human_glossary_warnings
    human_warnings = human_glossary_warnings(synced_cues, glossary_data)
    report["human_edit_warnings"] = human_warnings
    write_json(chunk_dir / "sync_report.json", report)

    # Group subtitle cards by cue_id for per-row preview
    cards_by_cue: dict[int, list[dict[str, Any]]] = {}
    for card in cards:
        cards_by_cue.setdefault(int(card.get("cue_id", 0)), []).append(card)

    # Build self-contained review.html
    rows_html: list[str] = []
    for c in synced_cues:
        cid = int(c["id"])
        status = str(c.get("sync_status") or "natural")
        needs_review = _cue_needs_review(c)
        infeasible_reason = str(c.get("infeasible_reason") or "").strip()
        badge_cls = {
            "natural": "ok",
            "homura": "ok",
            "homura-short": "ok",
            "homura-expand": "info",
            "manual": "info",
            "tempo-slow": "warn",
            "tempo-fast": "warn",
            "tempo": "warn",
            "homura+tempo": "warn",
            "underflow": "bad",
            "overflow": "bad",
            "needs_review": "bad",
        }.get(status, "warn")
        if needs_review:
            badge_cls = "bad"

        # Optional v0.4 sentence group pill (e.g. G12 · 1/2)
        group_pill_html = ""
        sent_id = c.get("sentence_id")
        try:
            g_size = int(c.get("group_size") or 1)
            g_idx = int(c.get("group_index") or 0)
        except (TypeError, ValueError):
            g_size, g_idx = 1, 0
        if sent_id is not None and str(sent_id).strip() != "" and g_size > 1:
            group_pill_html = f"<div class='sub'><span class='gpill'>G{html.escape(str(sent_id))} · {g_idx + 1}/{g_size}</span></div>"

        # Optional v0.4 internal boundary slide note
        slid_ms = _cue_boundary_slid_ms(c)
        slid_html = f"<div class='sub muted'>滑界 {slid_ms:+d}ms</div>" if slid_ms != 0 else ""

        # Optional v0.4 honest needs_review badge / reason
        review_extra_html = ""
        if needs_review and status != "needs_review":
            review_extra_html += "<div class='sub'><span class='badge bad'>needs_review</span></div>"
        if infeasible_reason:
            review_extra_html += f"<div class='sub review-reason'>{html.escape(infeasible_reason)}</div>"

        en_clean = str(c.get("en_clean") or c.get("text_en") or "")
        text_en = str(c.get("text_en") or "")
        en_raw_note = (
            f"<div class='sub'>ASR 原稿：{html.escape(text_en)}</div>"
            if text_en and text_en != en_clean
            else ""
        )

        zh_draft = str(c.get("zh_draft") or "")
        zh_initial = str(c.get("zh_initial") or "")
        final_zh = str(c.get("final_zh") or zh_initial)

        stage_parts: list[str] = []
        if zh_draft and zh_draft != zh_initial:
            stage_parts.append(f"<div class='sub'><span class='stag'>初译</span> {html.escape(zh_draft)}</div>")
        if zh_initial and zh_initial != final_zh:
            lbl = "反思润色" if zh_draft else "初译/润色"
            stage_parts.append(f"<div class='sub'><span class='stag'>{lbl}</span> {html.escape(zh_initial)}</div>")
        elif zh_draft and zh_draft == zh_initial and zh_initial == final_zh:
            stage_parts.append("<div class='sub muted'>初译 → 反思润色 → 最终定稿一致</div>")

        fill_pct = round(_cue_fill_ratio(c) * 100.0, 1)
        if 85.0 <= fill_pct <= 108.0:
            fill_cls = "ok"
        elif 78.0 <= fill_pct < 85.0 or 108.0 < fill_pct <= 115.0:
            fill_cls = "warn"
        else:
            fill_cls = "bad"

        base_ms = _cue_base_window_ms(c)
        allowed_ms = int(c.get("allowed_window_ms", base_ms))
        final_tts_ms = int(c.get("final_tts_ms", max(0, int(c.get("actual_end_ms", 0)) - int(c.get("actual_start_ms", 0)))))
        tempo = float(c.get("applied_tempo", 1.0))

        # Single-line card previews for this cue
        cue_cards = cards_by_cue.get(cid, [])
        card_html_parts: list[str] = []
        for card in cue_cards:
            c_zh_w = float(card.get("zh_width", _text_width(str(card.get("zh", "")))))
            w_warn = " card-warn" if c_zh_w > 19.5 else ""
            en_line = (
                f"<div class='card-en'>{html.escape(str(card['en']))} <span class='muted'>({card.get('en_width', 0)}c)</span></div>"
                if card.get("en")
                else ""
            )
            card_html_parts.append(
                f"<div class='subcard{w_warn}'>"
                f"<span class='mono card-ts'>[{card['start_ms']}→{card['end_ms']}ms]</span> "
                f"<span class='card-zh'>{html.escape(str(card['zh']))}</span> "
                f"<span class='muted'>({c_zh_w}字)</span>"
                f"{en_line}</div>"
            )
        cards_cell = "".join(card_html_parts) if card_html_parts else "<span class='muted'>—</span>"

        act_s = int(c.get("actual_start_ms", c.get("start_ms", 0)))
        act_e = int(c.get("actual_end_ms", c.get("end_ms", 0)))
        orig_s = int(c.get("start_ms", act_s))
        orig_e = int(c.get("end_ms", act_e))

        rows_html.append(
            f"""<tr{" class='row-review'" if needs_review else ""}>
              <td class="mono">{cid}{group_pill_html}</td>
              <td class="mono"><a href="javascript:void(0)" class="ts-link" onclick="seekBoth({act_s})" title="点击跳转同步播放">{ms_to_hms(act_s)}<br>→ {ms_to_hms(act_e)}</a><div class="sub muted">原 {orig_s}→{orig_e}ms</div>{slid_html}</td>
              <td>{html.escape(en_clean)}{en_raw_note}</td>
              <td><strong>{html.escape(final_zh)}</strong>{"".join(stage_parts)}</td>
              <td>{cards_cell}</td>
              <td class="mono"><span class="badge {fill_cls}">{fill_pct:.1f}%</span><div class="sub">{final_tts_ms} / {base_ms} ms<br>允许 {allowed_ms} ms</div></td>
              <td class="mono">{tempo:.2f}x</td>
              <td><span class="badge {badge_cls}">{html.escape(status)}</span>{review_extra_html}</td>
            </tr>"""
        )

    term_entries_map = glossary_data.get("term_entries") if isinstance(glossary_data.get("term_entries"), dict) else {}
    glossary_pill_parts: list[str] = []
    for k, v in (glossary_data.get("glossary") or {}).items():
        ent = term_entries_map.get(k) if isinstance(term_entries_map, dict) else None
        note_str = str(ent.get("note") or "").strip() if isinstance(ent, dict) else ""
        note_suffix = f" <span class='muted'>[译注: {html.escape(note_str)}]</span>" if note_str else ""
        glossary_pill_parts.append(
            f"<span class='pill'><b>{html.escape(str(k))}</b> → {html.escape(str(v))}{note_suffix}</span>"
        )
    glossary_pills = "".join(glossary_pill_parts)

    term_notes_html = ""
    if term_notes_list:
        note_parts: list[str] = []
        for a in term_notes_list:
            a_start = int(a["start_ms"])
            note_parts.append(
                f"<span class='pill'><a href='javascript:void(0)' class='ts-link' onclick='seekBoth({a_start})'>{ms_to_hms(a_start)}</a> "
                f"<b>注 {html.escape(str(a['term']))}</b>：{html.escape(str(a['note']))}</span>"
            )
        note_items = "".join(note_parts)
        term_notes_html = (
            f"<div style='font-size:12px;color:#79c0ff;margin:8px 0 4px;'>本批画面 ASS 视觉译注（共 {len(term_notes_list)} 条，仅视觉浮层不朗读）：</div>"
            f"<div>{note_items}</div>"
        )
    term_conflicts_html = ""
    if term_conflicts_list:
        conf_items = "".join(
            f"<span class='pill' style='border-color:#9e6a03;color:#f4c430;'><b>{html.escape(str(cf.get('source', '')))}</b>: "
            f"锁定 {html.escape(str(cf.get('canonical_target', '')))} ≠ 冲突提案 {html.escape(str(cf.get('conflicting_target', '')))}</span>"
            for cf in term_conflicts_list
        )
        term_conflicts_html = (
            f"<div style='font-size:12px;color:#f4c430;margin:8px 0 4px;'>术语冲突记录（已保留主表锁定译法，供复核）：</div>"
            f"<div>{conf_items}</div>"
        )
    tier1_repairs_html = ""
    if tier1_repairs_list:
        rep_items = "".join(
            f"<span class='pill' style='border-color:#1f6feb;color:#79c0ff;'>G{html.escape(str(r.get('sentence_id', '')))} "
            f"({html.escape(', '.join(str(x) for x in (r.get('issues') or [])))}): "
            f"{'已修复' if r.get('accepted', True) else '未采纳'}</span>"
            for r in tier1_repairs_list
        )
        tier1_repairs_html = (
            f"<div style='font-size:12px;color:#79c0ff;margin:8px 0 4px;'>Tier-1 术语自动修复记录（共 {len(tier1_repairs_list)} 组，采纳 {tier1_repair_cnt} 组）：</div>"
            f"<div>{rep_items}</div>"
        )
    hard_violations_html = ""
    if term_hard_violations_list:
        hv_items = "".join(
            f"<span class='pill' style='border-color:#f85149;color:#ff7b72;'>G{html.escape(str(hv.get('sentence_id', '')))}: "
            f"{html.escape(str(hv.get('reason', '')))}</span>"
            for hv in term_hard_violations_list
        )
        hard_violations_html = (
            f"<div style='font-size:12px;color:#ff7b72;margin:8px 0 4px;'>终稿硬性术语违规（共 {len(term_hard_violations_list)} 项，需复核清零）：</div>"
            f"<div>{hv_items}</div>"
        )
    soft_warnings_html = ""
    if term_soft_warnings_list:
        sw_items = "".join(
            f"<span class='pill' style='border-color:#9e6a03;color:#f4c430;'>G{html.escape(str(sw.get('sentence_id', '')))}: "
            f"{html.escape(str(sw.get('source', '')))} → 期望 {html.escape(str(sw.get('target', '')))}</span>"
            for sw in term_soft_warnings_list
        )
        soft_warnings_html = (
            f"<div style='font-size:12px;color:#f4c430;margin:8px 0 4px;'>软性术语提示（共 {len(term_soft_warnings_list)} 条，时长改写允许词性转换）：</div>"
            f"<div>{sw_items}</div>"
        )

    m = report["sync_metrics"]
    fill_card_cls = "val-ok" if m["avg_fill_pct"] >= 85.0 else ("val-warn" if m["avg_fill_pct"] >= 75.0 else "val-bad")
    underflow_card_cls = "val-ok" if m["underflow_cues"] == 0 else "val-bad"
    width_card_cls = "val-ok" if m["max_zh_card_width"] <= 19.5 else "val-warn"

    bgm_meta_str = ""
    if bgm_profile:
        bgm_meta_str = (
            f" | BGM检测: bg={bgm_profile.get('bg_rms_db', 'N/A')}dB / "
            f"ratio={bgm_profile.get('bg_to_speech_db', 'N/A')}dB → "
            f"{html.escape(str(bgm_profile.get('recommended_mode', bgm_mode)))}"
        )

    enc_meta_str = ""
    if video_encoder:
        enc_label = (
            f"{video_encoder.get('name')} ({video_encoder.get('codec')})"
            if isinstance(video_encoder, dict)
            else str(video_encoder)
        )
        enc_meta_str = f" | Encoder: {html.escape(enc_label)}"

    audio_meta_str = ""
    if audio_config is not None:
        audio_summary = (
            f"Audio mix: {audio_config.get('preset', 'custom')} "
            f"(dub={audio_config.get('dub_weight')}, orig={audio_config.get('orig_weight')}, "
            f"bgm={audio_config.get('bgm_weight')}; release={audio_config.get('duck_release_ms')}ms; "
            f"vocal EQ={audio_config.get('orig_vocal_cut_db')}dB; {audio_config.get('target_lufs')} LUFS)"
        )
        audio_meta_str = f" | {html.escape(audio_summary)}"

    llm_card_html = ""
    if isinstance(llm_usage, dict):
        tot_calls = int(llm_usage.get("total_calls", 0))
        tot_lat = float(llm_usage.get("total_latency_s", 0.0))
        by_tier = llm_usage.get("by_tier") or {}
        tier_parts = [f"{html.escape(str(k))}:{int(v)}" for k, v in by_tier.items()]
        tier_desc = " · ".join(tier_parts) if tier_parts else "缓存命中 (0 次新增)"
        llm_card_cls = "val-ok" if tot_calls <= 6 else ("val-warn" if tot_calls <= 14 else "")
        llm_card_html = (
            f"<div class='card'><div class='k'>LLM 调用账单</div>"
            f"<div class='v {llm_card_cls}'>{tot_calls} 次 ({tot_lat:.1f}s)</div>"
            f"<div class='s'>{tier_desc}</div></div>"
        )

    review_alert_card_html = ""
    if m["needs_review_cues"] > 0:
        review_alert_card_html = (
            f"<div class='card card-alert'><div class='k'>待人工复核 (needs_review)</div>"
            f"<div class='v val-bad'>{m['needs_review_cues']} 句</div>"
            f"<div class='s'>存在无法自动达标/连贯性告警句，请重点核对</div></div>"
        )
    hard_violation_card_html = ""
    if m["term_hard_violations"] > 0:
        hard_violation_card_html = (
            f"<div class='card card-alert'><div class='k'>硬性术语违规 (term_hard_violations)</div>"
            f"<div class='v val-bad'>{m['term_hard_violations']} 项</div>"
            f"<div class='s'>终稿存在硬性锁定术语漂移或括号泄漏，需复核</div></div>"
        )

    slid_sub_str = f" · 滑界 {m['boundary_slid_cues']} 句" if m["boundary_slid_cues"] > 0 else ""

    sub_src_name = sub_mp4.name
    bilingual_src_name = bilingual_mp4.name if has_bilingual_mp4 and bilingual_mp4 is not None else ""
    if (chunk_dir / "source.mp4").exists():
        orig_video_src = "source.mp4"
        orig_offset_s = 0.0
        orig_head_label = "原片切片 (source.mp4)"
    else:
        c_start_ms = max(0, int(chunk.get("source_start_ms") or 0))
        c_end_ms = max(
            c_start_ms + 100,
            int(chunk.get("source_end_ms") or (c_start_ms + int(src_info.get("duration_ms") or 1000))),
        )
        orig_offset_s = c_start_ms / 1000.0
        job_full_src = chunk_dir.parent.parent / "full_source.mp4"
        try:
            same_job_full = job_full_src.exists() and source_video.resolve() == job_full_src.resolve()
        except OSError:
            same_job_full = False
        rel_src = "../../full_source.mp4" if same_job_full else source_video.resolve().as_uri()
        orig_video_src = f"{rel_src}#t={orig_offset_s:.3f},{c_end_ms / 1000.0:.3f}"
        orig_head_label = f"原片直读 ({source_video.name} @ {ms_to_hms(c_start_ms)})"
    toggle_html = ""
    if has_bilingual_mp4:
        toggle_html = (
            f"<div class='player-toggle'>"
            f"<button id='btnSingle' class='tab-btn active' onclick=\"switchDubTrack('{html.escape(sub_src_name)}','btnSingle')\">单语 1 行版 ({html.escape(sub_src_name)})</button>"
            f"<button id='btnBilingual' class='tab-btn' onclick=\"switchDubTrack('{html.escape(bilingual_src_name)}','btnBilingual')\">中英 2 行版 ({html.escape(bilingual_src_name)})</button>"
            f"</div>"
        )

    review_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>音画同步审阅 - {html.escape(str(chunk.get('title', '')))}</title>
<style>
  body {{ font-family: "Noto Sans SC", "Microsoft YaHei", sans-serif; background: #0f1117; color: #e6edf3; margin: 0; padding: 24px; }}
  h1 {{ margin: 0 0 6px; font-size: 20px; }}
  .meta {{ color: #8b949e; font-size: 13px; margin-bottom: 18px; line-height: 1.5; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }}
  .card.card-alert {{ border-color: #f85149; background: #261418; }}
  .card .k {{ font-size: 12px; color: #8b949e; }}
  .card .v {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .card .s {{ font-size: 11px; color: #8b949e; margin-top: 3px; }}
  .val-ok {{ color: #74c69d; }}
  .val-warn {{ color: #f4c430; }}
  .val-bad {{ color: #ff7b72; }}
  .players {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 14px; }}
  .player-box {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; }}
  .player-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 8px; }}
  .player-box h3 {{ margin: 0; font-size: 14px; }}
  .player-toggle {{ display: flex; gap: 6px; }}
  .tab-btn {{ background: #21262d; color: #c9d1d9; border: 1px solid #30363d; border-radius: 6px; padding: 4px 10px; font-size: 12px; cursor: pointer; }}
  .tab-btn.active {{ background: #1f6feb; color: #fff; border-color: #388bfd; }}
  video {{ width: 100%; border-radius: 6px; background: #000; }}
  .controls {{ margin-bottom: 18px; display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  button {{ background: #238636; color: #fff; border: 0; border-radius: 6px; padding: 8px 14px; cursor: pointer; font-size: 13px; }}
  button.sec {{ background: #30363d; }}
  .glossary {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 12px; margin-bottom: 18px; }}
  .pill {{ display: inline-block; background: #21262d; border: 1px solid #30363d; border-radius: 6px; padding: 3px 8px; margin: 3px; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #161b22; border: 1px solid #30363d; border-radius: 10px; overflow: hidden; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #21262d; padding: 10px; text-align: left; vertical-align: top; }}
  th {{ background: #1c2128; color: #8b949e; white-space: nowrap; }}
  .mono {{ font-family: Consolas, monospace; font-size: 12px; white-space: nowrap; }}
  .sub {{ color: #9aa4b2; font-size: 12px; margin-top: 4px; line-height: 1.4; }}
  .muted {{ color: #6e7681; font-size: 11px; }}
  .stag {{ display: inline-block; background: #21262d; color: #79c0ff; border-radius: 4px; padding: 0 5px; font-size: 11px; margin-right: 4px; }}
  .gpill {{ display: inline-block; background: #1c2433; color: #a5c8ff; border: 1px solid #2d3d56; border-radius: 4px; padding: 1px 5px; font-size: 10px; white-space: nowrap; }}
  .review-reason {{ color: #ffa198; font-size: 11px; max-width: 220px; word-break: break-word; }}
  tr.row-review {{ background: #1f1417; }}
  .ts-link {{ color: #58a6ff; text-decoration: none; }}
  .ts-link:hover {{ text-decoration: underline; }}
  .subcard {{ background: #0d1117; border: 1px solid #262c36; border-radius: 6px; padding: 4px 7px; margin-bottom: 4px; font-size: 12px; line-height: 1.4; }}
  .subcard.card-warn {{ border-color: #9e6a03; }}
  .card-ts {{ color: #79c0ff; font-size: 11px; }}
  .card-zh {{ color: #f0f6fc; font-weight: 600; }}
  .card-en {{ color: #a5b4cb; font-size: 11px; margin-top: 2px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border-radius: 99px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: #1b4332; color: #74c69d; }}
  .badge.info {{ background: #12334d; color: #79c0ff; }}
  .badge.warn {{ background: #4d3800; color: #f4c430; }}
  .badge.bad {{ background: #5c1919; color: #ff7b72; }}
</style>
</head>
<body>
  <h1>{html.escape(str(meta.get('title', '')))} — [{html.escape(str(chunk.get('chunk_id', '')))}] {html.escape(str(chunk.get('title', '')))}</h1>
  <div class="meta">原片区间：{ms_to_hms(chunk['source_start_ms'])} → {ms_to_hms(chunk['source_end_ms'])} | ASR: {html.escape(asr_model)} | TTS: {html.escape(voice)} | BGM: {html.escape(bgm_mode)}{bgm_meta_str}{audio_meta_str}{enc_meta_str} | 原片/成片时长差：{src_delta_ms} ms | 成片音画差：{av_delta_ms} ms</div>

  <div class="grid">
    <div class="card"><div class="k">平均填满率 (fill%)</div><div class="v {fill_card_cls}">{m['avg_fill_pct']}%</div><div class="s">最低单句 {m['min_fill_pct']}% · 共 {m['cue_count']} 句</div></div>
    <div class="card"><div class="k">欠窗 / 嘴动无声预警</div><div class="v {underflow_card_cls}">{m['underflow_cues']}</div><div class="s">fill &lt; 82% 且余白 &gt; 500ms</div></div>
    <div class="card"><div class="k">超窗 / 重叠 / 截尾</div><div class="v">{m['overflow_cues']} / {m['overlap_cues']} / {m['truncated_tail_cues']}</div><div class="s">Homura 改写 {m['homura_rewritten_cues']} 句{slid_sub_str}</div></div>
    <div class="card"><div class="k">平均 / 最高语速</div><div class="v">{m['avg_tempo']}x / {m['max_tempo']}x</div><div class="s">≤1.0x {m['pct_no_speedup']}% · ≤1.15x {m['pct_within_1_15x']}%</div></div>
    <div class="card"><div class="k">单行字幕条数 (最大行宽)</div><div class="v {width_card_cls}">{m['single_line_card_count']} 条 ({m['max_zh_card_width']}字)</div><div class="s">严格单行不折行 (WrapStyle=2)</div></div>
    {review_alert_card_html}
    {hard_violation_card_html}
    {llm_card_html}
  </div>

  <div class="players">
    <div class="player-box">
      <div class="player-head"><h3>{html.escape(orig_head_label)}</h3></div>
      <video id="vOrig" controls src="{html.escape(orig_video_src)}"></video>
    </div>
    <div class="player-box">
      <div class="player-head">
        <h3 id="dubTitle">中文配音 + 硬字幕成片 ({html.escape(sub_src_name)})</h3>
        {toggle_html}
      </div>
      <video id="vDub" controls src="{html.escape(sub_src_name)}"></video>
    </div>
  </div>
  <div class="controls">
    <button onclick="syncPlay()">同步播放（成片有声 / 原片静音对照）</button>
    <button class="sec" onclick="syncPause()">全部暂停</button>
    <button class="sec" onclick="swapMute()">切换听原声 / 听配音</button>
  </div>

  <div class="glossary">
    <div style="font-size:13px;color:#8b949e;margin-bottom:6px;">全片共享术语表（作用域：{html.escape(glossary_scope)}{' · 已冻结' if glossary_frozen else ''} · 指纹：{html.escape(glossary_fingerprint)} · 风格：{html.escape(str(glossary_data.get('style', '')))}）</div>
    {glossary_pills}
    {term_notes_html}
    {hard_violations_html}
    {tier1_repairs_html}
    {soft_warnings_html}
    {term_conflicts_html}
  </div>

  <table>
    <thead>
      <tr>
        <th>#</th>
        <th>配音时间轴</th>
        <th>英文 (en_clean)</th>
        <th>初译 → 反思润色 → 最终定稿</th>
        <th>单行字幕切屏卡片预览</th>
        <th>fill% / 时长</th>
        <th>语速</th>
        <th>状态</th>
      </tr>
    </thead>
    <tbody>
      {"".join(rows_html)}
    </tbody>
  </table>

<script>
const vOrig = document.getElementById('vOrig');
const vDub = document.getElementById('vDub');
const origOffset = {orig_offset_s:.3f};
function syncPlay() {{
  vOrig.currentTime = origOffset + vDub.currentTime;
  vOrig.muted = true;
  vDub.muted = false;
  vOrig.play();
  vDub.play();
}}
function syncPause() {{
  vOrig.pause();
  vDub.pause();
}}
function swapMute() {{
  vOrig.muted = !vOrig.muted;
  vDub.muted = !vDub.muted;
}}
function seekBoth(ms) {{
  const t = Math.max(0, ms / 1000.0);
  vOrig.currentTime = origOffset + t;
  vDub.currentTime = t;
  vOrig.muted = true;
  vDub.muted = false;
  vOrig.play();
  vDub.play();
}}
function switchDubTrack(filename, btnId) {{
  const curTime = vDub.currentTime || 0;
  const wasPlaying = !vDub.paused;
  const wasMuted = vDub.muted;
  vDub.src = filename;
  vDub.muted = wasMuted;
  vDub.addEventListener('loadedmetadata', function onMeta() {{
    vDub.removeEventListener('loadedmetadata', onMeta);
    vDub.currentTime = curTime;
    if (wasPlaying) {{
      vDub.play();
    }}
  }});
  const titleEl = document.getElementById('dubTitle');
  if (titleEl) {{
    titleEl.textContent = '中文配音 + 硬字幕成片 (' + filename + ')';
  }}
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  const activeBtn = document.getElementById(btnId);
  if (activeBtn) {{
    activeBtn.classList.add('active');
  }}
}}
</script>
</body>
</html>"""

    review_path = chunk_dir / "review.html"
    if human_warnings:
        warning_html = "<section class='human-edit-warnings'><h2>Human-locked Glossary warnings</h2><ul>"
        warning_html += "".join(f"<li>Cue {w['cue_id']}: {html.escape(w['source'])} requires "
                                f"{html.escape(w['target'])}; retained human text: {html.escape(w['human_zh'])}</li>"
                                for w in human_warnings)
        warning_html += "</ul></section>"
        review_html = review_html.replace("</body>", warning_html + "</body>")
    review_path.write_text(review_html, encoding="utf-8")
    return report, review_path
