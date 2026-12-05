"""POS-aware single-line and bilingual subtitle card segmentation & timing alignment."""

from __future__ import annotations

import difflib
import logging
import math
import re
import threading
import warnings
from typing import Any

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
    preserve_speech: bool = False,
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
    if preserve_speech:
        card_windows[-1] = (last_s, max(last_e, actual_end_ms))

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
    reading_cps: float = 0.0,
    max_hold_ms: int = 800,
    chunk_duration_ms: int | None = None,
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
            preserve_speech=bool(reading_cps and max_hold_ms),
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
        if reading_cps and max_hold_ms:
            if cur["end_ms"] > nxt["start_ms"]:
                raise ValueError("Overlapping speech/card timing cannot safely receive reading hold")
            continue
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
    _apply_reading_hold(all_cards, synced_cues, reading_cps=reading_cps, max_hold_ms=max_hold_ms,
                        chunk_duration_ms=chunk_duration_ms, bilingual=bilingual)
    return all_cards


def effective_subtitle_read_length(text: str) -> float:
    """Han/non-ASCII letters count 1, ASCII letters/digits 0.5; punctuation/space 0.

    Bilingual cards add both displayed lines. This is a deterministic layout
    policy, not a measured reading-speed claim.
    """
    return sum(0.5 if c.isascii() else 1.0 for c in text if c.isalnum())


def _apply_reading_hold(cards, cues, *, reading_cps, max_hold_ms, chunk_duration_ms, bilingual):
    if (isinstance(reading_cps, bool) or not isinstance(reading_cps, (int, float))
            or not math.isfinite(reading_cps) or not (reading_cps == 0 or 1 <= reading_cps <= 60)):
        raise ValueError("reading_cps must be 0 or finite in [1, 60]")
    if type(max_hold_ms) is not int or not 0 <= max_hold_ms <= 800:
        raise ValueError("max_hold_ms must be an integer in [0, 800]")
    if chunk_duration_ms is not None and (type(chunk_duration_ms) is not int or chunk_duration_ms < 0):
        raise ValueError("chunk_duration_ms must be a nonnegative integer")
    if not reading_cps or not max_hold_ms:
        return
    # Without an actual Chunk cap the API cannot safely extend a display.
    by_id = {int(c["id"]): c for c in cues}
    if chunk_duration_ms is not None and any(int(c.get("actual_end_ms", c.get("end_ms", 0))) > chunk_duration_ms for c in cues):
        raise ValueError("Speech exceeds actual Chunk duration; reading hold cannot truncate it")
    next_start = {int(c["id"]): int(cues[i + 1].get("actual_start_ms", cues[i + 1].get("start_ms", 0)))
                  for i, c in enumerate(cues[:-1])}
    for i, card in enumerate(cards):
        if chunk_duration_ms is not None and card["part_index"] == card["part_count"]:
            card["end_ms"] = min(card["end_ms"], chunk_duration_ms)
        length = effective_subtitle_read_length(card["zh"])
        if bilingual:
            length += effective_subtitle_read_length(card.get("en", ""))
        required_ms = int(math.ceil(length / reading_cps * 1000))
        base_end = int(card["end_ms"])
        wanted = max(0, required_ms - (base_end - int(card["start_ms"])))
        extra = 0
        cue = by_id[card["cue_id"]]
        speech_end = int(cue.get("actual_end_ms", cue.get("end_ms", base_end)))
        if card["part_index"] == card["part_count"] and base_end >= speech_end and chunk_duration_ms is not None:
            cap = chunk_duration_ms
            if card["cue_id"] in next_start:
                cap = min(cap, next_start[card["cue_id"]] - 40)
            if i + 1 < len(cards):
                cap = min(cap, cards[i + 1]["start_ms"] - 40)
            extra = min(wanted, max_hold_ms, max(0, cap - base_end))
            # ASS has centisecond precision. Round down only the added hold.
            extra -= extra % 10
            card["end_ms"] = base_end + extra
        card["reading_hold_ms"] = extra
        card["reading_shortfall_ms"] = max(0, wanted - extra)
