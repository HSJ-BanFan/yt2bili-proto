"""Fact conservation, adjacent-cue anti-duplication, and spoken candidate coherence gates."""

from __future__ import annotations

import math
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any

from ..glossary.audit import check_group_terminology, check_untranslated_generic_concepts
from ..glossary.matcher import match_terms_in_text
from ..profiles import ToneCardConfig
from ..glossary.recall import _canonical_sing_word
from ..llm.client import _strip_thought_tags
from ..utils import count_spoken_syllables, extract_numbers_and_codes

_CN_DIGIT_MAP = {
    "0": "零",
    "1": "一",
    "2": "二两",
    "3": "三",
    "4": "四",
    "5": "五",
    "6": "六",
    "7": "七",
    "8": "八",
    "9": "九",
}

_ACRONYM_EQUIVALENTS = {
    "UI": ("界面",), "UX": ("交互", "体验"), "OS": ("系统", "操作系统"),
    "DB": ("数据库",), "URL": ("链接", "网址"), "FPS": ("帧",), "QA": ("质检", "测试"),
}
_SHORT_RESPONSES = {"yeah", "yep", "yes", "right", "sure", "no", "nope", "ok", "okay", "oh"}


def _short_response_ok(en: str, zh: str, window_ms: int | None) -> bool:
    words = re.findall(r"[a-z]+", en.lower())
    return bool(
        window_ms is not None and 0 < window_ms <= 1200
        and 1 <= len(words) <= 2 and all(w in _SHORT_RESPONSES for w in words)
        and _normalized_intent(zh) in set("对行好嗯不哦是")
    )


def _discount_equivalent(number: str, source: str, zh: str) -> bool:
    matches = list(re.finditer(r"\b(\d{1,2})%\s*off\b", source, re.IGNORECASE))
    for match in matches:
        if match.group(1) != number:
            continue
        # A second non-discount occurrence still needs ordinary number conservation.
        if any(not (match.start(1) <= m.start() < match.end(1))
               for m in re.finditer(rf"(?<![\w.]){re.escape(number)}(?![\w.])", source)):
            continue
        remaining = 100 - int(number)
        digits = str(remaining).rstrip("0")
        folded = "".join(_CN_DIGIT_MAP[d][0] for d in digits) + "折"
        if re.search(rf"(?<![零一二三四五六七八九十百]){folded}", zh) or (remaining == 50 and "半价" in zh):
            return True
    return bool(number == "50" and re.search(r"\b50%", source) and not matches and any(s in zh for s in ("一半", "半数", "二分之一")))

_MATCH_EN_STOPWORDS = frozenset(
    {
        "i", "m", "s", "t", "re", "ve", "ll", "d", "the", "a", "an", "to", "of", "and", "in", "is",
        "it", "that", "this", "gonna", "wanna", "yeah", "yes", "no", "oh", "uh", "um", "you", "we",
        "they", "he", "she", "so", "just", "like", "be", "are", "was", "were", "have", "has", "had",
        "do", "does", "did", "for", "on", "with", "at", "as", "but", "or", "if", "now", "well",
        "ok", "okay",
    }
)
_MATCH_SPOKEN_NUM_WORDS = frozenset(
    {
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
        "nineteen", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
        "hundred", "thousand", "million", "o", "oh",
    }
)

_CONTINUATION_ELLIPSIS_RE = re.compile(r"(?:……|…|\.{3})\s*[”’\"')）]?\s*$")
_EDGE_PUNCT_TAIL_RE = re.compile(r"[\s，,。\.、；;：:！!？\?…—\-~\"'“”‘’()（）]+$")
_EDGE_PUNCT_HEAD_RE = re.compile(r"^[\s，,。\.、；;：:！!？\?…—\-~\"'“”‘’()（）]+")

_BOUNDARY_DUP_1CHAR = set("能会要让把给去来就也都但而并是")
_BOUNDARY_DUP_2CHAR = {
    "可以", "能够", "应该", "需要", "必须", "因为", "所以", "如果", "但是", "而且",
    "并且", "或者", "然后", "接着", "就是", "其实", "已经", "正在", "就会", "就能",
    "也能", "还能", "都会", "都能", "不仅", "虽然", "不过", "只是", "甚至", "还是",
    "也是", "都是", "不是", "为了", "通过", "关于",
}
_BOUNDARY_DUP_STEM_PAIRS = {("能够", "能"), ("能", "能够")}
_NON_MODAL_SUFFIXES: dict[str, set[str]] = {
    "能": {
        "功能", "性能", "技能", "智能", "潜能", "本能", "全能", "产能",
        "效能", "耗能", "节能", "动能", "势能", "电能", "热能", "光能",
        "核能", "高能", "低能", "无能", "万能", "体能",
    },
    "会": {
        "机会", "会议", "社会", "体会", "误会", "大会", "协会", "工会",
        "约会", "展会", "晚会", "聚会", "教会", "议会", "领会", "理会",
        "照会", "行会", "商会", "总会", "分会", "例会",
    },
    "要": {
        "重要", "主要", "必要", "首要", "次要", "概要", "摘要", "纲要",
        "提要", "纪要", "简要", "紧要", "险要", "机要", "政要", "权要",
    },
    "来": {
        "未来", "原来", "本来", "后来", "以来", "从来", "向来", "历来",
        "近来", "外来", "年来", "月来", "日来",
    },
    "去": {"过去", "逝去", "离去", "死去"},
    "就": {"成就", "造就", "迁就", "将就"},
    "都": {"首都", "成都", "古都", "大都", "帝都", "魔都", "花都"},
    "并": {"合并", "兼并", "吞并", "归并", "一并"},
    "让": {"转让", "避让", "礼让", "退让", "谦让", "忍让", "出让"},
    "把": {"火把", "车把", "门把", "拖把", "扫把"},
    "给": {"供给", "补给", "配给", "自给"},
}


class TranslationCoherenceError(ValueError):
    """Unsafe automatic cue text must be corrected before TTS/rendering."""

    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("Unsafe cue translation: " + ", ".join(issues))


def _clean_spoken_zh(text: str) -> str:
    s = _strip_thought_tags(text).strip()
    s = re.sub(r"^(?:译文|配音稿|中文|最终译文|润色后|修改后|改写后|扩写后)[:：]\s*", "", s)
    s = s.strip().strip('"').strip("'")
    s = re.sub(r"[（(]\s*(?:注|译注|意指|即)[^）)]*[）)]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _norm_en_tokens_for_match(text: str) -> list[str]:
    """Normalize alphanumeric English tokens, collapsing digits & spoken numbers to '#num'."""
    out: list[str] = []
    for tok in re.findall(r"[a-z]+|[0-9]+", str(text or "").lower()):
        if tok.isdigit() or tok in _MATCH_SPOKEN_NUM_WORDS:
            if not out or out[-1] != "#num":
                out.append("#num")
        else:
            out.append(tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok)
    return out


def _en_lexical_match_ok(candidate: str, original: str) -> bool:
    """Verify an LLM-cleaned English cue still aligns lexically with the original ASR cue."""
    orig_toks = _norm_en_tokens_for_match(original)
    cand_toks = _norm_en_tokens_for_match(candidate)
    if not orig_toks:
        return True
    if not cand_toks:
        return False
    if len(cand_toks) > max(len(orig_toks) + 6, int(len(orig_toks) * 1.65)):
        return False
    if len(orig_toks) >= 5 and len(cand_toks) < max(2, int(len(orig_toks) * 0.45)):
        return False

    orig_c = {t for t in orig_toks if t not in _MATCH_EN_STOPWORDS and t != "#num"}
    cand_c = {t for t in cand_toks if t not in _MATCH_EN_STOPWORDS and t != "#num"}
    if not orig_c or not cand_c:
        oa, ca = set(orig_toks), set(cand_toks)
        return (len(oa & ca) / max(1, len(oa | ca))) >= 0.30
    jaccard_c = len(orig_c & cand_c) / max(1, len(orig_c | cand_c))
    if jaccard_c >= 0.35:
        return True
    oa, ca = set(orig_toks), set(cand_toks)
    return (len(oa & ca) / max(1, len(oa | ca))) >= 0.50


def _clean_en_text(candidate: str | None, fallback: str) -> str:
    if not candidate:
        return fallback
    s = re.sub(r"\s+", " ", str(candidate).strip().strip('"').strip("'"))
    if not s or re.search(r"[\u4e00-\u9fff]", s):
        return fallback
    if len(fallback) >= 12 and (len(s) < len(fallback) * 0.45 or len(s) > len(fallback) * 2.1):
        return fallback
    if fallback and not _en_lexical_match_ok(s, fallback):
        return fallback
    return s


def _chinese_integer(value: int) -> str:
    if value == 0:
        return "零"
    for unit, name in ((100000000, "亿"), (10000, "万")):
        if value >= unit:
            head, tail = divmod(value, unit)
            return _chinese_integer(head) + name + (("零" if tail < unit // 10 else "") + _chinese_integer(tail) if tail else "")
    result = ""
    remainder = value
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        digit, remainder = divmod(remainder, unit)
        if digit:
            result += _CN_DIGIT_MAP[str(digit)][0] + name
        elif remainder and result and not result.endswith("零"):
            result += "零"
    return result[1:] if result.startswith("一十") else result


def _number_present_in_zh(num_str: str, zh: str) -> bool:
    clean = num_str.replace(",", "")
    if re.search(rf"(?<![\d.]){re.escape(num_str)}(?![\d.])", zh) or re.search(rf"(?<![\d.]){re.escape(clean)}(?![\d.])", zh):
        return True
    forms: set[str] = set()
    if clean.isdigit():
        forms.add(_chinese_integer(int(clean)))
        forms.add("".join(_CN_DIGIT_MAP[d][0] for d in clean))
    elif re.fullmatch(r"\d+\.\d+", clean):
        head, tail = clean.split(".")
        forms.add(_chinese_integer(int(head)) + "点" + "".join(_CN_DIGIT_MAP[d][0] for d in tail))
    numeral_chars = "零〇一二两三四五六七八九十百千万亿点"
    normalized = zh.replace("两", "二").replace("〇", "零")
    return any(re.search(rf"(?<![{numeral_chars}]){re.escape(form)}(?![{numeral_chars}])", normalized) for form in forms)


def _normalized_intent(text: str) -> str:
    return "".join(ch.casefold() for ch in unicodedata.normalize("NFKC", text) if ch.isalnum())


def _english_restart(left: str, right: str) -> bool:
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", left.casefold())
    following = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", right.casefold())
    had_filler = bool(words and words[-1] in {"um", "uh", "erm", "er"})
    while words and words[-1] in {"um", "uh", "erm", "er"}:
        words.pop()
    return bool(
        2 <= len(words) <= 8
        and len(following) > len(words)
        and following[: len(words)] == words
        and (had_filler or not re.search(r"[.!?]\s*$", left))
    )


def check_adjacent_cue_coherence(
    en_list: list[str],
    zh_list: list[str],
    *,
    protected_cues: list[bool] | None = None,
    check_single_cues: bool = True,
) -> tuple[bool, list[str]]:
    """Conservative full-intent duplicate and broken-modifier checks across any adjacent cues."""
    if len(en_list) != len(zh_list) or (protected_cues is not None and len(protected_cues) != len(zh_list)):
        return False, ["group_len_mismatch"]
    protected = protected_cues if protected_cues is not None else [False] * len(zh_list)
    issues: list[str] = []
    for idx in range(len(zh_list) - 1):
        if protected[idx] and protected[idx + 1]:
            continue
        left, right = str(zh_list[idx] or ""), str(zh_list[idx + 1] or "")
        a, b = _normalized_intent(left), _normalized_intent(right)
        restart = _english_restart(en_list[idx], en_list[idx + 1])
        if a and b and restart:
            exact = a == b and len(a) >= 4
            marker_pattern = r"\d+|[零一二三四五六七八九十百千万两]+|不|没|未|无|别|能|可|会|要|必须"
            near = (
                min(len(a), len(b)) >= 8
                and re.findall(marker_pattern, a) == re.findall(marker_pattern, b)
                and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.90
            )
            if exact or near:
                issues.append(f"adjacent_duplicate:{idx}->{idx + 1}:restart")

        left_core = re.sub(r"[\s，。！？、,.!?；;：:]+$", "", left)
        right_core = re.sub(r"^[\s，。！？、,.!?；;：:]+", "", right)
        compressed = bool(re.search(r"(?:净|清洁)上下文(?:子)?\s*(?:AI\s*)?助手", right_core, re.IGNORECASE))
        strong_tail = left_core.endswith(("全新的", "崭新的", "干净的", "新的"))
        independent_restart = bool(re.match(r"\s*(?:a|an)\s+(?:new|clean|fresh)\b", en_list[idx + 1], re.IGNORECASE))
        clause_restart = bool(re.match(r"(?:然后|因此|所以|但是|接下来|我们(?:要|会)|它(?:会|能))", right_core))
        if strong_tail and (compressed or independent_restart or clause_restart):
            issues.append(f"dangling_modifier:{idx}->{idx + 1}")

    for idx, text in enumerate(zh_list):
        if (
            check_single_cues
            and not protected[idx]
            and re.search(r"(?:净|清洁)上下文(?:子)?\s*(?:AI\s*)?助手", str(text), re.IGNORECASE)
        ):
            issue = f"compressed_modifier:{idx}:clean_context"
            if issue not in issues:
                issues.append(issue)
    return not issues, issues


AUDIT_POLICY_VERSION = "fact-coherence-equivalence-v1"


def validate_translation_cues(
    cues: list[dict[str, Any]],
    glossary_data: dict[str, Any] | None = None,
    *,
    previous_cue: dict[str, Any] | None = None,
    tone: ToneCardConfig | None = None,
) -> None:
    """Fail closed on unsafe automatic text without changing protected cues or timing."""
    en = [str(c.get("text_en") or c.get("en_clean") or "") for c in cues]
    zh = [str(c.get("zh_initial") or c.get("zh_draft") or "") for c in cues]
    protected = [bool(c.get("locked") or c.get("manual_override")) for c in cues]
    _, issues = check_adjacent_cue_coherence(en, zh, protected_cues=protected)
    if previous_cue and cues:
        prev_en = str(previous_cue.get("text_en") or previous_cue.get("en_clean") or "")
        prev_zh = str(previous_cue.get("final_zh") or previous_cue.get("zh_initial") or previous_cue.get("zh_draft") or "")
        _, boundary_issues = check_adjacent_cue_coherence(
            [prev_en, en[0]],
            [prev_zh, zh[0]],
            protected_cues=[True, protected[0]],
            check_single_cues=False,
        )
        issues.extend("previous_chunk:" + issue for issue in boundary_issues)
    groups: list[list[dict[str, Any]]] = []
    for cue in cues:
        if not groups or cue.get("sentence_id", cue["id"]) != groups[-1][0].get("sentence_id", groups[-1][0]["id"]):
            groups.append([])
        groups[-1].append(cue)
    for group in groups:
        if any(c.get("locked") or c.get("manual_override") for c in group):
            continue
        _, group_issues = check_group_coherence(
            [str(c.get("text_en") or c.get("en_clean") or "") for c in group],
            [str(c.get("zh_initial") or c.get("zh_draft") or "") for c in group],
            glossary_data=glossary_data, tone=tone,
            source_windows_ms=[int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)) for c in group],
        )
        issues.extend(f"sentence:{group[0].get('sentence_id', group[0]['id'])}:{i}" for i in group_issues)
    if issues:
        raise TranslationCoherenceError(issues)


def _is_valid_spoken_candidate(
    zh_text: str,
    en_text: str,
    glossary_data: dict[str, Any] | None = None,
    ref_zh: str | None = None,
    source_window_ms: int | None = None,
) -> bool:
    """Allow normal Chinese text, or pure kept-English glossary terms / acronyms / numbers without stray untranslated English."""
    z = (zh_text or "").strip()
    if _short_response_ok(en_text, z, source_window_ms):
        return True
    if len(z) < 2:
        return False
    if re.search(r"[\u4e00-\u9fff]", z):
        return True

    alpha_tokens = re.findall(r"[A-Za-z][A-Za-z0-9._-]*", z)
    has_digits = bool(re.search(r"\d", z))
    if not alpha_tokens and not has_digits:
        return False

    if not alpha_tokens:
        return True

    allowed_words: set[str] = set()
    if glossary_data:
        for ent in match_terms_in_text(en_text, glossary_data, include_proposed=True):
            policy = str(ent.get("policy") or "").strip().lower()
            tgt = str(ent.get("target") or "")
            is_kept_en = policy in ("keep", "keep_with_note") or (
                tgt.isascii() and not re.search(r"[\u4e00-\u9fff]", tgt)
            )
            if not is_kept_en:
                continue
            for phrase in (ent.get("source"), tgt, *(ent.get("aliases") or [])):
                for w in re.findall(r"[A-Za-z0-9]+", str(phrase or "").lower()):
                    allowed_words.add(w)
                    allowed_words.add(_canonical_sing_word(w))
    for acr in re.findall(r"\b[A-Z]{2,5}\b", en_text or ""):
        allowed_words.add(acr.lower())
    if not allowed_words and ref_zh and not re.search(r"[\u4e00-\u9fff]", ref_zh):
        for w in re.findall(r"[A-Za-z0-9]+", ref_zh.lower()):
            allowed_words.add(w)
            allowed_words.add(_canonical_sing_word(w))

    if not allowed_words:
        return False

    for tok in alpha_tokens:
        parts = re.findall(r"[a-z0-9]+", tok.lower())
        if not parts:
            return False
        for p in parts:
            if p not in allowed_words and _canonical_sing_word(p) not in allowed_words:
                return False
    return True


def check_group_coherence(
    group_en_list: list[str],
    group_zh_list: list[str],
    *,
    min_syl_per_cue: list[int] | None = None,
    ref_zh_list: list[str] | None = None,
    glossary_data: dict[str, Any] | None = None,
    tone: ToneCardConfig | None = None,
    source_windows_ms: list[int] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic whole-group coherence, fact-conservation, and terminology validator for a sentence_id group."""
    issues: list[str] = []
    if not group_zh_list or len(group_zh_list) != len(group_en_list):
        return False, ["group_len_mismatch"]

    n_cues = len(group_zh_list)

    for idx, raw_z in enumerate(group_zh_list):
        z = (raw_z or "").strip()
        ref_z = ref_zh_list[idx] if ref_zh_list and idx < len(ref_zh_list) else None
        window = source_windows_ms[idx] if source_windows_ms is not None else None
        short_ok = _short_response_ok(group_en_list[idx], z, window)
        if not _is_valid_spoken_candidate(z, group_en_list[idx], glossary_data, ref_z, window):
            issues.append(f"empty_sibling:{idx}")
            continue
        req_min = 2
        if min_syl_per_cue is not None and idx < len(min_syl_per_cue):
            req_min = max(2, int(min_syl_per_cue[idx]))
        syl = count_spoken_syllables(z)
        if syl < req_min and not short_ok:
            issues.append(f"short_sibling:{idx}:{syl}<{req_min}")
        if idx < n_cues - 1 and _CONTINUATION_ELLIPSIS_RE.search(z):
            issues.append(f"continuation_ellipsis:{idx}")

    _, adjacent_issues = check_adjacent_cue_coherence(group_en_list, group_zh_list)
    issues.extend(adjacent_issues)

    for idx in range(n_cues - 1):
        left_core = _EDGE_PUNCT_TAIL_RE.sub("", (group_zh_list[idx] or "").strip())
        right_core = _EDGE_PUNCT_HEAD_RE.sub("", (group_zh_list[idx + 1] or "").strip())
        if not left_core or not right_core:
            continue
        dup_found = False
        if len(left_core) >= 2 and len(right_core) >= 2:
            tail2 = left_core[-2:]
            head2 = right_core[:2]
            if tail2 == head2 and tail2 in _BOUNDARY_DUP_2CHAR:
                issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{tail2}")
                dup_found = True
        if not dup_found:
            for l_stem, r_stem in _BOUNDARY_DUP_STEM_PAIRS:
                if left_core.endswith(l_stem) and right_core.startswith(r_stem):
                    issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{l_stem}/{r_stem}")
                    dup_found = True
                    break
        if not dup_found:
            ch = left_core[-1]
            if ch in _BOUNDARY_DUP_1CHAR and right_core[0] == ch:
                tail2 = left_core[-2:] if len(left_core) >= 2 else ""
                if tail2 not in _NON_MODAL_SUFFIXES.get(ch, ()) and not (
                    ch == "去" and right_core.startswith("去年")
                ):
                    issues.append(f"boundary_duplicate:{idx}->{idx + 1}:{ch}")

    combined_en = " ".join(str(x or "") for x in group_en_list)
    combined_zh = " ".join(str(x or "") for x in group_zh_list)

    for num in dict.fromkeys(extract_numbers_and_codes(combined_en)):
        if not _number_present_in_zh(num, combined_zh) and not _discount_equivalent(num, combined_en, combined_zh):
            issues.append(f"group_dropped_number:{num}")
    if re.search(r"\bhalf\b(?!-)", combined_en, re.IGNORECASE) and not any(
        s in combined_zh for s in ("一半", "半数", "二分之一", "半价", "半个", "半小时", "半天")
    ):
        issues.append("group_dropped_number:half")

    keep_acronyms = set((tone or ToneCardConfig()).acronym_keep)
    for ent in match_terms_in_text(combined_en, glossary_data, include_proposed=False):
        if ent.get("policy") in ("keep", "keep_with_note"):
            keep_acronyms.update(re.findall(r"\b[A-Z]{2,5}\b", str(ent.get("source") or "")))
    for acr in sorted(set(re.findall(r"\b[A-Z]{2,5}\b", combined_en))):
        must_keep = acr in keep_acronyms
        present = bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(acr)}(?![A-Za-z0-9_])", combined_zh))
        equivalent = not must_keep and any(z in combined_zh for z in _ACRONYM_EQUIVALENTS.get(acr, ()))
        if (must_keep or acr in _ACRONYM_EQUIVALENTS) and not present and not equivalent:
            issues.append(f"group_dropped_acronym:{acr}")

    _, term_issues = check_group_terminology(
        group_en_list,
        group_zh_list,
        glossary_data,
        ref_zh_list=ref_zh_list,
    )
    issues.extend(term_issues)

    return len(issues) == 0, issues


def check_semantic_integrity(
    text_en: str,
    zh_initial: str,
    zh_candidate: str,
    *,
    target_syllables: int | None = None,
    direction: str = "shorten",
    glossary_data: dict[str, Any] | None = None,
    tone: ToneCardConfig | None = None,
    source_window_ms: int | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic guard for both shortening and expansion rewrites."""
    issues: list[str] = []
    cand = zh_candidate.strip()
    if len(cand) < 2 and not _short_response_ok(text_en, cand, source_window_ms):
        return False, ["empty_candidate"]
    if not _is_valid_spoken_candidate(cand, text_en, glossary_data, zh_initial, source_window_ms):
        return False, ["no_chinese_chars"]
    issues.extend(check_untranslated_generic_concepts(cand, glossary_data))

    init_syl = count_spoken_syllables(zh_initial)
    cand_syl = count_spoken_syllables(cand)

    if direction == "expand":
        if cand_syl < init_syl:
            issues.append("shorter_than_initial")
        win_floor = (target_syllables + 4) if target_syllables is not None else 0
        max_allowed_syl = max(init_syl + 4, int(math.ceil(init_syl * 1.75)), win_floor)
        if cand_syl > max_allowed_syl:
            issues.append("over_expanded")
    else:
        min_syl = max(4, int(init_syl * 0.42))
        if target_syllables is not None:
            min_syl = min(min_syl, max(2, int(target_syllables * 0.72)))
        if init_syl >= 10 and cand_syl < min_syl:
            issues.append("over_compressed")

    init_clean = re.sub(r"\s+", "", zh_initial)
    cand_clean = re.sub(r"\s+", "", cand)
    if cand_clean.endswith(("，", "、", ",", "：", ":")):
        if not init_clean.endswith(("，", "、", ",")):
            issues.append("dangling_comma")

    _, facts = check_group_coherence([text_en], [cand], glossary_data=glossary_data, tone=tone,
                                    source_windows_ms=[source_window_ms] if source_window_ms is not None else None)
    for fact in facts:
        if fact.startswith("group_dropped_number:"):
            issues.append(fact.replace("group_dropped_number:", "dropped_number:", 1))
        elif fact.startswith("group_dropped_acronym:"):
            issues.append(fact.replace("group_dropped_acronym:", "dropped_acronym:", 1))

    if glossary_data:
        _, term_issues = check_group_terminology(
            [text_en],
            [cand],
            glossary_data,
            ref_zh_list=[zh_initial],
        )
        issues.extend(term_issues)

    return len(issues) == 0, issues


def _reflection_candidate_ok(
    en_clean: str,
    zh_draft: str,
    zh_polished: str,
    *,
    glossary_data: dict[str, Any] | None = None,
    tone: ToneCardConfig | None = None,
    source_window_ms: int | None = None,
) -> bool:
    cand = zh_polished.strip()
    if not _is_valid_spoken_candidate(cand, en_clean, glossary_data, zh_draft, source_window_ms):
        return False
    if check_untranslated_generic_concepts(cand, glossary_data):
        return False
    draft_syl = count_spoken_syllables(zh_draft)
    cand_syl = count_spoken_syllables(cand)
    if draft_syl >= 8 and (cand_syl < max(4, int(draft_syl * 0.45)) or cand_syl > int(draft_syl * 1.85)):
        return False
    _, facts = check_group_coherence([en_clean], [cand], glossary_data=glossary_data, tone=tone,
                                    source_windows_ms=[source_window_ms] if source_window_ms is not None else None)
    if any(i.startswith(("group_dropped_number:", "group_dropped_acronym:")) for i in facts):
        return False
    if glossary_data:
        term_ok, _ = check_group_terminology([en_clean], [cand], glossary_data, ref_zh_list=[zh_draft])
        if not term_ok:
            return False
    return True
