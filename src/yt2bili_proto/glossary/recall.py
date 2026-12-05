"""Zero-LLM statistical candidate term recall and 4-way classification merge."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

from ..utils import sha256_obj
from .matcher import _compile_phrase_matcher, source_entities
from .schema import (
    GENERIC_CONCEPT_TARGETS,
    _clamp_term_note,
    _clean_glossary_value,
    _infer_term_strictness,
    _iter_glossary_entries,
    _norm_term_key,
    _record_term_conflict,
    _strip_edge_punct,
    ensure_glossary_schema,
)

RECALL_STRATEGY_VERSION = 2


def _sentence_records(chunk_pairs: list[tuple[str, list[dict[str, Any]]]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for chunk_id, cues in chunk_pairs:
        groups: list[list[dict[str, Any]]] = []
        for cue in cues:
            if (groups and cue.get("sentence_id") is not None
                    and groups[-1][0].get("sentence_id") == cue["sentence_id"]):
                groups[-1].append(cue)
            else:
                groups.append([cue])
        for group in groups:
            text = " ".join(str(c.get("text_en") or "") for c in group).strip()
            records.append({"text": text, "chunk_id": chunk_id,
                            "sentence_id": group[0].get("sentence_id", group[0].get("id")),
                            "evidence_id": sha256_obj([chunk_id, group[0].get("sentence_id"), text])[:20]})
    return records


def _complete_recall(
    scored: list[dict[str, Any]], chunk_pairs: list[tuple[str, list[dict[str, Any]]]],
    existing_keys: set[str], max_candidates: int,
) -> list[dict[str, Any]]:
    records = _sentence_records(chunk_pairs)
    protected: dict[str, dict[str, Any]] = {}
    for record in records:
        for entity in source_entities(record["text"]):
            term = entity["term"]
            key = _norm_term_key(term)
            if key not in existing_keys:
                protected.setdefault(key, {"term": term, "key": key, "freq": 1, "score": 0,
                                           "signals": ["protected_identity"], "protected": True,
                                           "kind": entity["kind"]})
    selected = [*protected.values(),
                *[c for c in scored if _norm_term_key(c["term"]) not in protected][:max(0, max_candidates)]]
    for candidate in selected:
        term = candidate["term"]
        matcher = _compile_phrase_matcher(term)
        hits: list[dict[str, Any]] = []
        for record in records:
            match = matcher.search(record["text"])
            if not match:
                continue
            before = record["text"][max(0, match.start() - 80):match.start()]
            after = record["text"][match.end():match.end() + 80]
            definition = bool(
                re.search(r"\b(?:define|defines|definition of|called|named|term|word)\s+[`\"']?$", before, re.I)
                or re.match(r"\s+(?:means|refers to|is defined as)\b", after, re.I))
            start = max(0, ((match.start() - 90) // 120) * 120) if len(record["text"]) > 240 else 0
            end = max(match.end(), min(len(record["text"]), start + 240))
            excerpt = record["text"][start:end]
            hits.append({**record, "text": excerpt, "definition": definition,
                         "evidence_id": sha256_obj([record["evidence_id"], excerpt])[:20]})
        hits.sort(key=lambda hit: not hit["definition"])
        chosen = hits[:1]
        if chosen:
            second = next((hit for hit in reversed(hits) if hit["chunk_id"] != chosen[0]["chunk_id"]), None)
            if second is None:
                second = next((hit for hit in reversed(hits) if hit["evidence_id"] != chosen[0]["evidence_id"]), None)
            if second:
                chosen.append(second)
        candidate["examples"] = [hit["text"] for hit in chosen]
        candidate["evidence"] = chosen
        candidate["candidate_id"] = sha256_obj(["candidate", _norm_term_key(term)])
        if _canonical_sing_word(term) == "comment" and not candidate.get("protected"):
            texts = " ".join(hit["text"] for hit in hits).lower()
            candidate["multiple_senses"] = bool(
                re.search(r"\bcode\s+comments?\b", texts) and re.search(r"\breview\s+comments?\b", texts))
    return selected

_TERM_RECALL_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when", "while", "where", "which",
    "who", "whom", "whose", "that", "this", "these", "those", "there", "here", "what", "how", "why",
    "is", "are", "was", "were", "be", "been", "being", "am", "do", "does", "did", "done", "doing",
    "have", "has", "had", "having", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "to", "of", "in", "on", "at", "for", "with", "by", "from", "into", "onto",
    "out", "up", "down", "off", "over", "under", "about", "through", "between", "against", "without",
    "within", "across", "around", "along", "before", "after", "during", "until", "since", "as",
    "than", "so", "not", "no", "nor", "yes", "yeah", "yep", "nope", "ok", "okay", "alright", "well",
    "just", "very", "really", "actually", "basically", "literally", "pretty", "quite", "kind", "sort",
    "like", "also", "too", "even", "still", "already", "always", "never", "often", "usually", "maybe",
    "probably", "definitely", "certainly", "simply", "only", "much", "many", "more", "most", "less",
    "least", "some", "any", "each", "every", "all", "both", "few", "several", "other", "another",
    "same", "different", "such", "own", "new", "old", "good", "bad", "great", "nice", "big", "small",
    "little", "long", "short", "high", "low", "right", "left", "first", "second", "third", "last",
    "next", "previous", "current", "real", "true", "false", "sure", "clear", "simple", "easy", "hard",
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself", "we", "us", "our", "ours",
    "they", "them", "their", "theirs", "he", "him", "his", "she", "her", "hers", "it", "its", "itself",
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "get", "gets", "got", "getting", "make", "makes", "made", "making", "take", "takes", "took",
    "give", "gives", "gave", "go", "goes", "went", "going", "gonna", "wanna", "gotta", "come", "comes",
    "came", "see", "sees", "saw", "look", "looks", "looked", "want", "wants", "wanted", "need", "needs",
    "needed", "use", "uses", "used", "using", "try", "tries", "tried", "trying", "say", "says", "said",
    "saying", "tell", "tells", "told", "ask", "asks", "asked", "think", "thinks", "thought", "know",
    "knows", "knew", "feel", "feels", "felt", "mean", "means", "meant", "keep", "keeps", "kept",
    "let", "lets", "put", "puts", "set", "sets", "start", "starts", "started", "stop", "stops",
    "work", "works", "worked", "working", "call", "calls", "called", "calling", "show", "shows",
    "change", "changes", "changed", "move", "moves", "moved", "add", "adds", "added", "create",
    "build", "write", "read", "run", "running", "help", "helps", "find", "found", "talk", "talking",
    "thing", "things", "stuff", "way", "ways", "time", "times", "day", "part", "piece", "bit", "lot",
    "lots", "point", "case", "example", "question", "questions", "answer", "answers", "idea", "ideas",
    "something", "anything", "everything", "nothing", "someone", "anyone", "everyone", "now", "today",
    "back", "away", "again", "inside", "outside", "because", "though", "although", "however", "anyway",
    "almost", "enough", "either", "neither", "whether",
    "don't", "doesn't", "didn't", "won't", "wouldn't", "can't", "couldn't", "shouldn't", "isn't",
    "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't", "it's", "that's", "there's",
    "here's", "what's", "who's", "i'm", "you're", "we're", "they're", "i've", "you've", "we've",
    "they've", "i'll", "you'll", "we'll", "they'll", "i'd", "you'd", "we'd", "they'd", "let's",
    "video", "videos", "people", "person", "user", "users",
}

_META_PREFIX_WORDS = {
    "term", "word", "concept", "phrase", "name", "type", "kind", "sort", "form",
    "part", "bit", "piece", "section", "called", "new", "old", "real", "actual", "main",
}

_DEF_PATTERN_RE = re.compile(
    r"\b(?:new\s+term|the\s+term|term|called|call\s+(?:this|it|them)|defines?|definition\s+of|section\s+on|for\s+the\s+word)\s+"
    r"[\"'`“]?([A-Za-z][A-Za-z0-9_.\-]*(?:\s+[A-Za-z][A-Za-z0-9_.\-]*){0,2})[\"'`”]?",
    re.IGNORECASE,
)
_CODE_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][\w\-]*\.(?:md|json|ts|tsx|js|jsx|py|yaml|yml|toml|sql|sh|html|css|dev|io|ai)"
    r"|[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z]{2,5})(?![A-Za-z0-9_])"
)


def _canonical_sing_word(tok: str) -> str:
    low = _strip_edge_punct(tok).lower()
    if low.endswith("'s") or low.endswith("’s"):
        low = low[:-2]
    if "." in low or "_" in low or "-" in low:
        return low
    if len(low) > 4 and low.endswith("ies"):
        return low[:-3] + "y"
    if len(low) > 4 and low.endswith("s") and not low.endswith(("ss", "us", "is")):
        return low[:-1]
    return low


def _canonical_phrase_key(phrase: str) -> str:
    """Singularize each English token in a phrase so 'thumbnails diagram' == 'thumbnail diagram'."""
    parts = [p for p in _norm_term_key(phrase).split() if p]
    if not parts:
        return ""
    return " ".join(_canonical_sing_word(p) for p in parts)


def _existing_glossary_keys(glossary_data: dict[str, Any] | None) -> set[str]:
    gd = ensure_glossary_schema(dict(glossary_data or {}))
    existing_keys: set[str] = set()
    for ent in _iter_glossary_entries(gd, include_proposed=True):
        existing_keys.add(_norm_term_key(ent["source"]))
        existing_keys.add(_canonical_phrase_key(ent["source"]))
        for a in ent.get("aliases") or []:
            existing_keys.add(_norm_term_key(a))
            existing_keys.add(_canonical_phrase_key(a))
        src_low = _norm_term_key(ent["source"])
        if src_low.endswith("s") and len(src_low) > 4:
            existing_keys.add(src_low[:-1])
        else:
            existing_keys.add(src_low + "s")
    return existing_keys


def _collect_cue_term_signals(
    cues: list[dict[str, Any]],
    existing_keys: set[str],
) -> dict[str, Any]:
    """Deterministically collect unigram, 2-3gram, definitional, and code/filename signals from cues."""
    unigram_counts: Counter[str] = Counter()
    unigram_display: dict[str, Counter[str]] = {}
    ngram_counts: Counter[str] = Counter()
    ngram_display: dict[str, Counter[str]] = {}
    def_hits: Counter[str] = Counter()
    code_hits: Counter[str] = Counter()
    examples_by_key: dict[str, list[str]] = {}

    def _add_example(key: str, sent: str) -> None:
        arr = examples_by_key.setdefault(key, [])
        clean_s = sent.strip()
        if clean_s and clean_s not in arr and len(arr) < 3:
            arr.append(clean_s)

    token_re = re.compile(r"[A-Za-z][A-Za-z0-9_.\-']*")
    for cue in cues:
        txt = unicodedata.normalize("NFKC", str(cue.get("text_en") or ""))
        if not txt.strip():
            continue

        for m in _CODE_TOKEN_RE.finditer(txt):
            tok = m.group(0).strip(".")
            if len(tok) < 2 or tok.lower() in _TERM_RECALL_STOPWORDS:
                continue
            k = _norm_term_key(tok)
            if k in existing_keys:
                continue
            code_hits[k] += 1
            unigram_display.setdefault(k, Counter())[tok] += 1
            _add_example(k, txt)

        for m in _DEF_PATTERN_RE.finditer(txt):
            raw_phrase = re.sub(r"\s+", " ", m.group(1).strip(" .,:;\"'"))
            words = [w for w in raw_phrase.split() if w]
            while words and (words[0].lower() in _TERM_RECALL_STOPWORDS or words[0].lower() in _META_PREFIX_WORDS):
                words.pop(0)
            while words and words[-1].lower() in _TERM_RECALL_STOPWORDS:
                words.pop()
            if not words or len(words) > 3:
                continue
            phrase = " ".join(words)
            if len(phrase) < 3:
                continue
            pk = _canonical_phrase_key(phrase)
            if not pk or pk in existing_keys:
                continue
            def_hits[pk] += 1
            ngram_display.setdefault(pk, Counter())[phrase] += 1
            _add_example(pk, txt)

        raw_toks = [_strip_edge_punct(m.group(0)) for m in token_re.finditer(txt)]
        clean_toks = [t for t in raw_toks if len(t) >= 2]
        for tok in clean_toks:
            low = tok.lower()
            if low in _TERM_RECALL_STOPWORDS or len(low) < 3:
                continue
            ck = _canonical_sing_word(low)
            if ck in _TERM_RECALL_STOPWORDS or ck in existing_keys:
                continue
            unigram_counts[ck] += 1
            disp = tok[:-1] if (tok.lower().endswith("s") and ck == tok.lower()[:-1]) else tok
            unigram_display.setdefault(ck, Counter())[disp] += 1
            _add_example(ck, txt)

        for n_len in (2, 3):
            for idx in range(0, len(clean_toks) - n_len + 1):
                span = clean_toks[idx : idx + n_len]
                lows = [t.lower() for t in span]
                if lows[0] in _TERM_RECALL_STOPWORDS or lows[0] in _META_PREFIX_WORDS or lows[-1] in _TERM_RECALL_STOPWORDS:
                    continue
                if n_len == 3 and lows[1] in _TERM_RECALL_STOPWORDS and lows[1] not in ("to", "of", "in"):
                    continue
                canon_parts = [_canonical_sing_word(w) for w in lows]
                pk = " ".join(canon_parts)
                if not pk or pk in existing_keys:
                    continue
                ngram_counts[pk] += 1
                disp_parts = [
                    w[:-2] if (w.lower().endswith("'s") or w.lower().endswith("’s"))
                    else (w[:-1] if (w.lower().endswith("s") and cp == w.lower()[:-1]) else w)
                    for w, cp in zip(span, canon_parts)
                ]
                ngram_display.setdefault(pk, Counter())[" ".join(disp_parts)] += 1
                _add_example(pk, txt)

    return {
        "unigram_counts": unigram_counts,
        "unigram_display": unigram_display,
        "ngram_counts": ngram_counts,
        "ngram_display": ngram_display,
        "def_hits": def_hits,
        "code_hits": code_hits,
        "examples_by_key": examples_by_key,
    }


def recall_chunk_term_candidates(
    cues: list[dict[str, Any]],
    glossary_data: dict[str, Any] | None = None,
    *,
    max_candidates: int = 18,
) -> list[dict[str, Any]]:
    """Stage 1: Local deterministic candidate term recall across ALL cues of a chunk before Block 1."""
    if not cues:
        return []

    existing_keys = _existing_glossary_keys(glossary_data)
    sig = _collect_cue_term_signals(cues, existing_keys)
    unigram_counts: Counter[str] = sig["unigram_counts"]
    unigram_display: dict[str, Counter[str]] = sig["unigram_display"]
    ngram_counts: Counter[str] = sig["ngram_counts"]
    ngram_display: dict[str, Counter[str]] = sig["ngram_display"]
    def_hits: Counter[str] = sig["def_hits"]
    code_hits: Counter[str] = sig["code_hits"]
    examples_by_key: dict[str, list[str]] = sig["examples_by_key"]

    scored: list[dict[str, Any]] = []
    seen_out: set[str] = set()

    recalled_phrases: list[tuple[str, int]] = []
    for pk, cnt in ngram_counts.items():
        d_cnt = def_hits.get(pk, 0)
        if cnt >= 2 or d_cnt >= 1:
            recalled_phrases.append((pk, cnt))
    for pk, d_cnt in def_hits.items():
        if pk not in ngram_counts and " " in pk and d_cnt >= 1:
            recalled_phrases.append((pk, max(1, ngram_counts.get(pk, 0))))

    for pk, cnt in recalled_phrases:
        if pk in existing_keys or pk in seen_out:
            continue
        disp = ngram_display.get(pk, Counter()).most_common(1)[0][0] if pk in ngram_display else pk
        d_cnt = def_hits.get(pk, 0)
        signals = [f"freq={cnt}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        score = cnt * 2.4 + d_cnt * 4.5 + (0.8 if len(pk.split()) >= 2 else 0.0)
        scored.append(
            {
                "term": disp,
                "key": pk,
                "freq": int(cnt),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(pk, [])[:2],
            }
        )
        seen_out.add(pk)

    phrase_freq_by_word: Counter[str] = Counter()
    for pk, cnt in recalled_phrases:
        for w in pk.split():
            phrase_freq_by_word[w] += cnt

    all_uni_keys = set(unigram_counts.keys()) | set(code_hits.keys()) | {k for k in def_hits if " " not in k}
    for uk in all_uni_keys:
        if uk in existing_keys or uk in seen_out:
            continue
        cnt = unigram_counts.get(uk, 0)
        c_cnt = code_hits.get(uk, 0)
        d_cnt = def_hits.get(uk, 0)
        disp = unigram_display.get(uk, Counter()).most_common(1)[0][0] if uk in unigram_display else uk
        is_file_or_ident = bool("." in disp or "_" in disp or re.search(r"[a-z][A-Z]", disp))
        if not (cnt >= 3 or d_cnt >= 1 or (is_file_or_ident and c_cnt >= 1) or c_cnt >= 2):
            continue
        standalone_est = max(0, cnt - phrase_freq_by_word.get(uk, 0))
        multi_sense = uk == "comment" and "code comment" in ngram_counts and "review comment" in ngram_counts
        if phrase_freq_by_word.get(uk, 0) >= 2 and standalone_est < 2 and d_cnt == 0 and not is_file_or_ident and not multi_sense:
            continue
        signals = [f"freq={max(cnt, c_cnt)}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        if c_cnt > 0:
            signals.append(f"code_or_acronym={c_cnt}")
        score = max(cnt, c_cnt) * 1.5 + d_cnt * 4.5 + (3.0 if is_file_or_ident else 0.0)
        scored.append(
            {
                "term": disp,
                "key": uk,
                "freq": int(max(cnt, c_cnt)),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(uk, [])[:2],
            }
        )
        seen_out.add(uk)

    scored.sort(key=lambda x: (-x["score"], -x["freq"], x["term"]))
    return _complete_recall(scored, [("chunk", cues)], existing_keys, max_candidates)


def _normalize_chunks_cues_input(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
) -> list[tuple[str, list[dict[str, Any]]]]:
    if isinstance(chunks_cues, dict):
        return [(str(k), list(v or [])) for k, v in chunks_cues.items()]
    out: list[tuple[str, list[dict[str, Any]]]] = []
    for idx, item in enumerate(chunks_cues or []):
        if isinstance(item, tuple) and len(item) == 2:
            head, cues = item
            cid = str(head.get("chunk_id") if isinstance(head, dict) else head or f"chunk_{idx:03d}")
            out.append((cid, list(cues or [])))
        elif isinstance(item, dict) and "cues" in item:
            out.append((str(item.get("chunk_id") or f"chunk_{idx:03d}"), list(item.get("cues") or [])))
        elif isinstance(item, list):
            out.append((f"chunk_{idx:03d}", list(item)))
    return out


def recall_global_term_candidates(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
    glossary_data: dict[str, Any] | None = None,
    *,
    max_candidates: int = 48,
) -> list[dict[str, Any]]:
    """Pass-0 global deterministic candidate recall across all chunks' cues."""
    chunk_pairs = _normalize_chunks_cues_input(chunks_cues)
    if not chunk_pairs:
        return []

    existing_keys = _existing_glossary_keys(glossary_data)

    uni_total: Counter[str] = Counter()
    uni_df: Counter[str] = Counter()
    uni_burst: Counter[str] = Counter()
    uni_display: dict[str, Counter[str]] = {}

    ng_total: Counter[str] = Counter()
    ng_df: Counter[str] = Counter()
    ng_burst: Counter[str] = Counter()
    ng_display: dict[str, Counter[str]] = {}

    def_total: Counter[str] = Counter()
    code_total: Counter[str] = Counter()
    examples_by_key: dict[str, list[str]] = {}

    for _, cues in chunk_pairs:
        if not cues:
            continue
        sig = _collect_cue_term_signals(cues, existing_keys)
        for k, cnt in sig["unigram_counts"].items():
            uni_total[k] += cnt
            uni_df[k] += 1
            if cnt > uni_burst[k]:
                uni_burst[k] = cnt
        for k, disp_c in sig["unigram_display"].items():
            uni_display.setdefault(k, Counter()).update(disp_c)
        for k, cnt in sig["ngram_counts"].items():
            ng_total[k] += cnt
            ng_df[k] += 1
            if cnt > ng_burst[k]:
                ng_burst[k] = cnt
        for k, disp_c in sig["ngram_display"].items():
            ng_display.setdefault(k, Counter()).update(disp_c)
        for k, cnt in sig["def_hits"].items():
            def_total[k] += cnt
        for k, cnt in sig["code_hits"].items():
            code_total[k] += cnt
            if k not in sig["unigram_counts"]:
                uni_df[k] += 1
            if cnt > uni_burst[k]:
                uni_burst[k] = cnt
        for k, exs in sig["examples_by_key"].items():
            arr = examples_by_key.setdefault(k, [])
            for ex in exs:
                if ex not in arr and len(arr) < 3:
                    arr.append(ex)

    scored: list[dict[str, Any]] = []
    seen_out: set[str] = set()

    recalled_phrases: list[tuple[str, int]] = []
    for pk, tot in ng_total.items():
        df = ng_df.get(pk, 0)
        d_cnt = def_total.get(pk, 0)
        if df >= 2 or tot >= 2 or d_cnt >= 1:
            recalled_phrases.append((pk, tot))
    for pk, d_cnt in def_total.items():
        if pk not in ng_total and " " in pk and d_cnt >= 1:
            recalled_phrases.append((pk, max(1, ng_total.get(pk, 0))))

    for pk, tot in recalled_phrases:
        if pk in existing_keys or pk in seen_out:
            continue
        disp = ng_display.get(pk, Counter()).most_common(1)[0][0] if pk in ng_display else pk
        df = max(1, ng_df.get(pk, 0))
        burst = max(1, ng_burst.get(pk, 0))
        d_cnt = def_total.get(pk, 0)
        signals = [f"freq={tot}", f"chunks={df}", f"burst={burst}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        score = tot * 1.8 + (df ** 1.4) * 3.5 + burst * 1.4 + d_cnt * 5.0 + 1.2
        scored.append(
            {
                "term": disp,
                "key": pk,
                "freq": int(tot),
                "doc_freq": int(df),
                "max_chunk_freq": int(burst),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(pk, [])[:2],
            }
        )
        seen_out.add(pk)

    phrase_freq_by_word: Counter[str] = Counter()
    for pk, tot in recalled_phrases:
        for w in pk.split():
            phrase_freq_by_word[w] += tot

    all_uni_keys = set(uni_total.keys()) | set(code_total.keys()) | {k for k in def_total if " " not in k}
    for uk in all_uni_keys:
        if uk in existing_keys or uk in seen_out:
            continue
        tot = uni_total.get(uk, 0)
        c_cnt = code_total.get(uk, 0)
        d_cnt = def_total.get(uk, 0)
        df = max(1, uni_df.get(uk, 0))
        burst = max(1, uni_burst.get(uk, 0))
        disp = uni_display.get(uk, Counter()).most_common(1)[0][0] if uk in uni_display else uk
        is_file_or_ident = bool("." in disp or "_" in disp or re.search(r"[a-z][A-Z]", disp))
        if not (
            (is_file_or_ident and c_cnt >= 1)
            or d_cnt >= 1
            or c_cnt >= 2
            or df >= 2
            or burst >= 3
        ):
            continue
        standalone_est = max(0, tot - phrase_freq_by_word.get(uk, 0))
        multi_sense = uk == "comment" and "code comment" in ng_total and "review comment" in ng_total
        if phrase_freq_by_word.get(uk, 0) >= 2 and standalone_est < 2 and d_cnt == 0 and not is_file_or_ident and not multi_sense:
            continue
        eff_tot = max(tot, c_cnt)
        signals = [f"freq={eff_tot}", f"chunks={df}", f"burst={burst}"]
        if d_cnt > 0:
            signals.append(f"definitional={d_cnt}")
        if c_cnt > 0:
            signals.append(f"code_or_acronym={c_cnt}")
        score = eff_tot * 1.2 + (df ** 1.4) * 3.2 + burst * 1.2 + d_cnt * 5.0 + (3.5 if is_file_or_ident else 0.0)
        scored.append(
            {
                "term": disp,
                "key": uk,
                "freq": int(eff_tot),
                "doc_freq": int(df),
                "max_chunk_freq": int(burst),
                "score": round(score, 2),
                "signals": signals,
                "examples": examples_by_key.get(uk, [])[:2],
            }
        )
        seen_out.add(uk)

    scored.sort(key=lambda x: (-x["score"], -x["doc_freq"], -x["freq"], x["term"]))
    return _complete_recall(scored, chunk_pairs, existing_keys, max_candidates)


def expand_pass0_person_aliases(glossary_data: dict[str, Any], source_text: str) -> list[dict[str, str]]:
    """Add observed, unique two-part person short forms to newly discovered entries.

    Aliases resolve to the existing full target. No short Chinese target is
    invented. Curated/manual entries, compound names, ordinary words and shared
    components are excluded before the existing ambiguity freeze gate runs.
    """
    from ..publish import build_publish_expression_table
    from .packs import _is_manual_job_entry

    entries = glossary_data.get("term_entries") or {}
    ordinary = _TERM_RECALL_STOPWORDS | set("mark bill will may might can brown cook king long young white black light faith hope grace rose summer winter green baker grant park read stone clay chase drew frank art page west north south east jack miles robin hunter mason taylor turner reed forest river ash dawn".split())
    surname_prefixes = {"van", "von", "de", "del", "di", "da", "dos", "du", "la", "le", "saint"}
    owners: dict[str, set[str]] = {}
    for source, entry in entries.items():
        forms = (source, *(entry.get("aliases") or []))
        if entry.get("kind") == "person":
            forms = (*forms, *source.split())
        for form in forms:
            owners.setdefault(_norm_term_key(form), set()).add(source)
    decisions = []
    for source, entry in entries.items():
        if entry.get("kind") != "person" or entry.get("origin") != "llm" or entry.get("first_chunk") != "pass0":
            continue
        if entry.get("pack_locked") or _is_manual_job_entry(entry) or entry.get("status") != "confirmed":
            continue
        parts = source.split()
        if len(parts) != 2 or any(part.lower() in surname_prefixes or not re.fullmatch(r"[A-Z][a-z]{2,}", part) for part in parts):
            continue
        without_full = source_text.replace(source, " ")
        for part in parts:
            key = _norm_term_key(part)
            if key in ordinary or owners.get(key, set()) != {source}:
                continue
            observed = len(re.findall(r"(?<!\w)" + re.escape(part) + r"(?!\w)", without_full))
            person_context = re.search(r"\b" + re.escape(part) + r"\s+(?:said|says|explains|explained|asks|asked|wrote|writes)\b", without_full)
            aliases = list(entry.get("aliases") or [])
            if observed < 2 or not person_context or part in aliases or len(aliases) >= 4:
                continue
            entry["aliases"] = aliases + [part]
            if build_publish_expression_table(glossary_data)["ambiguous_aliases"]:
                entry["aliases"] = aliases
                continue
            decisions.append({"source": source, "alias": part, "basis": "unique repeated source person reference"})
    return decisions


def _apply_term_classification_decisions(
    glossary_data: dict[str, Any],
    decisions: list[Any],
    *,
    chunk_id: str = "",
    stage: str = "pre_block_classify",
) -> tuple[list[dict[str, Any]], bool]:
    """Validate and apply 4-way classification decisions onto glossary_data without overwriting canonical/pack-locked entries."""
    ensure_glossary_schema(glossary_data)
    glossary = glossary_data["glossary"]
    term_entries = glossary_data["term_entries"]
    existing_lower = {_norm_term_key(k): k for k in glossary}
    existing_entry_lower = {_norm_term_key(k): k for k in term_entries}
    existing_canon_map = {_canonical_phrase_key(k): k for k in term_entries if _canonical_phrase_key(k)}
    for k, ent in term_entries.items():
        if isinstance(ent, dict):
            for a in ent.get("aliases") or []:
                ak = _canonical_phrase_key(str(a))
                if ak:
                    existing_canon_map.setdefault(ak, k)

    added_entries: list[dict[str, Any]] = []
    changed = False

    for dec in decisions:
        if not isinstance(dec, dict):
            continue
        action = str(dec.get("action") or "ignore").strip().lower()
        if action not in ("keep_with_note", "keep", "translate"):
            continue
        src = re.sub(r"\s+", " ", _strip_edge_punct(str(dec.get("source") or "")))
        if not src or (not dec.get("protected") and (len(src.split()) > 4 or len(src) > 48)):
            continue
        src_words = src.split()
        if len(src_words) >= 2 and src_words[0].lower() in _META_PREFIX_WORDS:
            continue
        src_key = _norm_term_key(src)
        src_canon = _canonical_phrase_key(src)

        if action in ("keep_with_note", "keep"):
            tgt = _strip_edge_punct(_clean_glossary_value(str(dec.get("target") or src))) or src
            if re.search(r"[一-鿿]", tgt):
                tgt = src
        else:
            tgt = _clean_glossary_value(str(dec.get("target") or ""))
            if not tgt:
                continue

        kind = str(dec.get("kind") or "")
        explicit_strictness = dec.get("strictness")
        if src_key in GENERIC_CONCEPT_TARGETS and kind != "identifier":
            if action != "translate":
                explicit_strictness = None
            action = "translate"
            if not re.search(r"[一-鿿]", tgt):
                tgt = GENERIC_CONCEPT_TARGETS[src_key]

        note = _clamp_term_note(str(dec.get("note") or ""))
        if action != "keep_with_note" and not dec.get("sense_note"):
            note = ""

        status = str(dec.get("status") or "confirmed").strip().lower()
        if status not in ("confirmed", "proposed"):
            status = "confirmed"

        strictness = _infer_term_strictness(src, action, explicit_strictness)

        aliases = [
            re.sub(r"\s+", " ", str(a).strip())
            for a in (dec.get("aliases") or [])
            if isinstance(a, str) and str(a).strip() and _norm_term_key(str(a)) != src_key
        ][:4]

        if src_key not in existing_lower and src_canon and src_canon in existing_canon_map:
            canon_k = existing_canon_map[src_canon]
            ent = term_entries.get(canon_k)
            if isinstance(ent, dict) and not ent.get("pack_locked") and _norm_term_key(canon_k) != src_key:
                cur_aliases = list(ent.get("aliases") or [])
                if all(_norm_term_key(a) != src_key for a in cur_aliases) and len(cur_aliases) < 6:
                    cur_aliases.append(src)
                    ent["aliases"] = cur_aliases
                    changed = True
            continue

        if src_key in existing_lower:
            canon_k = existing_lower[src_key]
            canon_v = str(glossary[canon_k])
            if _norm_term_key(tgt) != _norm_term_key(canon_v):
                _record_term_conflict(
                    glossary_data,
                    source=canon_k,
                    canonical_target=canon_v,
                    conflicting_target=tgt,
                    chunk_id=chunk_id,
                    stage=stage,
                )
                changed = True
            elif action == "keep_with_note" and note:
                ent = term_entries.get(canon_k)
                if (
                    isinstance(ent, dict)
                    and not ent.get("pack_locked")
                    and not ent.get("note")
                    and _norm_term_key(canon_v) == src_key
                ):
                    ent["policy"] = "keep_with_note"
                    ent["strictness"] = "hard"
                    ent["note"] = note
                    changed = True
            continue

        if src_key in existing_entry_lower:
            continue

        entry = {
            "source": src,
            "target": tgt,
            "policy": action,
            "strictness": strictness,
            "note": note,
            "aliases": aliases,
            "status": status,
            "first_chunk": chunk_id,
            "origin": "llm",
            **({"kind": kind} if kind else {}),
        }
        term_entries[src] = entry
        existing_entry_lower[src_key] = src
        if src_canon:
            existing_canon_map[src_canon] = src
        if status == "confirmed":
            glossary[src] = tgt
            existing_lower[src_key] = src
        added_entries.append(entry)
        changed = True

    return added_entries, changed
