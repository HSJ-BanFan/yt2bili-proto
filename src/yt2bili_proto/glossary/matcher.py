"""Deterministic boundary-aware English term matching and scoped glossary projection."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .schema import (
    _format_glossary_lines,
    _infer_term_strictness,
    _iter_glossary_entries,
    _norm_term_key,
)

_LITERAL_SPAN_RE = re.compile(
    r"`[^`\n]+`|\"[^\"\n]+\"|(?<![A-Za-z0-9])'[^'\n]+'(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9_])(?:/[A-Za-z0-9_./-]+|[A-Za-z]:[\\/][A-Za-z0-9_.\\/-]+|[A-Za-z0-9_.-]+[/\\][A-Za-z0-9_.\\/-]+)"
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9_]*[_-][A-Za-z0-9_-]+|[a-z]+[A-Z][A-Za-z0-9_]*"
    r"|[A-Za-z][A-Za-z0-9_]*\.[A-Za-z0-9]+|[A-Za-z][A-Za-z0-9_]*\(\))(?![A-Za-z0-9_])"
)

_SOURCE_LITERAL_RE = re.compile(
    r"(?<![\w])(?:[A-Za-z]:[\\/]|/|(?:[A-Za-z0-9_.-]+[\\/])+)[A-Za-z0-9_.\\/-]+"
    r"|(?<![\w])(?:[A-Za-z][\w.-]*\.(?:md|json|ts|tsx|js|jsx|py|yaml|yml|toml|sql|sh|html|css|txt|csv)"
    r"|[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9_]*|[A-Z][a-z]+(?:[A-Z][a-z0-9]+)+|[A-Za-z][\w]*\(\))(?![\w])"
    r"|(?<![\w])\w[\w.-]*\s+--[\w-]+(?:[ =][\w./-]+)?"
)
_NAMED_ENTITY_RE = re.compile(
    r"\b(?:(?i:skill|tool|command|product|project|plugin|file)\s+(?:(?:is\s+)?(?:called|named)\s+|name\s+is\s+)|(?:called|named)\s+)"
    r"(?:[`\"']([^`\"'\n]+)[`\"']|([A-Z][\w.-]*(?:\s+(?:(?:with|of|for|and|the|to)\s+)?[A-Z][\w.-]*){1,5}))"
)
_COMMAND_CONTEXT_RE = re.compile(
    r"\b(?i:run|execute|command|symbol|identifier|variable|function|class)\s+(?:the\s+command\s+)?[`\"']([^`\"'\n]+)[`\"']"
)


def source_entities(text: str) -> list[dict[str, Any]]:
    """Literal identities and full names with explicit naming evidence."""
    entities = [{"term": m.group().rstrip(".,;:!?"), "span": m.span(), "kind": "identifier"}
                for m in _SOURCE_LITERAL_RE.finditer(text)]
    for m in _NAMED_ENTITY_RE.finditer(text):
        group = 1 if m.group(1) else 2
        term = m.group(group).rstrip(".,;:!?")
        entities.append({"term": term, "span": (m.start(group), m.start(group) + len(term)), "kind": "proper_name"})
    for m in _COMMAND_CONTEXT_RE.finditer(text):
        entities.append({"term": m.group(1), "span": m.span(1), "kind": "identifier"})
    claimed: list[dict[str, Any]] = []
    for entity in sorted(entities, key=lambda ent: len(ent["term"]), reverse=True):
        start, end = entity["span"]
        if not any(start < e["span"][1] and end > e["span"][0] for e in claimed):
            claimed.append(entity)
    return sorted(claimed, key=lambda ent: ent["span"][0])


def literal_identity_present(identity: str, text: str, *, ignore_case: bool = False) -> bool:
    return bool(re.search(r"(?<![A-Za-z0-9_./\\-])" + re.escape(identity)
                          + r"(?![A-Za-z0-9_./\\-])", text, re.I if ignore_case else 0))


def literal_text_spans(text: str) -> list[tuple[int, int]]:
    """Spans of literal code/paths/commands, excluded from prose term lint/alignment."""
    return [m.span() for m in _LITERAL_SPAN_RE.finditer(text)]


def _english_word_plural_regex(word: str) -> str:
    """Build a case-insensitive regex fragment matching singular/plural/possessive forms of an English word."""
    w = unicodedata.normalize("NFKC", word).strip()
    if not w:
        return ""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9\-']*", w):
        return re.escape(w)
    low = w.lower()
    if len(low) <= 2 or low.endswith("'s"):
        return re.escape(w)
    if re.fullmatch(r"[A-Z]{2,5}", w):
        return rf"{re.escape(w)}s?"
    if low.endswith("ies") and len(low) > 4:
        stem = re.escape(w[:-3])
        return rf"(?:{stem}y|{stem}ies)(?:'s)?"
    if low.endswith("y") and len(low) > 3 and low[-2] not in "aeiou":
        stem = re.escape(w[:-1])
        return rf"(?:{stem}y|{stem}ies)(?:'s)?"
    if low.endswith(("s", "x", "z", "ch", "sh")):
        if low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 4:
            sing = re.escape(w[:-1])
            return rf"{sing}s?(?:'s)?"
        return rf"{re.escape(w)}(?:es)?(?:'s)?"
    return rf"{re.escape(w)}s?(?:'s)?"


def _compile_phrase_matcher(phrase: str) -> re.Pattern[str]:
    """Compile a boundary-aware regex matching ``phrase`` with English inflection tolerance on its head word."""
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", phrase).strip())
    tokens = norm.split(" ")
    if not tokens:
        return re.compile(r"(?!)")
    parts: list[str] = []
    for i, tok in enumerate(tokens):
        if i == len(tokens) - 1:
            parts.append(_english_word_plural_regex(tok))
        else:
            parts.append(re.escape(tok))
    body = r"\s+".join(parts)
    starts_alnum = bool(re.match(r"^[A-Za-z0-9_]", norm))
    ends_alnum = bool(re.search(r"[A-Za-z0-9_]$", norm))
    prefix = r"(?<![A-Za-z0-9_])" if starts_alnum else ""
    suffix = r"(?![A-Za-z0-9_])" if ends_alnum else ""
    return re.compile(f"{prefix}{body}{suffix}", re.IGNORECASE)


def match_terms_in_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> list[dict[str, Any]]:
    """Shared deterministic source-term matcher (NFKC + casefold + word boundary + inflection + longest-phrase-first)."""
    norm_text = unicodedata.normalize("NFKC", str(text_en or ""))
    if not norm_text.strip() or not glossary_or_data:
        return []

    entries = _iter_glossary_entries(glossary_or_data, include_proposed=include_proposed)
    if not entries:
        return []

    candidates: list[tuple[str, dict[str, Any]]] = []
    for ent in entries:
        forms = [ent["source"], *ent.get("aliases", [])]
        for form in dict.fromkeys(f for f in forms if f.strip()):
            candidates.append((form, ent))
    candidates.sort(key=lambda pair: (len(pair[0].split()), len(pair[0])), reverse=True)

    claimed_spans: list[tuple[int, int]] = []
    literal_spans = [*literal_text_spans(norm_text), *(e["span"] for e in source_entities(norm_text))]

    def _overlaps(a: int, b: int) -> bool:
        for s, e in claimed_spans:
            if a < e and b > s:
                return True
        return False

    matched_by_key: dict[str, dict[str, Any]] = {}
    for surface, ent in candidates:
        pat = _compile_phrase_matcher(surface)
        for m in pat.finditer(norm_text):
            s, e = m.start(), m.end()
            if _overlaps(s, e):
                continue
            if ent["policy"] == "translate" and any(s < end and e > start for start, end in literal_spans):
                continue
            claimed_spans.append((s, e))
            key = _norm_term_key(ent["source"])
            if key not in matched_by_key:
                matched_by_key[key] = {
                    **ent,
                    "first_pos": s,
                    "matched_surface": m.group(0),
                    "spans": [(s, e)],
                }
            else:
                matched_by_key[key]["spans"].append((s, e))
                if s < matched_by_key[key]["first_pos"]:
                    matched_by_key[key]["first_pos"] = s

    return sorted(matched_by_key.values(), key=lambda x: x["first_pos"])


def project_glossary_for_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> dict[str, Any]:
    """Project a full glossary down to only entries actually matched in ``text_en``."""
    domain = str(glossary_or_data.get("domain") or "") if isinstance(glossary_or_data, dict) else ""
    style = str(glossary_or_data.get("style") or "") if isinstance(glossary_or_data, dict) else ""
    matched = match_terms_in_text(text_en, glossary_or_data, include_proposed=include_proposed)
    if not matched:
        return {"domain": domain, "style": style, "glossary": {}, "term_entries": {}}
    term_entries: dict[str, dict[str, Any]] = {}
    flat: dict[str, str] = {}
    for ent in matched:
        src = ent["source"]
        flat[src] = ent["target"]
        term_entries[src] = {
            "source": src,
            "target": ent["target"],
            "policy": ent.get("policy", "translate"),
            "strictness": ent.get("strictness", _infer_term_strictness(src, ent.get("policy", "translate"))),
            "note": ent.get("note", ""),
            "aliases": list(ent.get("aliases") or []),
            "status": ent.get("status", "confirmed"),
            "first_chunk": ent.get("first_chunk", ""),
        }
    return {
        "domain": domain,
        "style": style,
        "glossary": flat,
        "term_entries": term_entries,
    }


def format_glossary_for_text(
    text_en: str,
    glossary_or_data: dict[str, Any] | None,
    *,
    include_proposed: bool = False,
) -> str:
    """Format scoped glossary instructions containing only terms matched in ``text_en``."""
    projected = project_glossary_for_text(text_en, glossary_or_data, include_proposed=include_proposed)
    return _format_glossary_lines(projected)


def _target_present_in_zh(target: str, zh_text: str) -> bool:
    """Check whether canonical ``target`` is faithfully present in Chinese text."""
    tgt = unicodedata.normalize("NFKC", str(target or "")).strip()
    zh = unicodedata.normalize("NFKC", str(zh_text or ""))
    if not tgt or not zh:
        return False
    if tgt.isascii() and not re.search(r"[一-鿿]", tgt):
        pat = _compile_phrase_matcher(tgt)
        return bool(pat.search(zh))
    return tgt in zh
