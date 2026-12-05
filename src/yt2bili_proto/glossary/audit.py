"""Deterministic group-level hard/soft terminology consistency gates."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from .matcher import (
    _compile_phrase_matcher,
    _target_present_in_zh,
    literal_text_spans,
    match_terms_in_text,
)
from .schema import (
    GENERIC_CONCEPT_TARGETS,
    _infer_term_strictness,
    _iter_glossary_entries,
)


def check_untranslated_generic_concepts(
    zh_text: str,
    glossary_or_data: dict[str, Any] | None = None,
) -> list[str]:
    """Flag a small, explicit set of English concepts in Chinese prose, honoring keep terms."""
    text = unicodedata.normalize("NFKC", str(zh_text or ""))
    protected = literal_text_spans(text)
    for ent in _iter_glossary_entries(glossary_or_data):
        if ent["policy"] in ("keep", "keep_with_note") or ent.get("kind") == "identifier":
            for form in [ent["target"], ent["source"], *ent.get("aliases", [])]:
                protected.extend(m.span() for m in _compile_phrase_matcher(form).finditer(text))
    issues: list[str] = []
    claimed: list[tuple[int, int]] = []
    for source in sorted(GENERIC_CONCEPT_TARGETS, key=len, reverse=True):
        for match in _compile_phrase_matcher(source).finditer(text):
            a, b = match.span()
            if any(a < end and b > start for start, end in [*protected, *claimed]):
                continue
            claimed.append((a, b))
            issues.append(f"generic_english:{source}")
    return list(dict.fromkeys(issues))


def audit_group_terminology(
    group_en_list: list[str],
    group_zh_list: list[str],
    glossary_or_data: dict[str, Any] | None,
    *,
    ref_zh_list: list[str] | None = None,
) -> dict[str, Any]:
    """Tiered deterministic terminology audit for a sentence_id group."""
    combined_en = " ".join(str(x or "") for x in group_en_list)
    combined_zh = " ".join(str(x or "") for x in group_zh_list)
    hard_issues: list[str] = list(check_untranslated_generic_concepts(combined_zh, glossary_or_data))
    soft_warnings: list[str] = []
    soft_warning_details: list[dict[str, Any]] = []

    if glossary_or_data:
        matched = match_terms_in_text(combined_en, glossary_or_data, include_proposed=False)
        for ent in matched:
            src = ent["source"]
            tgt = ent["target"]
            policy = ent.get("policy", "translate")
            strictness = str(ent.get("strictness") or _infer_term_strictness(src, policy))
            if not _target_present_in_zh(tgt, combined_zh):
                if strictness == "hard":
                    hard_issues.append(f"term_missing:{src}->{tgt}")
                else:
                    reason = f"term_soft_missing:{src}->{tgt}"
                    soft_warnings.append(reason)
                    soft_warning_details.append(
                        {
                            "source": src,
                            "target": tgt,
                            "policy": policy,
                            "strictness": strictness,
                            "reason": reason,
                        }
                    )
                continue
            if policy == "keep_with_note" and tgt.isascii():
                inline_pat = re.compile(
                    rf"{re.escape(tgt)}s?\s*[（(][^）)]*[一-鿿][^）)]*[）)]",
                    re.IGNORECASE,
                )
                if inline_pat.search(combined_zh):
                    hard_issues.append(f"term_inline_gloss:{src}")

        from ..publish import align_publish_text, build_publish_expression_table

        alignment = align_publish_text(combined_zh, build_publish_expression_table(glossary_or_data), normalize=False)
        for issue in alignment["issues"]:
            if issue["type"] == "expression_drift":
                hard_issues.append(f"term_drift:{issue['source']}:{issue['surface']}->{issue['target']}")
            elif issue["type"] == "ambiguous_expression":
                hard_issues.append(f"term_ambiguous:{issue['surface']}")

    return {
        "ok": len(hard_issues) == 0,
        "hard_issues": hard_issues,
        "soft_warnings": soft_warnings,
        "soft_warning_details": soft_warning_details,
    }


def check_group_terminology(
    group_en_list: list[str],
    group_zh_list: list[str],
    glossary_or_data: dict[str, Any] | None,
    *,
    ref_zh_list: list[str] | None = None,
    soft_warnings_out: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic terminology enforcement gate for a sentence_id group."""
    audit = audit_group_terminology(
        group_en_list,
        group_zh_list,
        glossary_or_data,
        ref_zh_list=ref_zh_list,
    )
    if soft_warnings_out is not None and audit["soft_warnings"]:
        soft_warnings_out.extend(audit["soft_warnings"])
    return bool(audit["ok"]), list(audit["hard_issues"])
