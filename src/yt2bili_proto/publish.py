"""Deterministic living-glossary expressions and publish metadata alignment."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
from typing import Any
import unicodedata

from .translator import (
    _compile_phrase_matcher,
    _iter_glossary_entries,
    _norm_term_key,
    check_untranslated_generic_concepts,
    literal_text_spans,
)
from .utils import read_json, write_json

# Only apply these known Chinese variants when the job confirms this source
# concept. The job's target, including either naming choice, stays authoritative.
_CONCEPT_ZH_VARIANTS = {
    "smart zone": ("智能区", "聪明区"),
    "dumb zone": ("变笨区", "傻瓜区"),
}
_URL_SPAN_RE = re.compile(r"https?://[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=%-]+")
_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


@lru_cache(maxsize=8192)
def _cached_phrase_matcher(form: str) -> re.Pattern[str]:
    return _compile_phrase_matcher(form)


def _english_word_variants(word: str) -> tuple[str, ...]:
    low = word.lower()
    if len(low) <= 2:
        return (low,)
    if re.fullmatch(r"[A-Z]{2,5}", word):
        return (low, f"{low}s")
    if low.endswith("ies") and len(low) > 4:
        return (f"{low[:-3]}y", low)
    if low.endswith("y") and len(low) > 3 and low[-2] not in "aeiou":
        return (low, f"{low[:-1]}ies")
    if low.endswith(("s", "x", "z", "ch", "sh")):
        if low.endswith("s") and not low.endswith(("ss", "us", "is")) and len(low) > 4:
            return (low[:-1], low)
        return (low, f"{low}es")
    return (low, f"{low}s")


def _extract_form_anchors(form: str) -> tuple[list[tuple[str, tuple[str, ...]]], tuple[str, ...]]:
    """Return candidate index keys and exact ASCII words required for ``form`` to match."""
    norm = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(form or "")).strip())
    if not norm:
        return [], ()
    tokens = norm.split(" ")
    exact_words: list[str] = []
    candidates: list[tuple[str, tuple[str, ...]]] = []
    for idx, tok in enumerate(tokens):
        is_last = idx == len(tokens) - 1
        if tok.isascii() and re.fullmatch(r"[A-Za-z0-9_]+", tok):
            if not is_last or not re.fullmatch(r"[A-Za-z][A-Za-z0-9]*", tok):
                w = tok.lower()
                exact_words.append(w)
                candidates.append(("word", (w,)))
            else:
                candidates.append(("word", _english_word_variants(tok)))
    for cjk_match in _CJK_RUN_RE.finditer(norm):
        run = cjk_match.group(0)
        if len(run) >= 2:
            candidates.append(("cjk2", (run[:2],)))
    return candidates, tuple(dict.fromkeys(exact_words))


@dataclass(frozen=True)
class _IndexedExpressionTable:
    protected_by_word: dict[str, list[tuple[str, tuple[str, ...]]]]
    protected_by_cjk2: dict[str, list[tuple[str, tuple[str, ...]]]]
    protected_fallback: tuple[str, ...]
    match_by_word: dict[str, list[tuple[str, str, str, str, tuple[str, ...]]]]
    match_by_cjk2: dict[str, list[tuple[str, str, str, str, tuple[str, ...]]]]
    match_fallback: tuple[tuple[str, str, str, str], ...]
    keep_glossary: dict[str, Any]


@lru_cache(maxsize=64)
def _build_indexed_table(
    signature: tuple[tuple[str, str, str, str, str, tuple[str, ...], tuple[str, ...]], ...],
) -> _IndexedExpressionTable:
    key_freq: dict[tuple[str, str], int] = {}
    raw_protected: list[tuple[str, list[tuple[str, tuple[str, ...]]], tuple[str, ...]]] = []
    raw_matches: list[tuple[str, str, str, str, list[tuple[str, tuple[str, ...]]], tuple[str, ...]]] = []
    keep_entries: dict[str, dict[str, Any]] = {}

    for source, target, policy, strictness, kind, aliases, zh_aliases in signature:
        if policy in ("keep", "keep_with_note") or kind == "identifier":
            keep_entries[source] = {
                "source": source,
                "target": target,
                "policy": policy,
                "strictness": strictness,
                "kind": kind,
                "status": "confirmed",
                "aliases": list(aliases),
                "zh_aliases": list(zh_aliases),
            }
            seen_p: set[str] = set()
            for form in (source, target, *aliases):
                if form and form not in seen_p:
                    seen_p.add(form)
                    cands, req_words = _extract_form_anchors(form)
                    raw_protected.append((form, cands, req_words))
                    for kind_tag, keys in cands:
                        for k in keys:
                            key_freq[(kind_tag, k)] = key_freq.get((kind_tag, k), 0) + 1

        if policy == "translate" and kind != "identifier":
            forms = (target, source, *aliases, *zh_aliases)
        elif policy in ("keep", "keep_with_note"):
            forms = zh_aliases
        else:
            forms = ()
        seen_m: set[str] = set()
        for form in forms:
            if form and form not in seen_m:
                seen_m.add(form)
                cands, req_words = _extract_form_anchors(form)
                raw_matches.append((source, target, form, strictness, cands, req_words))
                for kind_tag, keys in cands:
                    for k in keys:
                        key_freq[(kind_tag, k)] = key_freq.get((kind_tag, k), 0) + 1

    def _pick_best(cands: list[tuple[str, tuple[str, ...]]]) -> tuple[str, tuple[str, ...]] | None:
        if not cands:
            return None
        return min(
            cands,
            key=lambda item: sum(key_freq.get((item[0], k), 0) for k in item[1]),
        )

    protected_by_word: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    protected_by_cjk2: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    protected_fallback: list[str] = []
    for form, cands, req_words in raw_protected:
        chosen = _pick_best(cands)
        if chosen is None:
            protected_fallback.append(form)
        elif chosen[0] == "word":
            bucket = protected_by_word
            for k in chosen[1]:
                bucket.setdefault(k, []).append((form, req_words))
        else:
            for k in chosen[1]:
                protected_by_cjk2.setdefault(k, []).append((form, req_words))

    match_by_word: dict[str, list[tuple[str, str, str, str, tuple[str, ...]]]] = {}
    match_by_cjk2: dict[str, list[tuple[str, str, str, str, tuple[str, ...]]]] = {}
    match_fallback: list[tuple[str, str, str, str]] = []
    for source, target, form, strictness, cands, req_words in raw_matches:
        chosen = _pick_best(cands)
        if chosen is None:
            match_fallback.append((source, target, form, strictness))
        elif chosen[0] == "word":
            for k in chosen[1]:
                match_by_word.setdefault(k, []).append((source, target, form, strictness, req_words))
        else:
            for k in chosen[1]:
                match_by_cjk2.setdefault(k, []).append((source, target, form, strictness, req_words))

    return _IndexedExpressionTable(
        protected_by_word=protected_by_word,
        protected_by_cjk2=protected_by_cjk2,
        protected_fallback=tuple(protected_fallback),
        match_by_word=match_by_word,
        match_by_cjk2=match_by_cjk2,
        match_fallback=tuple(match_fallback),
        keep_glossary={"term_entries": keep_entries},
    )


def _index_for_entries(entries: list[dict[str, Any]]) -> _IndexedExpressionTable:
    signature = tuple(
        (
            str(entry.get("source") or ""),
            str(entry.get("target") or ""),
            str(entry.get("policy") or "translate"),
            resolve_expression_strictness(
                str(entry.get("source") or ""),
                str(entry.get("policy") or "translate"),
                entry.get("strictness"),
            ),
            str(entry.get("kind") or ""),
            tuple(entry.get("aliases") or ()),
            tuple(entry.get("zh_aliases") or ()),
        )
        for entry in entries
    )
    return _build_indexed_table(signature)


def _url_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in _URL_SPAN_RE.finditer(text):
        a, b = match.span()
        while b > a and text[b - 1] in ".,;:!?)'\"":
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def resolve_expression_strictness(source: str, policy: str, explicit: Any = None) -> str:
    """Resolve term gate strictness ('hard' or 'soft') matching glossary.json term_entries."""
    pol = str(policy or "translate").strip().lower()
    if pol in ("keep", "keep_with_note"):
        return "hard"
    if isinstance(explicit, str):
        exp_norm = explicit.strip().lower()
        if exp_norm in ("hard", "soft"):
            return exp_norm
    words = [w for w in str(source or "").strip().split() if w]
    return "hard" if len(words) >= 2 else "soft"


def build_publish_expression_table(glossary_data: dict[str, Any] | None) -> dict[str, Any]:
    """Project confirmed entries without changing legacy glossary files or their policies."""
    data = deepcopy(glossary_data or {})
    if (
        isinstance(data, dict)
        and "glossary" not in data
        and "term_entries" not in data
        and isinstance(data.get("terms"), dict)
        and all(isinstance(k, str) and isinstance(v, str) for k, v in data["terms"].items())
    ):
        data = {**{k: v for k, v in data.items() if k != "terms"}, "glossary": dict(data["terms"])}
    expressions: list[dict[str, Any]] = []
    for entry in sorted(_iter_glossary_entries(data), key=lambda e: (_norm_term_key(e["source"]), e["source"])):
        source, target = entry["source"], entry["target"]
        policy = entry["policy"]
        strictness = resolve_expression_strictness(source, policy, entry.get("strictness"))
        zh_aliases = list(entry.get("zh_aliases") or [])
        if policy == "translate":
            zh_aliases.extend(_CONCEPT_ZH_VARIANTS.get(_norm_term_key(source), ()))
            for conflict in data.get("term_conflicts") or []:
                if isinstance(conflict, dict) and _norm_term_key(str(conflict.get("source") or "")) == _norm_term_key(source):
                    alias = str(conflict.get("conflicting_target") or "").strip()
                    if alias:
                        zh_aliases.append(alias)
        elif policy in ("keep", "keep_with_note"):
            kept_en_keys = {
                _norm_term_key(source),
                _norm_term_key(target),
                *(_norm_term_key(a) for a in (entry.get("aliases") or [])),
            }
            for conflict in data.get("term_conflicts") or []:
                if isinstance(conflict, dict) and _norm_term_key(str(conflict.get("source") or "")) == _norm_term_key(source):
                    alias = str(conflict.get("conflicting_target") or "").strip()
                    if alias and _norm_term_key(alias) not in kept_en_keys:
                        zh_aliases.append(alias)
            zh_aliases = [a for a in zh_aliases if _norm_term_key(a) not in kept_en_keys]
        expressions.append({
            "source": source,
            "target": target,
            "policy": policy,
            "strictness": strictness,
            "kind": entry.get("kind", ""),
            "note": str(entry.get("note") or ""),
            "aliases": sorted(set(entry.get("aliases") or [])),
            "zh_aliases": sorted({a for a in zh_aliases if a.strip() and a != target}),
        })
    owners: dict[str, set[str]] = {}
    for entry in expressions:
        for form in [entry["source"], entry["target"], *entry["aliases"], *entry["zh_aliases"]]:
            owners.setdefault(_norm_term_key(form), set()).add(entry["target"])
    ambiguous = {form: sorted(targets) for form, targets in sorted(owners.items()) if len(targets) > 1}
    return {
        "schema_version": 1,
        "glossary_revision": int(data.get("revision") or 1),
        "expressions": expressions,
        "ambiguous_aliases": ambiguous,
    }


def align_publish_text(
    text: str, table: dict[str, Any], *, normalize: bool = True,
) -> dict[str, Any]:
    """Detect aliases in prose and optionally replace them once, longest match first."""
    text = str(text or "")
    url_spans = _url_spans(text)
    protected = [*literal_text_spans(text), *url_spans]
    entries = table.get("expressions") or []
    indexed = _index_for_entries(entries)
    exotic_casefold = "\u017f" in text or "\u212a" in text

    if entries and not exotic_casefold:
        ascii_words = {w.lower() for w in _ASCII_WORD_RE.findall(text)}
        need_cjk2 = bool(indexed.protected_by_cjk2 or indexed.match_by_cjk2)
        cjk_bigrams: set[str] = set()
        if need_cjk2:
            for cjk_match in _CJK_RUN_RE.finditer(text):
                run = cjk_match.group(0)
                for idx in range(len(run) - 1):
                    cjk_bigrams.add(run[idx : idx + 2])

        protected_forms: set[str] = set(indexed.protected_fallback)
        for w in ascii_words:
            for form, req_words in indexed.protected_by_word.get(w, ()):
                if all(rw in ascii_words for rw in req_words):
                    protected_forms.add(form)
        for bg in cjk_bigrams:
            for form, req_words in indexed.protected_by_cjk2.get(bg, ()):
                if all(rw in ascii_words for rw in req_words):
                    protected_forms.add(form)
        for form in protected_forms:
            protected.extend(m.span() for m in _cached_phrase_matcher(form).finditer(text))

        candidate_matches: dict[tuple[str, str, str, str], None] = {
            item: None for item in indexed.match_fallback
        }
        for w in ascii_words:
            for source, target, form, strictness, req_words in indexed.match_by_word.get(w, ()):
                if all(rw in ascii_words for rw in req_words):
                    candidate_matches[(source, target, form, strictness)] = None
        for bg in cjk_bigrams:
            for source, target, form, strictness, req_words in indexed.match_by_cjk2.get(bg, ()):
                if all(rw in ascii_words for rw in req_words):
                    candidate_matches[(source, target, form, strictness)] = None

        matches: list[tuple[int, int, str, str, str, str]] = []
        for source, target, form, strictness in candidate_matches:
            for match in _cached_phrase_matcher(form).finditer(text):
                a, b = match.span()
                if not any(a < end and b > start for start, end in protected):
                    matches.append((a, b, source, target, form, strictness))
    else:
        for entry in entries:
            if entry["policy"] in ("keep", "keep_with_note") or entry.get("kind") == "identifier":
                for form in [entry["source"], entry["target"], *(entry.get("aliases") or [])]:
                    protected.extend(m.span() for m in _cached_phrase_matcher(form).finditer(text))
        matches = []
        for entry in entries:
            policy = entry["policy"]
            strictness = resolve_expression_strictness(entry["source"], policy, entry.get("strictness"))
            if policy == "translate" and entry.get("kind") != "identifier":
                forms = [entry["target"], entry["source"], *(entry.get("aliases") or []), *(entry.get("zh_aliases") or [])]
            elif policy in ("keep", "keep_with_note"):
                forms = list(entry.get("zh_aliases") or [])
            else:
                continue
            for form in forms:
                for match in _cached_phrase_matcher(form).finditer(text):
                    a, b = match.span()
                    if not any(a < end and b > start for start, end in protected):
                        matches.append((a, b, entry["source"], entry["target"], form, strictness))
    matches.sort(key=lambda m: (m[0], -(m[1] - m[0]), m[2], m[4]))
    issues: list[dict[str, Any]] = []
    replacements: list[tuple[int, int, str]] = []
    last_end = -1
    for a, b, source, target, form, strictness in matches:
        if a < last_end:
            continue
        last_end = b
        ambiguity = table.get("ambiguous_aliases", {}).get(_norm_term_key(form))
        if ambiguity:
            issues.append({"type": "ambiguous_expression", "surface": text[a:b], "targets": ambiguity, "start": a})
        elif text[a:b] != target:
            issues.append({
                "type": "expression_drift",
                "source": source,
                "surface": text[a:b],
                "target": target,
                "strictness": strictness,
                "start": a,
            })
            if normalize:
                replacements.append((a, b, target))
    def _is_ascii_word_char(ch: str) -> bool:
        return ch.isascii() and (ch.isalnum() or ch == "_")

    result = text
    for a, b, replacement in reversed(replacements):
        prefix = (
            " "
            if replacement and _is_ascii_word_char(replacement[0]) and a > 0 and _is_ascii_word_char(result[a - 1])
            else ""
        )
        suffix = (
            " "
            if replacement and _is_ascii_word_char(replacement[-1]) and b < len(result) and _is_ascii_word_char(result[b])
            else ""
        )
        result = result[:a] + prefix + replacement + suffix + result[b:]
    prose_text = text
    for a, b in reversed(url_spans):
        prose_text = prose_text[:a] + (" " * (b - a)) + prose_text[b:]
    if any(ch.isascii() and ch.isalpha() for ch in prose_text) or any("\uff21" <= ch <= "\uff5a" for ch in prose_text):
        keep_entries = indexed.keep_glossary["term_entries"]
        if len(keep_entries) > 8:
            raw_generic = check_untranslated_generic_concepts(prose_text, None)
            generic_issues = (
                check_untranslated_generic_concepts(prose_text, indexed.keep_glossary)
                if raw_generic
                else []
            )
        else:
            generic_issues = check_untranslated_generic_concepts(prose_text, indexed.keep_glossary)
        issues.extend({"type": "generic_english", "issue": i} for i in generic_issues)
    return {"text": result, "issues": issues}


def canonicalize_publish_metadata(metadata: dict[str, Any], table: dict[str, Any]) -> dict[str, Any]:
    """Return an aligned copy and field-addressed issues; chapter timing is untouched."""
    result = deepcopy(metadata)
    issues: list[dict[str, Any]] = []
    for key in ("title", "description"):
        if key in result:
            aligned = align_publish_text(str(result[key] or ""), table)
            result[key] = aligned["text"]
            issues.extend({"field": key, **issue} for issue in aligned["issues"])
    for idx, chapter in enumerate(result.get("chapters") or []):
        if isinstance(chapter, dict) and "title" in chapter:
            aligned = align_publish_text(str(chapter["title"] or ""), table)
            chapter["title"] = aligned["text"]
            issues.extend({"field": f"chapters[{idx}].title", **issue} for issue in aligned["issues"])
    return {"metadata": result, "issues": issues}


def _artifact_shape_errors(payload: Any, kind: str) -> list[str]:
    errors: list[str] = []

    def text_fields(item: dict[str, Any], fields: tuple[str, ...], location: str) -> None:
        for field in fields:
            if field in item and item[field] is not None and not isinstance(item[field], str):
                errors.append(f"{location}.{field} must be a string")

    def object_items(items: Any, location: str, fields: tuple[str, ...]) -> None:
        if not isinstance(items, list):
            errors.append(f"{location} must be an array")
            return
        for index, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{location}[{index}] must be an object")
            else:
                text_fields(item, fields, f"{location}[{index}]")

    if kind == "cues":
        items = payload.get("cues") if isinstance(payload, dict) else payload
        object_items(items, "cues", ("final_zh", "zh_initial"))
        return errors
    if not isinstance(payload, dict):
        return ["top level must be an object"]
    if kind == "metadata":
        text_fields(payload, ("title", "description"), "metadata")
        if "chapters" in payload and payload["chapters"] is not None:
            object_items(payload["chapters"], "chapters", ("title",))
        if "tags" in payload and payload["tags"] is not None:
            if not isinstance(payload["tags"], list) or any(not isinstance(tag, str) for tag in payload["tags"]):
                errors.append("tags must be an array of strings")
    elif kind == "report":
        if "cues" in payload:
            object_items(payload["cues"], "cues", ("final_zh", "zh_initial"))
        if "config" in payload:
            if not isinstance(payload["config"], dict):
                errors.append("config must be an object")
            else:
                text_fields(payload["config"], ("bgm_mode",), "config")
    elif kind == "glossary":
        if "glossary" in payload:
            flat = payload["glossary"]
            if not isinstance(flat, dict) or any(not isinstance(value, str) for value in flat.values()):
                errors.append("glossary must be an object of string targets")
        if "term_entries" in payload:
            entries = payload["term_entries"]
            if not isinstance(entries, dict):
                errors.append("term_entries must be an object")
            else:
                for index, entry in enumerate(entries.values()):
                    location = f"term_entries item {index}"
                    if not isinstance(entry, dict):
                        errors.append(f"{location} must be an object")
                        continue
                    text_fields(entry, ("source", "target", "policy", "strictness", "kind", "status", "note", "first_chunk"), location)
                    for field in ("aliases", "zh_aliases"):
                        values = entry.get(field)
                        if values is not None and (not isinstance(values, list) or any(not isinstance(value, str) for value in values)):
                            errors.append(f"{location}.{field} must be an array of strings")
        if "term_conflicts" in payload:
            object_items(payload["term_conflicts"], "term_conflicts", ("source", "canonical_target", "conflicting_target"))
        if "revision" in payload and payload["revision"] is not None:
            try:
                int(payload["revision"])
            except (TypeError, ValueError, OverflowError):
                errors.append("revision must be an integer")
        schema_fields = {"glossary", "term_entries", "term_conflicts", "revision", "schema_version"}
        if not schema_fields.intersection(payload) and any(not isinstance(value, str) for value in payload.values()):
            errors.append("flat glossary must contain string targets")
    return errors


def read_publish_artifact(
    path: Path, *, job_dir: Path, kind: str, artifact_errors: list[dict[str, Any]],
) -> Any:
    """Read optional evidence independently, recording safe parse/IO/shape errors."""
    artifact = path.relative_to(job_dir).as_posix()
    try:
        if not path.exists():
            return None
        payload = read_json(path)
    except (OSError, ValueError) as exc:
        # Exception messages can contain source paths or snippets of corrupt JSON.
        artifact_errors.append({"artifact": artifact, "type": "read_error", "error": type(exc).__name__})
        return None
    errors = _artifact_shape_errors(payload, kind)
    if errors:
        artifact_errors.extend({"artifact": artifact, "type": "invalid_shape", "error": error} for error in errors)
        return None
    return payload


def export_publish_package(job_dir: Path, stitched_chunks: list[str]) -> dict[str, Any]:
    """Export shared expressions and validate the persisted text for exactly the stitched chunks."""
    artifact_errors: list[dict[str, Any]] = []
    glossary_path = job_dir / "glossary.json"
    glossary = read_publish_artifact(glossary_path, job_dir=job_dir, kind="glossary", artifact_errors=artifact_errors)
    table = build_publish_expression_table(glossary or {})
    publish_metadata_path = job_dir / "publish_metadata.json"
    meta_path = job_dir / "meta.json"
    publish_metadata = read_publish_artifact(publish_metadata_path, job_dir=job_dir, kind="metadata", artifact_errors=artifact_errors)
    source_metadata = read_publish_artifact(meta_path, job_dir=job_dir, kind="metadata", artifact_errors=artifact_errors)
    metadata_path = None
    if publish_metadata is not None:
        metadata_path = publish_metadata_path
    elif source_metadata is not None:
        metadata_path = meta_path
    raw_metadata = publish_metadata if publish_metadata is not None else source_metadata or {}
    metadata = {key: raw_metadata[key] for key in ("title", "description", "chapters", "tags") if key in raw_metadata}
    aligned = canonicalize_publish_metadata(metadata, table)
    after = canonicalize_publish_metadata(aligned["metadata"], table)
    cue_issues: list[dict[str, Any]] = []
    unavailable: list[str] = []
    checked_cues = 0
    for chunk_id in stitched_chunks:
        chunk_dir = job_dir / "chunks" / chunk_id
        # synced_cues is the text actually rendered/dubbed; editable text may
        # contain pending user edits that have not been rendered yet.
        cues_path = chunk_dir / "synced_cues.json"
        payload = read_publish_artifact(cues_path, job_dir=job_dir, kind="cues", artifact_errors=artifact_errors)
        report = read_publish_artifact(chunk_dir / "sync_report.json", job_dir=job_dir, kind="report", artifact_errors=artifact_errors)
        cues = payload.get("cues") if isinstance(payload, dict) else payload
        if not cues and report is not None:
            cues = report.get("cues")
        if not cues:
            unavailable.append(chunk_id)
            continue
        for cue in cues:
            text = str(cue.get("final_zh") or cue.get("zh_initial") or "")
            checked_cues += 1
            validation = align_publish_text(text, table, normalize=False)
            cue_issues.extend({"chunk_id": chunk_id, "cue_id": cue.get("id"), **issue} for issue in validation["issues"])
    package = {
        "schema_version": 1,
        "expression_table": table,
        "metadata_source": metadata_path.name if metadata_path is not None else None,
        "metadata": aligned["metadata"],
        "metadata_issues": aligned["issues"],
        "metadata_remaining_issues": after["issues"],
        "subtitle_dubbing_issues": cue_issues,
        "checked_cues": checked_cues,
        "unavailable_cue_chunks": unavailable,
        "artifact_errors": artifact_errors,
        "validation_complete": bool(glossary is not None and metadata_path is not None and not unavailable and not artifact_errors),
        "consistent": not (cue_issues or after["issues"] or table["ambiguous_aliases"] or artifact_errors),
        "stitched_chunks": list(stitched_chunks),
    }
    write_json(job_dir / "publish_package.json", package)
    return package
