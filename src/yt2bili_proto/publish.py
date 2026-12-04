"""Deterministic living-glossary expressions and publish metadata alignment."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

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


def build_publish_expression_table(glossary_data: dict[str, Any] | None) -> dict[str, Any]:
    """Project confirmed entries without changing legacy glossary files or their policies."""
    data = deepcopy(glossary_data or {})
    expressions: list[dict[str, Any]] = []
    for entry in sorted(_iter_glossary_entries(data), key=lambda e: (_norm_term_key(e["source"]), e["source"])):
        source, target = entry["source"], entry["target"]
        zh_aliases = list(entry.get("zh_aliases") or [])
        if entry["policy"] == "translate":
            zh_aliases.extend(_CONCEPT_ZH_VARIANTS.get(_norm_term_key(source), ()))
            for conflict in data.get("term_conflicts") or []:
                if isinstance(conflict, dict) and _norm_term_key(str(conflict.get("source") or "")) == _norm_term_key(source):
                    alias = str(conflict.get("conflicting_target") or "").strip()
                    if alias:
                        zh_aliases.append(alias)
        expressions.append({
            "source": source,
            "target": target,
            "policy": entry["policy"],
            "kind": entry.get("kind", ""),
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
    protected = literal_text_spans(text)
    entries = table.get("expressions") or []
    for entry in entries:
        if entry["policy"] in ("keep", "keep_with_note") or entry.get("kind") == "identifier":
            for form in [entry["source"], entry["target"], *entry["aliases"]]:
                protected.extend(m.span() for m in _compile_phrase_matcher(form).finditer(text))
    matches: list[tuple[int, int, str, str, str]] = []
    for entry in entries:
        if entry["policy"] != "translate" or entry.get("kind") == "identifier":
            continue
        for form in [entry["target"], entry["source"], *entry["aliases"], *entry["zh_aliases"]]:
            for match in _compile_phrase_matcher(form).finditer(text):
                a, b = match.span()
                if not any(a < end and b > start for start, end in protected):
                    matches.append((a, b, entry["source"], entry["target"], form))
    matches.sort(key=lambda m: (m[0], -(m[1] - m[0]), m[2], m[4]))
    issues: list[dict[str, Any]] = []
    replacements: list[tuple[int, int, str]] = []
    last_end = -1
    for a, b, source, target, form in matches:
        if a < last_end:
            continue
        last_end = b
        ambiguity = table.get("ambiguous_aliases", {}).get(_norm_term_key(form))
        if ambiguity:
            issues.append({"type": "ambiguous_expression", "surface": text[a:b], "targets": ambiguity, "start": a})
        elif text[a:b] != target:
            issues.append({"type": "expression_drift", "source": source, "surface": text[a:b], "target": target, "start": a})
            if normalize:
                replacements.append((a, b, target))
    result = text
    for a, b, replacement in reversed(replacements):
        result = result[:a] + replacement + result[b:]
    glossary = {"term_entries": {e["source"]: e for e in entries}}
    issues.extend({"type": "generic_english", "issue": i} for i in check_untranslated_generic_concepts(text, glossary))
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


def export_publish_package(job_dir: Path, stitched_chunks: list[str]) -> dict[str, Any]:
    """Export shared expressions and validate the persisted text for exactly the stitched chunks."""
    glossary_path = job_dir / "glossary.json"
    table = build_publish_expression_table(read_json(glossary_path) if glossary_path.exists() else {})
    metadata_path = job_dir / "publish_metadata.json"
    if not metadata_path.exists():
        metadata_path = job_dir / "meta.json"
    raw_metadata = read_json(metadata_path) if metadata_path.exists() else {}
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
        cues: list[dict[str, Any]] | None = None
        if cues_path.exists():
            payload = read_json(cues_path)
            cues = payload if isinstance(payload, list) else payload.get("cues")
        else:
            report_path = chunk_dir / "sync_report.json"
            if report_path.exists():
                cues = read_json(report_path).get("cues")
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
        "metadata_source": metadata_path.name if metadata_path.exists() else None,
        "metadata": aligned["metadata"],
        "metadata_issues": aligned["issues"],
        "metadata_remaining_issues": after["issues"],
        "subtitle_dubbing_issues": cue_issues,
        "checked_cues": checked_cues,
        "unavailable_cue_chunks": unavailable,
        "validation_complete": bool(glossary_path.exists() and metadata_path.exists() and not unavailable),
        "consistent": not (cue_issues or after["issues"] or table["ambiguous_aliases"]),
        "stitched_chunks": list(stitched_chunks),
    }
    write_json(job_dir / "publish_package.json", package)
    return package
