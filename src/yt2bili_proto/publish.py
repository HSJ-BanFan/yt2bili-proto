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
                    text_fields(entry, ("source", "target", "policy", "kind", "status", "note", "first_chunk"), location)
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
