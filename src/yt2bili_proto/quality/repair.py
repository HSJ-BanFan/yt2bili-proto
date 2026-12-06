"""Version-bound Agent review and bounded acoustic boundary proposals.

Imported judgments are attributed attestations, not code-proven source truth.
Corrections remain pending until the regenerated target is reviewed again.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from ..pipeline.manifest import content_digest, input_fingerprint
from ..translation.coherence import validate_translation_cues
from ..source_captions import CAPTION_POLICY, confirmed_evidence
from ..translation.semantic import _group_contiguous_cues, _payload, _validate_response
from ..utils import read_json, write_json

REPAIR_POLICY = "agent-repair-v1"


def _read_record(path: Path) -> dict:
    record = read_json(path)
    if (not isinstance(record, dict) or type(record.get("schema_version")) is not int
        or record["schema_version"] != 1 or record.get("policy") != REPAIR_POLICY
        or record.get("integrity") != content_digest({k: v for k, v in record.items() if k != "integrity"})):
        raise ValueError("Agent repair record integrity mismatch; import a fresh response")
    return record


def _directory(job_dir: Path, chunk_id: str) -> Path:
    job_dir = Path(job_dir).resolve()
    chunks = read_json(job_dir / "chunks.json")
    if not isinstance(chunk_id, str) or chunk_id not in {c["chunk_id"] for c in chunks}:
        raise ValueError("Unknown planned Chunk")
    directory = (job_dir / "chunks" / chunk_id).resolve()
    if not directory.is_relative_to(job_dir) or directory.is_symlink():
        raise ValueError("Invalid Chunk directory")
    return directory


def _cues(path: Path) -> list[dict]:
    raw = read_json(path)
    items = raw.get("cues") if isinstance(raw, dict) else raw
    if not isinstance(items, list) or not items:
        raise ValueError("A nonempty Cue array is required")
    if any(not isinstance(c, dict) or type(c.get("id")) is not int for c in items):
        raise ValueError("Integer Cue IDs are required")
    if len({c["id"] for c in items}) != len(items):
        raise ValueError("Duplicate Cue ID")
    return deepcopy(items)


def analysis_source_binding(job_dir: Path, chunk_dir: Path) -> str:
    paths = [job_dir / "meta.json", job_dir / "full_source.mp4"]
    paths.extend(chunk_dir / name for name in ("source.mp4", "source_meta.json", "audio_16k.wav"))
    meta = read_json(job_dir / "meta.json") if (job_dir / "meta.json").is_file() else {}
    if meta.get("source_type") == "local" and meta.get("source"):
        paths.append(Path(meta["source"]))
    if (chunk_dir / "source_meta.json").is_file():
        direct = read_json(chunk_dir / "source_meta.json").get("source_path")
        if direct:
            paths.append(Path(direct))
    return input_fingerprint(paths)


def require_current_analysis_source(job_dir: Path, chunk_dir: Path) -> None:
    seal_path = chunk_dir / "production_binding.json"
    if seal_path.is_file():
        expected = read_json(seal_path).get("analysis_source_binding")
        if expected is not None and expected != analysis_source_binding(job_dir, chunk_dir):
            raise ValueError("Source bytes changed; create a new Job and redo source analysis before repair or re-render")


def caption_source_binding(job_dir: Path, chunk_dir: Path) -> str:
    return input_fingerprint([job_dir / "source_caption_track.json", chunk_dir / "source_caption_audit.json"],
        config={"policy": CAPTION_POLICY})


def require_current_caption_source(job_dir: Path, chunk_dir: Path) -> None:
    seal_path = chunk_dir / "production_binding.json"
    if seal_path.is_file():
        expected = read_json(seal_path).get("caption_source_binding")
        if expected is not None and expected != caption_source_binding(job_dir, chunk_dir):
            raise ValueError("Caption source changed; run normal production to redo source-caption analysis before repair or re-render")


def source_binding(job_dir: Path, chunk_dir: Path) -> str:
    paths = [job_dir / name for name in ("meta.json", "chunks.json", "glossary.json", "full_source.mp4", "source_caption_track.json")]
    paths.append(chunk_dir / "source_caption_audit.json")
    meta = read_json(job_dir / "meta.json") if (job_dir / "meta.json").is_file() else {}
    if meta.get("source_type") == "local" and meta.get("source"):
        paths.append(Path(meta["source"]))
    saved_source = chunk_dir / "source_meta.json"
    if saved_source.is_file():
        source_path = read_json(saved_source).get("source_path")
        if source_path:
            paths.append(Path(source_path))
    paths += [chunk_dir / name for name in ("polished_cues.json", "translated_cues.json", "cues.json",
        "asr_words.json", "scenes.json", "source_meta.json", "source.mp4", "audio_16k.wav")]
    index = 0
    plan_path = job_dir / "chunks.json"
    for c in (read_json(plan_path) if plan_path.is_file() else []):
        if c["chunk_id"] == chunk_dir.name:
            index = int(c.get("chunk_index", index))
            break
        index += 1
        previous = job_dir / "chunks" / c["chunk_id"]
        paths.extend(previous / name for name in ("synced_cues.json", "polished_cues.json", "translated_cues.json"))
    from ..translation.memory import load_story_context
    context = load_story_context(job_dir / "story_state.json", index)
    return input_fingerprint(paths, config={"story_context": context, "caption_policy": CAPTION_POLICY})


def group_binding(cues: list[dict], target_field: str = "zh_initial") -> str:
    """Semantic identity includes normalized caption evidence, not derived render timing."""
    return content_digest([{"id": c["id"], "sentence_id": c.get("sentence_id"), "text_en": c.get("text_en") or "",
        "en_clean": c.get("en_clean") or c.get("text_en") or "", "source_uncertain": bool(c.get("source_uncertain")),
        "confirmed_source_evidence": confirmed_evidence(c),
        "source_caption_identity": {name: c.get(name) for name in (
            "source_caption_status", "source_caption_digest", "source_caption_references", "words")},
        "exact_identifiers": c.get("exact_identifiers") or [], "low_conf_words": c.get("low_conf_words") or [],
        "target": str(c.get(target_field) or c.get("zh_initial") or c.get("zh_draft") or "")}
        for c in cues])


def _effective(job_dir: Path, directory: Path) -> list[dict]:
    path = directory / "polished_cues.json"
    if not path.is_file():
        path = directory / "translated_cues.json"
    items = _cues(path)
    synced = {c["id"]: c for c in _cues(directory / "synced_cues.json")} if (directory / "synced_cues.json").is_file() else {}
    baseline_path = directory / "synced_cues_auto.json"
    baseline = {c["id"]: c for c in _cues(baseline_path)} if baseline_path.is_file() else synced
    editable = {c["id"]: c for c in _cues(directory / "cues_editable.json")} if (directory / "cues_editable.json").is_file() else {}
    prior_path = directory / "agent_repair.json"
    prior = _read_record(prior_path) if prior_path.is_file() else {}
    prior_current = prior.get("source_binding") == source_binding(job_dir, directory)
    for cue in items:
        cid = cue["id"]
        existing = synced.get(cid, {})
        entry = editable.get(cid, {})
        base = baseline.get(cid, cue)
        for key in ("en_clean", "confirmed_source_evidence"):
            if key in existing:
                cue[key] = deepcopy(existing[key])
        cue["zh_initial"] = existing.get("final_zh") or cue.get("zh_initial") or cue.get("zh_draft")
        changed = bool(entry) and (entry.get("zh") != (base.get("final_zh") or base.get("zh_initial") or base.get("zh_draft"))
            or entry.get("en_clean") != (base.get("en_clean") or base.get("text_en"))
            or entry.get("speaker_id") != base.get("speaker_id"))
        intrinsic_lock = bool(cue.get("locked") or cue.get("human_locked") or existing.get("human_locked") or existing.get("locked"))
        locked = bool(intrinsic_lock or entry.get("locked") or entry.get("human_locked") or changed)
        if (prior_current and not intrinsic_lock
            and existing.get("agent_repaired") and not entry.get("locked") and not entry.get("human_locked")
            and entry.get("zh") == existing.get("final_zh") and entry.get("en_clean") == existing.get("en_clean")):
            locked = False
        if entry:
            if not isinstance(entry.get("zh"), str) or not entry["zh"].strip():
                raise ValueError("Editable targets must be nonempty")
            cue["zh_initial"] = entry["zh"]
            cue["en_clean"] = entry.get("en_clean") or cue.get("en_clean") or cue.get("text_en")
        if prior_current and str(cid) in prior.get("evidence", {}):
            cue["confirmed_source_evidence"] = deepcopy(prior["evidence"][str(cid)])
        cue["human_locked"] = locked
        cue["locked"] = locked
    return items


def prepare_repair(job_dir: Path, chunk_id: str, *, max_slide_ms: int = 350) -> dict:
    directory = _directory(job_dir, chunk_id)
    require_current_analysis_source(job_dir, directory)
    require_current_caption_source(job_dir, directory)
    if type(max_slide_ms) is not int or not 0 <= max_slide_ms <= 350:
        raise ValueError("Boundary displacement must be within 0..350ms")
    cues = _effective(job_dir, directory)
    glossary = read_json(job_dir / "glossary.json")
    groups = _group_contiguous_cues(cues)
    payloads = [_payload(groups, i, glossary, "zh_initial", None) for i in range(len(groups))]
    for payload, group in zip(payloads, groups):
        payload["target_binding"] = group_binding(group)
        for entry, cue in zip(payload["cues"], group):
            entry["acoustic_start_ms"] = cue["start_ms"]
            entry["acoustic_end_ms"] = cue["end_ms"]
            entry["boundary_movable_after"] = bool(cue.get("boundary_movable_after"))
    basis = source_binding(job_dir, directory)
    identity = {"policy": REPAIR_POLICY, "source_binding": basis, "groups": payloads,
        "editable_binding": input_fingerprint([directory / "cues_editable.json"]), "max_slide_ms": max_slide_ms}
    packet_hash = content_digest(identity)
    template = {"schema_version": 1, "policy": REPAIR_POLICY, "packet_hash": packet_hash,
        "reviewer": "", "source_evidence": [], "boundaries": [], "groups": [
            {"group_id": p["group_id"], "draft_hash": p["draft_hash"], "status": "source_uncertain",
             "reason": "", "corrections": []} for p in payloads]}
    return {"schema_version": 1, **identity, "packet_hash": packet_hash, "chunk_id": chunk_id,
        "response_template": template, "limitation": "Agent judgment and source truth are attributed, not proven by code."}


def _evidence(items: Any, cues: list[dict]) -> dict[int, list[dict]]:
    if not isinstance(items, list):
        raise ValueError("source_evidence must be an array")
    ids = {c["id"] for c in cues}
    result: dict[int, list[dict]] = {}
    for e in items:
        if not isinstance(e, dict) or set(e) != {"cue_id", "text", "source", "provenance", "confirmed", "reason"}:
            raise ValueError("Invalid source evidence fields")
        if type(e["cue_id"]) is not int or e["cue_id"] not in ids or type(e["confirmed"]) is not bool:
            raise ValueError("Unknown evidence Cue or invalid confirmation")
        if any(not isinstance(e[k], str) or not e[k].strip() for k in ("text", "source", "reason")):
            raise ValueError("Evidence requires text, source and reason")
        if e["provenance"] not in ("verified_manual_caption", "direct_audio_review", "auto_caption", "asr_reference"):
            raise ValueError("Unknown source provenance")
        if e["confirmed"] and e["provenance"] in ("auto_caption", "asr_reference"):
            raise ValueError("Automatic captions and ASR cannot be confirmed")
        if e["confirmed"]:
            result.setdefault(e["cue_id"], []).append(deepcopy(e))
    return result


def _boundaries(items: Any, cues: list[dict], *, max_slide_ms: int, scenes: list[int]) -> list[dict]:
    if not isinstance(items, list):
        raise ValueError("boundaries must be an array")
    seen = set()
    positions = {c["id"]: i for i, c in enumerate(cues)}
    approved = []
    deltas = [0] * (len(cues) - 1)
    for b in items:
        if not isinstance(b, dict) or set(b) != {"after_cue_id", "delta_ms", "reason"}:
            raise ValueError("Invalid boundary fields")
        cid, delta = b["after_cue_id"], b["delta_ms"]
        if type(cid) is not int or cid not in positions or cid in seen or type(delta) is not int:
            raise ValueError("Unknown or duplicate boundary")
        i = positions[cid]
        if i == len(cues) - 1 or abs(delta) > max_slide_ms or not isinstance(b["reason"], str) or not b["reason"].strip():
            raise ValueError("Boundary exceeds displacement limit")
        left, right = cues[i:i+2]
        if left.get("sentence_id", left["id"]) != right.get("sentence_id", right["id"]) or not left.get("boundary_movable_after"):
            raise ValueError("Only movable internal group boundaries can change")
        if any(c.get("human_locked") or c.get("locked") for c in (left, right)):
            raise ValueError("Human-locked boundary cannot change")
        for endpoint in (left["end_ms"], right["start_ms"]):
            if any(min(endpoint, endpoint + delta) <= cut <= max(endpoint, endpoint + delta) for cut in scenes) and delta:
                raise ValueError("Boundary crosses a scene cut")
        deltas[i] = delta
        approved.append(deepcopy(b)); seen.add(cid)
    for i, c in enumerate(cues):
        start = c["start_ms"] + (deltas[i-1] if i else 0)
        end = c["end_ms"] + (deltas[i] if i < len(deltas) else 0)
        if start < 0 or end - start < min(400, c["end_ms"] - c["start_ms"]):
            raise ValueError("Boundary violates minimum Cue window")
    return approved


def import_repair(job_dir: Path, chunk_id: str, response: dict, *, max_slide_ms: int = 350) -> dict:
    directory = _directory(job_dir, chunk_id)
    packet = prepare_repair(job_dir, chunk_id, max_slide_ms=max_slide_ms)
    fields = {"schema_version", "policy", "packet_hash", "reviewer", "source_evidence", "boundaries", "groups"}
    if not isinstance(response, dict) or set(response) != fields or type(response["schema_version"]) is not int or response["schema_version"] != 1:
        raise ValueError("Invalid Agent response schema")
    if response["policy"] != REPAIR_POLICY or response["packet_hash"] != packet["packet_hash"]:
        raise ValueError("Stale Agent repair packet")
    if not isinstance(response["reviewer"], str) or not response["reviewer"].strip():
        raise ValueError("Reviewer identity is required")
    cues = _effective(job_dir, directory)
    evidence = _evidence(response["source_evidence"], cues)
    for c in cues:
        merged = deepcopy(c.get("confirmed_source_evidence") or [])
        for item in evidence.get(c["id"], []):
            if item not in merged:
                merged.append(item)
        c["confirmed_source_evidence"] = merged
        normalized = confirmed_evidence(c)
        c["confirmed_source_evidence"] = normalized
        if normalized:
            evidence[c["id"]] = normalized
        else:
            evidence.pop(c["id"], None)
    payloads = deepcopy(packet["groups"])
    by_id = {c["id"]: c for c in cues}
    for p in payloads:
        for entry in p["cues"]:
            entry["confirmed_source_evidence"] = by_id[entry["cue_id"]].get("confirmed_source_evidence") or []
    rows = response["groups"]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Agent groups must be an array of objects")
    ids = [row.get("group_id") for row in rows]
    if (any(not isinstance(gid, str) for gid in ids) or len(ids) != len(payloads)
        or set(ids) != {p["group_id"] for p in payloads} or len(set(ids)) != len(ids)):
        raise ValueError("Agent groups must cover the complete packet exactly once")
    import json
    decisions = _validate_response(json.dumps({"groups": rows}), payloads)
    if any(decision["status"] == "request_failure" for decision in decisions.values()):
        raise ValueError("Agent response failed evidence-bound semantic validation")
    scenes = read_json(directory / "scenes.json") if (directory / "scenes.json").is_file() else []
    boundaries = _boundaries(response["boundaries"], cues, max_slide_ms=max_slide_ms, scenes=scenes)
    overlays = {}
    accepted = {}
    reviewed_context_binding = group_binding(cues)
    for group in _group_contiguous_cues(cues):
        gid = ":".join(str(c["id"]) for c in group)
        decision = decisions[gid]
        before = group_binding(group)
        for correction in decision["corrections"]:
            by_id[correction["cue_id"]]["zh_initial"] = correction["target"]
            overlays[str(correction["cue_id"])] = correction["target"]
        if decision["status"] == "pass":
            accepted[gid] = {"target_binding": before, "context_binding": reviewed_context_binding,
                "reason": decision["reason"], "reviewer": response["reviewer"]}
    if overlays:
        validate_translation_cues(cues, read_json(job_dir / "glossary.json"))
    previous_path = directory / "agent_repair.json"
    previous = _read_record(previous_path) if previous_path.is_file() else {}
    # Keep an earlier repair overlay only while its acoustic/source identity remains current.
    if previous.get("source_binding") == packet["source_binding"]:
        overlays = {**previous.get("targets", {}), **overlays}
        evidence = {int(k): v for k, v in previous.get("evidence", {}).items()} | evidence
        # The boundary array replaces the prior proposal; [] resumes automatic fitting from acoustic timing.
    record = {"schema_version": 1, "policy": REPAIR_POLICY, "source_binding": packet["source_binding"],
        "packet_hash": packet["packet_hash"], "reviewer": response["reviewer"], "targets": overlays,
        "evidence": {str(k): v for k, v in evidence.items()}, "boundaries": boundaries,
        "max_slide_ms": max_slide_ms, "accepted_groups": accepted,
        "human_locks": {str(c["id"]): bool(c.get("human_locked")) for c in cues},
        "response": deepcopy(response)}
    record["integrity"] = content_digest(record)
    write_json(previous_path, record)
    return {"ok": True, "command": "quality-import", "status": "imported", "chunk_id": chunk_id,
        "pending_corrections": len(response["groups"]) - len(accepted),
        "next_action": "Re-render, prepare a new packet, review regenerated targets, then quality-validate."}


def retire_superseded_repair(job_dir: Path, directory: Path) -> None:
    """Preserve stale attestations after normal production successfully replaces the draft."""
    path = directory / "agent_repair.json"
    if not path.is_file():
        return
    record = _read_record(path)
    if record.get("source_binding") == source_binding(job_dir, directory):
        return
    archive = directory / ("agent_repair.superseded." + record["integrity"] + ".json")
    if archive.exists():
        if _read_record(archive) != record:
            raise ValueError("Superseded repair archive conflicts with current record")
        path.unlink()
    else:
        path.rename(archive)


def apply_repair(job_dir: Path, directory: Path, cues: list[dict], overrides: dict | None = None, *, max_slide_ms: int = 350) -> tuple[list[dict], dict | None, dict | None]:
    path = directory / "agent_repair.json"
    if not path.is_file():
        return cues, overrides, None
    record = _read_record(path)
    if record.get("policy") != REPAIR_POLICY or record.get("source_binding") != source_binding(job_dir, directory):
        raise ValueError("Stale Agent repair source binding")
    output = deepcopy(cues)
    effective = _effective(job_dir, directory)
    current = {c["id"]: c for c in effective}
    filtered = deepcopy(overrides) if overrides else {}
    for c in output:
        cid = str(c["id"])
        locked = bool(current[c["id"]].get("human_locked"))
        if cid in record.get("targets", {}) and locked:
            raise ValueError("Agent repair conflicts with human-locked text")
        if cid in record.get("targets", {}):
            target = record["targets"][cid]
            c.update(zh_initial=target, zh_draft=target, agent_repaired=True)
            filtered.pop(c["id"], None)
        if cid in record.get("evidence", {}):
            c["confirmed_source_evidence"] = deepcopy(record["evidence"][cid])
        # Always seed from acoustic coordinates, including explicit proposal removal.
        original = current[c["id"]]
        c.update(start_ms=original["start_ms"], end_ms=original["end_ms"],
            base_window_ms=original["end_ms"]-original["start_ms"],
            allowed_window_ms=original.get("allowed_window_ms", original["end_ms"]-original["start_ms"]))
    scenes = read_json(directory / "scenes.json") if (directory / "scenes.json").is_file() else []
    _boundaries(record.get("boundaries", []), effective,
        max_slide_ms=min(max_slide_ms, record.get("max_slide_ms", 350)), scenes=scenes)
    return output, filtered or None, record
