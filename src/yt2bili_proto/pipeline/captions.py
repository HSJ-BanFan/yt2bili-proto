"""Per-run source acquisition and per-Chunk acoustic verification, with one transport."""

from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import tempfile

from ..config import SourceCaptionConfig
from ..source_captions import RawSourceCaption, CAPTION_POLICY, MAX_CAPTION_BYTES, verify_source_caption, parse_source_caption, CaptionSpan
from ..utils import sha256_obj, read_json, write_json
from .deps import resolve_caption_config


def acquire_job_caption(job_dir, meta, args, deps):
    saved = meta.get("source_caption_config") or {}
    config = getattr(args, "_source_caption_config", None) or resolve_caption_config(args)
    values = asdict(config)
    if getattr(args, "source_caption", None) is not None:
        values.update(sidecar=args.source_caption, provenance=getattr(args, "caption_provenance", None) or "auto")
    elif getattr(args, "caption_provenance", None) is not None:
        values["provenance"] = args.caption_provenance
    if getattr(args, "no_source_caption", False):
        values["enabled"] = False
    config = SourceCaptionConfig(**values)
    # Omitted flags on resume inherit the explicit plan-time declaration.
    if not (getattr(args, "source_caption", None) or getattr(args, "caption_provenance", None)
            or getattr(args, "no_source_caption", False)) and saved and config == SourceCaptionConfig():
        config = SourceCaptionConfig(**saved)
    raw = None
    status, reason = "missing", "no eligible source track"
    if config.enabled:
        try:
            with tempfile.TemporaryDirectory(prefix="yt2bili-caption-fetch-") as scratch:
                raw = deps.source_caption_fetcher.fetch(str(meta.get("source") or ""),
                    source_language=meta.get("language") or "en", scratch_dir=Path(scratch),
                    sidecar=Path(config.sidecar) if config.sidecar else None, provenance=config.provenance)
            status = "acquired" if raw else "missing"
            if raw and len(raw.content.encode("utf-8")) > MAX_CAPTION_BYTES:
                raise ValueError("caption exceeds byte budget")
        except Exception as exc:
            raw = None
            status, reason = "fetch_failed", "acquisition failed: " + type(exc).__name__
    else:
        reason = "disabled by configuration"
    payload = {"raw": asdict(raw) if raw else None, "status": status, "reason": reason, "policy": CAPTION_POLICY}
    payload["identity"] = sha256_obj({"policy": CAPTION_POLICY, "status": status,
        "raw": {k: getattr(raw, k) for k in ("content", "language", "provenance", "format", "origin")} if raw else None})
    path = job_dir / "source_caption_track.json"
    try:
        current = read_json(path) if path.exists() else None
    except (OSError, ValueError):
        current = None
    if current != payload:
        write_json(path, payload)
    active_meta = {**meta, "_caption_snapshot": payload}
    chunks_path = job_dir / "chunks.json"
    for chunk in read_json(chunks_path) if chunks_path.exists() else []:
        cd = job_dir / "chunks" / chunk["chunk_id"]
        asr_path = cd / "asr_words.json"
        if asr_path.exists():
            try:
                chunk_caption(active_meta, chunk, read_json(asr_path), cd)
            except (OSError, ValueError, KeyError):
                pass
    return active_meta


def caption_identity(meta=None, job_dir=None):
    snapshot = (meta or {}).get("_caption_snapshot")
    if snapshot is None and job_dir is not None:
        path = job_dir / "source_caption_track.json"
        snapshot = read_json(path) if path.exists() else None
    return snapshot.get("identity") if snapshot else None


def chunk_caption(meta, chunk, asr_data, chunk_dir):
    snapshot = meta.get("_caption_snapshot")
    if not snapshot:
        return None
    raw_data = snapshot.get("raw")
    raw = RawSourceCaption(**raw_data) if raw_data else None
    if raw:
        try:
            spans = parse_source_caption(raw)
            start, end = int(chunk["source_start_ms"]), int(chunk["source_end_ms"])
            # Omit spans crossing a Chunk boundary; never clip their text into
            # fabricated local reference spans.
            local = [CaptionSpan(s.start_ms - start, s.end_ms - start, s.text)
                     for s in spans if s.start_ms >= start and s.end_ms <= end]
            content = json.dumps({"events": [{"tStartMs": s.start_ms, "dDurationMs": s.end_ms - s.start_ms,
                "segs": [{"utf8": s.text}]} for s in local]})
            projected = RawSourceCaption(content, raw.language, raw.provenance, "json3", raw.origin)
            result = verify_source_caption(projected, asr_data.get("words") or [], source_language=meta.get("language") or "en")
            result = replace(result, raw_digest=hashlib.sha256(raw.content.encode("utf-8")).hexdigest())
        except (ValueError, TypeError, KeyError, AttributeError):
            result = verify_source_caption(raw, [], source_language=meta.get("language") or "en")
    else:
        result = verify_source_caption(None, [])
        if snapshot["status"] == "fetch_failed":
            result = replace(result, status="fetch_failed", reason=snapshot["reason"])
    write_json(chunk_dir / "source_caption_audit.json", result.audit())
    return result


def summarize_job_caption(job_dir, chunks):
    """Scoped Job audit. Mixed local results never become a global verification claim."""
    snapshot_path = job_dir / "source_caption_track.json"
    snapshot = read_json(snapshot_path) if snapshot_path.exists() else {}
    audits = {}
    for chunk in chunks:
        path = job_dir / "chunks" / chunk["chunk_id"] / "source_caption_audit.json"
        if path.exists():
            audits[chunk["chunk_id"]] = read_json(path)
    statuses = {a["status"] for a in audits.values()}
    status = next(iter(statuses)) if len(statuses) == 1 else "mixed_local_verification" if statuses else snapshot.get("status", "missing")
    raw = snapshot.get("raw") or {}
    result = {"status": status, "scope": "selected_chunks", "policy": snapshot.get("policy", CAPTION_POLICY),
        "raw_digest": hashlib.sha256(raw["content"].encode("utf-8")).hexdigest() if raw else "",
        "provenance": raw.get("provenance", "auto"), "reason": snapshot.get("reason", ""), "chunks": audits}
    write_json(job_dir / "source_caption_audit.json", result)
    return result
