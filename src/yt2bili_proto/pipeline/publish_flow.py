"""Offline publishing contracts and an explicitly authorized upload boundary."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path, PureWindowsPath
from typing import Any

from ..bilibili.catalog import BiliCatalogCache, atomic_save_json
from ..bilibili.post_publish import SUBSTEPS, run_post_publish
from ..bilibili.publisher import BiliupCliPublisher, PublishAttemptResult
from ..bilibili.validators import (
    ValidationResult, contains_sensitive_data, redact_sensitive_data,
    validate_native_chapters, validate_publish_plan, validate_seek_directory,
)
from ..bilibili.web_client import BiliWebClient, HumanVerificationRequiredError
from ..config import RuntimeConfig, load_app_config, resolve_runtime_config
from ..cover import (
    CoverBuildResult, CoverBuilderRegistry, CoverPostGate, CoverSpec, KeyframeSampler,
)
from ..cover.spec import TEXT_FIELDS, read_json
from ..profiles import sanitize_channel_for_report
from .manifest import JobManifest, content_digest, input_fingerprint
from .timeline import synthesize_timeline_map_from_job

PLAN_FILES = ("publish_plan.json", "chapters_plan.json", "comment_plan.json", "cover_spec.json")
DEFAULT_JOBS_ROOT = Path(__file__).resolve().parents[3] / "jobs"
MAX_CONTEXT_BYTES = 8000
_CREDENTIAL_KEY = re.compile(r"cookie|token|secret|password|authorization|api.?key|csrf|voucher", re.I)
_SECRET_TEXT = re.compile(r"(?:token|password|api_key|cookie|secret)\s*[\"']?\s*[:=]", re.I)
_LOCAL_PATH = re.compile(r"(?:^|[\s\"'=(:])(?:[a-z]:[\\/]|\\\\|/(?!/)(?=\S)|~[\\/])", re.I)
_PLACEHOLDER = re.compile(r"\{\{.*?\}\}|\b(?:TODO|TBD)\b|\[REDACTED\]", re.I | re.S)
_TEMPLATE_ALIASES = {
    "tech_walkthrough": "split_code_card", "wilderness_docu": "keyframe_gradient_banner",
    "interview": "quote_portrait_split", "science_diagram": "split_code_card",
    "bold_reaction": "keyframe_gradient_banner",
}
_HELD_PUBLISH_LOCKS: ContextVar[frozenset[Path]] = ContextVar("publish_locks", default=frozenset())


def sanitize_report(value: Any, secrets: tuple[str, ...] = ()) -> Any:
    """Sanitize before persisting receipts or crossing the JSON/log boundary."""
    value = redact_sensitive_data(value, secrets)
    if isinstance(value, dict):
        return {
            str(key): "[REDACTED]" if _CREDENTIAL_KEY.search(str(key)) and key != "estimated_tokens"
            else sanitize_report(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (tuple, list)):
        return [sanitize_report(item, secrets) for item in value]
    if isinstance(value, Path):
        return sanitize_report(str(value), secrets)
    if isinstance(value, str):
        if _SECRET_TEXT.search(value) or _LOCAL_PATH.search(value):
            return "[REDACTED]"
        if re.search(r"https?://[^\s/]*@", value):
            return "[REDACTED]"
        return re.sub(r"[\ud800-\udfff]", "[invalid Unicode]", value)
    return value


def _job_file(job_dir: Path, name: str) -> Path:
    path = job_dir / name
    if path.is_symlink() or not path.resolve().is_relative_to(job_dir.resolve()):
        raise ValueError("Job contracts must remain inside the Job workspace.")
    return path


def _read(job_dir: Path, name: str, *, optional: bool = False) -> dict:
    path = _job_file(job_dir, name)
    return {} if optional and not path.exists() else read_json(path)


def _asset(job_dir: Path, value: Any, *, suffixes: set[str]) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("A local asset path is required.")
    path = Path(value)
    if PureWindowsPath(str(value)).is_absolute() and not path.is_absolute():
        raise ValueError("An asset path must use the current platform.")
    path = (path if path.is_absolute() else job_dir / path).resolve()
    if not path.is_relative_to(job_dir.resolve()) or path.suffix.lower() not in suffixes:
        raise ValueError("Assets must be media files inside the Job workspace.")
    if _CREDENTIAL_KEY.search(path.name):
        raise ValueError("Credential references cannot be used as media assets.")
    return path


def _relative(job_dir: Path, path: Path) -> str:
    return path.resolve().relative_to(job_dir.resolve()).as_posix()


def _catalog(job_dir: Path) -> dict | None:
    data = _read(job_dir, "bili_catalog.json", optional=True)
    return data.get("catalog", data) or None


def _video(job_dir: Path, timeline: dict) -> Path | None:
    report = _read(job_dir, "stitch_report.json", optional=True)
    for value in (timeline.get("stitched_video"), report.get("output")):
        if value:
            # Legacy reports can contain an old absolute path after a Job move.
            try:
                candidate = _asset(job_dir, value, suffixes={".mp4", ".mkv"})
            except ValueError:
                candidate = _asset(job_dir, Path(value).name, suffixes={".mp4", ".mkv"})
            if candidate.is_file():
                return candidate
    for candidate in sorted(job_dir.glob("stitched_*.mp4")):
        return _asset(job_dir, candidate, suffixes={".mp4"})
    return None


def _duration(timeline: dict) -> float:
    value = timeline.get("total_stitched_video_ms", 0)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("Timeline Map requires a positive stitched duration.")
    return value / 1000


def _chapters(timeline: dict) -> list[dict]:
    duration = math.floor(_duration(timeline))
    chapters = []
    for chapter in timeline.get("chapters_mapped", []):
        start = chapter.get("platform_from_sec", chapter.get("stitched_start_ms", 0) / 1000)
        end = chapter.get("platform_to_sec", chapter.get("stitched_end_ms", duration * 1000) / 1000)
        chapters.append({
            "from": math.floor(start), "to": min(duration, math.floor(end)),
            "content": str(chapter.get("title", "Topic"))[:240],
        })
    return chapters or [{"from": 0, "to": duration, "content": "全片"}]


def _native_chapters(full: list[dict], duration: float) -> list[dict]:
    # Preserve evenly spaced top-level starts; full precision remains in Timeline Map.
    indices = sorted({index * len(full) // min(10, len(full)) for index in range(min(10, len(full)))})
    selected = []
    for index in indices:
        chapter = full[index]
        if chapter["from"] + 5 > duration or (selected and chapter["from"] - selected[-1]["from"] < 5):
            continue
        title = ""
        for char in chapter["content"]:
            if ord(char) > 0xFFFF or 0xD800 <= ord(char) <= 0xDFFF:
                continue
            if sum(1 if ord(c) <= 127 else 2 for c in title + char) > 32:
                break
            title += char
        selected.append({"from": chapter["from"], "content": title.strip() or "章节"})
    for index, chapter in enumerate(selected):
        chapter["to"] = selected[index + 1]["from"] if index + 1 < len(selected) else duration
    return selected


def _timestamp(seconds: int) -> str:
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"


def _compact(value: Any, *, depth: int = 2, count: int = 8, text: int = 160) -> Any:
    if isinstance(value, str):
        return value[:text]
    if isinstance(value, dict):
        return {str(k)[:60]: _compact(v, depth=depth - 1, count=count, text=text)
                for k, v in list(value.items())[:count]} if depth else {}
    if isinstance(value, (list, tuple)):
        return [_compact(v, depth=depth - 1, count=count, text=text) for v in value[:count]] if depth else []
    return value


def _load_job_expression_table(job_dir: Path) -> dict[str, Any] | None:
    """Load confirmed terminology expressions from glossary.json or publish_package.json."""
    from ..publish import (
        _artifact_shape_errors,
        build_publish_expression_table,
        resolve_expression_strictness,
    )

    glossary_path = _job_file(job_dir, "glossary.json")
    if glossary_path.is_file():
        try:
            raw = read_json(glossary_path)
        except (ValueError, OSError, TypeError):
            raw = None
        if isinstance(raw, dict):
            normalized = raw
            if (
                "glossary" not in raw
                and "term_entries" not in raw
                and isinstance(raw.get("terms"), dict)
                and all(isinstance(k, str) and isinstance(v, str) for k, v in raw["terms"].items())
            ):
                normalized = {**{k: v for k, v in raw.items() if k != "terms"}, "glossary": dict(raw["terms"])}
            if not _artifact_shape_errors(normalized, "glossary"):
                table = build_publish_expression_table(normalized)
                if table.get("expressions") or table.get("ambiguous_aliases"):
                    return table
    package_path = _job_file(job_dir, "publish_package.json")
    if package_path.is_file():
        try:
            pkg = read_json(package_path)
        except (ValueError, OSError, TypeError):
            pkg = None
        if isinstance(pkg, dict) and isinstance(pkg.get("expression_table"), dict):
            et = pkg["expression_table"]
            raw_exprs = et.get("expressions")
            if isinstance(raw_exprs, list):
                exprs = []
                for item in raw_exprs:
                    if isinstance(item, dict) and isinstance(item.get("source"), str) and isinstance(item.get("target"), str):
                        pol = str(item.get("policy") or "translate")
                        exprs.append({
                            **item,
                            "policy": pol,
                            "strictness": resolve_expression_strictness(item["source"], pol, item.get("strictness")),
                            "aliases": list(item.get("aliases") or []),
                            "zh_aliases": list(item.get("zh_aliases") or []),
                        })
                ambiguous = et.get("ambiguous_aliases") if isinstance(et.get("ambiguous_aliases"), dict) else {}
                if exprs or ambiguous:
                    return {
                        "schema_version": 1,
                        "glossary_revision": int(et.get("glossary_revision") or 1),
                        "expressions": exprs,
                        "ambiguous_aliases": ambiguous,
                    }
    return None


def _pre_align_text(text: str, table: dict[str, Any] | None) -> str:
    if not table or not table.get("expressions"):
        return text
    from ..publish import align_publish_text

    return align_publish_text(text, table, normalize=True)["text"]


def _build_glossary_highlights(job_dir: Path, table: dict[str, Any] | None = None) -> Any:
    effective_table = table if table is not None else _load_job_expression_table(job_dir)
    if effective_table and effective_table.get("expressions"):
        from ..publish import resolve_expression_strictness

        def _sort_key(entry: dict[str, Any]) -> tuple[int, int, str, str]:
            is_soft = 0 if entry.get("strictness") == "hard" else 1
            pol = entry.get("policy", "translate")
            if pol == "keep_with_note":
                pol_rank = 0
            elif pol == "translate" or entry.get("zh_aliases"):
                pol_rank = 1
            else:
                pol_rank = 2
            src = str(entry.get("source") or "")
            return (is_soft, pol_rank, src.casefold(), src)

        items: list[dict[str, Any]] = []
        for entry in sorted(effective_table["expressions"], key=_sort_key)[:20]:
            item: dict[str, Any] = {
                "term": entry["source"],
                "target": entry["target"],
                "translation": entry["target"],
                "policy": entry["policy"],
                "strictness": resolve_expression_strictness(
                    entry["source"], entry["policy"], entry.get("strictness")
                ),
            }
            if entry.get("note"):
                item["note"] = str(entry["note"])
            items.append(item)
        return items
    glossary = _read(job_dir, "glossary.json", optional=True)
    raw = glossary.get("terms", glossary.get("glossary", glossary))
    if isinstance(raw, list):
        return raw[:20]
    return []


def build_agent_context_pack(job_dir: Path, runtime: RuntimeConfig, *, timeline: dict,
                             candidates: list[dict],
                             expression_table: dict[str, Any] | None = None) -> dict:
    """Bound UTF-8 bytes as a conservative token budget, independent of tokenizer."""
    meta = _read(job_dir, "meta.json", optional=True)
    story = _read(job_dir, "story_state.json", optional=True)
    highlights = _build_glossary_highlights(job_dir, expression_table)
    pack = sanitize_report({
        "schema_version": 1, "job": job_dir.name,
        "style_profile": {"name": runtime.style_profile.name, "version": runtime.style_profile.version},
        "channel": sanitize_channel_for_report(runtime.channel) if runtime.channel else None,
        "source_meta": _compact({k: meta[k] for k in ("title", "source", "url", "webpage_url", "uploader", "duration", "description") if k in meta}, text=600),
        "timeline_summary": {k: timeline[k] for k in ("subtitle_variant", "total_source_planned_ms", "total_stitched_video_ms", "total_stitched_audio_ms") if k in timeline}
        | {"chunk_count": len(timeline.get("chunks", [])), "chapter_count": len(timeline.get("chapters_mapped", []))},
        "chapters_mapped": _compact(timeline.get("chapters_mapped", []), count=40, text=80),
        "story_summary": _compact({k: story[k] for k in ("premise", "video_premise", "recent_summary", "summary") if k in story}, text=500),
        "glossary_highlights": _compact(highlights, count=20, text=60),
        "catalog_snapshot": _compact(_catalog(job_dir), count=10, depth=3, text=60),
        "cover_candidates": _compact(candidates), "plan_files": list(PLAN_FILES),
        "estimated_tokens": 0,
    })
    # All required fields survive trimming; raw Cues and transcript fields never enter.
    def encoded_size():
        return len(json.dumps(pack, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    while encoded_size() > MAX_CONTEXT_BYTES - 16:
        arrays = [key for key in ("chapters_mapped", "glossary_highlights", "cover_candidates") if pack[key]]
        if arrays:
            key = max(arrays, key=lambda k: len(json.dumps(pack[k], ensure_ascii=False)))
            pack[key] = pack[key][:len(pack[key]) // 2]
        else:
            changed = False
            for key in ("source_meta", "story_summary", "catalog_snapshot", "channel"):
                reduced = _compact(pack[key], count=3, text=80, depth=2)
                if reduced != pack[key]:
                    pack[key], changed = reduced, True
            if not changed:
                raise ValueError("Agent Context Pack fixed fields exceed the size budget.")
    pack["estimated_tokens"] = encoded_size() + 8
    return pack


def _save_context_pack(job_dir: Path, pack: dict) -> None:
    path = _job_file(job_dir, "agent_context_pack.json")
    text = json.dumps(pack, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    if len(text.encode("utf-8")) > MAX_CONTEXT_BYTES:
        raise ValueError("Agent Context Pack exceeds the encoded size budget.")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=job_dir, delete=False,
                                         prefix="agent_context_pack.", suffix=".tmp") as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _record(job_dir: Path, runtime: RuntimeConfig, stage: str, status: str, metadata: dict,
            *, substeps: dict | None = None) -> None:
    _job_file(job_dir, "job_manifest.json")
    manifest = JobManifest.load(job_dir)
    manifest.configure(style_profile=runtime.style_profile.name,
                       channel=runtime.channel.name if runtime.channel else None,
                       config={"style_profile": runtime.style_profile.name,
                               "channel": sanitize_channel_for_report(runtime.channel) if runtime.channel else None})
    manifest.set_state(stage, status, metadata=sanitize_report(metadata),
                       substeps=sanitize_report(substeps) if substeps is not None else None)
    manifest.save()


def publish_prepare(job_dir: Path, runtime: RuntimeConfig, *, emit_context_pack: bool = True,
                    skip_keyframes: bool = False, force: bool = False,
                    keyframe_sampler=None, ffprobe_fn=None) -> dict:
    job_dir = Path(job_dir).resolve()
    timeline = _read(job_dir, "timeline_map.json", optional=True)
    video = _video(job_dir, timeline)
    if not timeline and video:
        kwargs = {"ffprobe_fn": ffprobe_fn} if ffprobe_fn else {}
        timeline = synthesize_timeline_map_from_job(job_dir, **kwargs)
    expression_table = _load_job_expression_table(job_dir)
    full = _chapters(timeline) if timeline else []
    if expression_table and full:
        for chapter in full:
            aligned_content = _pre_align_text(chapter["content"], expression_table)[:240].strip()
            chapter["content"] = aligned_content or chapter["content"]
    candidates = []
    if video and not skip_keyframes:
        sampler = keyframe_sampler if keyframe_sampler is not None else KeyframeSampler()
        strategy = runtime.style_profile.cover.keyframe_strategy
        strategy = strategy if strategy in {"uniform", "chapter_peaks", "scene_high_contrast"} else "uniform"
        frames = sampler.sample(video, _job_file(job_dir, "cover_frames"), duration_ms=round(_duration(timeline) * 1000),
                                strategy=strategy, chapter_peaks=[c["from"] * 1000 for c in full])
        sampler.build_contact_sheet(frames, _job_file(job_dir, "cover_grid.jpg"))
        candidates = [{"candidate_id": frame.candidate_id, "path": _relative(job_dir, frame.path),
                       "timestamp_ms": frame.timestamp_ms, "source": frame.source} for frame in frames]
        manifest = _read(job_dir, "cover_manifest.json", optional=True)
        if "result" in manifest:
            manifest["result"].setdefault("metadata", {}).update(candidates=candidates, grid="cover_grid.jpg")
        else:
            manifest.update(schema_version=1, candidates=candidates, grid="cover_grid.jpg")
        atomic_save_json(_job_file(job_dir, "cover_manifest.json"), manifest)
    else:
        candidates = _cover_candidates(_read(job_dir, "cover_manifest.json", optional=True))
    meta = _read(job_dir, "meta.json", optional=True)
    style, channel = runtime.style_profile, runtime.channel
    defaults = style.publish_defaults
    raw_title = str(meta.get("title", job_dir.name))
    title = _pre_align_text(raw_title, expression_table)
    plan_title = _pre_align_text(defaults.title_prefix + raw_title, expression_table)[:80]
    source = meta.get("webpage_url", meta.get("url", meta.get("source", "")))
    tid = channel.allowed_tids[0] if channel and channel.allowed_tids else defaults.default_tid
    human_type2 = next(iter(channel.human_type2_map.values()), defaults.default_human_type2) if channel else defaults.default_human_type2
    desc = f"【转载声明】本视频转载自 {source}，中文翻译与配音。\n完整时间目录见置顶评论 Seek Directory。"
    if channel and channel.attribution_footer:
        desc += "\n" + channel.attribution_footer
    desc = _pre_align_text(desc, expression_table)
    seek_directory = _pre_align_text(
        "时间目录\n" + "\n".join(f"{_timestamp(c['from'])} {c['content']}" for c in full),
        expression_table,
    )
    backend = "html_playwright" if style.cover.backend == "vlm_rank" else style.cover.backend
    # external_gen needs a human-selected image before its spec can pass the gate.
    spec = {"schema_version": 1, "backend": backend,
            "template": _TEMPLATE_ALIASES.get(style.cover.template, style.cover.template),
            "source_frame": candidates[0]["path"] if candidates else None,
            "headline": title[:80], "badge_text": _pre_align_text(style.cover.badge_text, expression_table)[:80],
            "safe_center_4_3": style.cover.safe_center_4_3, "output_path": "cover.jpg"}
    documents = {
        "publish_plan.json": {"schema_version": 1, "title": plan_title,
                              "desc": desc[:2000], "source": source, "copyright": channel.copyright if channel else 2,
                              "tid": tid, "tid_v2": None, "human_type2": human_type2, "tags": ["中文配音"],
                              "dynamic": "", "is_only_self": 1, "video_path": _relative(job_dir, video) if video else "",
                              "cover": "cover.jpg"},
        "chapters_plan.json": {"schema_version": 1, "full_chapters": full,
                               "native_chapters": _native_chapters(full, _duration(timeline)) if full else []},
        "comment_plan.json": {"schema_version": 1, "seek_directory": seek_directory, "pin": True},
        "cover_spec.json": spec,
    }
    written, preserved = [], []
    for name, document in documents.items():
        path = _job_file(job_dir, name)
        if path.exists() and not force:
            preserved.append(name)
        else:
            atomic_save_json(path, sanitize_report(document))
            written.append(name)
    pack = build_agent_context_pack(
        job_dir, runtime, timeline=timeline, candidates=candidates, expression_table=expression_table,
    )
    if emit_context_pack:
        _save_context_pack(job_dir, pack)
    _record(job_dir, runtime, "publish_prepare", "succeeded", {"written": written, "preserved": preserved})
    return {"ok": True, "command": "publish-prepare", "job": job_dir.name, "written": written,
            "preserved": preserved, "context_pack": "agent_context_pack.json" if emit_context_pack else None,
            "estimated_tokens": pack["estimated_tokens"], "cover_candidates": candidates,
            "next_action": "Inspect the Agent Context Pack and cover grid, edit all four plan files, then run publish-validate --json."}


def _add_result(target: ValidationResult, result: ValidationResult, prefix: str) -> None:
    for warning, items in ((False, result.violations), (True, result.warnings)):
        for item in items:
            target.add(item.code, f"{prefix}.{item.field}", item.message, warning=warning)


def _public_safety(gate: ValidationResult, value: Any, field: str, *, assets=()) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if key in assets:
                continue
            name = f"{field}.{key}"
            if _CREDENTIAL_KEY.search(key):
                gate.add("sensitive_data", name, "File contracts must not contain credential fields.")
            _public_safety(gate, item, name)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _public_safety(gate, item, f"{field}[{index}]")
    elif isinstance(value, str) and (contains_sensitive_data(value) or _SECRET_TEXT.search(value)
                                   or _LOCAL_PATH.search(value)):
        gate.add("sensitive_data", field, "Public text contains a local path or credential marker.")


def _cover_inputs(job_dir: Path, spec: CoverSpec) -> list[Path]:
    return [_asset(job_dir, value, suffixes={".png", ".jpg", ".jpeg"})
            for value in (spec.source_frame, spec.external_image_path) if value is not None]


def _cover_fp(job_dir: Path, spec: CoverSpec) -> str:
    return input_fingerprint(_cover_inputs(job_dir, spec), spec.to_dict())


def _relative_cover_spec(job_dir: Path, spec: CoverSpec) -> CoverSpec:
    paths = {name: Path(_relative(job_dir, _asset(job_dir, value, suffixes={".png", ".jpg", ".jpeg"})))
             for name in ("source_frame", "external_image_path", "output_path")
             if (value := getattr(spec, name)) is not None}
    return replace(spec, **paths)


def _cover_result(job_dir: Path) -> CoverBuildResult | None:
    manifest = _read(job_dir, "cover_manifest.json", optional=True)
    return CoverBuildResult.from_dict(manifest["result"]) if "result" in manifest else None


def _cover_candidates(manifest: dict) -> list[dict]:
    return manifest.get("candidates", manifest.get("result", {}).get("metadata", {}).get("candidates", []))


def _validate_job_terminology(job_dir: Path, documents: dict[str, Any], gate: ValidationResult) -> bool:
    """Validate tiered terminology alignment across all four editable publishing contracts."""
    table = _load_job_expression_table(job_dir)
    if table is None or (not table.get("expressions") and not table.get("ambiguous_aliases")):
        return True
    from ..publish import align_publish_text, resolve_expression_strictness

    terminology_ok = True
    seen: set[tuple[str, str, str]] = set()

    def _audit_field(field_path: str, text: str) -> None:
        nonlocal terminology_ok
        alignment = align_publish_text(text, table, normalize=False)
        for issue in alignment["issues"]:
            itype = issue["type"]
            if itype == "ambiguous_expression":
                targets = ", ".join(f"'{t}'" for t in issue["targets"])
                msg = (
                    f"Field {field_path} uses ambiguous alias '{issue['surface']}'; "
                    f"disambiguate with canonical target ({targets})."
                )
                key = ("ambiguous_expression", field_path, msg)
                if key not in seen:
                    seen.add(key)
                    gate.add("ambiguous_expression", field_path, msg, warning=False)
                    terminology_ok = False
            elif itype == "expression_drift":
                strictness = resolve_expression_strictness(
                    issue["source"], "translate", issue.get("strictness")
                )
                if strictness == "hard":
                    msg = (
                        f"Field {field_path} uses drifted term '{issue['surface']}' "
                        f"for '{issue['source']}'; expected canonical target '{issue['target']}'."
                    )
                    key = ("expression_drift_hard", field_path, msg)
                    if key not in seen:
                        seen.add(key)
                        gate.add("expression_drift", field_path, msg, warning=False)
                        terminology_ok = False
                else:
                    msg = (
                        f"Field {field_path} uses '{issue['surface']}' for soft term "
                        f"'{issue['source']}'; preferred canonical target is '{issue['target']}'."
                    )
                    key = ("expression_drift_soft", field_path, msg)
                    if key not in seen:
                        seen.add(key)
                        gate.add("expression_drift", field_path, msg, warning=True)
            elif itype == "generic_english":
                concept = str(issue["issue"]).split(":", 1)[-1]
                msg = f"Field {field_path} leaves generic English concept '{concept}' untranslated in prose."
                key = ("generic_english", field_path, msg)
                if key not in seen:
                    seen.add(key)
                    gate.add("generic_english", field_path, msg, warning=True)

    plan_doc = documents.get("publish_plan.json")
    if isinstance(plan_doc, dict):
        for field_name in ("title", "desc", "dynamic"):
            value = plan_doc.get(field_name)
            if isinstance(value, str) and value:
                _audit_field(f"publish_plan.{field_name}", value)

    cover_doc = documents.get("cover_spec.json")
    if isinstance(cover_doc, dict):
        cover_fields = (*TEXT_FIELDS, *(("subtitle",) if "subtitle" in cover_doc and "subtitle" not in TEXT_FIELDS else ()))
        for field_name in cover_fields:
            value = cover_doc.get(field_name)
            if isinstance(value, str) and value:
                _audit_field(f"cover_spec.{field_name}", value)

    chapters_doc = documents.get("chapters_plan.json")
    if isinstance(chapters_doc, dict):
        for list_key in ("native_chapters", "full_chapters"):
            items = chapters_doc.get(list_key)
            if isinstance(items, list):
                for idx, chapter in enumerate(items):
                    if isinstance(chapter, dict):
                        prop = "content" if "content" in chapter else ("title" if "title" in chapter else "content")
                        value = chapter.get(prop)
                        if isinstance(value, str) and value:
                            _audit_field(f"chapters_plan.{list_key}[{idx}].{prop}", value)

    comment_doc = documents.get("comment_plan.json")
    if isinstance(comment_doc, dict):
        value = comment_doc.get("seek_directory")
        if isinstance(value, str) and value:
            _audit_field("comment_plan.seek_directory", value)

    return terminology_ok


def _check_cover(job_dir: Path, spec: CoverSpec, result=None):
    # external_gen creates a review preview. Keep validation read-only in the Job.
    with tempfile.TemporaryDirectory(prefix="yt2bili-cover-gate-") as scratch:
        output = _asset(job_dir, spec.output_path, suffixes={".png", ".jpg", ".jpeg"})
        effective = replace(spec, output_path=output)
        if result is not None:
            result = replace(result, output_path=_asset(job_dir, result.output_path, suffixes={".png", ".jpg", ".jpeg"}))
        return CoverPostGate().check(effective, result, work_dir=Path(scratch))


def publish_validate(job_dir: Path, runtime: RuntimeConfig) -> dict:
    """Aggregate deterministic Schema/Safety Gate results without remote access."""
    job_dir = Path(job_dir).resolve()
    gate = ValidationResult()
    checks = {}
    documents = {}
    for name in (*PLAN_FILES, "timeline_map.json"):
        try:
            documents[name] = _read(job_dir, name)
        except (ValueError, OSError, TypeError):
            gate.add("contract_unreadable", name, "A required contract is missing or invalid JSON.")
    if len(documents) != 5:
        return _validation_report(job_dir, gate, checks)
    for name, document in documents.items():
        if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
            gate.add("schema_version", name, "Each file contract requires schema_version integer 1.")
    plan = documents["publish_plan.json"]
    try:
        catalog = _catalog(job_dir)
        channel = runtime.channel
        result = validate_publish_plan(plan, catalog=catalog,
                                       allowed_tids=channel.allowed_tids if channel and channel.allowed_tids else None)
        _add_result(gate, result, "publish_plan")
        checks["publish_plan"] = result.ok
    except (ValueError, OSError, TypeError):
        gate.add("catalog_invalid", "bili_catalog.json", "Cached catalog must be valid local JSON.")
    for name in ("tid", "human_type2"):
        if type(plan.get(name)) is not int or plan[name] <= 0:
            gate.add("taxonomy_required", name, "Choose a positive taxonomy ID; human_type2 and tid_v2 are separate fields.")
    if plan.get("tid_v2") is not None and (type(plan["tid_v2"]) is not int or plan["tid_v2"] <= 0):
        gate.add("taxonomy_type", "tid_v2", "tid_v2 must be a positive integer or null.")
    _public_safety(gate, plan, "publish_plan", assets=("video_path", "video_paths", "videos", "files", "cover"))
    if type(plan.get("is_only_self", 1)) is not int or plan.get("is_only_self", 1) not in (0, 1):
        gate.add("visibility_type", "is_only_self", "Visibility must be integer 0 or 1.")
    try:
        duration = _duration(documents["timeline_map.json"])
    except ValueError:
        duration = 0
        gate.add("timeline_duration", "timeline_map", "A positive stitched video duration is required.")
    chapters, comment = documents["chapters_plan.json"], documents["comment_plan.json"]
    _public_safety(gate, chapters, "chapters_plan")
    _public_safety(gate, comment, "comment_plan")
    full, native = chapters.get("full_chapters"), chapters.get("native_chapters")
    if not isinstance(full, list) or not full:
        gate.add("full_chapters", "full_chapters", "Provide the full mapped chapter list.")
        full = []
    else:
        result = validate_native_chapters(full, duration_sec=duration, max_count=max(1, len(full)),
                                          min_stay_sec=0, max_halfwidth=480)
        # Full chapters retain long titles and supplementary characters for comments.
        result.violations = [v for v in result.violations if v.code != "chapter_surrogate"]
        result.ok = not result.violations
        _add_result(gate, result, "full_chapters")
        try:
            expected_starts = {c["from"] for c in _chapters(documents["timeline_map.json"])}
            planned_starts = {c.get("from") for c in full if isinstance(c, dict)}
            if not expected_starts.issubset(planned_starts):
                gate.add("timeline_coverage", "full_chapters", "Retain every chapter start mapped by Timeline Map.")
        except (ValueError, TypeError, KeyError):
            gate.add("timeline_invalid", "timeline_map", "Timeline Map chapter boundaries must be valid numbers.")
    for key, result in (
        ("native_chapters", validate_native_chapters(native, duration_sec=duration)),
        ("seek_directory", validate_seek_directory(comment.get("seek_directory"), full, duration_sec=duration)),
    ):
        _add_result(gate, result, key)
        checks[key] = result.ok
    if type(comment.get("pin")) is not bool:
        gate.add("pin_type", "comment_plan.pin", "pin must be a boolean.")
    try:
        spec = CoverSpec.from_dict(documents["cover_spec.json"])
        if spec.backend not in {"html_playwright", "pillow_template", "external_gen"}:
            gate.add("cover_backend", "cover_spec.backend", "Select a supported CoverBuilder backend.")
        output = _asset(job_dir, spec.output_path, suffixes={".jpg", ".jpeg", ".png"})
        for source in _cover_inputs(job_dir, spec):
            if not source.is_file():
                gate.add("cover_source_missing", "cover_spec", "A selected cover input image is missing.")
        for name in TEXT_FIELDS:
            text = getattr(spec, name)
            if _PLACEHOLDER.search(text):
                gate.add("unresolved_placeholder", f"cover_spec.{name}", "Replace cover text placeholders before publishing.")
            if contains_sensitive_data(text) or _SECRET_TEXT.search(text) or _LOCAL_PATH.search(text):
                gate.add("sensitive_data", f"cover_spec.{name}", "Cover text contains a path or credential marker.")
        if _asset(job_dir, plan.get("cover"), suffixes={".jpg", ".jpeg", ".png"}) != output:
            gate.add("cover_path_mismatch", "cover", "Publish Plan cover must match CoverSpec output_path.")
        checks["cover_spec"] = True
        if output.is_file():
            result = _check_cover(job_dir, spec, _cover_result(job_dir))
            checks["cover_image"] = result.ok
            for code in result.violations:
                gate.add(code, "cover_image", "CoverPostGate rejected the built cover image.")
            for code in result.warnings:
                gate.add(code, "cover_image", "CoverPostGate requests visual review.", warning=True)
        else:
            checks["cover_image"] = "build_required"
            gate.add("cover_build_required", "cover_image", "Cover will be built and gated before upload.", warning=True)
    except (ValueError, OSError, TypeError, RuntimeError):
        checks["cover_spec"] = False
        gate.add("cover_spec_invalid", "cover_spec", "CoverSpec or its local asset references failed validation.")
    try:
        videos = plan.get("video_paths", plan.get("videos", plan.get("files", plan.get("video_path"))))
        videos = [videos] if isinstance(videos, str) else videos
        if not isinstance(videos, list) or not videos:
            raise ValueError("Missing video")
        for video in videos:
            if not _asset(job_dir, video, suffixes={".mp4", ".mkv"}).is_file():
                raise ValueError("Missing video")
        checks["video_assets"] = True
    except (ValueError, OSError, TypeError):
        gate.add("video_asset_invalid", "video_path", "Upload requires existing media files inside the Job workspace.")
        checks["video_assets"] = False
    checks["terminology_consistency"] = _validate_job_terminology(job_dir, documents, gate)
    from ..quality.gate import validate_production
    videos = plan.get("video_paths", plan.get("videos", plan.get("files", plan.get("video_path"))))
    videos = [videos] if isinstance(videos, str) else videos
    quality = validate_production(job_dir, video_paths=videos if isinstance(videos, list) else [])
    checks["production_quality"] = quality["ok"]
    for issue in quality["violations"]:
        gate.add("production_" + issue["code"], issue["field"], issue["message"])
    for issue in quality["warnings"]:
        gate.add("production_" + issue["code"], issue["field"], issue["message"], warning=True)
    return _validation_report(job_dir, gate, checks)


def _validation_report(job_dir: Path, gate: ValidationResult, checks: dict) -> dict:
    return sanitize_report(gate.to_dict() | {"command": "publish-validate", "job": job_dir.name,
                                            "checks": checks, "next_action":
        "Run publish --dry-run --json, then obtain explicit human authorization for --exec and separately for --confirm-public."
        if gate.ok else "Edit the reported plan fields and run publish-validate --json again."})


@contextmanager
def _publish_lock(job_dir: Path):
    """Serialize local callers; an OS lock releases on crash without a stale fence."""
    job_dir = job_dir.resolve()
    held = _HELD_PUBLISH_LOCKS.get()
    if job_dir in held:
        yield
        return
    with _job_file(job_dir, ".publish.lock").open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        token = _HELD_PUBLISH_LOCKS.set(held | {job_dir})
        try:
            yield
        finally:
            _HELD_PUBLISH_LOCKS.reset(token)
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _save_receipt(job_dir: Path, runtime: RuntimeConfig, receipt: dict) -> dict:
    safe = sanitize_report(receipt, (runtime.channel.cookie_file,) if runtime.channel and runtime.channel.cookie_file else ())
    atomic_save_json(_job_file(job_dir, "publish_receipt.json"), safe)
    _record(job_dir, runtime, "publish", receipt["status"], safe)
    return safe


def publish(job_dir: Path, runtime: RuntimeConfig, *, exec: bool = False,
            confirm_public: bool = False, cover_backend: str | None = None,
            publisher=None, cover_registry=None, run_post_publish_after: bool = False,
            web_client=None, only_substeps=None) -> dict:
    if type(exec) is not bool or type(confirm_public) is not bool:
        raise ValueError("Execution and public confirmation must be booleans.")
    job_dir = Path(job_dir).resolve()
    if only_substeps is not None:
        only_substeps = _selected_substeps(only_substeps)
    validation = publish_validate(job_dir, runtime)
    base = {"command": "publish", "job": job_dir.name, "warnings": validation["warnings"],
            "violations": validation["violations"], "is_only_self": 0 if confirm_public else 1}
    previous = _read(job_dir, "publish_receipt.json", optional=True) if exec else {}
    recovery_pending = previous.get("status") in {"uncertain", "awaiting_human", "running"}
    if not validation["ok"] and not recovery_pending:
        return base | {"ok": False, "status": "blocked", "next_action": validation["next_action"]}
    if not exec:
        result = base | {"ok": True, "status": "dry_run", "cover_build": "planned",
                       "next_action": "Obtain explicit human confirmation before publish --exec --json; public release also requires separate --confirm-public authorization."}
        if run_post_publish_after:
            result["post_publish"] = _post_publish_run(
                job_dir, runtime, {}, exec=False, confirm_public=confirm_public,
                only_substeps=only_substeps)
            result["ok"] = result["post_publish"]["ok"]
        return result
    if runtime.channel is None or not runtime.channel.cookie_file:
        return base | {"ok": False, "status": "blocked", "next_action": "Configure a Channel with an external cookie_file reference; do not read the credentials."}
    try:
        with _publish_lock(job_dir):
            result = _publish_exec(job_dir, runtime, base, cover_backend, publisher, cover_registry)
            if run_post_publish_after and result["status"] == "succeeded":
                result["post_publish"] = post_publish(
                    job_dir, runtime, exec=True, confirm_public=confirm_public,
                    only_substeps=only_substeps, web_client=web_client, publisher=publisher)
                result["ok"] = result["post_publish"]["ok"]
                result["status"] = result["post_publish"]["status"]
                result["next_action"] = result["post_publish"]["next_action"]
            return result
    except (BlockingIOError, PermissionError, OSError):
        return base | {"ok": False, "status": "blocked", "next_action": "Another publisher holds the Job lock or the workspace is not writable; inspect local state before retry."}


def _publish_exec(job_dir, runtime, base, cover_backend, publisher, cover_registry):
    # Readback of a previous uncertain write is independent of local production freshness.
    previous = _read(job_dir, "publish_receipt.json", optional=True)
    plan = _read(job_dir, "publish_plan.json", optional=True)
    adapter = publisher if publisher is not None else BiliupCliPublisher()
    cookie_ref = runtime.channel.cookie_file
    if previous.get("upload_status", previous.get("status")) == "succeeded":
        return base | {"ok": True, "status": "succeeded", "receipt": previous,
                       "is_only_self": previous.get("is_only_self", 1),
                       "next_action": "Release already uploaded; use the separately authorized post-publish workflow to change visibility."}
    if previous.get("status") in {"uncertain", "awaiting_human", "running"}:
        try:
            recovered = adapter.reconcile_uncertain_upload(
                previous.get("attempt_title") or plan.get("title", ""), cookie_file=cookie_ref,
                source_url=previous.get("attempt_source", plan.get("source")),
                since_unix=previous.get("attempt_started_unix"))
        except HumanVerificationRequiredError:
            return _attempt_report(job_dir, runtime, base, previous, PublishAttemptResult("awaiting_human"))
        except Exception:
            return _attempt_report(job_dir, runtime, base, previous, PublishAttemptResult("uncertain"))
        if recovered.status != "not_found" or not recovered.retry_permitted:
            return _attempt_report(job_dir, runtime, base, previous, recovered)
    validation = publish_validate(job_dir, runtime)
    if not validation["ok"]:
        return base | {"ok": False, "status": "blocked", "violations": validation["violations"],
                       "next_action": validation["next_action"]}
    contract_paths = [_job_file(job_dir, name) for name in (*PLAN_FILES, "timeline_map.json")]
    validated_fp = input_fingerprint(contract_paths)
    plan = _read(job_dir, "publish_plan.json")
    spec = CoverSpec.read(_job_file(job_dir, "cover_spec.json"))
    if cover_backend:
        spec = replace(spec, backend=cover_backend)
    output = _asset(job_dir, spec.output_path, suffixes={".jpg", ".jpeg", ".png"})
    manifest = _read(job_dir, "cover_manifest.json", optional=True)
    build_metadata = manifest.get("result", {}).get("metadata", {})
    fresh = (output.is_file() and build_metadata.get("publish_flow_input_fp") == _cover_fp(job_dir, spec)
             and build_metadata.get("publish_flow_output_fp") == input_fingerprint([output]))
    try:
        if not fresh:
            registry = cover_registry if cover_registry is not None else CoverBuilderRegistry.default(fallback_to_pillow=True)
            built = registry.build(spec, job_dir)
            gate = _check_cover(job_dir, spec, built)
            if not gate.ok:
                return base | {"ok": False, "status": "blocked", "violations": [
                    {"code": code, "field": "cover_image", "message": "CoverPostGate rejected the built cover."} for code in gate.violations],
                    "next_action": "Fix the cover and run publish-validate --json again."}
            atomic_save_json(_job_file(job_dir, "cover_manifest.json"), sanitize_report({
                "schema_version": 1, "spec": _relative_cover_spec(job_dir, spec).to_dict(),
                "result": replace(built, output_path=Path(_relative(job_dir, output)), metadata=built.metadata | {
                    "candidates": _cover_candidates(manifest), "grid": manifest.get("grid"),
                    "publish_flow_input_fp": _cover_fp(job_dir, spec),
                    "publish_flow_output_fp": input_fingerprint([output]),
                }).to_dict(),
                "gate": {"ok": gate.ok, "violations": list(gate.violations), "warnings": list(gate.warnings)},
            }))
            base["warnings"] = [w for w in base["warnings"] if w["code"] != "cover_build_required"] + [
                {"code": code, "field": "cover_image", "message": "CoverPostGate requests visual review."}
                for code in gate.warnings]
    except Exception:
        return base | {"ok": False, "status": "blocked", "next_action": "Cover build failed; inspect local renderer availability and cover inputs."}
    if input_fingerprint(contract_paths) != validated_fp:
        return base | {"ok": False, "status": "blocked", "next_action": "Plan files changed during cover build; run publish-validate --json and review the edits before retry."}
    final_validation = publish_validate(job_dir, runtime)
    if not final_validation["ok"]:
        return base | {"ok": False, "status": "blocked", "violations": final_validation["violations"],
            "next_action": "Production inputs or media changed during preparation; regenerate and validate before upload."}
    upload_plan = dict(plan)
    upload_plan["cover"] = str(output)
    for name in ("video_path", "video_paths", "videos", "files"):
        if name in upload_plan:
            values = upload_plan[name]
            upload_plan[name] = (str(_asset(job_dir, values, suffixes={".mp4", ".mkv"})) if isinstance(values, str)
                                 else [str(_asset(job_dir, v, suffixes={".mp4", ".mkv"})) for v in values])
    attempt = {"schema_version": 1, "status": "uncertain", "job": job_dir.name,
               "attempt_title": plan["title"], "attempt_source": plan.get("source"),
               "attempt_started_unix": time.time(), "is_only_self": base["is_only_self"],
               "human_type2": plan["human_type2"], "plan_digest": content_digest(plan)}
    # Write-ahead fence: even a killed process must reconcile before another upload.
    _save_receipt(job_dir, runtime, attempt)
    try:
        result = adapter.upload(upload_plan, cookie_file=cookie_ref, extra_fields={"human_type2": plan["human_type2"]},
                                is_only_self=base["is_only_self"], dry_run=False)
    except HumanVerificationRequiredError:
        result = PublishAttemptResult("awaiting_human")
    except Exception:
        result = PublishAttemptResult("uncertain")
    return _attempt_report(job_dir, runtime, base, attempt, result)


def _attempt_report(job_dir, runtime, base, attempt, result):
    status = result.status if result.status in {"succeeded", "awaiting_human", "uncertain"} else "uncertain"
    if status == "succeeded" and (type(result.aid) is not int or result.aid <= 0
                                  or not isinstance(result.bvid, str) or not re.fullmatch(r"BV[A-Za-z0-9]+", result.bvid)):
        status = "uncertain"
    receipt = _save_receipt(job_dir, runtime, attempt | {"status": status, "aid": result.aid, "bvid": result.bvid})
    next_action = {"succeeded": "Inspect the Publish Receipt; public-only enrichment requires separate human authorization.",
                   "uncertain": "Remote outcome is uncertain; rerun with authorized --exec to reconcile before any new upload.",
                   "awaiting_human": "Resolve captcha or risk-control in a normal browser session, then resume for reconciliation; never bypass the challenge."}[status]
    return base | {"ok": status == "succeeded", "status": status, "receipt": receipt,
                   "is_only_self": receipt.get("is_only_self", 1), "next_action": next_action}


def resolve_publish_job(args: argparse.Namespace) -> tuple[Path, RuntimeConfig]:
    root = Path(getattr(args, "jobs_root", None) or getattr(args, "jobs_dir", DEFAULT_JOBS_ROOT)).resolve()
    job_dir = (root / args.job).resolve()
    if not job_dir.is_relative_to(root) or not job_dir.is_dir():
        raise ValueError("Job must be an existing directory within jobs-root.")
    app = load_app_config(args.config)
    return job_dir, resolve_runtime_config(app, profile=args.profile, channel=args.channel)


def cmd_publish_prepare(args: argparse.Namespace) -> dict:
    job_dir, runtime = resolve_publish_job(args)
    return publish_prepare(job_dir, runtime, emit_context_pack=args.emit_context_pack,
                           skip_keyframes=args.skip_keyframes, force=args.force)


def cmd_publish_validate(args: argparse.Namespace) -> dict:
    return publish_validate(*resolve_publish_job(args))


def cmd_publish(args: argparse.Namespace) -> dict:
    job_dir, runtime = resolve_publish_job(args)
    return publish(job_dir, runtime, exec=args.exec, confirm_public=args.confirm_public,
                   cover_backend=args.cover_backend,
                   run_post_publish_after=getattr(args, "post_publish", False),
                   only_substeps=getattr(args, "only", None))


def _selected_substeps(value) -> set[str]:
    selected = set(SUBSTEPS) if value is None else set(value.split(",") if isinstance(value, str) else value)
    selected = {item.strip() for item in selected}
    if selected - set(SUBSTEPS):
        raise ValueError("Unknown post-publish substeps: " + ", ".join(sorted(selected - set(SUBSTEPS))))
    return selected


def _post_publish_plan(job_dir: Path) -> dict:
    documents = {name: _read(job_dir, name) for name in (
        "publish_plan.json", "chapters_plan.json", "comment_plan.json", "timeline_map.json")}
    gate = ValidationResult()
    for name, data in documents.items():
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("Post-publish contracts require schema_version integer 1.")
        if name != "timeline_map.json":
            _public_safety(gate, data, name, assets=("video_path", "video_paths", "videos", "files", "cover"))
    if not gate.ok:
        raise ValueError("Post-publish contracts contain sensitive data.")
    plan = documents["publish_plan.json"]
    result = {key: plan[key] for key in (
        "human_type2", "collection", "season_id", "section_id", "episode_ids") if key in plan}
    result.update(native_chapters=documents["chapters_plan.json"].get("native_chapters"),
                  full_chapters=documents["chapters_plan.json"].get("full_chapters", []),
                  seek_directory=documents["comment_plan.json"].get("seek_directory"),
                  duration_sec=_duration(documents["timeline_map.json"]))
    return result


def _post_publish_run(job_dir, runtime, receipt, *, exec, confirm_public, only_substeps,
                      refresh_catalog=False, web_client=None, publisher=None,
                      timeout_sec=180, poll_interval_sec=10):
    plan = _post_publish_plan(job_dir)
    base = {"command": "post-publish", "job": job_dir.name}
    cookie_ref = runtime.channel.cookie_file if runtime.channel else None
    if exec:
        if not cookie_ref:
            result = base | {"ok": False, "status": "blocked", "next_action":
                "Configure a Channel with an external cookie_file reference; do not read the credentials."}
            _record(job_dir, runtime, "post_publish", "blocked", result, substeps=receipt.get("substeps", {}))
            return result
        if receipt.get("upload_status", receipt.get("status")) != "succeeded":
            result = base | {"ok": False, "status": "blocked", "next_action":
                "Reconcile the upload with publish --exec before running post-publish."}
            _record(job_dir, runtime, "post_publish", "blocked", result, substeps=receipt.get("substeps", {}))
            return result
        selected = set(SUBSTEPS) if only_substeps is None else set(only_substeps)
        if confirm_public and "visibility_public" in selected:
            from ..quality.gate import validate_production
            quality = validate_production(job_dir)
            if not quality["ok"]:
                return base | {"ok": False, "status": "blocked", "violations": quality["violations"],
                    "next_action": "Current production evidence must pass before public release."}
        receipt.setdefault("upload_status", "succeeded")
        web_client = web_client if web_client is not None else BiliWebClient(cookie_ref)
        publisher = publisher if publisher is not None else BiliupCliPublisher()
        if refresh_catalog and receipt.get("status") == "awaiting_human" and hasattr(web_client, "refresh_cookies"):
            web_client.refresh_cookies()
    refresh = None
    if refresh_catalog:
        refresh = "planned"
        if exec:
            try:
                catalog = {"human_type2": web_client.fetch_human_type2_list(),
                           "viewpoint_rule": web_client.fetch_viewpoint_rule()}
                BiliCatalogCache(_job_file(job_dir, "bili_catalog.json")).save(sanitize_report(catalog, (cookie_ref,)))
                refresh = "succeeded"
            except HumanVerificationRequiredError:
                receipt.update(status="awaiting_human", human_pause={"next_action":
                    "Resolve captcha or risk-control in a normal browser session, then resume."})
                return _post_publish_report(job_dir, runtime, receipt, exec=True, catalog_refresh="awaiting_human")
            except Exception:
                receipt["status"] = "failed"
                return _post_publish_report(job_dir, runtime, receipt, exec=True, catalog_refresh="failed")
    # The runner persists sanitized write intents before each remote mutation.
    receipt = sanitize_report(receipt, (cookie_ref,) if cookie_ref else ())
    result = run_post_publish(
        receipt, plan, web_client=web_client, publisher=publisher, cookie_file=cookie_ref,
        receipt_path=_job_file(job_dir, "publish_receipt.json") if exec else None,
        dry_run=not exec, confirm_public=confirm_public, only_substeps=only_substeps,
        timeout_sec=timeout_sec, poll_interval_sec=poll_interval_sec)
    return _post_publish_report(job_dir, runtime, result, exec=exec, catalog_refresh=refresh)


def _post_publish_report(job_dir, runtime, receipt, *, exec, catalog_refresh=None):
    cookie_ref = runtime.channel.cookie_file if runtime.channel else None
    safe = sanitize_report(receipt, (cookie_ref,) if cookie_ref else ())
    status = safe["status"]
    if exec:
        atomic_save_json(_job_file(job_dir, "publish_receipt.json"), safe)
        _record(job_dir, runtime, "post_publish", status, safe, substeps=safe.get("substeps", {}))
    next_action = {
        "dry_run": "Review the substeps and obtain explicit authorization for --exec and separately for --confirm-public.",
        "succeeded": "Inspect the verified Publish Receipt and post_publish Manifest substeps.",
        "awaiting_human": "Resolve captcha or risk-control in a normal browser session, then rerun post-publish with the receipt intact.",
        "uncertain": "Preserve the receipt and resume post-publish from remote readback; never duplicate an unverified write.",
        "blocked": "Inspect the substep reason and authorization before resuming post-publish.",
        "failed": "Correct the reported contract or remote failure before resuming post-publish.",
    }[status]
    report = {"command": "post-publish", "job": job_dir.name, "ok": status in {"succeeded", "dry_run"},
              "status": status, "receipt": safe, "substeps": safe.get("substeps", {}), "next_action": next_action}
    if catalog_refresh is not None:
        report["catalog_refresh"] = catalog_refresh
    return report


def post_publish(job_dir: Path, runtime: RuntimeConfig, *, exec: bool = False,
                 confirm_public: bool = False, only_substeps=None, refresh_catalog: bool = False,
                 web_client=None, publisher=None, timeout_sec=180, poll_interval_sec=10) -> dict:
    if type(exec) is not bool or type(confirm_public) is not bool:
        raise ValueError("Execution and public confirmation must be booleans.")
    job_dir = Path(job_dir).resolve()
    selected = _selected_substeps(only_substeps)
    kwargs = dict(exec=exec, confirm_public=confirm_public, only_substeps=selected,
                  refresh_catalog=refresh_catalog, web_client=web_client, publisher=publisher,
                  timeout_sec=timeout_sec, poll_interval_sec=poll_interval_sec)
    if not exec:
        return _post_publish_run(job_dir, runtime, _read(job_dir, "publish_receipt.json"), **kwargs)
    try:
        with _publish_lock(job_dir):
            return _post_publish_run(job_dir, runtime, _read(job_dir, "publish_receipt.json"), **kwargs)
    except (BlockingIOError, PermissionError, OSError):
        return {"command": "post-publish", "job": job_dir.name, "ok": False, "status": "blocked",
                "next_action": "Another publisher holds the Job lock or the workspace is not writable; inspect local state before retry."}


def cmd_post_publish(args: argparse.Namespace) -> dict:
    return post_publish(*resolve_publish_job(args), exec=args.exec, confirm_public=args.confirm_public,
                        only_substeps=args.only, refresh_catalog=args.refresh_catalog)


def operation_failed(command: str, job: str) -> dict:
    """One safe error contract shared by CLI and MCP adapters."""
    return {"ok": False, "command": command, "job": job, "status": "blocked",
            "violations": [{"code": "operation_failed", "field": "job",
                            "message": "Configuration, Job contracts, or a local operation failed."}],
            "warnings": [], "checks": {},
            "next_action": "Inspect the Job contracts and configuration, correct the input, then retry --json."}
