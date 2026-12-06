"""Chunk cache identities and deterministic revalidation of verified saved media."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TYPE_CHECKING

from ..glossary import compute_glossary_fingerprint, project_glossary_for_text
from ..glossary.matcher import source_entities
from ..profiles import ToneCardConfig
from ..utils import read_json
from .manifest import JobManifest, StageSpec, content_digest, input_fingerprint

if TYPE_CHECKING:
    from .deps import PipelineDependencies

TRANSLATION_PROMPT_VERSION = "chinese-kernel-budgeted-v1"


def consumed_translation_context(job_dir, chunk_dir):
    from ..translation.memory import load_story_context
    from ..translation.tier1 import TIER1_CONTEXT_POLICY
    index = int(chunk_dir.name.split("_")[-1]) if chunk_dir.name.startswith("chunk_") else 0
    premise, summary, tail = load_story_context(job_dir / "story_state.json", index)
    meta_path = job_dir / "meta.json"
    meta = read_json(meta_path) if meta_path.exists() else {}
    if index > 0:
        previous_dir = job_dir / "chunks" / f"chunk_{index - 1:03d}"
        for filename in ("synced_cues.json", "polished_cues.json", "translated_cues.json"):
            path = previous_dir / filename
            if not path.exists():
                continue
            data = read_json(path)
            previous = data.get("cues", []) if isinstance(data, dict) else data
            if isinstance(previous, list) and previous:
                start = max(0, len(previous) - 3)
                while start > 0 and previous[start].get("sentence_id") is not None and previous[start].get("sentence_id") == previous[start - 1].get("sentence_id"):
                    start -= 1
                tail = [{key: cue[key] for key in ("id", "sentence_id", "text_en", "en_clean", "zh_initial", "final_zh",
                    "low_conf_words", "exact_identifiers", "confirmed_source_evidence", "source_uncertain") if key in cue}
                    for cue in previous[start:]]
                break
    return {"premise": premise, "summary": summary, "tail": tail, "policy": TIER1_CONTEXT_POLICY,
            "title": str(meta.get("title") or "")}


def saved_chunk_config(manifest: JobManifest, chunk_dir: Path) -> dict[str, Any]:
    config = {}
    for suffix, section in (
        ("S2", "media"),
        ("S3", "extract"),
        ("S4", "asr"),
        ("S5", "cues"),
        ("S6", "translation"),
        ("S7_dub", "dubbing"),
        ("S7_mix", "audio"),
        ("S8", "subtitle"),
    ):
        entry = manifest.data["stages"].get(f"{chunk_dir.name}:{suffix}", {})
        saved = entry.get("metadata", {}).get("config")
        config[section] = (
            saved.get("settings", saved)
            if section in ("translation", "subtitle") and isinstance(saved, dict)
            else saved
        )
    return config


def translation_settings(config: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in config.items()
        if k not in ("glossary_packs", "extra_glossary_packs")
    }


def translation_config(
    job_dir: Path, chunk_dir: Path, config: dict[str, Any] | None
) -> dict[str, Any]:
    cues = (
        read_json(chunk_dir / "cues.json")
        if (chunk_dir / "cues.json").is_file()
        else []
    )
    gd = (
        read_json(job_dir / "glossary.json")
        if (job_dir / "glossary.json").is_file()
        else {}
    )
    text = " ".join(str(c.get("text_en") or c.get("en_clean") or "") for c in cues)
    projected = project_glossary_for_text(text, gd)
    settings = translation_settings(config or {})
    chunks = (
        read_json(job_dir / "chunks.json")
        if (job_dir / "chunks.json").is_file()
        else []
    )
    boundary = next((c for c in chunks if c.get("chunk_id") == chunk_dir.name), {})
    return {
        "settings": settings,
        "context_identity": content_digest(consumed_translation_context(job_dir, chunk_dir)),
        "source_identity": content_digest(cues),
        "translation_identity": content_digest(
            {
                "boundary": boundary,
                "source": cues,
                "terms": projected,
                "protected_entities": source_entities(text),
                "prompt_version": TRANSLATION_PROMPT_VERSION,
                "settings": settings,
                "context": consumed_translation_context(job_dir, chunk_dir),
            }
        ),
    }


def layout_config(
    job_dir: Path, chunk_dir: Path, config: dict[str, Any] | None
) -> dict[str, Any]:
    if not (config or {}).get("term_notes"):
        return {"settings": config, "visual_terms": None}
    cues_path = chunk_dir / "cues.json"
    glossary_path = job_dir / "glossary.json"
    cues = read_json(cues_path) if cues_path.is_file() else []
    gd = read_json(glossary_path) if glossary_path.is_file() else {}
    text = " ".join(str(c.get("text_en") or c.get("en_clean") or "") for c in cues)
    return {"settings": config, "visual_terms": project_glossary_for_text(text, gd)}


@dataclass(frozen=True)
class ChunkIdentities:
    translation_identity: str
    audit_identity: str
    layout_identity: str
    audio_identity: str
    audit_policy_version: str

    def report(self) -> dict[str, str]:
        return dict(vars(self))


def chunk_identities(
    job_dir: Path, chunk_dir: Path, config: dict[str, Any], policy_version: str
) -> ChunkIdentities:
    cues = read_json(chunk_dir / "synced_cues.json")
    adopted = [
        {
            k: c.get(k)
            for k in (
                "id",
                "sentence_id",
                "final_zh",
                "start_ms",
                "end_ms",
                "actual_start_ms",
                "actual_end_ms",
                "speaker_id",
            )
        }
        for c in cues
    ]
    gd = read_json(job_dir / "glossary.json")
    tx = translation_config(job_dir, chunk_dir, config.get("translation"))
    tone = config.get("dubbing", {}).get("tone")
    audit = content_digest(
        {
            "final": adopted,
            "policy": policy_version,
            "glossary": compute_glossary_fingerprint(gd),
            "tone": tone,
            "context": config.get("dubbing", {}).get("semantic_context"),
            "source_evidence": [{k: c.get(k) for k in ("text_en", "words", "source_uncertain",
                "confirmed_source_evidence", "source_caption_references", "source_caption_status", "source_caption_digest")} for c in cues],
        }
    )
    audio = content_digest(
        {"final": adopted, "tts": config.get("dubbing"), "mix": config.get("audio")}
    )
    text = " ".join(str(c.get("text_en") or c.get("en_clean") or "") for c in cues)
    layout = content_digest(
        {
            "audio": audio,
            "subtitle": config.get("subtitle"),
            "notes": project_glossary_for_text(text, gd)
            if config.get("subtitle", {}).get("term_notes")
            else None,
        }
    )
    return ChunkIdentities(
        tx["translation_identity"], audit, layout, audio, policy_version
    )


def revalidate_cached_chunk(
    manifest: JobManifest,
    chunk_dir: Path,
    specs: list[StageSpec],
    config: dict[str, Any],
    deps: PipelineDependencies,
) -> bool:
    """Rebase only glossary-dependent stages after checking all retained bytes."""
    stages = manifest.data["stages"]
    if not all(manifest.is_fresh(spec) for spec in specs[:4]):
        return False
    for spec in specs[4:]:
        stage = stages.get(spec.key, {})
        if (
            stage.get("status") not in ("succeeded", "needs_review")
            or not all(p.is_file() for p in (*spec.inputs, *spec.outputs))
            or stage.get("metadata", {}).get("output_fp")
            != input_fingerprint(spec.outputs)
        ):
            return False
    script = specs[4]
    old_script = stages[script.key]["metadata"].get("config") or {}
    old_settings = old_script.get("settings", translation_settings(old_script))
    old_settings = dict(old_settings)
    old_settings.setdefault("llm_settings", None)
    expected_settings = dict(script.config["settings"])
    expected_settings.setdefault("llm_settings", None)
    if old_settings != expected_settings:
        return False
    if old_script.get("context_identity") != script.config.get("context_identity"):
        return False
    if old_script.get("source_identity") != script.config.get("source_identity"):
        return False
    dub = specs[5]
    if stages[dub.key]["metadata"].get("config") != dub.config:
        return False
    # Human edits and script modifications must follow their own regeneration path.
    old_record = manifest.data.get("chunk_identities", {}).get(chunk_dir.name, {})
    if old_record and old_record.get("dub_inputs") != input_fingerprint(dub.inputs):
        return False
    if not old_record:
        synced_by_id = {c["id"]: c for c in read_json(chunk_dir / "synced_cues.json")}
        editable = read_json(chunk_dir / "cues_editable.json")
        editable = editable.get("cues", []) if isinstance(editable, dict) else editable
        if any(
            str(c.get("zh") or "")
            != str(synced_by_id.get(c["id"], {}).get("final_zh") or "")
            or bool(c.get("human_locked"))
            != bool(synced_by_id.get(c["id"], {}).get("human_locked"))
            for c in editable
        ):
            return False
    identities = chunk_identities(
        manifest.job_dir, chunk_dir, config, deps.audit_policy_version()
    )
    current = identities.report()
    cues = read_json(chunk_dir / "synced_cues.json")
    if not cues or any(
        (c.get("semantic_review") or {}).get("status")
        not in ("pass", "corrected", "skipped")
        for c in cues
    ):
        return False
    if (
        old_record.get("audit_identity") == identities.audit_identity
        and old_record.get("status", "succeeded") == "succeeded"
    ):
        return not manifest.stale_stages(specs)
    gd = read_json(manifest.job_dir / "glossary.json")
    tone_data = config.get("dubbing", {}).get("tone")
    tone = ToneCardConfig(**tone_data) if tone_data else None
    context = config.get("dubbing", {}).get("semantic_context") or {}
    previous = context.get("prev_context_cues") or []
    review = deps.audit_final_cues(
        cues, gd, tone=tone, previous_cue=previous[-1] if previous else None
    )
    from ..quality.gate import refresh_cached_chunk_seal
    retained_seal = refresh_cached_chunk_seal(manifest.job_dir, chunk_dir)
    deps.refresh_cached_review(chunk_dir, gd, cues, review, current)
    if review["hard_violations"]:
        manifest.set_state(
            dub.key,
            "needs_review",
            metadata={
                **stages[dub.key]["metadata"],
                "cache_repair": review,
                "cache_repair_translation_identity": identities.translation_identity,
                "cache_repair_glossary_fp": compute_glossary_fingerprint(gd),
                "cache_repair_policy": identities.audit_policy_version,
                "cache_repair_inputs": input_fingerprint(dub.inputs),
            },
        )
        manifest.set_state(
            specs[-1].key,
            "needs_review",
            metadata={
                **stages[specs[-1].key]["metadata"],
                "output_fp": input_fingerprint(specs[-1].outputs),
            },
        )
        manifest.save()
        return False
    for spec in (script, dub):
        manifest.record_success(spec)
    # Report refresh changes S8 output bytes. Rebase S8 only if its media layout is unchanged.
    old_layout = old_record.get("layout_identity")
    if old_layout == identities.layout_identity:
        manifest.record_success(specs[-1])
    elif (
        not old_record
        and stages[specs[-1].key]["metadata"].get("config") == config.get("subtitle")
        and not (specs[-1].config.get("visual_terms") or {}).get("glossary")
    ):
        manifest.record_success(specs[-1])
    else:
        stages[specs[-1].key]["metadata"]["output_fp"] = input_fingerprint(
            specs[-1].outputs
        )
    save_chunk_identities(manifest, chunk_dir, config, deps)
    manifest.save()
    fresh = not manifest.stale_stages(specs)
    if fresh and retained_seal is not None:
        refresh_cached_chunk_seal(manifest.job_dir, chunk_dir, retained=retained_seal)
    return fresh


def save_chunk_identities(
    manifest: JobManifest,
    chunk_dir: Path,
    config: dict[str, Any],
    deps: PipelineDependencies,
    *,
    generated: bool = False,
    audit_passed: bool = True,
) -> ChunkIdentities:
    identities = chunk_identities(
        manifest.job_dir, chunk_dir, config, deps.audit_policy_version()
    )
    record = identities.report()
    record["status"] = "succeeded" if audit_passed else "needs_review"
    record["updated_at"] = datetime.now(timezone.utc).isoformat()
    record["dub_inputs"] = input_fingerprint(
        (chunk_dir / "polished_cues.json", chunk_dir / "cues_editable.json")
    )
    previous = manifest.data.setdefault("chunk_identities", {}).get(chunk_dir.name, {})
    report = read_json(chunk_dir / "sync_report.json")
    record["generation_glossary_fingerprint"] = previous.get(
        "generation_glossary_fingerprint",
        report.get(
            "generation_glossary_fingerprint", report.get("glossary_fingerprint")
        ),
    )
    record["generation_translation_identity"] = previous.get(
        "generation_translation_identity", identities.translation_identity
    )
    if generated:
        record["generation_glossary_fingerprint"] = report.get("glossary_fingerprint")
        record["generation_translation_identity"] = identities.translation_identity
    record["revalidated_glossary_fingerprint"] = report.get(
        "revalidated_glossary_fingerprint"
    )
    manifest.data["chunk_identities"][chunk_dir.name] = record
    return identities


def repair_cached_final_cues(
    cues: list[dict[str, Any]],
    review: dict[str, Any],
    glossary_data: dict[str, Any],
    *,
    llm_config,
    tracker,
    tone,
    deps: PipelineDependencies,
    previous_cue: dict[str, Any] | None = None,
    voice_sps: float = 4.55,
):
    """Repair only flagged complete groups, then check the adopted chunk again before TTS."""
    from ..translation.coherence import TranslationCoherenceError
    from ..translation.tier1 import _group_contiguous_cues, estimate_cue_syllable_budget

    seeds = [
        dict(c, zh_initial=str(c.get("final_zh") or c.get("zh_initial") or ""))
        for c in cues
    ]
    groups = _group_contiguous_cues(seeds)
    flagged = {cid for item in review["hard_violations"] for cid in item["cue_ids"]}
    block_out = {
        c["id"]: (str(c.get("text_en") or c.get("en_clean") or ""), c["zh_initial"])
        for c in seeds
    }
    budgets = {
        c["id"]: estimate_cue_syllable_budget(c, voice_sps=voice_sps) for c in seeds
    }
    records, selected = [], set()
    external_prev = (
        (
            str(previous_cue.get("text_en") or previous_cue.get("en_clean") or ""),
            str(previous_cue.get("final_zh") or previous_cue.get("zh_initial") or ""),
        )
        if previous_cue
        else None
    )
    for i, group in enumerate(groups):
        if not flagged.intersection(c["id"] for c in group):
            continue
        if any(
            c.get("human_locked") or c.get("locked") or c.get("manual_override")
            for c in group
        ):
            raise TranslationCoherenceError(["cached_final_requires_human_review"])
        selected.add(":".join(str(c["id"]) for c in group))
        issues = [
            item["reason"]
            for item in review["hard_violations"]
            if set(item["cue_ids"]).intersection(c["id"] for c in group)
        ]
        record = deps.repair_tier1_group_terminology(
            group,
            block_out=block_out,
            budgets=budgets,
            glossary_data=glossary_data,
            term_issues=issues,
            style=str(glossary_data.get("style") or "自然中文"),
            use_duration_budget=True,
            llm_config=llm_config,
            tracker=tracker,
            tone=tone,
            prev_neighbor=block_out[groups[i - 1][-1]["id"]] if i else external_prev,
            next_neighbor=block_out[groups[i + 1][0]["id"]]
            if i + 1 < len(groups)
            else None,
        )
        records.append(record)
    for cue in seeds:
        cue["zh_initial"] = block_out[cue["id"]][1]
        cue["final_zh"] = cue["zh_initial"]
    checked = deps.audit_final_cues(
        seeds, glossary_data, tone=tone, previous_cue=previous_cue
    )
    if checked["hard_violations"]:
        raise TranslationCoherenceError(
            [item["reason"] for item in checked["hard_violations"]]
        )
    return seeds, records, selected
