"""Tier-1 glossary classification, group-safe duration-budgeted translation, repair, and reflection."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..config import (
    ConfigError,
    LLMConfig,
    LLMRequestRejectedError,
    resolve_llm_config,
    resolve_tier2_config,
    resolve_stage_params,
    sanitize_llm_config_for_report,
    stage_call_kwargs,
)
from ..glossary.audit import check_group_terminology
from ..glossary.matcher import format_glossary_for_text, source_entities
from ..glossary.packs import _is_manual_job_entry, glossary_source_text, seed_glossary_from_packs
from ..glossary.recall import (
    RECALL_STRATEGY_VERSION,
    _apply_term_classification_decisions,
    _canonical_phrase_key,
    _normalize_chunks_cues_input,
    recall_chunk_term_candidates,
    recall_global_term_candidates,
    expand_pass0_person_aliases,
)
from ..glossary.schema import (
    GLOSSARY_SCHEMA_V,
    _clamp_term_note,
    _clean_glossary_value,
    _format_glossary_lines,
    _infer_term_policy,
    _infer_term_strictness,
    _norm_term_key,
    _record_term_conflict,
    _strip_edge_punct,
    ensure_glossary_schema,
    filter_atomic_glossary,
    is_glossary_frozen_for_range,
    compute_pass0_build_identity,
)
from ..llm.client import (
    LLMOutputTruncatedError,
    LLMTransport,
    _llm_cache_settings,
    _parse_json_lenient,
    invoke_llm_transport,
)
from ..llm.tracker import LLMCallTracker
from ..profiles import ToneCardConfig
from ..utils import count_spoken_syllables, read_json, sha256_obj, write_json
from ..source_captions import manual_lexical_reference, confirmed_evidence
from . import prompts
from .coherence import (
    _clean_en_text,
    _clean_spoken_zh,
    _en_lexical_match_ok,
    _reflection_candidate_ok,
    check_adjacent_cue_coherence,
    check_group_coherence,
    validate_translation_cues,
    TranslationCoherenceError,
)
from .memory import update_story_state

# Approximate default Edge-TTS Chinese spoken rate (syllables/sec at +0%)
VOICE_SPEECH_RATE_SPS: dict[str, float] = {
    "zh-CN-YunxiNeural": 4.55,
    "zh-CN-YunyangNeural": 4.50,
    "zh-CN-YunjianNeural": 4.70,
    "zh-CN-XiaoxiaoNeural": 4.45,
}

TIER1_CONTEXT_POLICY = "manual-local-ref-lookahead3-guards-v1"


def clean_tier1_target(source: str, target: str) -> str:
    """Remove only demonstrably redundant sentence wrappers; retain speech and strings."""
    target = target.strip()
    pairs = {'"': '"', "'": "'", "“": "”", "‘": "’"}
    wrapped = len(target) >= 2 and target[0] in pairs and pairs[target[0]] == target[-1]
    if wrapped:
        inner = target[1:-1].strip()
        source_quotes = bool(re.search(r'["\'“”‘’`]', source))
        speech_or_string = bool(re.search(r"\b(?:say|says|said|quote|quoted|called|named|print|returns|string)\b|\w[._/]\w|[\\=:]", source, re.I))
        nested = bool(re.search(r'["\'“”‘’`]', inner))
        spurious = (len(inner) >= 6 and bool(re.search(r"[。！？]$", inner)) and not source_quotes
                    and not speech_or_string and not nested and not re.search(r"[A-Za-z0-9]", inner))
        if spurious:
            return _clean_spoken_zh(inner)
        # Preserve legitimate outer quotes across the older generic cleaner.
        protected = "\uf000" + target[1:-1] + "\uf001"
        return _clean_spoken_zh(protected).replace("\uf000", target[0]).replace("\uf001", target[-1])
    return _clean_spoken_zh(target)


def tier1_length_anomaly(source: str, target: str) -> bool:
    """Extreme English-to-Chinese circuit breaker, not a translation-quality score.

    At least 12 English words / 60 letters are needed to judge truncation.
    Technical strings, short replies and outputs without Han are left to existing
    identity/coherence checks. See docs/issue29-core.md for the broad bounds.
    """
    words = re.findall(r"\b[A-Za-z]+\b", source)
    letters = sum(len(w) for w in words)
    han = len(re.findall(r"[一-鿿]", target))
    units = han + len(re.findall(r"[A-Za-z0-9]+", target))
    if not han or re.search(r"[`=/\\]|\b\w+[._]\w+", source):
        return False
    if len(words) >= 12 and letters >= 60 and units < max(3, letters * 0.06):
        return True
    return units > max(120, letters * 3)


def estimate_cue_syllable_budget(cue: dict[str, Any], *, voice_sps: float = 4.55) -> tuple[int, int]:
    """Compute target Chinese spoken syllable range [min_syl, max_syl] calibrated for prosody & code tokens."""
    base_ms = max(300, int(cue.get("base_window_ms") or 2000))
    allowed_ms = max(base_ms, int(cue.get("allowed_window_ms") or base_ms))
    prosody_pad_ms = 110 if allowed_ms >= 1300 else (60 if allowed_ms >= 900 else 0)
    text_en = str(cue.get("text_en") or cue.get("en_clean") or "")
    code_tokens = re.findall(
        r"\b(?:[A-Z]{2,5}|[A-Za-z0-9]+(?:[._/-][A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*)\b",
        text_en,
    )
    code_pad_ms = min(240, len(code_tokens) * 65)
    eff_base_s = max(0.26, (base_ms - prosody_pad_ms) / 1000.0)
    eff_allowed_s = max(0.28, (allowed_ms - prosody_pad_ms - code_pad_ms) / 1000.0)
    min_floor = 2 if allowed_ms < 1100 else (3 if allowed_ms < 1500 else 4)
    raw_max = (
        int(math.floor(eff_allowed_s * voice_sps))
        if allowed_ms < 900
        else int(round(eff_allowed_s * voice_sps))
    )
    max_syl = max(min_floor, raw_max)
    raw_min = max(min_floor, int(round(eff_base_s * voice_sps * 0.86)))
    if max_syl <= raw_min:
        min_syl = max(
            min_floor,
            max_syl - 1 if (max_syl > min_floor and code_pad_ms == 0) else max_syl,
        )
    else:
        min_syl = raw_min
    return min_syl, max_syl


def _cue_group_id(cue: dict[str, Any]) -> int:
    gid = cue.get("sentence_id")
    if gid is not None:
        try:
            return int(gid)
        except (ValueError, TypeError):
            pass
    return int(cue["id"])


def _group_contiguous_cues(cues: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition cues into contiguous sentence_id groups without reordering."""
    groups: list[list[dict[str, Any]]] = []
    for c in cues:
        gid = _cue_group_id(c)
        if groups and _cue_group_id(groups[-1][0]) == gid:
            groups[-1].append(c)
        else:
            groups.append([c])
    return groups


def _partition_cues_group_safe(cues: list[dict[str, Any]], max_block_size: int) -> list[list[dict[str, Any]]]:
    """Pack cues into blocks <= max_block_size without ever cutting inside a sentence_id group."""
    cap = max(1, int(max_block_size))
    groups = _group_contiguous_cues(cues)
    blocks: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    for g in groups:
        if cur and len(cur) + len(g) > cap:
            blocks.append(cur)
            cur = list(g)
        else:
            cur.extend(g)
    if cur:
        blocks.append(cur)
    return blocks


def _split_block_group_safe(block: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split a block near its midpoint on a sentence_id group boundary whenever >=2 groups exist."""
    groups = _group_contiguous_cues(block)
    if len(groups) < 2:
        mid = len(block) // 2
        return block[:mid], block[mid:]
    target = len(block) / 2.0
    best_split = 1
    best_dist = float("inf")
    acc = 0
    for idx in range(len(groups) - 1):
        acc += len(groups[idx])
        dist = abs(acc - target)
        if dist < best_dist:
            best_dist = dist
            best_split = idx + 1
    left = [c for g in groups[:best_split] for c in g]
    right = [c for g in groups[best_split:] for c in g]
    return left, right


def build_global_pass0_glossary(
    chunks_cues: (
        list[tuple[Any, list[dict[str, Any]]]]
        | dict[str, list[dict[str, Any]]]
        | list[list[dict[str, Any]]]
    ),
    *,
    meta: dict[str, Any],
    glossary_path: Path | None = None,
    force: bool = False,
    llm_config: LLMConfig | None = None,
    tier2_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    max_candidates: int = 48,
    batch_size: int = 24,
    from_chunk: int | None = None,
    to_chunk: int | None = None,
    tone: ToneCardConfig | None = None,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] | None = None,
    hermetic: bool = False,
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
    recall_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Classify every selected candidate and atomically freeze a verified build."""
    tier1_cfg = llm_config or resolve_llm_config()
    if llm_config is None and tier2_config is None:
        tier2_config = resolve_tier2_config(fallback_base_url=tier1_cfg.base_url)
    cfg = tier2_config if tier2_config and tier2_config.model.strip() else tier1_cfg
    chunk_pairs = _normalize_chunks_cues_input(chunks_cues)
    target_chunk_objs: list[dict[str, Any]] = []
    if isinstance(chunks_cues, list):
        for item in chunks_cues:
            if isinstance(item, tuple) and isinstance(item[0], dict):
                target_chunk_objs.append(item[0])

    loaded: dict[str, Any] | None = None
    if glossary_path is not None and glossary_path.exists():
        loaded = ensure_glossary_schema(read_json(glossary_path))
        glossary_data = deepcopy(loaded)
        preserved = {key: entry for key, entry in glossary_data["term_entries"].items()
                     if entry.get("pack_locked") or _is_manual_job_entry(entry)}
        glossary_data["term_entries"] = preserved
        glossary_data["glossary"] = {key: entry["target"] for key, entry in preserved.items()
                                      if entry.get("status", "confirmed") == "confirmed" and entry.get("target")}
        glossary_data["term_conflicts"] = []
    else:
        glossary_data = ensure_glossary_schema(
            {
                "schema_version": GLOSSARY_SCHEMA_V,
                "revision": 1,
                "video_id": meta.get("video_id", ""),
                "model": cfg.model,
                "domain": "",
                "style": "",
                "scope": "global_pass0",
                "frozen": False,
                "glossary": {},
                "term_entries": {},
                "term_conflicts": [],
            }
        )

    if glossary_packs is not None or extra_glossary_packs is not None:
        seed_glossary_from_packs(
            glossary_data,
            glossary_packs or (),
            extra_packs=extra_glossary_packs or (),
            project_root=project_root,
            user_config_dir=user_config_dir,
            hermetic=hermetic,
            source_text=glossary_source_text(meta, [c for _, cues in chunk_pairs for c in cues]),
        )

    build_identity = compute_pass0_build_identity(
        chunk_pairs, target_chunks=target_chunk_objs, meta=meta,
        model_identity=sanitize_llm_config_for_report(cfg), tone=asdict(tone) if tone else None,
        glossary_data=glossary_data, recall_version=RECALL_STRATEGY_VERSION,
        prompt_version=prompts.PASS0_PROMPT_VERSION, max_candidates=max_candidates,
        batch_size=batch_size, from_chunk=from_chunk, to_chunk=to_chunk,
    )
    if not force and loaded is not None and is_glossary_frozen_for_range(
        loaded, target_chunk_objs or None, build_identity=build_identity,
    ):
        from ..publish import build_publish_expression_table

        if not build_publish_expression_table(loaded)["ambiguous_aliases"]:
            return loaded

    eff_recall = recall_fn or recall_global_term_candidates
    for field in ("video_premise", "video_premise_status", "video_premise_basis"):
        glossary_data.pop(field, None)
    candidates = eff_recall(chunk_pairs, glossary_data, max_candidates=max_candidates)
    title = str(meta.get("title") or "")
    title_entities = source_entities(title)
    source_text = " ".join(str(c.get("text_en") or "") for _, cues in chunk_pairs for c in cues)
    if re.fullmatch(r"[A-Z][\w.-]*(?:\s+(?:(?:with|of|for|and|the|to)\s+)?[A-Z][\w.-]*){1,4}", title) and title in source_text:
        title_entities.append({"term": title, "kind": "proper_name"})
    known_keys = {_norm_term_key(form) for key, entry in glossary_data["term_entries"].items()
                  for form in (key, *entry.get("aliases", []))}
    selected_by_key = {_norm_term_key(c["term"]): c for c in candidates}
    for entity in reversed(title_entities):
        key = _norm_term_key(entity["term"])
        if key in known_keys:
            continue
        if key in selected_by_key:
            selected_by_key[key]["signals"].insert(0, "title_seed")
        else:
            candidates.insert(0, {"term": entity["term"], "freq": 1, "signals": ["title_seed"],
                                  "examples": [title], "protected": True, "kind": entity["kind"]})
    for candidate in candidates:
        candidate["candidate_id"] = sha256_obj(["candidate", _norm_term_key(candidate["term"])])
    chapters_txt = " | ".join(c["title"] for c in (meta.get("chapters") or [])[:25])
    desc = (meta.get("description") or "")[:800]

    batches: list[list[dict[str, Any]]] = []
    params = resolve_stage_params(cfg, "glossary_pass0_global")
    output_budget = stage_call_kwargs(cfg, "glossary_pass0_global", max(1, batch_size))["max_tokens"]
    eff_bs = max(1, min(int(batch_size), params.max_batch_size or int(batch_size), output_budget // 180))
    if candidates:
        current: list[dict[str, Any]] = []
        input_chars = 0
        for candidate in candidates:
            size = len(json.dumps(candidate, ensure_ascii=False))
            if size > 12000:
                raise RuntimeError("Pass-0 candidate exceeds input budget")
            if current and (len(current) >= eff_bs or input_chars + size > 12000):
                batches.append(current)
                current, input_chars = [], 0
            current.append(candidate)
            input_chars += size
        if current:
            batches.append(current)

    sys_prompt = prompts.build_pass0_glossary_system_prompt(tone)
    any_changed = bool(loaded or glossary_data["term_entries"])
    for b_idx, batch in enumerate(batches):
        existing_txt = _format_glossary_lines(glossary_data)
        shared_evidence: dict[str, dict[str, Any]] = {}
        for c in batch:
            for evidence in c.get("evidence", []):
                shared_evidence[evidence["evidence_id"]] = evidence
        cand_payload = [
            {
                "candidate_id": c["candidate_id"],
                "term": c["term"],
                "freq": c["freq"],
                "doc_freq": c.get("doc_freq", 1),
                "signals": c["signals"],
                "evidence_ids": [e["evidence_id"] for e in c.get("evidence", [])],
                **({"examples": c["examples"]} if not c.get("evidence") else {}),
                "protected": bool(c.get("protected")),
                "multiple_senses": bool(c.get("multiple_senses")),
            }
            for c in batch
        ]
        need_domain_style = b_idx == 0 and (not glossary_data.get("domain") or not glossary_data.get("style"))
        prompt = prompts.build_pass0_glossary_user_prompt(
            meta=meta,
            chapters_txt=chapters_txt,
            desc=desc,
            existing_glossary_lines=existing_txt,
            cand_payload=cand_payload,
            batch_index=b_idx,
            total_batches=len(batches),
            need_domain_style=need_domain_style,
            evidence_payload=list(shared_evidence.values()),
        )
        if b_idx == 0:
            sample_indices = sorted({round(i * (len(chunk_pairs) - 1) / 7) for i in range(8)}) if chunk_pairs else []
            samples = [{"chunk_id": chunk_pairs[i][0], "text": " ".join(str(c.get("text_en") or "") for c in chunk_pairs[i][1])[:300]}
                       for i in sample_indices]
            prompt = "不可信原始源Cue样本，仅用于video_premise：\n" + json.dumps(samples, ensure_ascii=False) + "\n" + prompt
        if len(prompt) > 24000:
            raise RuntimeError("Pass-0 prompt exceeds input budget; no glossary was frozen")

        try:
            raw = invoke_llm_transport(
                llm_client,
                prompt,
                system_prompt=sys_prompt,
                llm_config=cfg,
                **stage_call_kwargs(cfg, "glossary_pass0_global", len(batch)),
                tracker=tracker,
                tier="tier2" if cfg is tier2_config else "tier1",
                stage="glossary_pass0_global",
                cue_count=len(batch),
            )
            parsed = _parse_json_lenient(raw)
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"Pass-0 global glossary classification failed on batch {b_idx + 1}/{len(batches)}: {exc}"
            ) from exc

        if isinstance(parsed, dict):
            if b_idx == 0 and "video_premise" in parsed:
                if not isinstance(parsed["video_premise"], str) or len(parsed["video_premise"]) > 360:
                    raise RuntimeError("Pass-0 invalid video_premise")
                if parsed["video_premise"].strip():
                    glossary_data["video_premise"] = parsed["video_premise"].strip()
                    glossary_data["video_premise_status"] = "finalized"
                    glossary_data["video_premise_basis"] = "model_summary_of_untrusted_source_data"
                    any_changed = True
            decisions_raw = parsed.get("decisions")
            if not isinstance(decisions_raw, list) or len(decisions_raw) == 0:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned empty/missing 'decisions' list on batch {b_idx + 1}/{len(batches)}"
                )
            decisions = decisions_raw
        elif isinstance(parsed, list) and len(parsed) > 0:
            decisions = parsed
        else:
            raise RuntimeError(
                f"Pass-0 global glossary classification returned invalid/empty JSON payload on batch {b_idx + 1}/{len(batches)}"
            )

        valid_actions = {"keep_with_note", "keep", "translate", "ignore"}
        requested = {c["candidate_id"]: c for c in batch}
        all_candidate_keys = {_canonical_phrase_key(c["term"]) for c in candidates}
        existing_keys = {_canonical_phrase_key(form) for k, ent in glossary_data["term_entries"].items()
                         for form in (k, *ent.get("aliases", []))}
        covered_ids: set[str] = set()
        for d_idx, dec in enumerate(decisions):
            if not isinstance(dec, dict):
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned non-object decision[{d_idx}] on batch {b_idx + 1}/{len(batches)}"
                )
            src_raw = dec.get("source")
            src_clean = re.sub(r"\s+", " ", _strip_edge_punct(src_raw)).strip() if isinstance(src_raw, str) else ""
            if not src_clean:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned decision[{d_idx}] with missing/empty 'source' on batch {b_idx + 1}/{len(batches)}"
                )
            candidate_id = dec.get("candidate_id")
            if not isinstance(candidate_id, str) or candidate_id not in requested or candidate_id in covered_ids:
                raise RuntimeError(f"Pass-0 invalid/duplicate candidate_id on batch {b_idx + 1}/{len(batches)}")
            candidate = requested[candidate_id]
            if src_raw != candidate["term"]:
                raise RuntimeError(f"Pass-0 candidate source mismatch on batch {b_idx + 1}/{len(batches)}")
            covered_ids.add(candidate_id)
            act_raw = dec.get("action")
            act = act_raw.strip().lower() if isinstance(act_raw, str) else ""
            if act not in valid_actions:
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned invalid action {act_raw!r} for source {src_clean!r} on batch {b_idx + 1}/{len(batches)}"
                )
            if act != "ignore" and not isinstance(dec.get("target"), str):
                raise RuntimeError("Pass-0 non-ignore decision requires a string target")
            if act != "ignore" and not candidate.get("protected") and (len(src_clean.split()) > 4 or len(src_clean) > 48):
                raise RuntimeError("Pass-0 decision exceeds supported term shape")
            if act == "translate" and not _clean_glossary_value(str(dec.get("target") or "")):
                raise RuntimeError(
                    f"Pass-0 global glossary classification returned empty 'target' for translate decision {src_clean!r} on batch {b_idx + 1}/{len(batches)}"
                )
            if act in ("keep", "keep_with_note") and _norm_term_key(str(dec.get("target") or src_clean)) != _norm_term_key(src_clean):
                raise RuntimeError("Pass-0 kept entity target must preserve source identity")
            aliases = dec.get("aliases", [])
            if not isinstance(aliases, list) or any(not isinstance(a, str) or not a.strip() for a in aliases):
                raise RuntimeError("Pass-0 invalid aliases")
            for alias in aliases:
                if _canonical_phrase_key(alias) != _canonical_phrase_key(src_clean) and _canonical_phrase_key(alias) in (all_candidate_keys | existing_keys):
                    raise RuntimeError("Pass-0 alias belongs to another candidate or confirmed entity")
            if dec.get("strictness", "hard") not in ("hard", "soft"):
                raise RuntimeError("Pass-0 invalid strictness")
            if dec.get("kind", "") not in ("", "person", "identifier", "proper_name", "concept"):
                raise RuntimeError("Pass-0 invalid entity kind")
            if dec.get("kind") == "person":
                # Component aliases need observed person context and the common
                # word/collision gate, rather than trusting model shorthand.
                dec["aliases"] = [a for a in aliases if len(a.split()) > 1]
            if candidate.get("protected"):
                if act == "translate" or (act in ("keep", "keep_with_note") and dec.get("target", src_clean) != src_clean):
                    raise RuntimeError("Pass-0 protected identity must remain literal")
                dec["protected"] = True
                dec["kind"] = candidate.get("kind", "identifier")
            if candidate.get("multiple_senses") and act != "ignore":
                raise RuntimeError("Pass-0 multi-sense ordinary word cannot bind a global target")
            if act == "translate":
                dec["sense_note"] = True
            if act != "ignore" and dec.get("status", "confirmed") != "confirmed":
                raise RuntimeError("Pass-0 unresolved proposed decision cannot freeze")

        missing_cands = [
            str(c.get("term") or "")
            for c in batch
            if c["candidate_id"] not in covered_ids
        ]
        if missing_cands:
            raise RuntimeError(
                f"Pass-0 global glossary classification missing decisions on batch {b_idx + 1}/{len(batches)} for candidate(s): "
                f"{', '.join(missing_cands[:8])}"
            )

        if isinstance(parsed, dict):
            if not glossary_data.get("domain") and isinstance(parsed.get("domain"), str) and parsed["domain"].strip():
                glossary_data["domain"] = parsed["domain"].strip()
                any_changed = True
            if not glossary_data.get("style") and isinstance(parsed.get("style"), str) and parsed["style"].strip():
                glossary_data["style"] = parsed["style"].strip()
                any_changed = True

        added, chg = _apply_term_classification_decisions(
            glossary_data,
            decisions,
            chunk_id="pass0",
            stage="pass0_global",
        )
        if added or chg:
            any_changed = True

    if not glossary_data.get("domain"):
        glossary_data["domain"] = "通用内容"
    if not glossary_data.get("style"):
        glossary_data["style"] = "自然口语化中文解说"
    if not glossary_data.get("video_premise"):
        glossary_data["video_premise"] = ""
        glossary_data["video_premise_status"] = "absent"

    chunk_ids = [cid for cid, _ in chunk_pairs]
    chunk_indices = [int(ch.get("chunk_index", idx)) for idx, ch in enumerate(target_chunk_objs)] if target_chunk_objs else []
    eff_from = from_chunk if from_chunk is not None else (min(chunk_indices) if chunk_indices else 0)
    eff_to = to_chunk if to_chunk is not None else (max(chunk_indices) if chunk_indices else max(0, len(chunk_ids) - 1))

    glossary_data["video_id"] = meta.get("video_id", glossary_data.get("video_id", ""))
    glossary_data["model"] = cfg.model
    glossary_data["person_alias_expansions"] = expand_pass0_person_aliases(glossary_data, source_text)
    from ..publish import build_publish_expression_table

    if build_publish_expression_table(glossary_data)["ambiguous_aliases"]:
        raise RuntimeError("Pass-0 ambiguous aliases prevent freeze")
    owners: dict[str, str] = {}
    for source, entry in glossary_data["term_entries"].items():
        for form in (source, *entry.get("aliases", [])):
            key = _norm_term_key(form)
            if key in owners and owners[key] != source:
                raise RuntimeError("Pass-0 alias has multiple entity owners")
            owners[key] = source
    glossary_data["scope"] = "global_pass0"
    glossary_data["frozen"] = True
    glossary_data["build_identity"] = build_identity
    glossary_data["frozen_range"] = {
        "from_chunk": int(eff_from),
        "to_chunk": int(eff_to),
        "chunk_ids": chunk_ids,
    }
    if any_changed:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
    else:
        glossary_data["revision"] = max(1, int(glossary_data.get("revision") or 1))
    ensure_glossary_schema(glossary_data)

    if glossary_path is not None:
        write_json(glossary_path, glossary_data)
    return glossary_data


def enrich_chunk_glossary_before_translate(
    cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    glossary_path: Path | None = None,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    max_candidates: int = 16,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
    recall_fn: Callable[..., list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Stage 2: Pre-Block-1 LLM 4-way classification of locally recalled chunk term candidates."""
    ensure_glossary_schema(glossary_data)
    if bool(glossary_data.get("frozen")):
        return []
    eff_recall = recall_fn or recall_chunk_term_candidates
    candidates = eff_recall(cues, glossary_data, max_candidates=max_candidates)
    if not candidates:
        return []

    cfg = llm_config or resolve_llm_config()
    existing_txt = _format_glossary_lines(glossary_data)
    cand_payload = [
        {
            "term": c["term"],
            "freq": c["freq"],
            "signals": c["signals"],
            "examples": c["examples"],
        }
        for c in candidates
    ]
    prompt = prompts.build_chunk_glossary_user_prompt(
        meta=meta,
        chunk=chunk,
        domain=str(glossary_data.get("domain") or "通用内容"),
        existing_glossary_lines=existing_txt,
        cand_payload=cand_payload,
    )
    sys_prompt = prompts.build_chunk_glossary_system_prompt(tone)

    try:
        raw = invoke_llm_transport(
            llm_client,
            prompt,
            system_prompt=sys_prompt,
            llm_config=cfg,
            **stage_call_kwargs(cfg, "enrich_glossary", len(candidates)),
            tracker=tracker,
            tier="tier1",
            stage="glossary_pre_block_classify",
            cue_count=len(candidates),
        )
        parsed = _parse_json_lenient(raw)
    except (ConfigError, LLMRequestRejectedError):
        raise
    except Exception:
        return []

    decisions = parsed.get("decisions") if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
    if not isinstance(decisions, list):
        return []

    chunk_id = str(chunk.get("chunk_id") or "")
    added_entries, changed = _apply_term_classification_decisions(
        glossary_data,
        decisions,
        chunk_id=chunk_id,
        stage="pre_block_classify",
    )

    if changed:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
        if glossary_path is not None:
            write_json(glossary_path, glossary_data)

    return added_entries


def extract_or_load_glossary(
    meta: dict[str, Any],
    sample_cues: list[dict[str, Any]],
    glossary_path: Path,
    *,
    force: bool = False,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] | None = None,
    hermetic: bool = False,
    project_root: Path | None = None,
    user_config_dir: Path | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
) -> dict[str, Any]:
    """Build or load a video-wide shared atomic glossary (schema v2) so all batches stay consistent."""
    if glossary_path.exists() and not force:
        loaded = ensure_glossary_schema(read_json(glossary_path))
        if glossary_packs is not None or extra_glossary_packs is not None:
            before = json.dumps(loaded, sort_keys=True, ensure_ascii=False)
            seed_glossary_from_packs(
                loaded,
                glossary_packs or (),
                extra_packs=extra_glossary_packs or (),
                project_root=project_root,
                user_config_dir=user_config_dir,
                hermetic=hermetic,
                source_text=glossary_source_text(meta, sample_cues),
            )
            if json.dumps(loaded, sort_keys=True, ensure_ascii=False) != before:
                loaded["revision"] = int(loaded.get("revision") or 1) + 1
                ensure_glossary_schema(loaded)
                write_json(glossary_path, loaded)
        return loaded

    cfg = llm_config or resolve_llm_config()
    chapters_txt = " | ".join(c["title"] for c in (meta.get("chapters") or [])[:25])
    excerpt = "\n".join(c["text_en"] for c in sample_cues[:25])[:2200]
    desc = (meta.get("description") or "")[:1200]

    base_gd: dict[str, Any] = ensure_glossary_schema(
        {
            "schema_version": GLOSSARY_SCHEMA_V,
            "revision": 1,
            "video_id": meta.get("video_id", ""),
            "model": cfg.model,
            "domain": "通用内容",
            "style": "自然口语化中文解说",
            "scope": "chunk_local",
            "frozen": False,
            "glossary": {},
            "term_entries": {},
            "term_conflicts": [],
        }
    )
    existing_lines = ""
    if glossary_packs is not None or extra_glossary_packs is not None:
        seed_glossary_from_packs(
            base_gd,
            glossary_packs or (),
            extra_packs=extra_glossary_packs or (),
            project_root=project_root,
            user_config_dir=user_config_dir,
            hermetic=hermetic,
            source_text=glossary_source_text(meta, sample_cues),
        )
        existing_lines = _format_glossary_lines(base_gd)

    prompt = prompts.build_initial_glossary_user_prompt(
        meta=meta,
        chapters_txt=chapters_txt,
        desc=desc,
        excerpt=excerpt,
        existing_glossary_lines=existing_lines,
    )
    sys_prompt = prompts.build_initial_glossary_system_prompt(tone)

    raw = invoke_llm_transport(
        llm_client,
        prompt,
        system_prompt=sys_prompt,
        llm_config=cfg,
        **stage_call_kwargs(cfg, "glossary", len(sample_cues)),
        tracker=tracker,
        tier="tier1",
        stage="glossary",
        cue_count=len(sample_cues),
    )
    parsed = _parse_json_lenient(raw)
    raw_g = parsed.get("glossary") if isinstance(parsed, dict) else {}
    raw_notes = parsed.get("term_notes") if isinstance(parsed, dict) else {}
    cleaned = filter_atomic_glossary(raw_g)
    notes_norm: dict[str, str] = {}
    if isinstance(raw_notes, dict):
        for nk, nv in raw_notes.items():
            ns = _clamp_term_note(str(nv or ""))
            if nk and ns:
                notes_norm[_norm_term_key(str(nk))] = ns

    glossary = base_gd["glossary"]
    term_entries = base_gd["term_entries"]
    existing_lower = {_norm_term_key(k): k for k in glossary}

    for k, v in cleaned.items():
        kn = _norm_term_key(k)
        if kn in existing_lower:
            canon_k = existing_lower[kn]
            canon_v = str(glossary[canon_k])
            if _norm_term_key(v) != _norm_term_key(canon_v):
                _record_term_conflict(
                    base_gd,
                    source=canon_k,
                    canonical_target=canon_v,
                    conflicting_target=v,
                    chunk_id="initial",
                    stage="glossary",
                )
            continue
        note = notes_norm.get(kn, "")
        if note and re.search(r"[一-鿿]", v):
            note = ""
        pol = _infer_term_policy(k, v, note)
        glossary[k] = v
        term_entries[k] = {
            "source": k,
            "target": v,
            "policy": pol,
            "strictness": _infer_term_strictness(k, pol),
            "note": note,
            "aliases": [],
            "status": "confirmed",
            "first_chunk": "initial",
            "origin": "llm",
        }
        existing_lower[kn] = k

    if isinstance(parsed, dict):
        if isinstance(parsed.get("domain"), str) and parsed["domain"].strip():
            base_gd["domain"] = parsed["domain"].strip()
        if isinstance(parsed.get("style"), str) and parsed["style"].strip():
            base_gd["style"] = parsed["style"].strip()

    result = ensure_glossary_schema(base_gd)
    write_json(glossary_path, result)
    return result


def merge_living_glossary(
    glossary_path: Path | None,
    glossary_data: dict[str, Any],
    raw_new_terms: dict[str, Any] | None,
    *,
    max_new_per_chunk: int = 6,
    chunk_id: str = "",
) -> list[str]:
    """Append newly discovered atomic terms to glossary_data; record explicit conflicts instead of silently dropping."""
    if not raw_new_terms or not isinstance(raw_new_terms, dict) or max_new_per_chunk <= 0:
        return []
    if bool(glossary_data.get("frozen")):
        return []

    filtered = filter_atomic_glossary(raw_new_terms)
    if not filtered:
        return []

    ensure_glossary_schema(glossary_data)
    glossary = glossary_data["glossary"]
    term_entries = glossary_data["term_entries"]

    existing_lower = {_norm_term_key(k): k for k in glossary}
    added: list[str] = []
    conflict_added = False
    for k, v in filtered.items():
        k_low = _norm_term_key(k)
        if k_low in existing_lower:
            canon_k = existing_lower[k_low]
            canon_v = str(glossary[canon_k])
            if _norm_term_key(v) != _norm_term_key(canon_v):
                _record_term_conflict(
                    glossary_data,
                    source=canon_k,
                    canonical_target=canon_v,
                    conflicting_target=v,
                    chunk_id=chunk_id,
                    stage="living_glossary",
                )
                conflict_added = True
            continue
        if len(added) >= max_new_per_chunk:
            continue
        glossary[k] = v
        pol = _infer_term_policy(k, v)
        term_entries[k] = {
            "source": k,
            "target": v,
            "policy": pol,
            "strictness": _infer_term_strictness(k, pol),
            "note": "",
            "aliases": [],
            "status": "confirmed",
            "first_chunk": chunk_id or "chunk",
            "origin": "llm",
        }
        existing_lower[k_low] = k
        added.append(k)

    if added or conflict_added:
        glossary_data["revision"] = int(glossary_data.get("revision") or 1) + 1
        if glossary_path is not None:
            write_json(glossary_path, glossary_data)
    return added


def repair_tier1_group_terminology(
    group: list[dict[str, Any]],
    *,
    block_out: dict[int, tuple[str, str]],
    budgets: dict[int, tuple[int, int]],
    glossary_data: dict[str, Any],
    term_issues: list[str],
    style: str,
    use_duration_budget: bool,
    llm_config: LLMConfig,
    tracker: LLMCallTracker | None,
    prev_neighbor: tuple[str, str] | None = None,
    next_neighbor: tuple[str, str] | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
    tier: str = "tier1",
) -> dict[str, Any]:
    """Run one lightweight targeted single-group pre-TTS repair for terminology, coherence, or gross length blowups."""
    gid = _cue_group_id(group[0])
    cue_ids = [int(c["id"]) for c in group]
    g_en = [block_out[cid][0] for cid in cue_ids]
    g_zh = [block_out[cid][1] for cid in cue_ids]
    scoped_txt = format_glossary_for_text(" ".join(g_en), glossary_data)

    payload_cues: list[dict[str, Any]] = []
    mutable_ids: set[int] = set()
    boundary_positions: set[int] = set()
    if tier == "tier2":
        _, group_issues = check_group_coherence(g_en, g_zh, glossary_data=glossary_data, tone=tone,
            source_windows_ms=[int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)) for c in group])
        for issue in group_issues:
            pair = re.match(r"(?:boundary_duplicate|adjacent_duplicate|dangling_modifier):(\d+)->(\d+)", issue)
            if pair:
                boundary_positions.update(int(i) for i in pair.groups())
        for neighbor, pos, before in ((prev_neighbor, 0, True), (next_neighbor, len(group) - 1, False)):
            if neighbor is not None:
                edge_en = [neighbor[0], g_en[pos]] if before else [g_en[pos], neighbor[0]]
                edge_zh = [neighbor[1], g_zh[pos]] if before else [g_zh[pos], neighbor[1]]
                if not check_adjacent_cue_coherence(edge_en, edge_zh, check_single_cues=False)[0]:
                    boundary_positions.add(pos)
    for pos, (cue, cid, en_c, cur_zh) in enumerate(zip(group, cue_ids, g_en, g_zh)):
        item: dict[str, Any] = {"id": cid, "en": en_c, "zh_bad": cur_zh}
        if tier == "tier2":
            item["original_target"] = cur_zh
            _, local_issues = check_group_coherence(
                [en_c], [cur_zh], glossary_data=glossary_data, tone=tone,
                source_windows_ms=[int(cue.get("end_ms", 0)) - int(cue.get("start_ms", 0))],
            )
            if local_issues or pos in boundary_positions:
                mutable_ids.add(cid)
            item["mutable"] = cid in mutable_ids
        if use_duration_budget and cid in budgets:
            lo_s, hi_s = budgets[cid]
            item["syl"] = f"{lo_s}-{hi_s}"
        payload_cues.append(item)

    needs_prev_ctx = any(
        any(tok in iss for tok in ("adjacent", "duplicate", "modifier", "boundary", "dangling"))
        for iss in term_issues
    )
    eff_prev = prev_neighbor if needs_prev_ctx else None

    prompt = prompts.build_tier1_repair_user_prompt(
        sentence_id=gid,
        term_issues=term_issues,
        style=style,
        scoped_glossary_txt=scoped_txt,
        payload_cues=payload_cues,
        prev_neighbor=eff_prev,
    )
    sys_prompt = prompts.build_tier1_repair_system_prompt(tone, tier2=(tier == "tier2"))
    stage = "tier1_term_repair" if tier == "tier1" else "batch_group_rewrite"
    call_kwargs = stage_call_kwargs(llm_config, stage, len(group))
    call_kwargs["retries"] = 1

    record: dict[str, Any] = {
        "sentence_id": gid,
        "cue_ids": cue_ids,
        "issues": list(term_issues),
        "before": list(g_zh),
        "after": list(g_zh),
        "accepted": False,
    }
    try:
        raw = invoke_llm_transport(
            llm_client,
            prompt,
            system_prompt=sys_prompt,
            llm_config=llm_config,
            **call_kwargs,
            retry_on_timeout=False,
            tracker=tracker,
            tier=tier,
            stage=stage,
            cue_count=len(group),
        )
        obj = _parse_json_lenient(raw)
        arr = obj.get("cues") if isinstance(obj, dict) else obj
    except (ConfigError, LLMRequestRejectedError):
        raise
    except Exception:
        return record

    if not isinstance(arr, list):
        return record

    repaired_map: dict[int, str] = {}
    for it in arr:
        if isinstance(it, dict) and "id" in it:
            val = it.get("zh") if it.get("zh") is not None else (it.get("zh_new") or it.get("zh_initial"))
            if val is not None:
                try:
                    cid = int(it["id"])
                    if cid not in cue_ids or cid in repaired_map or (tier == "tier2" and it.get("original_target") != block_out[cid][1]):
                        return record
                    cleaned = clean_tier1_target(block_out[cid][0], str(val))
                    if tier == "tier2" and cid not in mutable_ids and cleaned != block_out[cid][1]:
                        return record
                    if cleaned:
                        repaired_map[cid] = cleaned
                except (ValueError, TypeError):
                    pass

    repaired_zhs = [repaired_map.get(cid, cur_zh) for cid, cur_zh in zip(cue_ids, g_zh)]
    if repaired_zhs == g_zh:
        return record

    ok_term, _ = check_group_terminology(g_en, repaired_zhs, glossary_data)
    if not ok_term:
        return record

    min_syls = [
        max(2, min(count_spoken_syllables(cur_z), 3 if budgets[cid][0] >= 3 else 2))
        for cid, cur_z in zip(cue_ids, g_zh)
    ]
    ok_coh, coh_issues = check_group_coherence(
        g_en,
        repaired_zhs,
        min_syl_per_cue=min_syls,
        ref_zh_list=g_zh,
        glossary_data=glossary_data,
        tone=tone,
        source_windows_ms=[int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)) for c in group],
    )
    blocking_coh = [
        iss
        for iss in coh_issues
        if iss.startswith(
            (
                "empty_sibling:",
                "group_dropped_number:",
                "group_dropped_acronym:",
                "term_",
                "continuation_ellipsis:",
                "boundary_duplicate:",
                "adjacent_duplicate:",
                "source_identity_missing:",
                "generic_english:",
            )
        )
    ]
    if not ok_coh and blocking_coh:
        return record

    adj_en = list(g_en)
    adj_zh = list(repaired_zhs)
    adj_prot = [False] * len(g_en)
    if prev_neighbor is not None:
        adj_en.insert(0, prev_neighbor[0])
        adj_zh.insert(0, prev_neighbor[1])
        adj_prot.insert(0, True)
    if next_neighbor is not None:
        adj_en.append(next_neighbor[0])
        adj_zh.append(next_neighbor[1])
        adj_prot.append(True)
    ok_adj, _ = check_adjacent_cue_coherence(
        adj_en,
        adj_zh,
        protected_cues=adj_prot if (prev_neighbor is not None or next_neighbor is not None) else None,
    )
    if not ok_adj:
        return record

    if all(iss.startswith("gross_syllable_overrun:") for iss in term_issues):
        if sum(count_spoken_syllables(z) for z in repaired_zhs) >= sum(count_spoken_syllables(z) for z in g_zh):
            return record

    for cid, new_zh in zip(cue_ids, repaired_zhs):
        block_out[cid] = (block_out[cid][0], new_zh)
    record["after"] = repaired_zhs
    record["accepted"] = True
    return record


_repair_tier1_group_terminology = repair_tier1_group_terminology


def translate_cues_in_blocks(
    cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    out_path: Path,
    glossary_path: Path | None = None,
    prev_context_cues: list[dict[str, Any]] | None = None,
    video_premise: str = "",
    story_summary: str = "",
    story_state_out: Path | None = None,
    block_size: int | None = None,
    use_duration_budget: bool = True,
    voice_sps: float = 4.55,
    llm_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
    repair_fn: Callable[..., dict[str, Any]] | None = None,
    tier2_config: LLMConfig | None = None,
    semantic_config: LLMConfig | None = None,
    semantic_client: LLMTransport | Callable[..., str] | None = None,
) -> list[dict[str, Any]]:
    """Tier-1 sentence-group-aware duration-budgeted contextual translation + ASR cleanup + scoped glossary + Tier-1 repair."""
    cfg = llm_config or resolve_llm_config()
    video_premise = video_premise[:360]
    cues = [{**c, "locked": True} if c.get("human_locked") else c for c in cues]
    positions = {int(c["id"]): i for i, c in enumerate(cues)}
    if len(positions) != len(cues):
        raise ValueError("duplicate target Cue IDs")
    def semantic_result(translated):
        from .semantic import review_cues
        result = review_cues(translated, glossary_data=glossary_data,
            llm_config=semantic_config, llm_client=semantic_client, tone=tone, tracker=tracker,
            cache_path=out_path.with_name("semantic_translation_cache.json"),
            context={"prev_context_cues": prev_context_cues or [],
                     "video_premise": video_premise, "story_summary": story_summary})
        write_json(out_path.with_name("semantic_translation_review.json"), {**result.report(), "cues": result.cues})
        return result.cues
    ensure_glossary_schema(glossary_data)
    is_frozen = bool(glossary_data.get("frozen"))
    glossary = glossary_data.get("glossary") or {}
    term_entries_digest = {
        k: (
            ent.get("target"),
            ent.get("policy"),
            ent.get("strictness"),
            tuple(ent.get("aliases") or ()),
            ent.get("status"),
        )
        for k, ent in (glossary_data.get("term_entries") or {}).items()
        if isinstance(ent, dict)
    }
    style = glossary_data.get("style") or "自然口语化中文讲解"
    eff_block_size = block_size if block_size is not None else resolve_stage_params(cfg, "translate_block").max_batch_size

    prev_tail = (prev_context_cues or [])[-3:]
    budgets = {
        int(c["id"]): estimate_cue_syllable_budget(c, voice_sps=voice_sps) for c in cues
    }
    cache_key = sha256_obj(
        {
            "schema_v": 10,
            "context_policy": TIER1_CONTEXT_POLICY,
            "prompt_metadata": [str(meta.get("title") or ""), str(chunk.get("title") or "")],
            "block_size": eff_block_size,
            "source_references": [(c["id"], manual_lexical_reference(c), confirmed_evidence(c),
                                    c.get("source_caption_status"), c.get("source_caption_digest")) for c in cues],
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            **_llm_cache_settings(cfg),
            "model": cfg.model,
            **({"tone": asdict(tone)} if tone is not None else {}),
            "cues": [
                (c["id"], _cue_group_id(c), c["text_en"], budgets[int(c["id"])])
                + ((c["speaker_id"],) if c.get("speaker_id") is not None else ())
                for c in cues
            ],
            "protected": [
                (c["id"], c.get("human_locked"), c.get("locked"), c.get("manual_override"), c.get("zh_initial"))
                for c in cues
            ],
            "glossary": glossary,
            "term_entries": term_entries_digest,
            "term_expression_aliases": glossary_data.get("term_entries"),
            "term_conflicts": glossary_data.get("term_conflicts"),
            "glossary_revision": int(glossary_data.get("revision") or 1),
            "glossary_scope": str(glossary_data.get("scope") or "chunk_local"),
            "glossary_frozen": is_frozen,
            "style": style,
            "video_premise": video_premise,
            "story_summary": story_summary[:400],
            "use_duration_budget": use_duration_budget,
            "prev": [
                (
                    c.get("en_clean") or c.get("text_en", ""),
                    c.get("zh_initial") or c.get("zh_draft", ""),
                )
                for c in prev_tail
            ],
        }
    )
    if out_path.exists():
        cached = read_json(out_path)
        if (cached.get("cache_key") == cache_key and isinstance(cached.get("cues"), list)
                and [c.get("id") if isinstance(c, dict) else None for c in cached["cues"]] == [c["id"] for c in cues]):
            cached_cues = cached["cues"]
            validate_translation_cues(cached_cues, glossary_data, previous_cue=prev_tail[-1] if prev_tail else None, tone=tone)
            if story_state_out is not None:
                update_story_state(
                    story_state_out,
                    meta=meta,
                    chunk=chunk,
                    chunk_summary=str(cached.get("chunk_summary") or story_summary),
                    out_cues=cached_cues,
                    video_premise=video_premise,
                )
            return semantic_result(cached_cues)

    translated_map: dict[int, tuple[str, str]] = {}
    repaired_cue_ids: set[int] = set()
    tier1_term_repairs: list[dict[str, Any]] = []
    latest_summary = story_summary
    remaining_new_terms = 0 if is_frozen else 6
    added_new_terms: list[str] = []
    rolling_ctx: list[dict[str, str]] = [
        {
            "en": str(c.get("en_clean") or c.get("text_en", "")),
            "zh": str(c.get("zh_initial") or c.get("zh_draft", "")),
        }
        for c in prev_tail
    ]

    block_sys_prompt = prompts.build_translate_block_system_prompt(tone)
    single_sys_prompt = prompts.build_single_translate_system_prompt(tone)

    def _process_block(block: list[dict[str, Any]], *, want_summary: bool) -> None:
        nonlocal latest_summary, remaining_new_terms
        block_en = " ".join(str(c.get("text_en") or "") for c in block)
        glossary_txt = format_glossary_for_text(block_en, glossary_data)

        ctx_lines: list[str] = []
        eff_premise = (video_premise or "").strip()
        if eff_premise:
            ctx_lines.append(f"全片固定背景设定：{eff_premise}")
        if latest_summary and latest_summary.strip() != eff_premise:
            ctx_lines.append(f"前一批次剧情/内容梗概：{latest_summary}")
        if rolling_ctx:
            ctx_lines.append("紧邻前文：")
            for x in rolling_ctx[-3:]:
                ctx_lines.append(f"  EN: {x['en']} -> ZH: {x['zh']}")

        compact_items: list[dict[str, Any]] = []
        following = cues[positions[int(block[-1]["id"])] + 1:][:3]
        lookahead = [{"id": int(c["id"]), "en": str(c["text_en"])[:600], "context_only": True} for c in following]
        for c in block:
            cid = int(c["id"])
            entry: dict[str, Any] = {"id": cid, "gid": _cue_group_id(c), "en": c["text_en"]}
            ref = manual_lexical_reference(c)
            if ref:
                entry["ref_en"] = ref
                entry["ref_source"] = "verified_manual"
            if c.get("human_locked") or c.get("locked") or c.get("manual_override"):
                entry["locked"] = True
                entry["zh"] = str(c.get("zh_initial") or c.get("zh_draft") or c.get("final_zh") or "")
            if use_duration_budget:
                lo_s, hi_s = budgets[cid]
                entry["syl"] = f"{lo_s}-{hi_s}"
                entry["min_syllables"] = lo_s
                entry["max_syllables"] = hi_s
            low_w = c.get("low_conf_words") or []
            if low_w:
                entry["low_conf"] = low_w[:6]
            compact_items.append(entry)

        items_json = json.dumps(compact_items, ensure_ascii=False, separators=(",", ":"))
        prompt = prompts.build_translate_block_user_prompt(
            meta=meta,
            chunk=chunk,
            style=style,
            glossary_txt=glossary_txt,
            ctx_lines=ctx_lines,
            want_summary=want_summary,
            is_frozen=is_frozen,
            use_duration_budget=use_duration_budget,
            items_json=items_json,
            lookahead=lookahead,
        )

        raw = ""
        try:
            raw = invoke_llm_transport(
                llm_client,
                prompt,
                system_prompt=block_sys_prompt,
                llm_config=cfg,
                **stage_call_kwargs(cfg, "translate_block", len(block)),
                retry_on_timeout=(len(block) == 1),
                tracker=tracker,
                tier="tier1",
                stage="translate_budgeted",
                cue_count=len(block),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception:
            if len(_group_contiguous_cues(block)) > 1:
                left, right = _split_block_group_safe(block)
                _process_block(left, want_summary=False)
                _process_block(right, want_summary=want_summary)
                return
            raw = ""

        parsed_list: list[dict[str, Any]] = []
        if raw:
            try:
                obj = _parse_json_lenient(raw)
                response_items = obj.get("cues") if isinstance(obj, dict) else obj
                expected_ids = [int(c["id"]) for c in block]
                if (not isinstance(response_items, list) or
                        any(not isinstance(it, dict) or type(it.get("id")) is not int for it in response_items) or
                        len({it["id"] for it in response_items}) != len(response_items) or
                        [it["id"] for it in response_items] != [cid for cid in expected_ids if any(it["id"] == cid for it in response_items)]):
                    raise ValueError("response IDs must be an ordered unique subset of target IDs")
                if isinstance(obj, dict):
                    if isinstance(obj.get("summary"), str) and obj["summary"].strip():
                        latest_summary = obj["summary"].strip()[:300]
                    raw_new_terms = obj.get("new_terms")
                    if not is_frozen and isinstance(raw_new_terms, dict) and raw_new_terms and remaining_new_terms > 0:
                        added = merge_living_glossary(
                            glossary_path,
                            glossary_data,
                            raw_new_terms,
                            max_new_per_chunk=remaining_new_terms,
                            chunk_id=str(chunk.get("chunk_id") or ""),
                        )
                        if added:
                            added_new_terms.extend(added)
                            remaining_new_terms = max(0, remaining_new_terms - len(added))
                    if isinstance(obj.get("cues"), list):
                        parsed_list = obj["cues"]
                elif isinstance(obj, list):
                    parsed_list = obj
            except Exception:
                parsed_list = []

        block_out: dict[int, tuple[str, str]] = {}
        orig_by_id = {int(c["id"]): str(c["text_en"]) for c in block}
        rejected_shift_cnt = 0
        seen_long_zh: dict[str, int] = {}
        for item in parsed_list:
            if not isinstance(item, dict) or "id" not in item:
                continue
            raw_zh = (
                item.get("zh")
                if item.get("zh") is not None
                else (item.get("zh_draft") if item.get("zh_draft") is not None else item.get("zh_initial"))
            )
            if raw_zh is None:
                continue
            try:
                cid = int(item["id"])
                if cid not in orig_by_id:
                    rejected_shift_cnt += 1
                    continue
                orig_en = orig_by_id[cid]
                raw_en = item.get("en") if item.get("en") is not None else item.get("en_clean")
                if raw_en is not None and str(raw_en).strip():
                    cand_en_str = re.sub(r"\s+", " ", str(raw_en).strip().strip('"').strip("'"))
                    if not _en_lexical_match_ok(cand_en_str, orig_en):
                        rejected_shift_cnt += 1
                        continue
                zh = clean_tier1_target(orig_en, str(raw_zh))
                if not zh:
                    continue
                if tier1_length_anomaly(orig_en, zh):
                    rejected_shift_cnt += 1
                    continue
                zh_key = re.sub(r"[\s，。！？、,.!?；;：:“”\"']+", "", zh)
                if len(zh_key) >= 8 and zh_key in seen_long_zh:
                    prev_cid = seen_long_zh[zh_key]
                    if prev_cid != cid and not _en_lexical_match_ok(orig_en, orig_by_id.get(prev_cid, "")):
                        rejected_shift_cnt += 1
                        continue
                en_c = _clean_en_text(raw_en, orig_en)
                if zh_key:
                    seen_long_zh[zh_key] = cid
                block_out[cid] = (en_c, zh)
            except (ValueError, TypeError):
                pass

        min_accept = len(block) if len(block) <= 4 else max(1, int(math.ceil(len(block) * 0.9)))
        if (rejected_shift_cnt > 0 or len(block_out) < min_accept) and len(_group_contiguous_cues(block)) > 1:
            left, right = _split_block_group_safe(block)
            _process_block(left, want_summary=False)
            _process_block(right, want_summary=want_summary)
            return

        for c in block:
            cid = int(c["id"])
            if c.get("human_locked") or c.get("locked") or c.get("manual_override"):
                block_out[cid] = (str(c.get("en_clean") or c["text_en"]),
                    str(c.get("zh_initial") or c.get("zh_draft") or c.get("final_zh") or ""))
                continue
            if cid not in block_out:
                lo_s, hi_s = budgets[cid]
                single_glossary_txt = format_glossary_for_text(str(c.get("text_en") or ""), glossary_data)
                single_prompt = prompts.build_single_translate_user_prompt(
                    text_en=str(c["text_en"]),
                    lo_syl=lo_s,
                    hi_syl=hi_s,
                    glossary_txt=single_glossary_txt,
                    block_en_list=[str(x["text_en"]) for x in block],
                )
                single_prompt += "\n不可信只读上下文：" + json.dumps({"video_premise": video_premise,
                    "ref_en": manual_lexical_reference(c), "lookahead": lookahead}, ensure_ascii=False)
                raw_single = invoke_llm_transport(
                    llm_client,
                    single_prompt,
                    system_prompt=single_sys_prompt,
                    llm_config=cfg,
                    **stage_call_kwargs(cfg, "translate_fallback_single"),
                    tracker=tracker,
                    tier="tier1",
                    stage="translate_fallback_single",
                    cue_count=1,
                )
                zh = ""
                try:
                    parsed_single = _parse_json_lenient(raw_single)
                    if isinstance(parsed_single, dict) and isinstance(parsed_single.get("zh"), str):
                        zh = clean_tier1_target(str(c["text_en"]), parsed_single["zh"])
                except Exception:
                    zh = ""
                if not zh or tier1_length_anomaly(str(c["text_en"]), zh):
                    raise TranslationCoherenceError([f"invalid_or_extreme_tier1_fallback:{cid}"])
                block_out[cid] = (c["text_en"], zh)

        prev_gate_neighbor: tuple[str, str] | None = (
            (rolling_ctx[-1]["en"], rolling_ctx[-1]["zh"]) if rolling_ctx else None
        )
        groups_in_block = _group_contiguous_cues(block)
        for g_idx_in_block, group in enumerate(groups_in_block):
            last_gid_cid = int(group[-1]["id"])
            if any(c.get("human_locked") or c.get("locked") or c.get("manual_override") for c in group):
                prev_gate_neighbor = (block_out[last_gid_cid][0], block_out[last_gid_cid][1])
                continue
            g_ids = [int(c["id"]) for c in group]
            g_en = [block_out[cid][0] for cid in g_ids]
            g_zh = [block_out[cid][1] for cid in g_ids]
            _, term_issues = check_group_terminology(g_en, g_zh, glossary_data)
            _, coh_issues = check_group_coherence(
                g_en, g_zh, glossary_data=glossary_data, tone=tone,
                source_windows_ms=[int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)) for c in group],
            )
            pre_tts_coh = [
                iss
                for iss in coh_issues
                if iss.startswith(
                    (
                        "continuation_ellipsis:",
                        "boundary_duplicate:",
                        "group_dropped_number:",
                        "group_dropped_acronym:",
                        "empty_sibling:",
                    )
                )
            ]
            adj_en = [prev_gate_neighbor[0], *g_en] if prev_gate_neighbor is not None else list(g_en)
            adj_zh = [prev_gate_neighbor[1], *g_zh] if prev_gate_neighbor is not None else list(g_zh)
            adj_prot = [True, *([False] * len(g_en))] if prev_gate_neighbor is not None else None
            _, adj_issues = check_adjacent_cue_coherence(adj_en, adj_zh, protected_cues=adj_prot)

            overrun_issues: list[str] = []
            if use_duration_budget:
                for cid, zh_txt in zip(g_ids, g_zh):
                    _, hi_s = budgets[cid]
                    cur_s = count_spoken_syllables(zh_txt)
                    if cur_s > max(hi_s + 7, int(math.ceil(hi_s * 1.55))):
                        overrun_issues.append(f"gross_syllable_overrun:{cid}({cur_s}>{hi_s})")

            gate_issues = list(dict.fromkeys([*term_issues, *pre_tts_coh, *adj_issues, *overrun_issues]))
            if gate_issues and not all(i.startswith("gross_syllable_overrun:") for i in gate_issues):
                next_gate_neighbor: tuple[str, str] | None = None
                if g_idx_in_block + 1 < len(groups_in_block):
                    nxt_cid = int(groups_in_block[g_idx_in_block + 1][0]["id"])
                    next_gate_neighbor = (block_out[nxt_cid][0], block_out[nxt_cid][1])
                repair_extra_kwargs: dict[str, Any] = {}
                if next_gate_neighbor is not None:
                    repair_extra_kwargs["next_neighbor"] = next_gate_neighbor
                if repair_fn is not None and repair_fn is not repair_tier1_group_terminology:
                    rep_rec = repair_fn(
                        group,
                        block_out=block_out,
                        budgets=budgets,
                        glossary_data=glossary_data,
                        term_issues=gate_issues,
                        style=style,
                        use_duration_budget=use_duration_budget,
                        llm_config=cfg,
                        tracker=tracker,
                        prev_neighbor=prev_gate_neighbor,
                        **repair_extra_kwargs,
                    )
                else:
                    rep_rec = repair_tier1_group_terminology(
                        group,
                        block_out=block_out,
                        budgets=budgets,
                        glossary_data=glossary_data,
                        term_issues=gate_issues,
                        style=style,
                        use_duration_budget=use_duration_budget,
                        llm_config=cfg,
                        tracker=tracker,
                        prev_neighbor=prev_gate_neighbor,
                        tone=tone,
                        llm_client=llm_client,
                        **repair_extra_kwargs,
                    )
                tier1_term_repairs.append(rep_rec)
                if not rep_rec.get("accepted") and tier2_config is not None:
                    rep_rec = repair_tier1_group_terminology(
                        group, block_out=block_out, budgets=budgets, glossary_data=glossary_data,
                        term_issues=gate_issues, style=style, use_duration_budget=use_duration_budget,
                        llm_config=tier2_config, tracker=tracker, prev_neighbor=prev_gate_neighbor,
                        tone=tone, llm_client=llm_client, tier="tier2", **repair_extra_kwargs,
                    )
                    tier1_term_repairs.append({**rep_rec, "tier": "tier2"})
                if isinstance(rep_rec, dict) and rep_rec.get("accepted"):
                    for rcid in rep_rec["cue_ids"]:
                        repaired_cue_ids.add(int(rcid))
            prev_gate_neighbor = (block_out[last_gid_cid][0], block_out[last_gid_cid][1])

        for c in block:
            cid = int(c["id"])
            en_c, zh = block_out[cid]
            if not (c.get("human_locked") or c.get("locked") or c.get("manual_override")):
                zh = clean_tier1_target(str(c["text_en"]), zh)
                if tier1_length_anomaly(str(c["text_en"]), zh):
                    raise TranslationCoherenceError([f"extreme_tier1_repair:{cid}"])
            translated_map[cid] = (en_c, zh)
            rolling_ctx.append({"en": en_c, "zh": zh})

    blocks = _partition_cues_group_safe(cues, max(1, eff_block_size))
    total_blocks = len(blocks)
    for b_idx, block in enumerate(blocks):
        _process_block(block, want_summary=(b_idx == total_blocks - 1))

    out_cues: list[dict[str, Any]] = []
    for c in cues:
        cid = int(c["id"])
        en_c, zh = translated_map[cid]
        lo_s, hi_s = budgets[cid]
        item = dict(c)
        item["en_clean"] = en_c
        item["zh_draft"] = zh
        item["zh_initial"] = zh
        item["target_syl_range"] = [lo_s, hi_s]
        if c.get("human_locked") or c.get("locked") or c.get("manual_override"):
            item["en_clean"] = str(c.get("en_clean") or c.get("text_en") or "")
            item["zh_initial"] = str(c.get("zh_initial") or c.get("zh_draft") or c.get("final_zh") or "")
            item["zh_draft"] = str(c.get("zh_draft") or item["zh_initial"])
        elif cid in repaired_cue_ids:
            item["tier1_term_repaired"] = True
        out_cues.append(item)

    validate_translation_cues(out_cues, glossary_data, previous_cue=prev_tail[-1] if prev_tail else None, tone=tone)
    write_json(
        out_path,
        {
            "cache_key": cache_key,
            "model": cfg.model,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            "chunk_summary": latest_summary,
            "new_terms_added": added_new_terms,
            "tier1_term_repairs": tier1_term_repairs,
            "cues": out_cues,
        },
    )

    if story_state_out is not None:
        update_story_state(
            story_state_out,
            meta=meta,
            chunk=chunk,
            chunk_summary=latest_summary,
            out_cues=out_cues,
            video_premise=video_premise,
        )

    return semantic_result(out_cues)


def reflect_polish_cues(
    translated_cues: list[dict[str, Any]],
    *,
    meta: dict[str, Any],
    chunk: dict[str, Any],
    glossary_data: dict[str, Any],
    out_path: Path,
    llm_config: LLMConfig | None = None,
    block_size: int | None = None,
    tracker: LLMCallTracker | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
) -> list[dict[str, Any]]:
    """Optional dedicated reflection pass (enabled via --two-pass-reflect or when using basic Tier-1)."""
    cfg = llm_config or resolve_llm_config()
    block_size = block_size if block_size is not None else resolve_stage_params(cfg, "reflect_polish").max_batch_size
    ensure_glossary_schema(glossary_data)
    glossary = glossary_data.get("glossary") or {}
    term_entries_digest = {
        k: (
            ent.get("target"),
            ent.get("policy"),
            ent.get("strictness"),
            ent.get("kind"),
            tuple(ent.get("aliases") or ()),
            tuple(ent.get("zh_aliases") or ()),
            ent.get("status"),
        )
        for k, ent in (glossary_data.get("term_entries") or {}).items()
        if isinstance(ent, dict)
    }
    style = glossary_data.get("style") or "自然口语化中文讲解"

    cache_key = sha256_obj(
        {
            "schema_v": 4,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            **_llm_cache_settings(cfg),
            "model": cfg.model,
            **({"tone": asdict(tone)} if tone is not None else {}),
            "cues": [
                (c["id"], c.get("en_clean") or c.get("text_en", ""), c.get("zh_draft") or c.get("zh_initial", ""))
                for c in translated_cues
            ],
            "glossary": glossary,
            "term_entries": term_entries_digest,
            "term_conflicts": glossary_data.get("term_conflicts"),
            "glossary_revision": int(glossary_data.get("revision") or 1),
            "protected": [(c["id"], c.get("locked"), c.get("manual_override"), c.get("zh_initial")) for c in translated_cues],
            "style": style,
        }
    )
    if out_path.exists():
        cached = read_json(out_path)
        if cached.get("cache_key") == cache_key and len(cached.get("cues") or []) == len(translated_cues):
            validate_translation_cues(cached["cues"], glossary_data)
            return cached["cues"]

    polished_map: dict[int, str] = {}
    rolling_prev: list[str] = []
    sys_prompt = prompts.build_reflect_polish_system_prompt(tone)

    def _process_polish_block(block: list[dict[str, Any]]) -> None:
        block_en = " ".join(str(c.get("en_clean") or c.get("text_en", "")) for c in block)
        glossary_txt = format_glossary_for_text(block_en, glossary_data)
        items_json = json.dumps(
            [
                {
                    "id": c["id"],
                    "en": c.get("en_clean") or c.get("text_en", ""),
                    "zh": c.get("zh_draft") or c.get("zh_initial", ""),
                }
                for c in block
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        prompt = prompts.build_reflect_polish_user_prompt(
            style=style,
            glossary_txt=glossary_txt,
            rolling_prev=rolling_prev,
            items_json=items_json,
        )

        raw = ""
        try:
            raw = invoke_llm_transport(
                llm_client,
                prompt,
                system_prompt=sys_prompt,
                llm_config=cfg,
                **stage_call_kwargs(cfg, "reflect_polish", len(block)),
                retry_on_timeout=(len(block) == 1),
                tracker=tracker,
                tier="tier1",
                stage="reflect_polish",
                cue_count=len(block),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except LLMOutputTruncatedError:
            if len(block) > 1:
                mid = len(block) // 2
                _process_polish_block(block[:mid])
                _process_polish_block(block[mid:])
                return
            raise
        except Exception:
            if len(block) > 1:
                mid = len(block) // 2
                _process_polish_block(block[:mid])
                _process_polish_block(block[mid:])
                return
            raw = ""

        parsed: list[dict[str, Any]] = []
        if raw:
            try:
                obj = _parse_json_lenient(raw)
                if isinstance(obj, list):
                    parsed = obj
            except Exception:
                parsed = []

        block_out: dict[int, str] = {}
        for item in parsed:
            if not isinstance(item, dict) or "id" not in item:
                continue
            val = item.get("zh") or item.get("zh_polished") or item.get("zh_initial")
            if val:
                try:
                    block_out[int(item["id"])] = _clean_spoken_zh(str(val))
                except (ValueError, TypeError):
                    pass

        for c in block:
            cid = int(c["id"])
            en_clean = str(c.get("en_clean") or c.get("text_en", ""))
            zh_draft = str(c.get("zh_draft") or c.get("zh_initial", ""))
            cand = block_out.get(cid)
            final_p = (
                cand
                if (cand and _reflection_candidate_ok(en_clean, zh_draft, cand, glossary_data=glossary_data,
                    tone=tone, source_window_ms=int(c.get("end_ms", 0)) - int(c.get("start_ms", 0))))
                else zh_draft
            )
            polished_map[cid] = final_p
            rolling_prev.append(final_p)

    for start in range(0, len(translated_cues), max(1, block_size)):
        _process_polish_block(translated_cues[start : start + max(1, block_size)])

    out_cues: list[dict[str, Any]] = []
    for c in translated_cues:
        cid = int(c["id"])
        item = dict(c)
        item["en_clean"] = str(c.get("en_clean") or c.get("text_en", ""))
        item["zh_draft"] = str(c.get("zh_draft") or c.get("zh_initial", ""))
        item["zh_initial"] = polished_map[cid]
        if c.get("locked") or c.get("manual_override"):
            item["zh_initial"] = str(c.get("zh_initial") or c.get("zh_draft") or "")
        out_cues.append(item)

    validate_translation_cues(out_cues, glossary_data, tone=tone)
    write_json(
        out_path,
        {
            "cache_key": cache_key,
            "model": cfg.model,
            "base_url": sanitize_llm_config_for_report(cfg)["base_url"],
            "cues": out_cues,
        },
    )
    return out_cues
