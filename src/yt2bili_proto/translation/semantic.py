"""Evidence-bound sentence-group review. Model judgments remain model judgments."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from ..config import LLMConfig, sanitize_llm_config_for_report, stage_call_kwargs, resolve_stage_params
from ..glossary.matcher import project_glossary_for_text
from ..llm.client import LLMTransport, invoke_llm_transport
from ..llm.tracker import LLMCallTracker
from ..profiles import ToneCardConfig
from ..utils import read_json, sha256_obj, write_json
from . import prompts
from .tier1 import _group_contiguous_cues
from .coherence import check_group_coherence, validate_translation_cues

SEMANTIC_REVIEW_POLICY = "evidence-bound-groups-v1"
ReviewStatus = Literal["pass", "corrected", "source_uncertain", "request_failure", "skipped"]


@dataclass(frozen=True)
class GroupReviewOutcome:
    group_id: str
    cue_ids: tuple[int, ...]
    status: ReviewStatus
    draft_hash: str
    reason: str
    corrections: tuple[dict[str, Any], ...] = ()
    judgment_basis: str = "model_review_with_validated_response_binding"
    reviewer: str | None = None

    @property
    def accepted(self) -> bool:
        return self.status in ("pass", "corrected")


@dataclass
class SemanticReviewResult:
    cues: list[dict[str, Any]]
    outcomes: list[GroupReviewOutcome]
    cache_key: str

    @property
    def accepted(self) -> bool:
        return bool(self.outcomes) and all(o.accepted for o in self.outcomes)

    def report(self) -> dict[str, Any]:
        return {"policy": SEMANTIC_REVIEW_POLICY, "cache_key": self.cache_key,
                "judgment_basis": sorted({o.judgment_basis for o in self.outcomes}),
                "limitation": "Source binding is validated; semantic judgment and source truth are not proven by code.",
                "groups": [asdict(o) for o in self.outcomes]}


def _target(cue: dict[str, Any], field: str) -> str:
    return str(cue.get(field) or cue.get("zh_initial") or cue.get("zh_draft") or "")


def _payload(groups, index, glossary_data, target_field, context):
    group = groups[index]
    raw_en = " ".join(str(c.get("text_en") or "") for c in group)
    clean_en = " ".join(str(c.get("en_clean") or c.get("text_en") or "") for c in group)
    entries = [{"cue_id": int(c["id"]), "raw_en": str(c.get("text_en") or ""),
                "en_clean": str(c.get("en_clean") or c.get("text_en") or ""),
                "target": _target(c, target_field),
                "locked": bool(c.get("human_locked") or c.get("locked") or c.get("manual_override")),
                "source_uncertain": bool(c.get("source_uncertain")),
                "low_conf_words": deepcopy(c.get("low_conf_words") or []),
                "exact_identifiers": deepcopy(c.get("exact_identifiers") or []),
                "confirmed_source_evidence": [deepcopy(e) for e in c.get("confirmed_source_evidence", [])
                    if isinstance(e, dict) and e.get("confirmed") is True
                    and isinstance(e.get("text"), str) and e["text"].strip()
                    and isinstance(e.get("source"), str) and e["source"].strip()]}
               for c in group]
    neighbors = []
    for neighbor in (index - 1, index + 1):
        if 0 <= neighbor < len(groups):
            neighbors.append({"raw_en": " ".join(str(c.get("text_en") or "") for c in groups[neighbor]),
                "en_clean": " ".join(str(c.get("en_clean") or c.get("text_en") or "") for c in groups[neighbor]),
                "target": " ".join(_target(c, target_field) for c in groups[neighbor])})
    return {"group_id": ":".join(str(c["id"]) for c in group), "raw_en": raw_en,
            "en_clean": clean_en, "cues": entries, "context": neighbors,
            "prior_context": deepcopy(context or {}),
            "glossary": project_glossary_for_text(raw_en + " " + clean_en, glossary_data),
            "draft_hash": sha256_obj(entries)}


def _validate_response(raw: str, batch: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    obj = json.loads(raw)
    if not isinstance(obj, dict) or set(obj) != {"groups"} or not isinstance(obj["groups"], list):
        raise ValueError("Invalid semantic review envelope")
    expected = {g["group_id"]: g for g in batch}
    results = {}
    for item in obj["groups"]:
        if not isinstance(item, dict) or set(item) != {"group_id", "draft_hash", "status", "reason", "corrections"}:
            raise ValueError("Invalid semantic review fields")
        gid = item["group_id"]
        if not isinstance(gid, str) or gid not in expected or gid in results:
            raise ValueError("Unknown or duplicate semantic group")
        group = expected[gid]
        if item["draft_hash"] != group["draft_hash"]:
            raise ValueError("Stale semantic draft")
        if item["status"] not in ("pass", "corrected", "source_uncertain"):
            raise ValueError("Invalid semantic status")
        if not isinstance(item["reason"], str) or not item["reason"].strip():
            raise ValueError("Missing semantic reason")
        corrections = item["corrections"]
        if not isinstance(corrections, list) or bool(corrections) != (item["status"] == "corrected"):
            raise ValueError("Invalid semantic corrections")
        by_id = {c["cue_id"]: c for c in group["cues"]}
        changed = set()
        for correction in corrections:
            if not isinstance(correction, dict) or set(correction) != {"cue_id", "source_quote", "original_target", "target", "error_category", "reason"}:
                raise ValueError("Invalid correction fields")
            cid = correction["cue_id"]
            if type(cid) is not int or cid not in by_id or cid in changed:
                raise ValueError("Unknown or duplicate correction cue")
            cue = by_id[cid]
            if cue["locked"] or correction["original_target"] != cue["target"]:
                raise ValueError("Locked or stale correction")
            for key in ("target", "source_quote", "reason"):
                if not isinstance(correction[key], str) or not correction[key].strip():
                    raise ValueError("Empty correction evidence")
            if correction["target"] == cue["target"] or correction["error_category"] not in (
                "negation", "condition", "order", "subject_object", "identity", "omission", "addition", "duplication", "meaning"):
                raise ValueError("Invalid correction category or unchanged target")
            sources = [group["raw_en"], group["en_clean"]]
            sources.extend(e["text"] for c in group["cues"] for e in c["confirmed_source_evidence"])
            if not any(correction["source_quote"] in source for source in sources):
                raise ValueError("Unbound source quote")
            changed.add(cid)
        # Explicit source uncertainty cannot be promoted to semantic success without confirmed evidence.
        if any(c["source_uncertain"] and not c["confirmed_source_evidence"] for c in group["cues"]):
            if item["status"] != "source_uncertain":
                raise ValueError("Unresolved source uncertainty")
        results[gid] = item
    if set(results) != set(expected):
        raise ValueError("Missing semantic group")
    return results


def review_cues(
    cues: list[dict[str, Any]], *, glossary_data: dict[str, Any], llm_config: LLMConfig | None,
    target_field: str = "zh_initial", llm_client: LLMTransport | Callable[..., str] | None = None,
    tracker: LLMCallTracker | None = None, tone: ToneCardConfig | None = None,
    cache_path: Path | None = None, review_group_ids: set[str] | None = None,
    context: dict[str, Any] | None = None,
) -> SemanticReviewResult:
    """Review complete groups with at most one correction round and one verification per group.

    Unverified corrections never alter returned text. Cache entries contain responses,
    which are rebound and validated on replay rather than trusting stored success flags.
    """
    output = deepcopy(cues)
    if any(type(c["id"]) is not int for c in output):
        raise ValueError("Semantic review requires integer cue IDs")
    if len({c["id"] for c in output}) != len(output):
        raise ValueError("Duplicate input cue ID")
    groups = _group_contiguous_cues(output)
    payloads = [_payload(groups, i, glossary_data, target_field, context) for i in range(len(groups))]
    from ..quality.repair import group_binding
    agent_record = (context or {}).get("agent_review") or {}
    agent_decisions = {}
    for group in groups:
        gid = ":".join(str(c["id"]) for c in group)
        accepted = agent_record.get("accepted_groups", {}).get(gid)
        if (accepted and accepted.get("target_binding") == group_binding(group, target_field)
            and accepted.get("context_binding") == group_binding(output, target_field)):
            agent_decisions[gid] = {"status": "pass", "reason": accepted["reason"], "corrections": [],
                "group_id": gid, "draft_hash": next(p["draft_hash"] for p in payloads if p["group_id"] == gid)}
    key = sha256_obj({"policy": SEMANTIC_REVIEW_POLICY, "groups": payloads,
        "glossary": glossary_data, "tone": asdict(tone) if tone else None,
        "config": sanitize_llm_config_for_report(llm_config) if llm_config else None,
        "endpoint": llm_config.base_url if llm_config else None,
        "extra_body": llm_config.extra_body if llm_config else None,
        "system_prompt": prompts.build_semantic_review_system_prompt(tone)})
    cached = {}
    if cache_path and cache_path.exists() and llm_config is not None:
        try:
            record = read_json(cache_path)
            if record.get("cache_key") == key and record.get("policy") == SEMANTIC_REVIEW_POLICY:
                cached = record.get("responses", {})
        except (OSError, ValueError, AttributeError):
            pass
    outcomes = []
    responses = {}
    selected = [p for p in payloads if (review_group_ids is None or p["group_id"] in review_group_ids)
        and p["group_id"] not in agent_decisions]
    cap = max(1, int(resolve_stage_params(llm_config, "semantic_review").max_batch_size or 6)) if llm_config else 6
    decisions = dict(agent_decisions)
    for offset in range(0, len(selected), cap):
        batch = selected[offset:offset + cap]
        if llm_config is None:
            continue
        try:
            if all(p["group_id"] in cached for p in batch):
                for p in batch:
                    raw = cached[p["group_id"]][0]
                    decisions.update(_validate_response(raw, [p]))
            else:
                raw = invoke_llm_transport(llm_client, json.dumps({"groups": batch}, ensure_ascii=False),
                    system_prompt=prompts.build_semantic_review_system_prompt(tone), llm_config=llm_config,
                    **stage_call_kwargs(llm_config, "semantic_review", sum(len(p["cues"]) for p in batch)),
                    tier="tier2", stage="semantic_review", cue_count=sum(len(p["cues"]) for p in batch), tracker=tracker)
                decisions.update(_validate_response(raw, batch))
        except Exception as exc:
            for p in batch:
                decisions[p["group_id"]] = {"status": "request_failure", "reason": type(exc).__name__, "corrections": []}
    for i, payload in enumerate(payloads):
        gid = payload["group_id"]
        decision = decisions.get(gid, {"status": "skipped", "reason": "tier2_not_configured" if llm_config is None else "group_not_selected", "corrections": []})
        status, reason = decision["status"], decision["reason"]
        corrections = decision["corrections"]
        if status in ("pass", "corrected", "source_uncertain"):
            responses[gid] = [json.dumps({"groups": [decision]}, ensure_ascii=False)]
        if status == "corrected":
            proposed = deepcopy(groups[i])
            by_id = {c["id"]: c for c in proposed}
            for correction in corrections:
                by_id[correction["cue_id"]][target_field] = correction["target"]
            proposed_groups = list(groups)
            proposed_groups[i] = proposed
            check = _payload(proposed_groups, i, glossary_data, target_field, context)
            try:
                if gid in cached and len(cached[gid]) == 2:
                    raw = cached[gid][1]
                else:
                    if llm_config is None:
                        raise ValueError("Correction verification requires a configured reviewer")
                    raw = invoke_llm_transport(llm_client, json.dumps({"groups": [check]}, ensure_ascii=False),
                        system_prompt=prompts.build_semantic_review_system_prompt(tone), llm_config=llm_config,
                        **stage_call_kwargs(llm_config, "semantic_review", len(proposed)),
                        tier="tier2", stage="semantic_review", cue_count=len(proposed), tracker=tracker)
                verified = _validate_response(raw, [check])[gid]
                if verified["status"] != "pass":
                    status, reason = "source_uncertain", "correction_not_verified: " + verified["reason"]
                else:
                    raw_sources = [str(c.get("text_en") or c.get("en_clean") or "") for c in proposed]
                    targets = [_target(c, target_field) for c in proposed]
                    ok, issues = check_group_coherence(raw_sources, targets, glossary_data=glossary_data, tone=tone,
                        source_windows_ms=[int(c.get("end_ms", 0)) - int(c.get("start_ms", 0)) for c in proposed])
                    if not ok:
                        raise ValueError("Deterministic group gate: " + ",".join(issues))
                    all_candidates = [dict(c, zh_initial=_target(c, target_field)) for group in proposed_groups for c in group]
                    previous = (context or {}).get("prev_context_cues") or []
                    validate_translation_cues(all_candidates, glossary_data, previous_cue=previous[-1] if previous else None, tone=tone)
                    for original, changed in zip(groups[i], proposed):
                        original[target_field] = changed[target_field]
                    responses[gid].append(raw)
            except Exception as exc:
                status, reason = "request_failure", "correction_verification: " + type(exc).__name__
        if gid in agent_decisions:
            all_candidates = [dict(c, zh_initial=_target(c, target_field)) for c in output]
            try:
                validate_translation_cues(all_candidates, glossary_data, tone=tone)
            except ValueError as exc:
                status, reason = "request_failure", "agent_deterministic_gate: " + type(exc).__name__
        imported = agent_record.get("accepted_groups", {}).get(gid) if gid in agent_decisions else None
        basis = "agent_attestation_with_validated_response_binding" if imported else (
            "unreviewed" if status == "skipped" else "model_review_with_validated_response_binding")
        outcome = GroupReviewOutcome(gid, tuple(c["id"] for c in groups[i]), status,
                                     payload["draft_hash"], reason, tuple(corrections), basis,
                                     imported.get("reviewer") if imported else None)
        outcomes.append(outcome)
        for cue in groups[i]:
            cue["semantic_review"] = asdict(outcome)
            if not outcome.accepted and status != "skipped":
                cue["needs_review"] = True
        if not outcome.accepted:
            responses.pop(gid, None)
    if cache_path and llm_config is not None:
        write_json(cache_path, {"policy": SEMANTIC_REVIEW_POLICY, "cache_key": key, "responses": responses})
    return SemanticReviewResult(output, outcomes, key)
