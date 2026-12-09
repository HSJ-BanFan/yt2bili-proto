"""Evidence-bound sentence-group review. Model judgments remain model judgments."""

from __future__ import annotations

import json
import re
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
from .coherence import check_adjacent_cue_coherence, validate_translation_cues
from ..source_captions import confirmed_evidence

SEMANTIC_REVIEW_POLICY = "evidence-bound-groups-v4-cue-attribution"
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
    correction_scope: Literal["cue", "group_redistribution"] = "cue"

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
                "start_ms": c.get("start_ms", 0), "end_ms": c.get("end_ms", 0),
                "source_caption_identity": sha256_obj({name: c.get(name) for name in (
                    "source_caption_status", "source_caption_digest", "source_caption_references", "words")}),
                "confirmed_source_evidence": confirmed_evidence(c)}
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


class _ReviewError(ValueError):
    def __init__(self, category: str):
        self.category = category
        super().__init__(category)


def _parse_response(raw: str) -> list[Any]:
    # Only a single whole-response JSON fence is normalized. Never extract from prose.
    text = raw.strip() if isinstance(raw, str) else ""
    fence = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, re.DOTALL)
    if fence:
        text = fence[1]
    try:
        obj = json.loads(text)
    except (ValueError, RecursionError):
        raise _ReviewError("json_parse") from None
    if not isinstance(obj, dict) or set(obj) != {"groups"} or not isinstance(obj["groups"], list):
        raise _ReviewError("invalid_envelope")
    return obj["groups"]


def _validate_group(item: Any, group: dict[str, Any]) -> dict[str, Any]:
    fields = {"group_id", "draft_hash", "status", "reason", "corrections"}
    if not isinstance(item, dict) or set(item) not in (fields, fields | {"correction_scope"}):
        raise _ReviewError("invalid_fields")
    if item["draft_hash"] != group["draft_hash"]:
        raise _ReviewError("stale_draft")
    if item["status"] not in ("pass", "corrected", "source_uncertain"):
        raise _ReviewError("invalid_status")
    if not isinstance(item["reason"], str) or not item["reason"].strip():
        raise _ReviewError("missing_reason")
    corrections = item["corrections"]
    if not isinstance(corrections, list) or bool(corrections) != (item["status"] == "corrected"):
        raise _ReviewError("invalid_corrections")
    scope = item.get("correction_scope", "cue")
    if scope not in ("cue", "group_redistribution") or (scope == "group_redistribution" and item["status"] != "corrected"):
        raise _ReviewError("invalid_correction_scope")
    by_id = {c["cue_id"]: c for c in group["cues"]}
    changed = set()
    for correction in corrections:
        if not isinstance(correction, dict) or set(correction) != {"cue_id", "source_quote", "original_target", "target", "error_category", "reason"}:
            raise _ReviewError("invalid_correction_fields")
        cid = correction["cue_id"]
        if type(cid) is not int or cid not in by_id or cid in changed:
            raise _ReviewError("invalid_correction_id")
        cue = by_id[cid]
        if cue["locked"]:
            raise _ReviewError("human_locked")
        if correction["original_target"] != cue["target"]:
            raise _ReviewError("stale_target")
        for field in ("target", "source_quote", "reason"):
            if not isinstance(correction[field], str) or not correction[field].strip():
                raise _ReviewError("empty_evidence")
        if (scope == "cue" and correction["target"] == cue["target"]) or correction["error_category"] not in (
            "negation", "condition", "order", "subject_object", "identity", "omission", "addition", "duplication", "meaning"):
            raise _ReviewError("invalid_correction_category")
        if scope == "group_redistribution":
            sources = [group["raw_en"], group["en_clean"]]
            sources.extend(e["text"] for c in group["cues"] for e in c["confirmed_source_evidence"])
        else:
            sources = [cue["raw_en"], cue["en_clean"]]
            sources.extend(e["text"] for e in cue["confirmed_source_evidence"])
        if not any(correction["source_quote"] in source for source in sources):
            raise _ReviewError("unbound_source_quote")
        changed.add(cid)
    if scope == "group_redistribution":
        if changed != set(by_id):
            raise _ReviewError("incomplete_group_redistribution")
        if all(c["target"] == by_id[c["cue_id"]]["target"] for c in corrections):
            raise _ReviewError("unchanged_group_redistribution")
    if any(c["source_uncertain"] and not c["confirmed_source_evidence"] for c in group["cues"]):
        if item["status"] != "source_uncertain":
            raise _ReviewError("unresolved_source_uncertainty")
    return item


def _failure(gid: str, category: str, stage: str) -> dict[str, Any]:
    return {"status": "request_failure", "reason": f"category={category};stage={stage};group_id={gid}", "corrections": []}


def _validate_response(raw: str, batch: list[dict[str, Any]], stage: str = "review") -> dict[str, dict[str, Any]]:
    items = _parse_response(raw)
    expected = {g["group_id"]: g for g in batch}
    by_group: dict[str, list[Any]] = {gid: [] for gid in expected}
    unbound = False
    for item in items:
        gid = item.get("group_id") if isinstance(item, dict) else None
        if not isinstance(gid, str) or gid not in expected:
            unbound = True
            continue
        by_group[gid].append(item)
    # Replaced IDs fail their missing slots. Extra unbound rows fail the envelope.
    if unbound and all(by_group.values()):
        return {gid: _failure(gid, "unknown_group", stage) for gid in expected}
    results = {}
    for gid, rows in by_group.items():
        if len(rows) != 1:
            category = "duplicate_group" if rows else "unknown_group" if unbound else "missing_group"
            results[gid] = _failure(gid, category, stage)
            continue
        try:
            results[gid] = _validate_group(rows[0], expected[gid])
        except _ReviewError as exc:
            results[gid] = _failure(gid, exc.category, stage)
    return results


def _request_review(batch, *, llm_config, llm_client, tracker, system_prompt, stage,
                    remaining_seconds=None):
    count = sum(len(p["cues"]) for p in batch)
    kwargs = stage_call_kwargs(llm_config, "semantic_review", count)
    kwargs["retries"] = min(3, max(1, kwargs["retries"]))
    prompt = json.dumps({"groups": batch}, ensure_ascii=False)
    if remaining_seconds is not None:
        remaining = remaining_seconds()
        if remaining <= 0:
            return {p["group_id"]: _failure(p["group_id"], "rewrite_budget_exhausted", stage)
                    for p in batch}, False
        kwargs["timeout"] = min(kwargs["timeout"], remaining)
        kwargs["retries"] = 1
    try:
        raw = invoke_llm_transport(llm_client, prompt,
            system_prompt=system_prompt, llm_config=llm_config, **kwargs,
            tier="tier2", stage="semantic_review", cue_count=count, tracker=tracker)
    except Exception:
        return {p["group_id"]: _failure(p["group_id"], "transport", stage) for p in batch}, False
    try:
        return _validate_response(raw, batch, stage), False
    except _ReviewError as exc:
        return {p["group_id"]: _failure(p["group_id"], exc.category, stage) for p in batch}, True


def _review_with_recovery(batch, **kwargs):
    decisions, unparsed = _request_review(batch, **kwargs)
    if unparsed:
        for payload in batch:
            recovered, _ = _request_review([payload], **dict(kwargs, stage=kwargs["stage"] + "_recovery"))
            decisions.update(recovered)
    return decisions


def _validate_proposal(proposed, groups, index, glossary_data, tone, target_field, context):
    candidates = [dict(c, zh_initial=_target(c, target_field)) for c in proposed]
    previous = groups[index - 1][-1] if index else ((context or {}).get("prev_context_cues") or [None])[-1]
    if index:
        previous = dict(previous, final_zh=_target(previous, target_field))
    validate_translation_cues(candidates, glossary_data, previous_cue=previous, tone=tone)
    if index + 1 < len(groups):
        right = groups[index + 1][0]
        ok, _ = check_adjacent_cue_coherence(
            [str(proposed[-1].get("text_en") or ""), str(right.get("text_en") or "")],
            [_target(proposed[-1], target_field), _target(right, target_field)],
            protected_cues=[False, True], check_single_cues=False)
        if not ok:
            raise _ReviewError("deterministic_gate")


def review_cues(
    cues: list[dict[str, Any]], *, glossary_data: dict[str, Any], llm_config: LLMConfig | None,
    target_field: str = "zh_initial", llm_client: LLMTransport | Callable[..., str] | None = None,
    tracker: LLMCallTracker | None = None, tone: ToneCardConfig | None = None,
    cache_path: Path | None = None, review_group_ids: set[str] | None = None,
    context: dict[str, Any] | None = None,
    remaining_seconds: Callable[[], float] | None = None,
) -> SemanticReviewResult:
    """Review groups independently with one correction and bounded parse recovery.

    A batch gets one singleton recovery pass only if its envelope cannot be parsed.
    A correction gets one verification and one parse retry. Repeated identities,
    including failures, reuse cache entries; responses are rebound on every replay.
    remaining_seconds is a runtime deadline query, checked before every new transport.
    It does not participate in content identity or prevent reuse of bound cache entries.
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
    system_prompt = prompts.build_semantic_review_system_prompt(tone)
    identity = {"policy": SEMANTIC_REVIEW_POLICY,
        "glossary": glossary_data, "tone": asdict(tone) if tone else None,
        "config": sanitize_llm_config_for_report(llm_config) if llm_config else None,
        "endpoint": llm_config.base_url if llm_config else None,
        "extra_body": llm_config.extra_body if llm_config else None,
        "model": llm_config.model if llm_config else None,
        "stage_params": asdict(resolve_stage_params(llm_config, "semantic_review")) if llm_config else None,
        "target_field": target_field, "system_prompt": system_prompt}
    key = sha256_obj({**identity, "groups": payloads})
    group_keys = {p["group_id"]: sha256_obj({**identity, "phase": "review", "group": p}) for p in payloads}
    entries = {}
    if cache_path and cache_path.exists() and llm_config is not None:
        try:
            record = read_json(cache_path)
            if record.get("policy") == SEMANTIC_REVIEW_POLICY and record.get("schema") == 2:
                entries = record["entries"]
                if not isinstance(entries, dict):
                    raise ValueError("Invalid cache entries")
                # Keep the previous responses field authoritative for the latest group identities.
                for gid, entry_key in record["group_keys"].items():
                    if entry_key in entries and isinstance(entries[entry_key], dict):
                        entries[entry_key]["responses"] = record["responses"].get(gid, [])
        except (OSError, ValueError, AttributeError):
            entries = {}
        except (KeyError, TypeError):
            entries = {}
    outcomes = []
    selected = [p for p in payloads if (review_group_ids is None or p["group_id"] in review_group_ids)
        and p["group_id"] not in agent_decisions]
    cap = min(6, max(1, int(resolve_stage_params(llm_config, "semantic_review").max_batch_size or 6))) if llm_config else 6
    decisions = dict(agent_decisions)
    pending = []
    for payload in selected if llm_config else []:
        gid = payload["group_id"]
        entry = entries.get(group_keys[gid])
        if entry is None:
            pending.append(payload)
            continue
        try:
            if entry.get("failure_stage") == "review":
                decisions[gid] = _failure(gid, "cached_failure", "cache_review")
            else:
                decisions.update(_validate_response(entry["responses"][0], [payload], "cache_review"))
        except (_ReviewError, KeyError, IndexError, TypeError, AttributeError):
            decisions[gid] = _failure(gid, "invalid_cache", "cache_review")
            entries[group_keys[gid]] = {"responses": [], "failure_stage": "review"}
    for offset in range(0, len(pending), cap):
        batch = pending[offset:offset + cap]
        decisions.update(_review_with_recovery(batch, llm_config=llm_config, llm_client=llm_client,
            tracker=tracker, system_prompt=system_prompt, stage="review",
            remaining_seconds=remaining_seconds))
        for payload in batch:
            gid = payload["group_id"]
            decision = decisions[gid]
            entries[group_keys[gid]] = {"responses": [] if decision["status"] == "request_failure" else
                [json.dumps({"groups": [decision]}, ensure_ascii=False)]}
            if decision["status"] == "request_failure":
                entries[group_keys[gid]]["failure_stage"] = "review"
    for i, payload in enumerate(payloads):
        gid = payload["group_id"]
        decision = decisions.get(gid, {"status": "skipped", "reason": "tier2_not_configured" if llm_config is None else "group_not_selected", "corrections": []})
        status, reason = decision["status"], decision["reason"]
        corrections = decision["corrections"]
        if status == "corrected":
            proposed = deepcopy(groups[i])
            by_id = {c["id"]: c for c in proposed}
            for correction in corrections:
                by_id[correction["cue_id"]][target_field] = correction["target"]
            proposed_groups = list(groups)
            proposed_groups[i] = proposed
            check = _payload(proposed_groups, i, glossary_data, target_field, context)
            verification_key = sha256_obj({**identity, "phase": "correction_verification", "group": check})
            entry = entries[group_keys[gid]]
            try:
                if entry.get("verification_key") == verification_key:
                    if entry.get("failure_stage") == "correction_verification":
                        verified = _failure(gid, "cached_failure", "correction_verification")
                    else:
                        verified = _validate_response(entry["responses"][1], [check], "cache_verification")[gid]
                else:
                    verified = _review_with_recovery([check], llm_config=llm_config, llm_client=llm_client,
                        tracker=tracker, system_prompt=system_prompt, stage="correction_verification",
                        remaining_seconds=remaining_seconds)[gid]
                    entry["verification_key"] = verification_key
                    entry.pop("failure_stage", None)
                    entry["responses"] = entry["responses"][:1]
                    if verified["status"] == "request_failure":
                        entry["failure_stage"] = "correction_verification"
                    else:
                        entry["responses"].append(json.dumps({"groups": [verified]}, ensure_ascii=False))
                if verified["status"] == "request_failure":
                    status, reason = "request_failure", verified["reason"]
                elif verified["status"] != "pass":
                    status, reason = "source_uncertain", "correction_not_verified: " + verified["reason"]
                else:
                    _validate_proposal(proposed, groups, i, glossary_data, tone, target_field, context)
                    for original, changed in zip(groups[i], proposed):
                        original[target_field] = changed[target_field]
            except _ReviewError as exc:
                status, reason = "request_failure", _failure(gid, exc.category, "correction_verification")["reason"]
            except ValueError:
                status, reason = "request_failure", _failure(gid, "deterministic_gate", "correction_verification")["reason"]
            except (KeyError, IndexError, TypeError):
                status, reason = "request_failure", _failure(gid, "invalid_cache", "cache_verification")["reason"]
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
                                     imported.get("reviewer") if imported else None,
                                     decision.get("correction_scope", "cue"))
        outcomes.append(outcome)
        for cue in groups[i]:
            cue["semantic_review"] = asdict(outcome)
            if not outcome.accepted and status != "skipped":
                cue["needs_review"] = True
    if cache_path and llm_config is not None:
        latest = {p["group_id"]: group_keys[p["group_id"]] for p in selected}
        write_json(cache_path, {"schema": 2, "policy": SEMANTIC_REVIEW_POLICY, "cache_key": key,
            "entries": entries, "group_keys": latest,
            "responses": {gid: entries[entry_key]["responses"] for gid, entry_key in latest.items()}})
    return SemanticReviewResult(output, outcomes, key)
