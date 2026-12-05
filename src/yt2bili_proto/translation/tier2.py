"""Tier-2 risk-routed bounded-concurrency group timing rewrites and Homura-9B fallback."""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from typing import Any

from ..config import (
    HOMURA_MODEL,
    ConfigError,
    LLMConfig,
    LLMRequestRejectedError,
    _is_index_endpoint,
    resolve_stage_params,
    stage_call_kwargs,
)
from ..glossary.matcher import match_terms_in_text, project_glossary_for_text
from ..glossary.schema import _format_glossary_lines
from ..llm.client import LLMTransport, _parse_json_lenient, invoke_llm_transport
from ..llm.tracker import LLMCallTracker
from ..profiles import ToneCardConfig
from ..utils import count_spoken_syllables, extract_numbers_and_codes
from . import prompts
from .coherence import (
    _clean_spoken_zh,
    check_adjacent_cue_coherence,
    check_group_coherence,
)


class TimingRewriteCandidates(dict[int, str]):
    """Compatibility mapping whose candidates have no implicit semantic approval."""

    def __init__(self, candidates: dict[int, str], semantic_review: dict[str, Any] | None = None):
        super().__init__(candidates)
        self.semantic_review = semantic_review or {"status": "pending", "reason": "requires_group_semantic_review"}


class TimingRewriteText(str):
    """Compatibility string carrying the pending review state of a timing candidate."""

    def __new__(cls, text: str):
        value = super().__new__(cls, text)
        value.semantic_review = {"status": "pending", "reason": "requires_group_semantic_review"}
        return value


def batch_rewrite_cues_tier2(
    flagged_items: list[dict[str, Any]],
    *,
    glossary: dict[str, str],
    tier2_config: LLMConfig,
    tracker: LLMCallTracker | None = None,
    max_batch_size: int | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
) -> dict[int, str]:
    """Tier-2 surgical escalation with balanced auto sub-batching (<= max_batch_size) and half-split fallback."""
    if not flagged_items:
        return {}

    cap = max(
        1,
        int(
            max_batch_size
            if max_batch_size is not None
            else resolve_stage_params(tier2_config, "batch_surgical_rewrite").max_batch_size
        ),
    )
    last_leaf_err: Exception | None = None
    sys_prompt = prompts.build_surgical_rewrite_system_prompt(tone)

    def _run_subbatch(sub_items: list[dict[str, Any]]) -> dict[int, str]:
        nonlocal last_leaf_err
        if not sub_items:
            return {}

        joined_en = " ".join(str(x.get("en_clean") or "") for x in sub_items)
        projected = project_glossary_for_text(joined_en, glossary)
        term_block = _format_glossary_lines(projected)

        payload_items: list[dict[str, Any]] = []
        for x in sub_items:
            direction = str(x["direction"])
            t_syl = int(x["target_syl"])
            item_entry: dict[str, Any] = {
                "id": int(x["id"]),
                "en": x["en_clean"],
                "zh_cur": x["zh_current"],
                "direction": direction,
                "target_syl": t_syl,
            }
            if x.get("measured_ms") is not None:
                item_entry["measured_ms"] = x["measured_ms"]
            if direction == "shorten" and x.get("allowed_ms") is not None:
                item_entry["allowed_ms"] = x["allowed_ms"]
            elif x.get("base_ms") is not None:
                item_entry["base_ms"] = x["base_ms"]
            payload_items.append(item_entry)

        prompt = prompts.build_surgical_rewrite_user_prompt(
            term_block=term_block,
            payload_items=payload_items,
        )

        try:
            raw = invoke_llm_transport(
                llm_client,
                prompt,
                system_prompt=sys_prompt,
                llm_config=tier2_config,
                **stage_call_kwargs(tier2_config, "batch_surgical_rewrite", len(sub_items)),
                retry_on_timeout=(len(sub_items) == 1),
                tracker=tracker,
                tier="tier2",
                stage="batch_surgical_rewrite",
                cue_count=len(sub_items),
            )
        except (ConfigError, LLMRequestRejectedError):
            raise
        except Exception as exc:
            if len(sub_items) > 1:
                mid = len(sub_items) // 2
                left = _run_subbatch(sub_items[:mid])
                right = _run_subbatch(sub_items[mid:])
                return {**left, **right}
            last_leaf_err = exc
            return {}

        sub_out: dict[int, str] = {}
        try:
            obj = _parse_json_lenient(raw)
            arr = obj.get("cues") if isinstance(obj, dict) else obj
            if isinstance(arr, list):
                for it in arr:
                    if isinstance(it, dict) and "id" in it and (it.get("zh") or it.get("zh_new")):
                        cid = int(it["id"])
                        zh = _clean_spoken_zh(str(it.get("zh") or it.get("zh_new")))
                        if zh:
                            sub_out[cid] = zh
        except Exception:
            sub_out = {}

        if not sub_out and len(sub_items) > 1:
            mid = len(sub_items) // 2
            left = _run_subbatch(sub_items[:mid])
            right = _run_subbatch(sub_items[mid:])
            return {**left, **right}

        return sub_out

    n_total = len(flagged_items)
    n_batches = math.ceil(n_total / cap)
    base_sz, rem = divmod(n_total, n_batches)

    merged: dict[int, str] = {}
    pos = 0
    for b_idx in range(n_batches):
        sz = base_sz + (1 if b_idx < rem else 0)
        batch = flagged_items[pos : pos + sz]
        pos += sz
        merged.update(_run_subbatch(batch))

    if not merged and last_leaf_err is not None:
        raise last_leaf_err
    return TimingRewriteCandidates(merged)


def _pack_groups_for_tier2(
    flagged_groups: list[dict[str, Any]],
    max_cues_per_batch: int,
) -> list[list[dict[str, Any]]]:
    """Pack whole sentence_id groups into balanced sub-batches <= max_cues_per_batch without ever splitting inside a group."""
    cap = max(1, int(max_cues_per_batch))
    total_cues = sum(max(1, len(g.get("cues") or [])) for g in flagged_groups)
    n_target_batches = max(1, math.ceil(total_cues / cap))
    soft_target = max(1, math.ceil(total_cues / n_target_batches))

    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_cues = 0
    for idx, g in enumerate(flagged_groups):
        g_len = max(1, len(g.get("cues") or []))
        remaining_groups = len(flagged_groups) - idx
        remaining_batches_needed = max(0, n_target_batches - len(batches) - 1)
        if cur and (
            cur_cues + g_len > cap
            or (
                remaining_batches_needed > 0
                and remaining_groups >= remaining_batches_needed
                and cur_cues >= soft_target
            )
        ):
            batches.append(cur)
            cur = [g]
            cur_cues = g_len
        else:
            cur.append(g)
            cur_cues += g_len
    if cur:
        batches.append(cur)
    return batches


_HIGH_RISK_EN_TOKEN_RE = re.compile(
    r"\b(?:not|no|never|without|cannot|can't|don't|doesn't|didn't|won't|isn't|aren't|wasn't|weren't|"
    r"it|its|this|that|these|those|they|them|their|he|him|his|she|her|which)\b",
    re.IGNORECASE,
)


def batch_rewrite_groups_tier2(
    flagged_groups: list[dict[str, Any]],
    *,
    glossary: dict[str, str],
    tier2_config: LLMConfig,
    low_risk_config: LLMConfig | None = None,
    glossary_data: dict[str, Any] | None = None,
    tracker: LLMCallTracker | None = None,
    max_cues_per_batch: int | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
    semantic_config: LLMConfig | None = None,
    semantic_client: LLMTransport | Callable[..., str] | None = None,
) -> dict[int, str]:
    """Whole-group joint Tier-2 rewrite preserving locked cues verbatim and sub-batching strictly on group boundaries."""
    if not flagged_groups:
        return {}

    params = resolve_stage_params(tier2_config, "batch_group_rewrite")
    concurrency = params.max_concurrency
    if type(concurrency) is not int or concurrency < 1:
        raise ConfigError("batch_group_rewrite.max_concurrency must be a positive integer")
    flagged_groups = deepcopy(flagged_groups)
    eff_glossary_src: dict[str, Any] = deepcopy(glossary_data if glossary_data is not None else glossary)
    last_leaf_err: Exception | None = None
    abort = Event()
    sys_prompt = prompts.build_tier2_rewrite_system_prompt(tone)

    def _is_high_risk_group(g: dict[str, Any]) -> bool:
        if g.get("coherence_issues"):
            return True
        g_cues = g.get("cues") or []
        if len(g_cues) > 1:
            return True
        for c in g_cues:
            if str(c.get("direction") or "") == "coherence":
                return True
            zh_cur = str(c.get("zh_current") or "")
            if "……" in zh_cur or "..." in zh_cur:
                return True
            en_txt = str(c.get("en_clean") or "")
            if extract_numbers_and_codes(en_txt) or _HIGH_RISK_EN_TOKEN_RE.search(en_txt):
                return True
            for ent in match_terms_in_text(
                en_txt, eff_glossary_src, include_proposed=False
            ):
                if ent.get("strictness") == "hard":
                    return True
        return False

    def _resolve_low_risk_call_config(cue_cnt: int) -> tuple[LLMConfig, dict[str, Any]]:
        base_cfg = low_risk_config if low_risk_config is not None else tier2_config
        has_custom_stage_budget = (
            base_cfg.max_tokens is not None
            or "batch_group_rewrite" in (base_cfg.stage_overrides or {})
        )
        call_kwargs = stage_call_kwargs(base_cfg, "batch_group_rewrite", cue_cnt)
        if has_custom_stage_budget:
            return base_cfg, call_kwargs
        call_kwargs = dict(call_kwargs)
        call_kwargs["max_tokens"] = min(
            int(call_kwargs["max_tokens"]),
            max(1024, 320 * max(1, cue_cnt)),
        )
        return base_cfg, call_kwargs

    def _run_group_subbatch(
        sub_groups: list[dict[str, Any]],
        call_tracker: LLMCallTracker | None,
        leaf_errors: list[Exception],
        *,
        low_risk: bool = False,
    ) -> dict[int, str]:
        if not sub_groups or abort.is_set():
            return {}

        all_cues = [c for g in sub_groups for c in (g.get("cues") or [])]
        if not all_cues:
            return {}

        joined_en = " ".join(str(c.get("en_clean") or "") for c in all_cues)
        projected = project_glossary_for_text(joined_en, eff_glossary_src, include_proposed=False)
        term_block = _format_glossary_lines(projected)

        locked_verbatim: dict[int, str] = {}
        current_targets: dict[int, str] = {}
        guarded_ids: set[int] = set()
        frozen_ids: set[int] = set()
        payload_groups: list[dict[str, Any]] = []
        for g in sub_groups:
            g_cues_payload: list[dict[str, Any]] = []
            for c in g.get("cues") or []:
                cid = int(c["id"])
                locked = bool(c.get("locked") or c.get("manual_override"))
                zh_cur = str(c.get("zh_current") or "")
                direction = str(c.get("direction") or "ok")
                current_targets[cid] = zh_cur
                if "original_target" in c:
                    if c["original_target"] != zh_cur:
                        return {}
                    guarded_ids.add(cid)
                mutable = bool(c.get("mutable", "direction" not in c or direction != "ok")) and not locked
                if not mutable:
                    frozen_ids.add(cid)
                t_syl = int(c.get("target_syl") or count_spoken_syllables(zh_cur))
                if locked:
                    locked_verbatim[cid] = zh_cur
                cue_entry: dict[str, Any] = {
                    "id": cid,
                    "en": str(c.get("en_clean") or ""),
                    "zh_cur": zh_cur,
                    "locked": locked,
                    "direction": direction,
                    "target_syl": t_syl,
                    "original_target": zh_cur,
                    "mutable": mutable,
                }
                if c.get("measured_ms") is not None:
                    cue_entry["measured_ms"] = c["measured_ms"]
                if c.get("allowed_ms") is not None:
                    cue_entry["allowed_ms"] = c["allowed_ms"]
                if c.get("base_ms") is not None:
                    cue_entry["base_ms"] = c["base_ms"]
                g_cues_payload.append(cue_entry)

            g_entry: dict[str, Any] = {
                "sentence_id": int(g["sentence_id"]),
                "cues": g_cues_payload,
            }
            prev_zh = str(g.get("prev_group_zh") or "").strip()
            next_zh = str(g.get("next_group_zh") or "").strip()
            if prev_zh:
                g_entry["prev_group_zh"] = prev_zh
            if next_zh:
                g_entry["next_group_zh"] = next_zh
            coh_issues = g.get("coherence_issues") or []
            if coh_issues:
                g_entry["coherence_issues"] = list(coh_issues)
            payload_groups.append(g_entry)

        prompt = prompts.build_tier2_rewrite_user_prompt(
            term_block=term_block,
            payload_groups=payload_groups,
        )

        eff_cfg = tier2_config
        call_kwargs = stage_call_kwargs(tier2_config, "batch_group_rewrite", len(all_cues))
        if low_risk:
            eff_cfg, call_kwargs = _resolve_low_risk_call_config(len(all_cues))
        try:
            raw = invoke_llm_transport(
                llm_client,
                prompt,
                system_prompt=sys_prompt,
                llm_config=eff_cfg,
                **call_kwargs,
                retry_on_timeout=(len(sub_groups) == 1),
                tracker=call_tracker,
                tier="tier2",
                stage="batch_group_rewrite",
                cue_count=len(all_cues),
            )
        except (ConfigError, LLMRequestRejectedError):
            abort.set()
            raise
        except Exception as exc:
            if len(sub_groups) > 1:
                mid = len(sub_groups) // 2
                left = _run_group_subbatch(sub_groups[:mid], call_tracker, leaf_errors, low_risk=low_risk)
                right = _run_group_subbatch(sub_groups[mid:], call_tracker, leaf_errors, low_risk=low_risk)
                return {**left, **right}
            leaf_errors.append(exc)
            return {}

        sub_out: dict[int, str] = {}
        expected_ids = {int(c["id"]) for c in all_cues}
        seen_ids: set[int] = set()
        try:
            obj = _parse_json_lenient(raw)
            arr = obj.get("cues") if isinstance(obj, dict) else obj
            if isinstance(arr, list):
                for it in arr:
                    if isinstance(it, dict) and "id" in it and (it.get("zh") or it.get("zh_new")):
                        cid = int(it["id"])
                        if cid not in expected_ids or cid in seen_ids:
                            return {}
                        seen_ids.add(cid)
                        if cid in locked_verbatim:
                            sub_out[cid] = locked_verbatim[cid]
                            continue
                        if (cid in guarded_ids or "original_target" in it) and it.get("original_target") != current_targets[cid]:
                            return {}
                        if cid in frozen_ids:
                            if str(it.get("zh") or it.get("zh_new")) != current_targets[cid]:
                                return {}
                            continue
                        zh = _clean_spoken_zh(str(it.get("zh") or it.get("zh_new")))
                        if zh:
                            sub_out[cid] = zh
        except Exception:
            sub_out = {}

        if not sub_out and len(sub_groups) > 1:
            mid = len(sub_groups) // 2
            left = _run_group_subbatch(sub_groups[:mid], call_tracker, leaf_errors, low_risk=low_risk)
            right = _run_group_subbatch(sub_groups[mid:], call_tracker, leaf_errors, low_risk=low_risk)
            return {**left, **right}

        if sub_out:
            for cid, orig_zh in locked_verbatim.items():
                sub_out[cid] = orig_zh

        accepted: dict[int, str] = {}
        for group in sub_groups:
            group_cues = group.get("cues") or []
            ids = [int(c["id"]) for c in group_cues]
            if not any(cid in guarded_ids for cid in ids) and not all(cid in sub_out for cid in ids):
                continue
            if not any(cid in sub_out for cid in ids):
                continue
            en_list = [str(c.get("en_clean") or c.get("text_en") or "") for c in group_cues]
            zhs = [sub_out.get(cid, current_targets[cid]) for cid in ids]
            windows = [int(c.get("base_ms") or 0) for c in group_cues]
            ok, _ = check_group_coherence(en_list, zhs, glossary_data=eff_glossary_src, tone=tone, source_windows_ms=windows)
            if not ok:
                continue
            boundary_en, boundary_zh = list(en_list), list(zhs)
            if group.get("prev_group_zh"):
                boundary_en.insert(0, str(group.get("prev_group_en") or ""))
                boundary_zh.insert(0, str(group["prev_group_zh"]))
            if group.get("next_group_zh"):
                boundary_en.append(str(group.get("next_group_en") or ""))
                boundary_zh.append(str(group["next_group_zh"]))
            if check_adjacent_cue_coherence(boundary_en, boundary_zh)[0]:
                accepted.update((cid, zh) for cid, zh in zip(ids, zhs)
                                if cid in sub_out and (cid not in guarded_ids or zh != current_targets[cid]))
        return accepted

    def _run_batch(
        item: tuple[list[dict[str, Any]], bool],
    ) -> tuple[dict[int, str], list[dict[str, Any]], Exception | None]:
        batch, low_risk = item
        call_tracker = LLMCallTracker() if tracker is not None else None
        leaf_errors: list[Exception] = []
        try:
            result = _run_group_subbatch(batch, call_tracker, leaf_errors, low_risk=low_risk)
            error = leaf_errors[-1] if leaf_errors else None
        except (ConfigError, LLMRequestRejectedError) as exc:
            abort.set()
            result, error = {}, exc
        return result, call_tracker.calls if call_tracker is not None else [], error

    cap = max_cues_per_batch if max_cues_per_batch is not None else params.max_cues_per_batch
    low_risk_groups = [g for g in flagged_groups if not _is_high_risk_group(g)]
    high_risk_groups = [g for g in flagged_groups if _is_high_risk_group(g)]
    work_items: list[tuple[list[dict[str, Any]], bool]] = []
    if low_risk_groups:
        work_items.extend((b, True) for b in _pack_groups_for_tier2(low_risk_groups, cap))
    if high_risk_groups:
        work_items.extend((b, False) for b in _pack_groups_for_tier2(high_risk_groups, cap))

    merged: dict[int, str] = {}
    fatal_error: Exception | None = None
    executor = (
        ThreadPoolExecutor(max_workers=min(concurrency, len(work_items)))
        if concurrency > 1 and len(work_items) > 1
        else None
    )
    batch_results = executor.map(_run_batch, work_items) if executor is not None else map(_run_batch, work_items)
    try:
        for result, calls, error in batch_results:
            if tracker is not None:
                tracker.calls.extend(calls)
            if isinstance(error, (ConfigError, LLMRequestRejectedError)):
                if fatal_error is None:
                    fatal_error = error
            if error is not None:
                last_leaf_err = error
            merged.update(result)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    if fatal_error is not None:
        raise fatal_error

    flattened = [(group, c) for group in flagged_groups for c in (group.get("cues") or [])]
    rejected_ids: set[int] = set()
    for (left_group, left), (right_group, right) in zip(flattened, flattened[1:]):
        if left_group is right_group:
            continue
        if int(right["id"]) != int(left["id"]) + 1:
            continue
        en_pair = [str(c.get("en_clean") or c.get("text_en") or "") for c in (left, right)]
        zh_pair = [
            merged.get(int(c["id"]), str(c.get("zh_current") or c.get("zh_initial") or ""))
            for c in (left, right)
        ]
        if not check_adjacent_cue_coherence(en_pair, zh_pair)[0]:
            rejected_ids.update(int(c["id"]) for g in (left_group, right_group) for c in g.get("cues") or [])
    input_ids = [int(c["id"]) for _, c in flattened]
    merged = {cid: merged[cid] for cid in input_ids if cid in merged and cid not in rejected_ids}

    if not merged and last_leaf_err is not None:
        raise last_leaf_err
    if semantic_config is not None:
        from .semantic import review_cues
        candidate_cues = [dict(c, sentence_id=group.get("sentence_id", c["id"]),
            text_en=c.get("text_en", c.get("en_clean", "")),
            zh_initial=merged.get(int(c["id"]), str(c.get("zh_current") or ""))) for group, c in flattened]
        reviewed = review_cues(candidate_cues, glossary_data=eff_glossary_src,
            llm_config=semantic_config, llm_client=semantic_client, tracker=tracker, tone=tone)
        accepted_ids = {cid for outcome in reviewed.outcomes if outcome.accepted for cid in outcome.cue_ids}
        final_by_id = {c["id"]: c["zh_initial"] for c in reviewed.cues}
        return TimingRewriteCandidates({cid: final_by_id[cid] for cid in merged if cid in accepted_ids}, reviewed.report())
    return TimingRewriteCandidates(merged)


def rewrite_cue_for_timing(
    *,
    text_en: str,
    zh_initial: str,
    target_syllables: int,
    glossary: dict[str, str],
    glossary_data: dict[str, Any] | None = None,
    direction: str = "shorten",
    prev_zh: str = "",
    next_zh: str = "",
    tracker: LLMCallTracker | None = None,
    fallback_config: LLMConfig | None = None,
    tone: ToneCardConfig | None = None,
    llm_client: LLMTransport | Callable[..., str] | None = None,
) -> str:
    """Free Bilibili Index-Homura-9B fallback for single-cue bidirectional syllable rewriting."""
    if direction not in ("shorten", "expand"):
        raise ValueError(f"Unsupported rewrite direction: {direction!r}")

    eff_glossary_src: dict[str, Any] = glossary_data if glossary_data is not None else glossary
    projected = project_glossary_for_text(text_en, eff_glossary_src, include_proposed=False)
    term_lines = _format_glossary_lines(projected) if projected.get("glossary") else ""
    nums = extract_numbers_and_codes(text_en)

    prompt = prompts.build_single_rewrite_user_prompt(
        direction=direction,
        target_syllables=target_syllables,
        nums=nums,
        term_lines=term_lines,
        prev_zh=prev_zh,
        next_zh=next_zh,
        text_en=text_en,
        zh_initial=zh_initial,
    )
    sys_prompt = prompts.build_single_rewrite_system_prompt(tone, direction=direction)

    cfg = fallback_config if fallback_config is not None else LLMConfig(model=HOMURA_MODEL)
    raw = invoke_llm_transport(
        llm_client,
        prompt,
        system_prompt=sys_prompt,
        llm_config=cfg,
        **stage_call_kwargs(cfg, "timing_fallback"),
        tier="tier2-free" if _is_index_endpoint(cfg.base_url) else "fallback",
        tracker=tracker,
        stage=f"homura_{direction}",
        cue_count=1,
    )
    try:
        parsed = _parse_json_lenient(raw)
    except Exception:
        parsed = None
    if isinstance(parsed, dict) and isinstance(parsed.get("zh"), str):
        return TimingRewriteText(_clean_spoken_zh(parsed["zh"]))
    if tone is not None:
        raise ValueError("Timing rewriter must return a JSON object with zh")
    first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), raw.strip())
    return TimingRewriteText(_clean_spoken_zh(first_line))
