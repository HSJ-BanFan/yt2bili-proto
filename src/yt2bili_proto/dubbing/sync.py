"""Bidirectional A/V sync convergence loop and sample-accurate master WAV assembly."""

from __future__ import annotations

import math
import inspect
import os
import re
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from ..config import ConfigError, HOMURA_MODEL, INDEX_API_URL, LLMConfig, LLMRequestRejectedError, StageLLMParams
from ..pipeline.registries import TimingRewriter
from ..profiles import ToneCardConfig
from ..utils import count_spoken_syllables, ensure_dir, write_json, sha256_obj
from ..source_captions import confirmed_evidence
from ..translation.semantic import SEMANTIC_REVIEW_POLICY, GroupReviewOutcome, SemanticReviewResult, review_cues
from .adapters import TTSAdapter, TTSResult, get_tts_adapter, resolve_voice
from .audio_ops import (
    SAMPLE_RATE,
    _read_mono_f32,
    _scale_word_boundaries,
    _write_stereo_s16,
    _trim_dead_air_numpy,
    apply_rubberband_tempo,
)
from .slider import (
    _compute_cue_target_syl,
    _min_shorten_syllables,
    _sync_fit_rank,
)

if TYPE_CHECKING:
    from ..translator import LLMCallTracker


FIXED_TEXT_TIMING_POLICY = "fixed-text-silence-tempo-v2"


@dataclass
class _RewriteBudget:
    calls_left: int
    seconds: float
    deadline: float | None = None
    stop_reason: str = ""

    def remaining(self) -> float:
        return self.seconds if self.deadline is None else max(0.0, self.deadline - time.monotonic())

    def take(self) -> bool:
        if self.stop_reason:
            return False
        if self.calls_left <= 0 or self.remaining() <= 0:
            self.stop_reason = "rewrite_budget_exhausted"
            return False
        if self.deadline is None:
            self.deadline = time.monotonic() + self.seconds
        self.calls_left -= 1
        return True

    def config(self, config: LLMConfig | None) -> LLMConfig | None:
        if config is None:
            return None
        # Rewrite and legacy hooks get a bounded timeout; built-in review checks each request.
        timeout = max(0.001, min(config.timeout, math.floor(self.remaining() / 2)))
        stages = {name: replace(params, timeout=min(params.timeout or timeout, timeout), retries=1)
                  for name, params in config.stage_overrides.items()}
        for name in ("batch_group_rewrite", "timing_fallback", "semantic_review"):
            existing = stages.get(name, StageLLMParams())
            stages[name] = replace(existing, timeout=min(existing.timeout or timeout, timeout), retries=1)
        return replace(config, timeout=timeout, retries=1, stage_overrides=stages)


def _plan_fixed_boundaries(group_states, *, max_slide_ms, chunk_duration_ms):
    """Use declared silence; keep spoken source windows and outer group edges fixed."""
    for index, st in enumerate(group_states):
        next_start = (group_states[index + 1]["orig_start_ms"] if index + 1 < len(group_states)
                      else st["group_end_ms"])
        limit = min(chunk_duration_ms, next_start, st["group_end_ms"])
        base = st["orig_base_window_ms"]
        silence = max(0, limit - st["orig_end_ms"])
        declared = max(0, st["orig_allowed_ms"] - base)
        allowance = min(silence, declared, max_slide_ms)
        if st["manual_override"] or not st["boundary_movable_after"]:
            allowance = 0
        st["allowed_ms"] = max(1, min(base + allowance, limit - st["start_ms"]))
        st["allowed_window_ms"] = st["allowed_ms"]


@dataclass(frozen=True)
class SyncRewriteHooks:
    """Explicit dependency seam for translation rewrite, coherence, and Glossary audit callbacks."""

    rewrite_groups: Callable[..., dict[int, str | dict[str, str]]] | None = None
    rewrite_single: Callable[..., str] | None = None
    check_group_coherence: Callable[..., tuple[bool, list[str]]] | None = None
    check_adjacent_cue_coherence: Callable[..., tuple[bool, list[str]]] | None = None
    check_semantic_integrity: Callable[..., tuple[bool, list[str]]] | None = None
    audit_group_terminology: Callable[..., dict[str, Any]] | None = None
    tone: ToneCardConfig | None = None
    review_cues: Callable[..., SemanticReviewResult] | None = None

    @classmethod
    def default(cls) -> SyncRewriteHooks:
        """Bind production translation, coherence, and Glossary audit implementations on demand."""
        from .. import translator

        return cls(
            rewrite_groups=translator.batch_rewrite_groups_tier2,
            rewrite_single=translator.rewrite_cue_for_timing,
            check_group_coherence=translator.check_group_coherence,
            check_adjacent_cue_coherence=translator.check_adjacent_cue_coherence,
            check_semantic_integrity=translator.check_semantic_integrity,
            audit_group_terminology=translator.audit_group_terminology,
            review_cues=review_cues,
        )

    def resolved(self) -> SyncRewriteHooks:
        """Return a complete hook bundle, filling any omitted slots from production defaults."""
        if (
            self.rewrite_groups is not None
            and self.rewrite_single is not None
            and self.check_group_coherence is not None
            and self.check_adjacent_cue_coherence is not None
            and self.check_semantic_integrity is not None
            and self.audit_group_terminology is not None
            and self.review_cues is not None
        ):
            return self
        defaults = self.default()
        return SyncRewriteHooks(
            rewrite_groups=self.rewrite_groups or defaults.rewrite_groups,
            rewrite_single=self.rewrite_single or defaults.rewrite_single,
            check_group_coherence=self.check_group_coherence or defaults.check_group_coherence,
            check_adjacent_cue_coherence=(
                self.check_adjacent_cue_coherence or defaults.check_adjacent_cue_coherence
            ),
            check_semantic_integrity=self.check_semantic_integrity or defaults.check_semantic_integrity,
            audit_group_terminology=self.audit_group_terminology or defaults.audit_group_terminology,
            tone=self.tone,
            review_cues=self.review_cues or defaults.review_cues,
        )


def sync_cues_and_assemble(
    translated_cues: list[dict[str, Any]],
    *,
    chunk_dir: Path,
    chunk_duration_ms: int,
    glossary: dict[str, str],
    glossary_data: dict[str, Any] | None = None,
    voice: str = "zh-CN-YunxiNeural",
    tts_rate: str = "+0%",
    tts_provider: str = "edge",
    tts_concurrency: int = 3,
    min_fill_ratio: float = 0.85,
    comfort_tempo: float = 1.08,
    min_tempo: float = 0.88,
    max_tempo: float = 1.18,
    max_rewrites: int = 2,
    timing_rewrite_enabled: bool = False,
    rewrite_call_budget: int = 2,
    rewrite_budget_seconds: float = 30.0,
    max_slide_ms: int = 350,
    voice_sps: float = 4.55,
    timing_rewriter: TimingRewriter | None = None,
    rewrite_hooks: SyncRewriteHooks | None = None,
    rubberband_fn: Callable[[Path, Path, float], tuple[Path, int]] | None = None,
    tts_adapter: TTSAdapter | None = None,
    speaker_voices: dict[str, str] | None = None,
    tts_adapter_factory: Callable[[str], TTSAdapter] | None = None,
    editable_overrides: dict[int, dict[str, Any]] | None = None,
    tier2_config: LLMConfig | None = None,
    fallback_config: LLMConfig | None = None,
    tracker: LLMCallTracker | None = None,
    semantic_tone: ToneCardConfig | None = None,
    semantic_context: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    """Accept semantics, synthesize fixed text, then adapt within declared silence and tempo limits.

    max_rewrites retains its per-stage round cap and zero-disable behavior. The separate
    per-group call/deadline budget covers both rewrite routes and candidate reviews.
    Arbitrary hooks and in-flight requests cannot be forcibly cancelled here.
    """
    if (not 0 < min_tempo <= 1 <= max_tempo or not math.isfinite(max_tempo)
            or not math.isfinite(comfort_tempo) or comfort_tempo < 1):
        raise ConfigError("sync: expected 0 < min_tempo <= 1 <= max_tempo and finite comfort_tempo >= 1")
    comfort_tempo = min(comfort_tempo, max_tempo)
    if not isinstance(timing_rewrite_enabled, bool):
        raise ConfigError("sync.timing_rewrite_enabled must be boolean")
    if isinstance(rewrite_call_budget, bool) or not isinstance(rewrite_call_budget, int) or rewrite_call_budget < 0:
        raise ConfigError("sync.rewrite_call_budget must be a nonnegative integer")
    if isinstance(rewrite_budget_seconds, bool) or not math.isfinite(rewrite_budget_seconds) or rewrite_budget_seconds < 0:
        raise ConfigError("sync.rewrite_budget_seconds must be finite and nonnegative")
    from ..llm.client import _llm_cache_settings
    audio_identity = sha256_obj({
        "policy": FIXED_TEXT_TIMING_POLICY, "voice": resolve_voice(voice), "rate": tts_rate,
        "provider": tts_provider, "speaker_voices": speaker_voices,
        "model_policy": [tier2_config.model, _llm_cache_settings(tier2_config)] if tier2_config else None,
        "fallback_policy": [fallback_config.model, _llm_cache_settings(fallback_config)] if fallback_config else None,
        "layout": [(c["id"], c["start_ms"], c["end_ms"], c.get("allowed_window_ms"),
                    c.get("sentence_id"), c.get("speaker_id"), c.get("boundary_movable_after"))
                   for c in translated_cues],
        "quality": [min_tempo, comfort_tempo, max_tempo, max_slide_ms, min_fill_ratio,
                    timing_rewrite_enabled, rewrite_call_budget, rewrite_budget_seconds],
        "tone": asdict(semantic_tone) if semantic_tone else None,
    })
    cache_dir = ensure_dir(chunk_dir / "tts_cache" / audio_identity)
    synced_dir = ensure_dir(chunk_dir / "tts_synced")
    eff_glossary_data: dict[str, Any] = glossary_data if glossary_data is not None else glossary

    eff_hooks = (rewrite_hooks or SyncRewriteHooks.default()).resolved()
    assert eff_hooks.rewrite_groups is not None
    assert eff_hooks.rewrite_single is not None
    assert eff_hooks.check_group_coherence is not None
    assert eff_hooks.check_adjacent_cue_coherence is not None
    assert eff_hooks.check_semantic_integrity is not None
    assert eff_hooks.audit_group_terminology is not None

    rewrite_groups = (
        timing_rewriter.rewrite_groups if timing_rewriter is not None else eff_hooks.rewrite_groups
    )
    rewrite_single = (
        timing_rewriter.rewrite_single if timing_rewriter is not None else eff_hooks.rewrite_single
    )
    check_group_coherence_fn = eff_hooks.check_group_coherence
    active_tone = semantic_tone or getattr(timing_rewriter, "tone", None) or eff_hooks.tone
    if not isinstance(active_tone, ToneCardConfig):
        active_tone = None
    check_adjacent_cue_coherence_fn = eff_hooks.check_adjacent_cue_coherence
    check_semantic_integrity_fn = eff_hooks.check_semantic_integrity
    audit_group_terminology_fn = eff_hooks.audit_group_terminology
    review_fn = eff_hooks.review_cues
    assert review_fn is not None
    try:
        review_signature = inspect.signature(review_fn)
        review_supports_remaining = "remaining_seconds" in review_signature.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in review_signature.parameters.values())
    except (TypeError, ValueError):
        review_supports_remaining = False
    semantic_reports: list[dict[str, Any]] = []
    eff_rubberband = rubberband_fn or apply_rubberband_tempo

    resolved_voice = resolve_voice(voice)
    adapter = tts_adapter or get_tts_adapter(provider=tts_provider, voice=resolved_voice, rate=tts_rate)
    voice_adapters = {None: adapter}
    synthesis_results = {}

    def cue_route(cue):
        speaker = cue.get("speaker_id")
        return (
            resolve_voice(speaker_voices[speaker])
            if speaker and speaker_voices and speaker in speaker_voices
            else None
        )

    def cue_voice(cue):
        return cue_route(cue) or resolved_voice

    def cue_adapter(cue):
        selected_voice = cue_route(cue)
        if selected_voice not in voice_adapters:
            voice_adapters[selected_voice] = (
                tts_adapter_factory(selected_voice)
                if tts_adapter_factory
                else get_tts_adapter(provider=tts_provider, voice=selected_voice, rate=tts_rate)
            )
        return voice_adapters[selected_voice]

    def synthesize_for_cues(pairs):
        batches: dict[str | None, list[str]] = {}
        for cue, text in pairs:
            selected_voice = cue_route(cue)
            cue_adapter(cue)
            if (selected_voice, text) not in synthesis_results:
                batches.setdefault(selected_voice, []).append(text)
        new_results = {
            (selected_voice, text): result
            for selected_voice, texts in batches.items()
            for text, result in voice_adapters[selected_voice]
            .synthesize_batch(texts, cache_dir, max_concurrency=tts_concurrency)
            .items()
        }
        for key, result in new_results.items():
            samples = _read_mono_f32(result.wav_path)
            trimmed, lead_ms = _trim_dead_air_numpy(samples, threshold=1 / 32768)
            if len(trimmed) < len(samples):
                path = cache_dir / (sha256_obj([str(result.wav_path), key]) + "_silence.wav")
                # Trim changes positions only. The decoded int16 values round-trip exactly.
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(SAMPLE_RATE)
                    stream.writeframes((trimmed * 32768).astype(np.int16).tobytes())
                duration = round(len(trimmed) * 1000 / SAMPLE_RATE)
                boundaries = [dict(wb, start_ms=max(0, wb["start_ms"] - lead_ms),
                    end_ms=min(duration, max(0, wb["end_ms"] - lead_ms)),
                    duration_ms=max(0, min(duration, wb["end_ms"] - lead_ms) - max(0, wb["start_ms"] - lead_ms)))
                    for wb in result.word_boundaries]
                result = TTSResult(path, duration, result.leading_trim_ms + lead_ms, boundaries)
            synthesis_results[key] = result
        return synthesis_results

    # Phase 1: Resolve overrides & synthesize initial TTS for ALL cues concurrently via synthesize_batch
    prepared: list[dict[str, Any]] = []
    for cue in translated_cues:
        cid = int(cue["id"])
        start_ms = int(cue["start_ms"])
        end_ms = int(cue["end_ms"])
        base_window_ms = max(250, int(cue.get("base_window_ms") or (end_ms - start_ms)))
        allowed_ms = max(base_window_ms, int(cue.get("allowed_window_ms") or base_window_ms))

        raw_sid = cue.get("sentence_id")
        try:
            sentence_id = int(raw_sid) if raw_sid is not None else cid
        except (ValueError, TypeError):
            sentence_id = cid

        text_en = str(cue.get("text_en") or "")
        en_clean = str(cue.get("en_clean") or text_en)
        zh_draft = str(cue.get("zh_draft") or cue.get("zh_initial") or "")
        zh_initial = str(cue.get("zh_initial") or zh_draft)

        override: dict[str, Any] | None = None
        if editable_overrides:
            ov = editable_overrides.get(cid)
            if ov is None:
                ov = editable_overrides.get(str(cid))  # type: ignore[arg-type]
            if isinstance(ov, dict):
                override = ov

        manual_override = False
        internal_passthrough = False
        seed_zh = zh_initial
        if override is not None:
            ov_en = str(override.get("en_clean") or "").strip()
            if ov_en:
                en_clean = ov_en
            ov_zh = str(override.get("zh") or "").strip()
            internal_passthrough = bool(override.get("_auto_passthrough")) and not bool(
                override.get("human_locked") or cue.get("human_locked") or cue.get("locked") or cue.get("manual_override"))
            ov_locked = bool(override.get("human_locked") or (override.get("locked", False) and not internal_passthrough))
            if ov_zh and (internal_passthrough or ov_locked or ov_zh != zh_initial):
                manual_override = not internal_passthrough or tier2_config is None
                seed_zh = ov_zh
        elif bool(cue.get("human_locked") or cue.get("locked") or cue.get("manual_override")):
            manual_override = True

        prepared.append(
            {
                "cue": cue,
                "cid": cid,
                "sentence_id": sentence_id,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "base_window_ms": base_window_ms,
                "allowed_ms": allowed_ms,
                "boundary_movable_after": bool(cue.get("boundary_movable_after", False)),
                "text_en": text_en,
                "en_clean": en_clean,
                "zh_draft": zh_draft,
                "zh_initial": zh_initial,
                "manual_override": manual_override,
                "semantic_locked": manual_override and not internal_passthrough,
                "seed_zh": seed_zh,
            }
        )

    review_input = [dict(p["cue"], text_en=p["text_en"], en_clean=p["en_clean"],
                         zh_initial=p["seed_zh"], human_locked=p["semantic_locked"],
                         locked=p["semantic_locked"], manual_override=p["semantic_locked"])
                    for p in prepared]
    initial_review = review_fn(review_input, glossary_data=eff_glossary_data,
        llm_config=tier2_config, tracker=tracker, tone=semantic_tone, context=semantic_context,
        cache_path=chunk_dir / "semantic_review_cache.json")
    semantic_reports.append(dict(initial_review.report(), phase="before_tts"))
    for p, reviewed in zip(prepared, initial_review.cues):
        p["seed_zh"] = reviewed["zh_initial"]
        p["cue"] = reviewed
    init_tts_map = synthesize_for_cues([(p["cue"], p["seed_zh"]) for p in prepared])

    states: list[dict[str, Any]] = []
    for p in prepared:
        init_res = init_tts_map[(cue_route(p["cue"]), p["seed_zh"])]
        states.append(
            {
                "cue": p["cue"],
                "cid": p["cid"],
                "sentence_id": p["sentence_id"],
                "group_index": 0,
                "group_size": 1,
                "group_start_ms": p["start_ms"],
                "group_end_ms": p["end_ms"],
                "boundary_movable_after": p["boundary_movable_after"],
                "orig_start_ms": p["start_ms"],
                "orig_end_ms": p["end_ms"],
                "orig_base_window_ms": p["base_window_ms"],
                "orig_allowed_ms": p["allowed_ms"],
                "start_ms": p["start_ms"],
                "end_ms": p["end_ms"],
                "base_window_ms": p["base_window_ms"],
                "allowed_ms": p["allowed_ms"],
                "allowed_window_ms": p["allowed_ms"],
                "boundary_slid_ms": 0,
                "text_en": p["text_en"],
                "en_clean": p["en_clean"],
                "zh_draft": p["zh_draft"],
                "zh_initial": p["zh_initial"],
                "manual_override": p["manual_override"],
                "semantic_locked": p["semantic_locked"],
                "locked": p["manual_override"],
                "init_ms": init_res.duration_ms,
                "best_zh": p["seed_zh"],
                "best_res": init_res,
                "best_ms": init_res.duration_ms,
                "rewrite_history": [],
                "used_homura": False,
                "homura_direction": None,
                "rewrite_provider": None,
            }
        )

    # Group contiguous cues by sentence_id preserving exact chunk order
    groups: list[list[dict[str, Any]]] = []
    group_idx_by_cid: dict[int, tuple[int, int]] = {}
    for st in states:
        if groups and groups[-1][0]["sentence_id"] == st["sentence_id"]:
            groups[-1].append(st)
        else:
            groups.append([st])

    for g_idx, g_states in enumerate(groups):
        g_size = len(g_states)
        g_start = int(g_states[0]["cue"].get("group_start_ms") or g_states[0]["orig_start_ms"])
        g_end = int(g_states[-1]["cue"].get("group_end_ms") or g_states[-1]["orig_end_ms"])
        for pos, st in enumerate(g_states):
            st["group_index"] = pos
            st["group_size"] = g_size
            st["group_start_ms"] = g_start
            st["group_end_ms"] = g_end
            if pos == g_size - 1:
                st["boundary_movable_after"] = False
            group_idx_by_cid[st["cid"]] = (g_idx, pos)

    budgets = [_RewriteBudget(rewrite_call_budget, rewrite_budget_seconds) for _ in groups]
    candidate_reviews = {}
    fallback_candidates = set()
    for g_idx, g_states in enumerate(groups):
        if any((st["cue"].get("semantic_review") or {}).get("status") == "source_uncertain"
               or (st["cue"].get("source_uncertain") and not confirmed_evidence(st["cue"])) for st in g_states):
            budgets[g_idx].stop_reason = "source_uncertain"

    def review_candidate(g_states, candidate_texts):
        if all(text == st["best_zh"] for st, text in zip(g_states, candidate_texts)):
            return candidate_texts, None
        changed = {st["cid"]: text for st, text in zip(g_states, candidate_texts)}
        candidate_cues = [dict(st["cue"], text_en=st["text_en"], en_clean=st["en_clean"],
            zh_initial=changed.get(st["cid"], st["best_zh"]), human_locked=st["semantic_locked"],
            locked=st["semantic_locked"], manual_override=st["semantic_locked"])
            for st in states]
        gid = ":".join(str(st["cid"]) for st in g_states)
        g_idx, _ = group_idx_by_cid[g_states[0]["cid"]]
        budget = budgets[g_idx]
        key = sha256_obj({"group": gid, "cues": candidate_cues, "context": semantic_context,
            "glossary": eff_glossary_data, "tone": asdict(active_tone) if active_tone else None,
            "policy": SEMANTIC_REVIEW_POLICY})
        if key in candidate_reviews:
            return candidate_reviews[key]
        if not budget.take():
            outcome = GroupReviewOutcome(gid, tuple(st["cid"] for st in g_states),
                "request_failure", key, budget.stop_reason)
            return None, outcome
        result = review_fn(candidate_cues, glossary_data=eff_glossary_data,
            llm_config=tier2_config if review_supports_remaining else budget.config(tier2_config),
            **({"remaining_seconds": budget.remaining} if review_supports_remaining else {}),
            tracker=tracker, tone=semantic_tone,
            context=semantic_context, review_group_ids={gid},
            cache_path=chunk_dir / "semantic_review_cache.json")
        semantic_reports.append(dict(result.report(), phase="timing_candidate", group_id=gid))
        if budget.remaining() <= 0:
            budget.stop_reason = "rewrite_budget_exhausted"
        outcome = next(o for o in result.outcomes if o.group_id == gid)
        if (tier2_config is not None or (semantic_context or {}).get("agent_review")) and not outcome.accepted:
            if outcome.status == "source_uncertain":
                budget.stop_reason = "source_uncertain"
            candidate_reviews[key] = (None, outcome)
            return None, outcome
        reviewed = {c["id"]: c["zh_initial"] for c in result.cues}
        accepted = [reviewed[st["cid"]] for st in g_states], outcome
        candidate_reviews[key] = accepted
        return accepted

    def _group_min_syls(g_states: list[dict[str, Any]]) -> list[int]:
        out: list[int] = []
        for s in g_states:
            init_s = count_spoken_syllables(s["zh_initial"])
            floor_s = 2 if s["orig_allowed_ms"] < 1100 else 3
            out.append(max(2, min(init_s, floor_s)))
        return out

    def _check_group(
        g_states: list[dict[str, Any]],
        zhs: list[str] | None = None,
        *,
        use_ref: bool = False,
    ) -> tuple[bool, list[str]]:
        en_list = [s["en_clean"] for s in g_states]
        zh_list = zhs if zhs is not None else [s["best_zh"] for s in g_states]
        ref_list = [s["zh_initial"] for s in g_states] if use_ref else None
        ok, issues = check_group_coherence_fn(
            en_list,
            zh_list,
            min_syl_per_cue=_group_min_syls(g_states),
            ref_zh_list=ref_list,
            glossary_data=eff_glossary_data,
            source_windows_ms=[s["orig_end_ms"] - s["orig_start_ms"] for s in g_states],
            tone=active_tone,
        )
        g_idx, _ = group_idx_by_cid[g_states[0]["cid"]]
        if g_idx > 0:
            neighbor = groups[g_idx - 1][-1]
            _, edge_issues = check_adjacent_cue_coherence_fn(
                [neighbor["text_en"] or neighbor["en_clean"], en_list[0]], [neighbor["best_zh"], zh_list[0]],
                check_single_cues=False,
            )
            issues.extend(f"external_boundary:0:{i}" for i in edge_issues)
        if g_idx + 1 < len(groups):
            neighbor = groups[g_idx + 1][0]
            _, edge_issues = check_adjacent_cue_coherence_fn(
                [en_list[-1], neighbor["text_en"] or neighbor["en_clean"]], [zh_list[-1], neighbor["best_zh"]],
                check_single_cues=False,
            )
            issues.extend(f"external_boundary:{len(g_states)-1}:{i}" for i in edge_issues)
        issues = list(dict.fromkeys(issues))
        ok = not issues
        # Guard against introducing a dangling trailing comma on the final cue of a group
        if zh_list and g_states:
            last_cand = zh_list[-1].strip()
            last_init = g_states[-1]["zh_initial"].strip()
            if last_cand.endswith(("，", "、", ",", "：", ":")) and not last_init.endswith(("，", "、", ",")):
                ok = False
                issues = list(issues) + ["dangling_group_tail_comma"]
        return ok, issues

    def _cue_issues(g_states: list[dict[str, Any]], issues: list[str]) -> list[list[str]]:
        attributed: list[list[str]] = [[] for _ in g_states]
        for issue in issues:
            indexed = re.match(r"(?:short_sibling|empty_sibling|continuation_ellipsis|compressed_modifier|boundary_duplicate|adjacent_duplicate|dangling_modifier|external_boundary):(\d+)(?:->(\d+))?", issue)
            if indexed:
                indices = [int(i) for i in indexed.groups() if i is not None]
            elif issue == "dangling_group_tail_comma":
                indices = [len(g_states) - 1]
            else:
                indices = []
                for idx, st in enumerate(g_states):
                    _, local = check_group_coherence_fn(
                        [st["en_clean"]], [st["best_zh"]], glossary_data=eff_glossary_data,
                        source_windows_ms=[st["orig_end_ms"] - st["orig_start_ms"]],
                        tone=active_tone,
                    )
                    if issue in local:
                        indices.append(idx)
            for idx in indices:
                if 0 <= idx < len(attributed):
                    attributed[idx].append(issue)
        return attributed

    def _group_fit_score(g_states: list[dict[str, Any]]) -> tuple[int, int, int, int, float]:
        """Lexicographic group fitness: coherence > fewest infeasible > worst cue tier > sum tiers > proximity."""
        coh_ok, _ = _check_group(g_states, use_ref=False)
        ranks = [
            _sync_fit_rank(
                s["best_ms"],
                s["base_window_ms"],
                s["allowed_ms"],
                min_fill_ratio=min_fill_ratio,
                comfort_tempo=comfort_tempo,
                max_tempo=max_tempo,
            )
            for s in g_states
        ]
        infeasible = sum(1 for r in ranks if r[0] <= 1)
        min_tier = min(r[0] for r in ranks) if ranks else 5
        sum_tier = sum(r[0] for r in ranks)
        tie = sum(r[1] for r in ranks)
        return (1 if coh_ok else 0, -infeasible, min_tier, sum_tier, tie)

    boundary_proposals = ((semantic_context or {}).get("agent_review") or {}).get("boundaries", [])
    proposed = {b["after_cue_id"]: b["delta_ms"] for b in boundary_proposals}

    def slide_boundaries(group_states):
        if not any(s["cid"] in proposed for s in group_states):
            return _plan_fixed_boundaries(group_states, max_slide_ms=max_slide_ms,
                chunk_duration_ms=chunk_duration_ms)
        # Imported coordinates are absolute deltas from immutable acoustic slots.
        for i, state in enumerate(group_states):
            left = proposed.get(group_states[i-1]["cid"], 0) if i else 0
            right = proposed.get(state["cid"], 0) if i < len(group_states)-1 else 0
            state["start_ms"] = state["orig_start_ms"] + left
            state["end_ms"] = state["orig_end_ms"] + right
            state["base_window_ms"] = state["end_ms"] - state["start_ms"]
            slack = max(0, state["orig_allowed_ms"] - state["orig_base_window_ms"])
            state["allowed_ms"] = state["base_window_ms"] + slack
            state["allowed_window_ms"] = state["allowed_ms"]
            state["boundary_slid_ms"] = right - left if right != left else left
            state["agent_timing_repaired"] = True

    # Phase 1.5: Bounded imported proposals or automatic internal sliding.
    for g_states in groups:
        slide_boundaries(g_states)

    round2_shorten_tempo = min(max_tempo, comfort_tempo + 0.07)

    def _cue_needs_shorten(b_ms: int, allow_w: int, syl_now: int, coh_ok: bool, batch_round: int) -> bool:
        if not timing_rewrite_enabled or b_ms <= allow_w * max_tempo:
            return False
        min_floor = _min_shorten_syllables(allow_w)
        if syl_now <= min_floor and batch_round > 0 and coh_ok:
            return False
        return True

    # Phase 2A: Whole-Group Joint Tier-2 Escalation (up to 2 rounds; Round 2 gated to high-risk defects)
    if tier2_config is not None and max_rewrites > 0:
        for batch_round in range(min(2, max_rewrites)):
            flagged_groups: list[dict[str, Any]] = []
            flagged_group_refs: list[tuple[dict[str, Any], list[dict[str, Any]], bool]] = []

            for g_idx, g_states in enumerate(groups):
                if all(st["manual_override"] for st in g_states) or budgets[g_idx].stop_reason:
                    continue
                coh_ok, coh_issues = _check_group(g_states, use_ref=False)
                if batch_round > 0 and coh_ok:
                    has_round2_defect = False
                    for st in g_states:
                        if st["manual_override"]:
                            continue
                        b_ms = st["best_ms"]
                        base_w = st["base_window_ms"]
                        allow_w = st["allowed_ms"]
                        fit_tier = _sync_fit_rank(
                            b_ms,
                            base_w,
                            allow_w,
                            min_fill_ratio=min_fill_ratio,
                            comfort_tempo=comfort_tempo,
                            max_tempo=max_tempo,
                        )[0]
                        if (
                            b_ms > allow_w * max_tempo
                            or (
                                b_ms > allow_w * round2_shorten_tempo
                                and (b_ms - allow_w * comfort_tempo) > 220
                            )
                            or fit_tier <= 2
                        ):
                            has_round2_defect = True
                            break
                    if not has_round2_defect:
                        continue

                cue_payloads: list[dict[str, Any]] = []
                group_needs_action = not coh_ok
                local_issues = _cue_issues(g_states, coh_issues)

                for pos, st in enumerate(g_states):
                    b_ms = st["best_ms"]
                    base_w = st["base_window_ms"]
                    allow_w = st["allowed_ms"]
                    syl_now = count_spoken_syllables(st["best_zh"])
                    direction = "ok"
                    if not st["manual_override"]:
                        if _cue_needs_shorten(b_ms, allow_w, syl_now, coh_ok, batch_round):
                            direction = "shorten"
                            group_needs_action = True
                        elif local_issues[pos]:
                            direction = "coherence"

                    t_syl = _compute_cue_target_syl(
                        st,
                        direction,
                        batch_round,
                        voice_sps=voice_sps,
                        min_fill_ratio=min_fill_ratio,
                        comfort_tempo=comfort_tempo,
                    )
                    if t_syl is None:
                        t_syl = syl_now
                    cue_payloads.append(
                        {
                            "id": st["cid"],
                            "en_clean": st["en_clean"],
                            "zh_current": st["best_zh"],
                            "original_target": st["best_zh"],
                            "locked": bool(st["manual_override"]),
                            "direction": direction,
                            "measured_ms": b_ms,
                            "base_ms": base_w,
                            "allowed_ms": allow_w,
                            "target_syl": t_syl,
                        }
                    )

                cross_indices: set[int] = set()
                for pos, (st, request) in enumerate(zip(g_states, cue_payloads)):
                    seam = any(i.startswith(("boundary_duplicate:", "adjacent_duplicate:")) for i in local_issues[pos])
                    at_floor = request["direction"] == "shorten" and count_spoken_syllables(st["best_zh"]) <= _min_shorten_syllables(st["allowed_ms"])
                    if seam:
                        cross_indices.add(pos)
                    if at_floor:
                        cross_indices.update(i for i in (pos - 1, pos, pos + 1) if 0 <= i < len(g_states))
                for pos, request in enumerate(cue_payloads):
                    request["mutable"] = not request["locked"] and (request["direction"] != "ok" or pos in cross_indices)

                if not group_needs_action:
                    continue

                prev_group_zh = " ".join(s["best_zh"] for s in groups[g_idx - 1]) if g_idx > 0 else ""
                next_group_zh = (
                    " ".join(s["best_zh"] for s in groups[g_idx + 1]) if g_idx + 1 < len(groups) else ""
                )
                g_req = {
                    "sentence_id": g_states[0]["sentence_id"],
                    "prev_group_zh": prev_group_zh,
                    "next_group_zh": next_group_zh,
                    "prev_group_en": (groups[g_idx - 1][-1]["text_en"] if g_idx > 0 else ""),
                    "next_group_en": (groups[g_idx + 1][0]["text_en"] if g_idx + 1 < len(groups) else ""),
                    "coherence_issues": coh_issues,
                    "cues": cue_payloads,
                }
                flagged_groups.append(g_req)
                flagged_group_refs.append((g_req, g_states, coh_ok))

            if not flagged_groups:
                break

            has_custom_low_risk_fallback = (
                fallback_config is not None
                and (fallback_config.model != HOMURA_MODEL or fallback_config.base_url != INDEX_API_URL)
            )
            low_risk_kwargs: dict[str, Any] = (
                {"low_risk_config": fallback_config} if has_custom_low_risk_fallback else {}
            )
            rewrites = {}
            for g_req, g_states, _ in flagged_group_refs:
                g_idx, _ = group_idx_by_cid[g_states[0]["cid"]]
                budget = budgets[g_idx]
                if not budget.take():
                    continue
                try:
                    rewrites.update(rewrite_groups([g_req], glossary=glossary,
                        glossary_data=eff_glossary_data, tone=active_tone,
                        tier2_config=budget.config(tier2_config), tracker=tracker,
                        **({"low_risk_config": budget.config(fallback_config)} if low_risk_kwargs else {})))
                except (ConfigError, LLMRequestRejectedError):
                    raise
                except Exception as exc:
                    for c_req, st in zip(g_req["cues"], g_states):
                        if c_req["direction"] != "ok" and not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": "",
                                    "accepted": False,
                                    "reason": f"tier2_error:{str(exc)[:180]}",
                                }
                            )

            valid_group_cands: list[tuple[dict[str, Any], list[dict[str, Any]], list[str], GroupReviewOutcome | None]] = []
            texts_to_synth: list[tuple[dict, str]] = []

            for g_req, g_states, orig_coh_ok in flagged_group_refs:
                locked_violated = False
                cand_zhs: list[str] = []
                for st, c_req in zip(g_states, g_req["cues"]):
                    cid = st["cid"]
                    ret_zh = rewrites.get(cid)
                    if isinstance(ret_zh, dict):
                        ret_zh = ret_zh.get("zh") if ret_zh.get("original_target") == st["best_zh"] else None
                    if c_req["original_target"] != st["best_zh"] or not c_req["mutable"]:
                        ret_zh = None
                    if st["manual_override"]:
                        if ret_zh is not None and ret_zh != st["best_zh"]:
                            locked_violated = True
                            break
                        cand_zhs.append(st["best_zh"])
                    else:
                        cand_zhs.append(ret_zh if ret_zh else st["best_zh"])

                if locked_violated:
                    for c_req, st in zip(g_req["cues"], g_states):
                        if not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": rewrites.get(st["cid"], ""),
                                    "accepted": False,
                                    "reason": "locked_cue_altered",
                                }
                            )
                    continue

                if not any(st["cid"] in rewrites for st in g_states if not st["manual_override"]):
                    for c_req, st in zip(g_req["cues"], g_states):
                        if not st["manual_override"]:
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": "",
                                    "accepted": False,
                                    "reason": "tier2_no_rewrite_returned",
                                }
                            )
                    continue

                if all(cz == st["best_zh"] for cz, st in zip(cand_zhs, g_states)):
                    continue

                reviewed_texts, semantic_outcome = review_candidate(g_states, cand_zhs)
                if reviewed_texts is None:
                    for st, text in zip(g_states, cand_zhs):
                        st["rewrite_history"].append({"round": batch_round + 1,
                            "provider": f"tier2:{tier2_config.model}", "candidate_zh": text,
                            "accepted": False, "reason": "semantic_review:" + semantic_outcome.status})
                    continue
                cand_zhs = reviewed_texts
                if any(not request["mutable"] and text != st["best_zh"]
                       for request, st, text in zip(g_req["cues"], g_states, cand_zhs)):
                    continue

                # Pre-TTS syllable feasibility gate: reject candidates moving in the wrong syllable direction
                if orig_coh_ok:
                    changed_dirs = {
                        str(c_req["direction"])
                        for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs)
                        if not st["manual_override"] and (cz != st["best_zh"] or c_req["direction"] != "ok")
                    } - {"ok"}
                    if changed_dirs in ({"shorten"}, {"expand"}):
                        sole_dir = next(iter(changed_dirs))
                        cur_total_syl = sum(
                            count_spoken_syllables(st["best_zh"])
                            for st in g_states
                            if not st["manual_override"]
                        )
                        cand_total_syl = sum(
                            count_spoken_syllables(cz)
                            for cz, st in zip(cand_zhs, g_states)
                            if not st["manual_override"]
                        )
                        wrong_dir = (
                            (sole_dir == "shorten" and cand_total_syl > cur_total_syl)
                            or (sole_dir == "expand" and cand_total_syl < cur_total_syl)
                        )
                        if wrong_dir:
                            for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs):
                                if not st["manual_override"] and (cz != st["best_zh"] or c_req["direction"] != "ok"):
                                    st["rewrite_history"].append(
                                        {
                                            "round": batch_round + 1,
                                            "provider": f"tier2:{tier2_config.model}",
                                            "direction": c_req["direction"],
                                            "target_syllables": c_req["target_syl"],
                                            "candidate_zh": cz,
                                            "accepted": False,
                                            "reason": "candidate_syllable_regression",
                                        }
                                    )
                            continue

                coh_ok, coh_issues = _check_group(g_states, cand_zhs, use_ref=True)
                if not coh_ok:
                    for c_req, st, cz in zip(g_req["cues"], g_states, cand_zhs):
                        if cz != st["best_zh"] or c_req["direction"] != "ok":
                            st["rewrite_history"].append(
                                {
                                    "round": batch_round + 1,
                                    "provider": f"tier2:{tier2_config.model}",
                                    "direction": c_req["direction"],
                                    "target_syllables": c_req["target_syl"],
                                    "candidate_zh": cz,
                                    "accepted": False,
                                    "reason": ",".join(coh_issues),
                                }
                            )
                    continue

                valid_group_cands.append((g_req, g_states, cand_zhs, semantic_outcome))
                for cz, st in zip(cand_zhs, g_states):
                    if cz != st["best_zh"]:
                        g_idx, _ = group_idx_by_cid[st["cid"]]
                        if budgets[g_idx].remaining() > 0:
                            texts_to_synth.append((st["cue"], cz))

            cand_tts_map = synthesize_for_cues(texts_to_synth) if texts_to_synth else {}

            for g_req, g_states, cand_zhs, semantic_outcome in valid_group_cands:
                if any(cz != st["best_zh"] and (cue_route(st["cue"]), cz) not in cand_tts_map
                       for cz, st in zip(cand_zhs, g_states)):
                    continue
                cur_score = _group_fit_score(g_states)
                cand_states: list[dict[str, Any]] = []
                for st, cz in zip(g_states, cand_zhs):
                    cloned = dict(st)
                    if cz != st["best_zh"]:
                        c_res = cand_tts_map[(cue_route(st["cue"]), cz)]
                        cloned["best_zh"] = cz
                        cloned["best_res"] = c_res
                        cloned["best_ms"] = c_res.duration_ms
                    cand_states.append(cloned)

                slide_boundaries(cand_states)
                cand_score = _group_fit_score(cand_states)
                accepted_group = cand_score > cur_score

                for c_req, st, cl in zip(g_req["cues"], g_states, cand_states):
                    changed = cl["best_zh"] != st["best_zh"]
                    if changed or c_req["direction"] != "ok":
                        st["rewrite_history"].append(
                            {
                                "round": batch_round + 1,
                                "provider": f"tier2:{tier2_config.model}",
                                "direction": c_req["direction"],
                                "target_syllables": c_req["target_syl"],
                                "candidate_zh": cl["best_zh"],
                                "measured_ms": cl["best_ms"],
                                "ratio": round(cl["best_ms"] / max(1, cl["allowed_ms"]), 3),
                                "fill_ratio": round(cl["best_ms"] / max(1, cl["base_window_ms"]), 3),
                                "accepted": accepted_group,
                                **({} if accepted_group else {"reason": "no_group_improvement"}),
                            }
                        )

                if accepted_group:
                    for c_req, st, cl in zip(g_req["cues"], g_states, cand_states):
                        changed = cl["best_zh"] != st["best_zh"]
                        st["start_ms"] = cl["start_ms"]
                        st["end_ms"] = cl["end_ms"]
                        st["base_window_ms"] = cl["base_window_ms"]
                        st["allowed_ms"] = cl["allowed_ms"]
                        st["allowed_window_ms"] = cl["allowed_window_ms"]
                        st["boundary_slid_ms"] = cl["boundary_slid_ms"]
                        if changed:
                            st["best_zh"] = cl["best_zh"]
                            st["best_res"] = cl["best_res"]
                            st["best_ms"] = cl["best_ms"]
                            st["used_homura"] = True
                            st["homura_direction"] = c_req["direction"]
                            st["rewrite_provider"] = f"tier2:{tier2_config.model}"
                    if semantic_outcome is not None:
                        for st in g_states:
                            st["cue"]["semantic_review"] = asdict(semantic_outcome)

    fallback_provider = "homura-9b"
    if fallback_config is not None and (
        fallback_config.model != HOMURA_MODEL or fallback_config.base_url != INDEX_API_URL
    ):
        fallback_provider = f"fallback:{fallback_config.model}"

    # Phase 2B: Free Index-Homura-9B fallback (only when Tier-2 wasn't configured, or for any stubborn cue still > max_tempo)
    for flat_idx, st in enumerate(states):
        if st["manual_override"] or max_rewrites <= 0:
            continue
        g_idx, pos_in_group = group_idx_by_cid[st["cid"]]
        g_states = groups[g_idx]
        budget = budgets[g_idx]
        if budget.stop_reason or not timing_rewrite_enabled:
            continue
        base_w = st["base_window_ms"]
        allow_w = st["allowed_ms"]
        coh_ok_fb, _ = _check_group(g_states, use_ref=False)
        syl_now_fb = count_spoken_syllables(st["best_zh"])
        is_shorten_fallback_no_t2 = _cue_needs_shorten(
            st["best_ms"], allow_w, syl_now_fb, coh_ok_fb, 0
        )
        need_fallback = (
            tier2_config is None and is_shorten_fallback_no_t2
        ) or (tier2_config is not None and st["best_ms"] > allow_w * max_tempo)
        if not need_fallback:
            continue

        prev_zh = states[flat_idx - 1]["best_zh"] if flat_idx > 0 else ""
        next_zh = states[flat_idx + 1]["best_zh"] if flat_idx + 1 < len(states) else ""

        def _try_commit_homura(cand_zh: str, direction: str, target_syl: int) -> tuple[bool, int]:
            candidate_key = (g_idx, tuple(cand_zh if i == pos_in_group else s["best_zh"]
                                          for i, s in enumerate(g_states)))
            if cand_zh == st["best_zh"] or candidate_key in fallback_candidates:
                return False, st["best_ms"]
            fallback_candidates.add(candidate_key)
            if len(g_states) == 1:
                ok_sem, sem_issues = check_semantic_integrity_fn(
                    st["en_clean"],
                    st["zh_initial"],
                    cand_zh,
                    target_syllables=target_syl,
                    direction=direction,
                    glossary_data=eff_glossary_data,
                    tone=active_tone,
                    source_window_ms=st["orig_end_ms"] - st["orig_start_ms"],
                )
                if not ok_sem:
                    st["rewrite_history"].append(
                        {
                            "round": len(st["rewrite_history"]) + 1,
                            "provider": fallback_provider,
                            "direction": direction,
                            "target_syllables": target_syl,
                            "candidate_zh": cand_zh,
                            "accepted": False,
                            "reason": ",".join(sem_issues),
                        }
                    )
                    return False, st["best_ms"]
            cand_group_zhs = [cand_zh if i == pos_in_group else s["best_zh"] for i, s in enumerate(g_states)]
            reviewed_texts, semantic_outcome = review_candidate(g_states, cand_group_zhs)
            if reviewed_texts is None or any(text != s["best_zh"] for i, (text, s) in enumerate(zip(reviewed_texts, g_states)) if i != pos_in_group):
                st["rewrite_history"].append({"round": len(st["rewrite_history"]) + 1,
                    "provider": fallback_provider, "candidate_zh": cand_zh,
                    "accepted": False, "reason": "semantic_review_failed_or_changed_sibling"})
                return False, st["best_ms"]
            cand_zh = reviewed_texts[pos_in_group]
            cand_group_zhs = reviewed_texts
            ok_coh, coh_issues = _check_group(g_states, cand_group_zhs, use_ref=True)
            if not ok_coh:
                st["rewrite_history"].append(
                    {
                        "round": len(st["rewrite_history"]) + 1,
                        "provider": fallback_provider,
                        "direction": direction,
                        "target_syllables": target_syl,
                        "candidate_zh": cand_zh,
                        "accepted": False,
                        "reason": ",".join(coh_issues),
                    }
                )
                return False, st["best_ms"]

            if budget.remaining() <= 0:
                budget.stop_reason = "rewrite_budget_exhausted"
                return False, st["best_ms"]
            cand_res = synthesize_for_cues([(st["cue"], cand_zh)])[(cue_route(st["cue"]), cand_zh)]
            cand_ms = cand_res.duration_ms
            cur_score = _group_fit_score(g_states)
            cand_states = [dict(s) for s in g_states]
            cand_states[pos_in_group]["best_zh"] = cand_zh
            cand_states[pos_in_group]["best_res"] = cand_res
            cand_states[pos_in_group]["best_ms"] = cand_ms
            slide_boundaries(cand_states)
            improved = _group_fit_score(cand_states) > cur_score
            st["rewrite_history"].append(
                {
                    "round": len(st["rewrite_history"]) + 1,
                    "provider": fallback_provider,
                    "direction": direction,
                    "target_syllables": target_syl,
                    "candidate_zh": cand_zh,
                    "measured_ms": cand_ms,
                    "ratio": round(cand_ms / max(1, cand_states[pos_in_group]["allowed_ms"]), 3),
                    "fill_ratio": round(cand_ms / max(1, cand_states[pos_in_group]["base_window_ms"]), 3),
                    "accepted": improved,
                }
            )
            if improved:
                if semantic_outcome is not None:
                    for s in g_states:
                        s["cue"]["semantic_review"] = asdict(semantic_outcome)
                for orig_s, cl_s in zip(g_states, cand_states):
                    orig_s["start_ms"] = cl_s["start_ms"]
                    orig_s["end_ms"] = cl_s["end_ms"]
                    orig_s["base_window_ms"] = cl_s["base_window_ms"]
                    orig_s["allowed_ms"] = cl_s["allowed_ms"]
                    orig_s["allowed_window_ms"] = cl_s["allowed_window_ms"]
                    orig_s["boundary_slid_ms"] = cl_s["boundary_slid_ms"]
                st["best_zh"] = cand_zh
                st["best_res"] = cand_res
                st["best_ms"] = cand_ms
                st["used_homura"] = True
                st["homura_direction"] = direction
                st["rewrite_provider"] = fallback_provider
            return improved, cand_ms

        if st["best_ms"] > allow_w * comfort_tempo:
            cur_zh = st["best_zh"]
            cur_ms = st["best_ms"]
            min_good_ms = base_w * min_fill_ratio
            max_good_ms = allow_w * comfort_tempo
            rounds = 1 if tier2_config is not None else max_rewrites
            factors = [0.94, 0.86]
            for r_idx in range(rounds):
                syl_now = count_spoken_syllables(cur_zh)
                min_floor = _min_shorten_syllables(allow_w)
                if syl_now <= min_floor and (cur_ms <= allow_w * max_tempo or r_idx > 0):
                    break
                rate_sps = max(2.5, syl_now / max(0.3, cur_ms / 1000.0))
                target_ms = allow_w * (
                    factors[min(r_idx, len(factors) - 1)] if cur_ms >= min_good_ms else 0.94
                )
                raw_target = rate_sps * (target_ms / 1000.0)
                calc_syl = int(math.floor(raw_target)) if allow_w < 750 else int(round(raw_target))
                target_syl = max(min_floor, calc_syl)
                if cur_ms > max_good_ms and target_syl >= syl_now:
                    if syl_now > min_floor:
                        step = 1 if syl_now <= 4 else 2
                        target_syl = max(min_floor, syl_now - step)
                    else:
                        target_syl = syl_now

                if not budget.take():
                    break
                cand_zh = rewrite_single(
                    text_en=st["en_clean"],
                    zh_initial=st["zh_initial"],
                    target_syllables=target_syl,
                    glossary=glossary,
                    glossary_data=eff_glossary_data,
                    direction="shorten",
                    fallback_config=budget.config(fallback_config or LLMConfig(model=HOMURA_MODEL)),
                    prev_zh=prev_zh,
                    next_zh=next_zh,
                    tracker=tracker,
                )
                _, cand_ms = _try_commit_homura(cand_zh, "shorten", target_syl)
                cur_zh, cur_ms = cand_zh, cand_ms
                base_w = st["base_window_ms"]
                allow_w = st["allowed_ms"]
                if base_w * min_fill_ratio <= st["best_ms"] <= allow_w * comfort_tempo:
                    break
    # Final group coherence & tiered terminology audit (used for honest needs_review + soft warnings)
    final_group_coherence: dict[int, tuple[bool, list[str]]] = {}
    final_group_soft_warnings: dict[int, list[dict[str, Any]]] = {}
    for g_idx, g_states in enumerate(groups):
        final_group_coherence[g_idx] = _check_group(g_states, use_ref=False)
        t_audit = audit_group_terminology_fn(
            [s["en_clean"] for s in g_states],
            [s["best_zh"] for s in g_states],
            eff_glossary_data,
        )
        final_group_soft_warnings[g_idx] = list(t_audit.get("soft_warning_details") or [])

    # Phase 3: Parallel pitch-preserving FFmpeg rubberband (0.88x ~ 1.18x) & finalize cue metadata in exact order
    phase3_plans: list[dict[str, Any]] = []
    rb_jobs: list[tuple[int, Path, Path, float]] = []

    for idx, st in enumerate(states):
        cid = st["cid"]
        base_window_ms = st["base_window_ms"]
        allowed_ms = st["allowed_ms"]
        best_res = st["best_res"]
        best_ms = st["best_ms"]
        g_idx, _ = group_idx_by_cid[st["cid"]]
        budget = budgets[g_idx]
        st["cue"]["timing_adaptation"] = {
            "policy": FIXED_TEXT_TIMING_POLICY,
            "text_changed": st["best_zh"] != st["zh_initial"],
            "state": "cannot_fit" if best_ms > allowed_ms * max_tempo else "fixed_text",
            "stop_reason": budget.stop_reason,
            "calls_used": rewrite_call_budget - budget.calls_left,
            "call_budget": rewrite_call_budget,
            "budget_seconds": rewrite_budget_seconds,
            "inflight_cancellation": False,
        }

        applied_tempo = 1.0
        needs_rb = False
        final_wav = synced_dir / f"cue_{cid:04d}.wav"

        if best_ms > allowed_ms:
            rb_pad_ms = min(10, max(4, int(round(allowed_ms * 0.002))))
            target_fit_ms = max(1, allowed_ms - rb_pad_ms)
            needed = max(1.002, best_ms / target_fit_ms)
            cand_tempo = min(needed, max_tempo)
            if cand_tempo > 1.001:
                applied_tempo = cand_tempo
                needs_rb = True

        if needs_rb:
            rb_jobs.append((idx, best_res.wav_path, final_wav, applied_tempo))
        else:
            final_wav.write_bytes(best_res.wav_path.read_bytes())

        phase3_plans.append(
            {
                "st": st,
                "final_wav": final_wav,
                "applied_tempo": applied_tempo,
                "needs_rb": needs_rb,
            }
        )

    rb_durations: dict[int, int] = {}
    if rb_jobs:
        rb_workers = min(4, os.cpu_count() or 2)

        def _run_rb_job(job: tuple[int, Path, Path, float]) -> tuple[int, int]:
            j_idx, in_w, out_w, tempo = job
            _, out_ms = eff_rubberband(in_w, out_w, tempo)
            return j_idx, out_ms

        with ThreadPoolExecutor(max_workers=rb_workers) as rb_exec:
            for j_idx, out_ms in rb_exec.map(_run_rb_job, rb_jobs):
                rb_durations[j_idx] = out_ms

    for idx, plan in enumerate(phase3_plans):
        st = plan["st"]
        actual_ms = rb_durations.get(idx, st["best_ms"])
        st["cue"]["timing_adaptation"].update(
            state="cannot_fit" if actual_ms > st["allowed_ms"] else "fixed_text",
            output_ms=actual_ms,
        )

    synced_cues: list[dict[str, Any]] = []
    for idx, plan in enumerate(phase3_plans):
        st = plan["st"]
        cue = st["cue"]
        base_window_ms = st["base_window_ms"]
        allowed_ms = st["allowed_ms"]
        en_clean = st["en_clean"]
        zh_draft = st["zh_draft"]
        zh_initial = st["zh_initial"]
        best_zh = st["best_zh"]
        best_res = st["best_res"]
        best_ms = st["best_ms"]
        init_ms = st["init_ms"]
        manual_override = st["manual_override"]
        used_homura = st["used_homura"]
        homura_direction = st["homura_direction"]
        rewrite_history = st["rewrite_history"]
        final_wav = plan["final_wav"]
        applied_tempo = plan["applied_tempo"]

        if plan["needs_rb"]:
            final_ms = rb_durations[idx]
            rel_boundaries = _scale_word_boundaries(best_res.word_boundaries, applied_tempo, final_ms)
        else:
            final_ms = best_ms
            rel_boundaries = list(best_res.word_boundaries)

        g_idx, _ = group_idx_by_cid[st["cid"]]
        grp_coh_ok, grp_coh_issues = final_group_coherence[g_idx]
        local_coh_issues = _cue_issues(groups[g_idx], grp_coh_issues)[group_idx_by_cid[st["cid"]][1]]
        grp_soft_warnings = list(final_group_soft_warnings.get(g_idx) or [])

        fill_ratio = round(final_ms / max(1, base_window_ms), 3)
        underflow_ms = max(0, base_window_ms - final_ms)
        timing_underflow = bool(fill_ratio < 0.82 and underflow_ms > 500)
        timing_overflow = bool(
            final_ms > allowed_ms + 80 or (best_ms / max(1, allowed_ms)) > max_tempo + 0.02
        )

        tempo_fast = applied_tempo > 1.001
        tempo_slow = applied_tempo < 0.99
        if manual_override:
            status = "manual"
        elif timing_overflow:
            status = "overflow"
        elif timing_underflow:
            status = "underflow"
        elif used_homura and (tempo_fast or tempo_slow):
            status = "homura+tempo"
        elif used_homura and homura_direction == "expand":
            status = "homura-expand"
        elif used_homura:
            status = "homura-short"
        elif tempo_fast:
            status = "tempo-fast"
        elif tempo_slow:
            status = "tempo-slow"
        else:
            status = "natural"

        item = dict(cue)
        item.update(
            {
                "start_ms": st["start_ms"],
                "end_ms": st["end_ms"],
                "orig_start_ms": st["orig_start_ms"],
                "orig_end_ms": st["orig_end_ms"],
                "base_window_ms": base_window_ms,
                "allowed_window_ms": allowed_ms,
                "sentence_id": st["sentence_id"],
                "group_index": st["group_index"],
                "group_size": st["group_size"],
                "group_start_ms": st["group_start_ms"],
                "group_end_ms": st["group_end_ms"],
                "boundary_movable_after": st["boundary_movable_after"],
                "boundary_slid_ms": st["boundary_slid_ms"],
                "agent_timing_repaired": bool(st.get("agent_timing_repaired")),
                "en_clean": en_clean,
                "zh_draft": zh_draft,
                "zh_initial": zh_initial,
                "final_zh": best_zh,
                "initial_tts_ms": init_ms,
                "pre_tempo_ms": best_ms,
                "applied_tempo": round(applied_tempo, 3),
                "final_tts_ms": final_ms,
                "sync_ratio": round(final_ms / max(1, allowed_ms), 3),
                "fill_ratio": fill_ratio,
                "underflow_ms": underflow_ms,
                "used_homura": used_homura,
                "homura_direction": homura_direction,
                "rewrite_provider": st["rewrite_provider"],
                "manual_override": manual_override,
                "human_locked": bool(
                    cue.get("human_locked") or (editable_overrides or {}).get(st["cid"], {}).get("human_locked")
                ),
                "speaker_id": cue.get("speaker_id"),
                "rewrite_rounds": len(rewrite_history),
                "rewrite_history": rewrite_history,
                "timing_underflow": timing_underflow,
                "timing_overflow": timing_overflow,
                "group_coherence_ok": grp_coh_ok,
                "group_coherence_issues": list(grp_coh_issues),
                "cue_coherence_issues": local_coh_issues,
                "term_soft_warnings": grp_soft_warnings,
                "needs_review": False,
                "infeasible_reason": "",
                "sync_status": status,
                "leading_trim_ms": best_res.leading_trim_ms,
                "tts_provider": cue_adapter(cue).provider_name,
                "tts_voice": cue_voice(cue),
                "final_wav": str(final_wav),
                "_rel_word_boundaries": rel_boundaries,
            }
        )
        synced_cues.append(item)

    # 4. Validate complete, sample-exact placements before writing the master.
    total_samples = int(round(chunk_duration_ms * SAMPLE_RATE / 1000.0))
    placements = _plan_final_placements(synced_cues, total_samples, max_slide_ms)
    placement_failed = False
    for cue, placement in zip(synced_cues, placements):
        start_idx, samples = placement["start"], placement["samples"]
        end_idx = start_idx + len(samples)
        desired_start_ms = int(round(start_idx * 1000.0 / SAMPLE_RATE))
        actual_end_ms = int(round(end_idx * 1000.0 / SAMPLE_RATE))
        final_ms = int(round(len(samples) * 1000.0 / SAMPLE_RATE))
        cue["final_tts_ms"] = final_ms
        cue["timing_adaptation"].update(
            output_ms=final_ms,
            state="cannot_fit" if final_ms > cue["allowed_window_ms"] else "fixed_text",
        )
        cue["sync_ratio"] = round(final_ms / max(1, cue["allowed_window_ms"]), 3)
        cue["fill_ratio"] = round(final_ms / max(1, cue["base_window_ms"]), 3)
        cue["underflow_ms"] = max(0, cue["base_window_ms"] - final_ms)
        cue["timing_underflow"] = bool(cue["fill_ratio"] < 0.82 and cue["underflow_ms"] > 500)
        cue["timing_overflow"] = bool(final_ms > cue["allowed_window_ms"] + 80 or
            cue["pre_tempo_ms"] / max(1, cue["allowed_window_ms"]) > max_tempo + 0.02)

        rel_wbs = cue.pop("_rel_word_boundaries", [])
        abs_wbs: list[dict[str, Any]] = []
        for wb in rel_wbs:
            wb_s = max(desired_start_ms, min(actual_end_ms, desired_start_ms + int(wb["start_ms"])))
            wb_e = max(wb_s, min(actual_end_ms, desired_start_ms + int(wb["end_ms"])))
            abs_wbs.append(
                {
                    "text": wb["text"],
                    "start_ms": wb_s,
                    "end_ms": wb_e,
                    "duration_ms": max(0, wb_e - wb_s),
                }
            )

        cue["word_boundaries"] = abs_wbs
        cue["actual_start_ms"] = desired_start_ms
        cue["actual_end_ms"] = actual_end_ms
        cue["actual_start_sample"] = start_idx
        cue["actual_end_sample"] = end_idx
        cue["center_offset_ms"] = placement["center_offset_ms"]
        cue["micro_shift_ms"] = desired_start_ms - int(cue["start_ms"]) - placement["center_offset_ms"]
        cue["overlap_ms"] = placement["overlap_ms"]
        cue["overlap_cue_ids"] = placement["overlap_cue_ids"]
        cue["truncated_tail_ms"] = 0
        cue["tail_overflow_ms"] = int(math.ceil(max(0, end_idx - total_samples) * 1000.0 / SAMPLE_RATE))
        cue["silent_tail_trimmed_samples"] = placement["silent_tail_trimmed_samples"]
        cue["placement_status"] = "failed" if placement["reasons"] else "placed"
        placement_failed |= bool(placement["reasons"])

        # Honest needs_review signaling (never fake green via >max_tempo speedup or silent clipping)
        reasons: list[str] = []
        if cue["timing_overflow"]:
            reasons.append(f"overflow:{cue['pre_tempo_ms']}ms>{cue['allowed_window_ms']}ms@{max_tempo:.2f}x")
        if cue["timing_underflow"]:
            reasons.append(f"underflow:{cue['fill_ratio'] * 100:.0f}%(-{cue['underflow_ms']}ms)")
        reasons.extend(placement["reasons"])
        if cue["cue_coherence_issues"]:
            issues = cue["cue_coherence_issues"]
            reasons.append(f"coherence:{','.join(issues[:3])}")
        semantic_status = (cue.get("semantic_review") or {}).get("status")
        semantic_needs_review = semantic_status in ("source_uncertain", "request_failure")
        if semantic_needs_review:
            reasons.append("semantic_review:" + semantic_status)
        needs_review = bool(placement["reasons"] or semantic_needs_review or
            ((not cue["manual_override"]) and len(reasons) > 0))
        cue["needs_review"] = needs_review
        cue["infeasible_reason"] = "; ".join(reasons) if needs_review else ""
        if needs_review:
            cue["sync_status"] = "needs_review"

    master_wav = chunk_dir / "dub_master.wav"
    write_json(chunk_dir / "synced_cues.json", synced_cues)
    write_json(chunk_dir / "semantic_review.json", {"policy": SEMANTIC_REVIEW_POLICY, "reviews": semantic_reports})
    if placement_failed:
        master_wav.unlink(missing_ok=True)
        affected = [int(c["id"]) for c in synced_cues if c["placement_status"] == "failed"]
        raise RuntimeError(f"Audio placement failed for cue IDs {affected}; complete cue WAVs preserved")

    canvas = np.zeros(total_samples, dtype=np.float32)
    fade_samples = int(round(0.006 * SAMPLE_RATE))
    for placement in placements:
        start_idx, samples = placement["start"], placement["samples"]
        if len(samples) > fade_samples * 2:
            samples = samples.copy()
            ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
            samples[:fade_samples] *= ramp
            samples[-fade_samples:] *= ramp[::-1]
        canvas[start_idx:start_idx + len(samples)] = samples
    _write_stereo_s16(master_wav, canvas)
    return synced_cues, master_wav


def _plan_final_placements(cues: list[dict[str, Any]], total_samples: int, max_slide_ms: int) -> list[dict[str, Any]]:
    """Bound full PCM intervals, solve the ordered plan, then audit every interval."""
    def sample(ms: int) -> int:
        return int(round(ms * SAMPLE_RATE / 1000.0))

    placements: list[dict[str, Any]] = []
    for i, cue in enumerate(cues):
        samples = _read_mono_f32(Path(cue["final_wav"]))
        base = sample(int(cue["start_ms"]))
        locked = bool(cue["manual_override"] or cue.get("human_locked") or cue.get("locked"))
        earliest = max(0, sample(int(cue["group_start_ms"])), base - sample(min(350, max(0, max_slide_ms))))
        if i > 0:
            prev_cue = cues[i - 1]
            movable_before = (prev_cue["sentence_id"] == cue["sentence_id"]
                and prev_cue["boundary_movable_after"] and not locked
                and not prev_cue["manual_override"] and not prev_cue.get("human_locked") and not prev_cue.get("locked"))
            if not movable_before:
                earliest = max(earliest, sample(int(prev_cue["end_ms"])))
        right = min(total_samples, sample(int(cue["group_end_ms"])))
        if i + 1 < len(cues):
            nxt = cues[i + 1]
            movable = (cue["sentence_id"] == nxt["sentence_id"] and cue["boundary_movable_after"]
                and not locked and not nxt["manual_override"] and not nxt.get("human_locked") and not nxt.get("locked"))
            if not movable:
                right = min(right, sample(int(nxt["start_ms"])))
        for name in ("scene_end_ms", "scene_boundary_ms"):
            if cue.get(name) is not None:
                right = min(right, sample(int(cue[name])))
        if cue.get("scene_start_ms") is not None:
            earliest = max(earliest, sample(int(cue["scene_start_ms"])))
        if locked:
            earliest = max(earliest, base)

        # Only exact digital silence may be discarded; quiet speech is retained.
        capacity = max(0, right - earliest)
        trim = 0
        if len(samples) > capacity and not np.any(samples[capacity:]):
            trim = len(samples) - capacity
            samples = samples[:capacity]
        latest = min(base + sample(min(250, max(0, max_slide_ms))), right - len(samples))
        if locked:
            latest = min(base, latest)
        final_ms = len(samples) * 1000.0 / SAMPLE_RATE
        center = 0 if locked else max(0, min(int((int(cue["base_window_ms"]) - final_ms) * .35), 260))
        desired = base + sample(center)
        placements.append({"samples": samples, "earliest": earliest, "latest": latest,
            "right": right, "desired": desired, "start": desired, "center_offset_ms": center,
            "locked": locked, "silent_tail_trimmed_samples": trim,
            "overlap_ms": 0, "overlap_cue_ids": [], "reasons": []})

    # Backward limits reserve enough room for every following cue. Forward choice
    # stays near the source clock, with bounded pullback and forward movement.
    latest = [p["latest"] for p in placements]
    for i in range(len(placements) - 2, -1, -1):
        latest[i] = min(latest[i], latest[i + 1] - len(placements[i]["samples"]))
    previous_end = 0
    starts: list[int] = []
    for p, upper in zip(placements, latest):
        lower = max(previous_end, p["earliest"])
        if lower > upper:
            starts = []
            break
        start = max(lower, min(p["desired"], upper))
        starts.append(start)
        previous_end = start + len(p["samples"])
    if len(starts) == len(placements):
        for p, start in zip(placements, starts):
            p["start"] = start
    else:
        # A failed plan describes full proposed audio, never a clipped substitute.
        for p in placements:
            p["start"] = p["desired"] if p["locked"] else max(p["earliest"],
                min(p["desired"], max(p["earliest"], p["latest"])))

    for i, p in enumerate(placements):
        start, end = p["start"], p["start"] + len(p["samples"])
        if start < 0 or start < p["earliest"] or start > p["latest"] or end > p["right"]:
            p["reasons"].append(f"placement_boundary:cue={cues[i]['id']},end_sample={end},limit_sample={p['right']}")
        if end > total_samples:
            p["reasons"].append(f"tail_overflow:{int(math.ceil((end - total_samples) * 1000.0 / SAMPLE_RATE))}ms")
        for j in range(i):
            prev = placements[j]
            overlap = max(0, min(end, prev["start"] + len(prev["samples"])) - max(start, prev["start"]))
            if not overlap:
                continue
            ms = int(math.ceil(overlap * 1000.0 / SAMPLE_RATE))
            for left, other in ((p, j), (prev, i)):
                left["overlap_ms"] = max(left["overlap_ms"], ms)
                left["overlap_cue_ids"].append(int(cues[other]["id"]))
                left["reasons"].append(f"overlap:{ms}ms:cue={cues[other]['id']}")
    return placements


__all__ = [
    "SyncRewriteHooks",
    "sync_cues_and_assemble",
]
