"""Compatibility delegation facade over yt2bili_proto.glossary, llm, and translation."""

from __future__ import annotations

import time
import urllib.error
import urllib.request
from typing import Any

from .config import (
    ENV_LLM_API_KEY,
    ENV_LLM_BASE_URL,
    ENV_LLM_MODEL,
    ENV_TIER2_API_KEY,
    ENV_TIER2_BASE_URL,
    ENV_TIER2_MODEL,
    HOMURA_MODEL,
    INDEX_API_URL,
    INDEX_CALL_DEFAULTS,
    INDEX_USER_AGENT,
    TRANSLATE_MODEL,
    ConfigError,
    LLMConfig,
    LLMRequestRejectedError,
    StageLLMParams,
    detect_thinking_protocol,
    resolve_fallback_config,
    resolve_llm_config,
    resolve_stage_params,
    resolve_thinking_payload,
    resolve_tier2_config,
    sanitize_llm_config_for_report,
    sanitize_llm_error,
    stage_call_kwargs,
    validate_extra_body,
)
from .glossary import (
    GENERIC_CONCEPT_TARGETS,
    GLOSSARY_SCHEMA_V,
    GlossaryPack,
    GlossaryPackEntry,
    GlossaryPackError,
    PromotionConflict,
    PromotionItem,
    PromotionPlan,
    _apply_term_classification_decisions,
    _canonical_phrase_key,
    _canonical_sing_word,
    _clamp_term_note,
    _clean_glossary_value,
    _compile_phrase_matcher,
    _english_word_plural_regex,
    _format_glossary_lines,
    _infer_term_policy,
    _infer_term_strictness,
    _iter_glossary_entries,
    _norm_term_key,
    _normalize_chunks_cues_input,
    _record_term_conflict,
    _strip_edge_punct,
    _target_present_in_zh,
    apply_glossary_promotion,
    audit_group_terminology,
    base_keep_acronyms,
    base_keep_terms,
    check_group_terminology,
    check_untranslated_generic_concepts,
    compose_glossary_packs,
    compute_glossary_fingerprint,
    compute_pass0_build_identity,
    ensure_glossary_schema,
    filter_atomic_glossary,
    format_glossary_for_text,
    is_glossary_frozen_for_range,
    list_available_glossary_packs,
    literal_text_spans,
    load_glossary_pack,
    match_terms_in_text,
    plan_glossary_promotion,
    project_glossary_for_text,
    recall_chunk_term_candidates,
    recall_global_term_candidates,
    resolve_glossary_pack,
    seed_glossary_from_packs,
)
from .llm import (
    DEFAULT_LLM_CLIENT,
    LLMCallTracker,
    LLMOutputTruncatedError,
    LLMTransport,
    UrllibLLMClient,
    _llm_cache_settings,
    _parse_json_lenient,
    _strip_thought_tags,
    call_index_api as _impl_call_index_api,
    call_llm_api as _impl_call_llm_api,
)
from .translation import (
    TranslationCoherenceError,
    VOICE_SPEECH_RATE_SPS,
    _clean_en_text,
    _clean_spoken_zh,
    _cue_group_id,
    _en_lexical_match_ok,
    _group_contiguous_cues,
    _pack_groups_for_tier2,
    _partition_cues_group_safe,
    _reflection_candidate_ok,
    _split_block_group_safe,
    _update_story_state,
    batch_rewrite_cues_tier2 as _impl_batch_rewrite_cues_tier2,
    batch_rewrite_groups_tier2 as _impl_batch_rewrite_groups_tier2,
    build_global_pass0_glossary as _impl_build_global_pass0_glossary,
    check_adjacent_cue_coherence,
    check_group_coherence,
    check_semantic_integrity,
    enrich_chunk_glossary_before_translate as _impl_enrich_chunk_glossary,
    estimate_cue_syllable_budget,
    extract_or_load_glossary as _impl_extract_or_load_glossary,
    load_story_context,
    merge_living_glossary,
    reflect_polish_cues as _impl_reflect_polish_cues,
    repair_tier1_group_terminology as _impl_repair_tier1_group_terminology,
    rewrite_cue_for_timing as _impl_rewrite_cue_for_timing,
    translate_cues_in_blocks as _impl_translate_cues_in_blocks,
    update_story_state,
    validate_translation_cues,
)

# Keep stdlib module attributes live on this facade for legacy mock.patch targets.
_ = (time, urllib.error, urllib.request)


def _call_llm_api(prompt: str, **kwargs: Any) -> str:
    return _impl_call_llm_api(prompt, **kwargs)


def _call_index_api(model: str, prompt: str, **kwargs: Any) -> str:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_call_index_api(model, prompt, **kwargs)


def _repair_tier1_group_terminology(*args: Any, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_repair_tier1_group_terminology(*args, **kwargs)


def build_global_pass0_glossary(*args: Any, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("llm_client", _call_llm_api)
    kwargs.setdefault("recall_fn", recall_global_term_candidates)
    return _impl_build_global_pass0_glossary(*args, **kwargs)


def enrich_chunk_glossary_before_translate(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    kwargs.setdefault("llm_client", _call_llm_api)
    kwargs.setdefault("recall_fn", recall_chunk_term_candidates)
    return _impl_enrich_chunk_glossary(*args, **kwargs)


def extract_or_load_glossary(*args: Any, **kwargs: Any) -> dict[str, Any]:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_extract_or_load_glossary(*args, **kwargs)


def translate_cues_in_blocks(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    kwargs.setdefault("llm_client", _call_llm_api)
    if "repair_fn" not in kwargs and _repair_tier1_group_terminology is not _DEFAULT_REPAIR_WRAPPER:
        kwargs["repair_fn"] = _repair_tier1_group_terminology
    return _impl_translate_cues_in_blocks(*args, **kwargs)


_DEFAULT_REPAIR_WRAPPER = _repair_tier1_group_terminology


def reflect_polish_cues(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_reflect_polish_cues(*args, **kwargs)


def batch_rewrite_cues_tier2(*args: Any, **kwargs: Any) -> dict[int, str]:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_batch_rewrite_cues_tier2(*args, **kwargs)


def batch_rewrite_groups_tier2(*args: Any, **kwargs: Any) -> dict[int, str]:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_batch_rewrite_groups_tier2(*args, **kwargs)


def rewrite_cue_for_timing(*args: Any, **kwargs: Any) -> str:
    kwargs.setdefault("llm_client", _call_llm_api)
    return _impl_rewrite_cue_for_timing(*args, **kwargs)
