"""Composable Glossary Packs, deterministic term recall/matching, auditing, and promotion."""

from __future__ import annotations

from .audit import (
    audit_group_terminology,
    check_group_terminology,
    check_untranslated_generic_concepts,
)
from .matcher import (
    _compile_phrase_matcher,
    _english_word_plural_regex,
    _target_present_in_zh,
    format_glossary_for_text,
    literal_text_spans,
    match_terms_in_text,
    project_glossary_for_text,
)
from .packs import (
    GlossaryPack,
    GlossaryPackEntry,
    GlossaryPackError,
    base_keep_acronyms,
    base_keep_terms,
    compose_glossary_packs,
    list_available_glossary_packs,
    load_glossary_pack,
    resolve_glossary_pack,
    seed_glossary_from_packs,
)
from .promote import (
    PromotionConflict,
    PromotionItem,
    PromotionPlan,
    apply_glossary_promotion,
    plan_glossary_promotion,
)
from .recall import (
    _apply_term_classification_decisions,
    _canonical_phrase_key,
    _canonical_sing_word,
    _collect_cue_term_signals,
    _existing_glossary_keys,
    _normalize_chunks_cues_input,
    recall_chunk_term_candidates,
    recall_global_term_candidates,
)
from .schema import (
    GENERIC_CONCEPT_TARGETS,
    GLOSSARY_SCHEMA_V,
    _clamp_term_note,
    _clean_glossary_value,
    _format_glossary_lines,
    _infer_term_policy,
    _infer_term_strictness,
    _iter_glossary_entries,
    _norm_term_key,
    _record_term_conflict,
    _strip_edge_punct,
    compute_glossary_fingerprint,
    compute_pass0_build_identity,
    ensure_glossary_schema,
    filter_atomic_glossary,
    is_glossary_frozen_for_range,
)

__all__ = [
    "GENERIC_CONCEPT_TARGETS",
    "GLOSSARY_SCHEMA_V",
    "GlossaryPack",
    "GlossaryPackEntry",
    "GlossaryPackError",
    "PromotionConflict",
    "PromotionItem",
    "PromotionPlan",
    "apply_glossary_promotion",
    "audit_group_terminology",
    "base_keep_acronyms",
    "base_keep_terms",
    "check_group_terminology",
    "check_untranslated_generic_concepts",
    "compose_glossary_packs",
    "compute_glossary_fingerprint",
    "ensure_glossary_schema",
    "filter_atomic_glossary",
    "format_glossary_for_text",
    "is_glossary_frozen_for_range",
    "compute_pass0_build_identity",
    "list_available_glossary_packs",
    "literal_text_spans",
    "load_glossary_pack",
    "match_terms_in_text",
    "plan_glossary_promotion",
    "project_glossary_for_text",
    "recall_chunk_term_candidates",
    "recall_global_term_candidates",
    "resolve_glossary_pack",
    "seed_glossary_from_packs",
]
