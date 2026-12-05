"""Compatibility facade delegating to yt2bili_proto.translation.prompts."""

from __future__ import annotations

from .translation.prompts import (
    _DISFLUENCY_GUIDANCE,
    _GLOSSARY_GUIDANCE,
    _INVARIANTS,
    build_chunk_glossary_system_prompt,
    build_initial_glossary_system_prompt,
    build_pass0_glossary_system_prompt,
    build_reflect_polish_system_prompt,
    build_single_rewrite_system_prompt,
    build_single_translate_system_prompt,
    build_surgical_rewrite_system_prompt,
    build_tier1_repair_system_prompt,
    build_tier2_rewrite_system_prompt,
    build_translate_block_system_prompt,
)

__all__ = [
    "build_chunk_glossary_system_prompt",
    "build_initial_glossary_system_prompt",
    "build_pass0_glossary_system_prompt",
    "build_reflect_polish_system_prompt",
    "build_single_rewrite_system_prompt",
    "build_single_translate_system_prompt",
    "build_surgical_rewrite_system_prompt",
    "build_tier1_repair_system_prompt",
    "build_tier2_rewrite_system_prompt",
    "build_translate_block_system_prompt",
]
