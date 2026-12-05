"""Slim pipeline coordinator delegating to focused stage flow modules.

All stage flows accept an explicit :class:`PipelineDependencies` instance
(defaulting to :data:`DEFAULT_DEPS`) with zero hidden ``ContextVar`` state.
"""

from __future__ import annotations

from .chunk_flow import (
    _cli_stage_config,
    _compute_scaled_chunk_src_info,
    _dub_mix_and_render,
    _execute_chunk_stage,
    _is_chunk_completed,
    _prepare_chunk_stage,
    _production_stage_config,
    _recompute_auto_status,
    _resolve_chunk_media_artifact,
    _run_single_chunk,
    chunk_stage_specs,
    cmd_re_render,
    cmd_run_all,
    cmd_run_chunk,
    human_glossary_warnings,
    merge_editable_cues,
    protect_human_edits,
)
from .deps import (
    DEFAULT_DEPS,
    DEFAULT_JOBS_ROOT,
    PipelineDependencies,
    _record_stage_failure,
    _resolve_cli_audio_config,
    _resolve_cli_llm_config,
    _resolve_cli_llm_configs,
    _resolve_cli_runtime,
    _resolve_cli_tier2_config,
    _with_runtime_args,
    default_log as _log,
    execute_stage,
    resolve_deps,
)
from .manifest import JobManifest, StageSpec
from .pass0_flow import (
    ChunkPrefetcher,
    Pass0PrelimState,
    compute_next_pending_indices,
    resolve_pass0_prelim_state,
    run_pass0_global_blueprint,
)
from .plan_flow import (
    _resolve_chunk_target,
    _resolve_full_source_path,
    cmd_plan,
)
from .stitch_flow import cmd_stitch

__all__ = [
    "DEFAULT_DEPS",
    "DEFAULT_JOBS_ROOT",
    "ChunkPrefetcher",
    "JobManifest",
    "Pass0PrelimState",
    "PipelineDependencies",
    "StageSpec",
    "_cli_stage_config",
    "_compute_scaled_chunk_src_info",
    "_dub_mix_and_render",
    "_execute_chunk_stage",
    "_is_chunk_completed",
    "_log",
    "_prepare_chunk_stage",
    "_production_stage_config",
    "_recompute_auto_status",
    "_record_stage_failure",
    "_resolve_chunk_media_artifact",
    "_resolve_chunk_target",
    "_resolve_cli_audio_config",
    "_resolve_cli_llm_config",
    "_resolve_cli_llm_configs",
    "_resolve_cli_runtime",
    "_resolve_cli_tier2_config",
    "_resolve_full_source_path",
    "_run_single_chunk",
    "_with_runtime_args",
    "chunk_stage_specs",
    "cmd_plan",
    "cmd_re_render",
    "cmd_run_all",
    "cmd_run_chunk",
    "cmd_stitch",
    "compute_next_pending_indices",
    "execute_stage",
    "human_glossary_warnings",
    "merge_editable_cues",
    "protect_human_edits",
    "resolve_deps",
    "resolve_pass0_prelim_state",
    "run_pass0_global_blueprint",
]
