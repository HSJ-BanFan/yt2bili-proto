"""Explicit dependency bundle and shared CLI/stage helpers for pipeline flows."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from functools import wraps
import inspect
import os
from pathlib import Path
import sys
from typing import Any

from ..asr import build_asr_initial_prompt, build_canonical_cues, transcribe_chunk_auto
from ..config import (
    AppConfig,
    AudioMixConfig,
    LLMConfig,
    RuntimeConfig,
    SourceCaptionConfig,
    StageLLMParams,
    load_app_config,
    resolve_app_llm_configs,
    resolve_llm_config,
    resolve_runtime_config,
    resolve_tier2_config,
    sanitize_audio_config_for_report,
    sanitize_llm_config_for_report,
)
from ..dubbing import resolve_voice, sync_cues_and_assemble
from ..glossary import (
    compute_glossary_fingerprint,
    ensure_glossary_schema,
    is_glossary_frozen_for_range,
)
from ..media import (
    compute_chunk_media_fingerprint,
    detect_bgm_profile,
    detect_scenes,
    detect_silences,
    download_full_audio,
    download_full_source,
    extract_audio_16k,
    extract_chunk_audio_from_full,
    fetch_source_metadata,
    plan_chunks,
    prepare_chunk_media,
    refine_chunk_boundaries_with_asr,
    resolve_job_bgm_mode,
    stitch_chunks,
)
from ..rendering import (
    generate_subtitles,
    load_editable_overrides,
    mix_audio,
    render_chunk_outputs,
    resolve_video_encoder,
    verify_and_build_review_html,
    write_editable_cues,
)
from ..translation import (
    VOICE_SPEECH_RATE_SPS,
    build_global_pass0_glossary,
    enrich_chunk_glossary_before_translate,
    extract_or_load_glossary,
    load_story_context,
    reflect_polish_cues,
    translate_cues_in_blocks,
)
from ..utils import (
    ensure_dir,
    ffprobe_media,
    ms_to_hms,
    parse_timestamp_to_ms,
    read_json,
    write_json,
)
from .manifest import JobManifest, StageSpec
from ..rendering.review_report import audit_final_cues, audit_policy_version, refresh_cached_review
from ..translation.tier1 import repair_tier1_group_terminology
from ..translation.semantic import review_cues
from ..translation.memory import seed_story_premise
from ..source_captions import SourceCaptionFetcher, DefaultSourceCaptionFetcher

DEFAULT_JOBS_ROOT = Path(__file__).resolve().parents[3] / "jobs"


def default_log(msg: str) -> None:
    print(f"[yt2bili-proto] {msg}", file=sys.stderr, flush=True)


def _supported_kwargs(
    fn: Callable[..., Any], candidates: dict[str, Any]
) -> dict[str, Any]:
    """Filter optional keyword arguments to those accepted by ``fn``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return {}
    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    ):
        return dict(candidates)
    return {
        name: value
        for name, value in candidates.items()
        if name in sig.parameters
    }


def _call_with_optional_deps(
    override: Callable[..., Any] | None,
    default: Callable[..., Any],
    deps: PipelineDependencies,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke ``default(..., deps=deps)`` or an override without leaking ``deps`` to mocks/fakes."""
    if override is None:
        return default(*args, **kwargs, deps=deps)
    try:
        sig = inspect.signature(override)
        accepts_deps = "deps" in sig.parameters
    except (TypeError, ValueError):
        accepts_deps = False
    if accepts_deps:
        return override(*args, **kwargs, deps=deps)
    return override(*args, **kwargs)


@dataclass(slots=True)
class PipelineDependencies:
    """Explicit dependency container replacing hidden ContextVar service lookup."""

    # Logging & IO utilities
    log: Callable[[str], None] = default_log
    ensure_dir: Callable[..., Path] = ensure_dir
    ffprobe_media: Callable[..., dict[str, Any]] = ffprobe_media
    ms_to_hms: Callable[[int], str] = ms_to_hms
    parse_timestamp_to_ms: Callable[[str], int] = parse_timestamp_to_ms
    read_json: Callable[[Path], Any] = read_json
    write_json: Callable[[Path, Any], None] = write_json

    # Configuration
    load_app_config: Callable[..., AppConfig] = load_app_config
    resolve_app_llm_configs: Callable[
        ..., tuple[LLMConfig, LLMConfig | None, LLMConfig]
    ] = resolve_app_llm_configs
    sanitize_audio_config_for_report: Callable[..., dict[str, Any]] = (
        sanitize_audio_config_for_report
    )
    sanitize_llm_config_for_report: Callable[..., dict[str, Any]] = (
        sanitize_llm_config_for_report
    )
    resolve_llm_config: Callable[..., LLMConfig] = resolve_llm_config
    resolve_tier2_config: Callable[..., LLMConfig | None] = resolve_tier2_config

    # Media planning, slicing & stitching
    fetch_source_metadata: Callable[..., dict[str, Any]] = fetch_source_metadata
    source_caption_fetcher: SourceCaptionFetcher = field(default_factory=DefaultSourceCaptionFetcher)
    download_full_audio: Callable[..., Path] = download_full_audio
    download_full_source: Callable[..., Path] = download_full_source
    detect_silences: Callable[..., list[dict[str, int]]] = detect_silences
    plan_chunks: Callable[..., list[dict[str, Any]]] = plan_chunks
    refine_chunk_boundaries_with_asr: Callable[
        ..., tuple[list[dict[str, Any]], list[dict[str, Any]]]
    ] = refine_chunk_boundaries_with_asr
    compute_chunk_media_fingerprint: Callable[..., dict[str, Any]] = (
        compute_chunk_media_fingerprint
    )
    prepare_chunk_media: Callable[..., Path] = prepare_chunk_media
    extract_audio_16k: Callable[..., Path] = extract_audio_16k
    extract_chunk_audio_from_full: Callable[..., Path] = extract_chunk_audio_from_full
    detect_scenes: Callable[..., list[int]] = detect_scenes
    detect_bgm_profile: Callable[..., dict[str, Any]] = detect_bgm_profile
    resolve_job_bgm_mode: Callable[..., str] = resolve_job_bgm_mode
    stitch_chunks: Callable[..., Path] = stitch_chunks

    # ASR & canonical cues
    build_asr_initial_prompt: Callable[..., str] = build_asr_initial_prompt
    transcribe_chunk_auto: Callable[..., dict[str, Any]] = transcribe_chunk_auto
    build_canonical_cues: Callable[..., list[dict[str, Any]]] = build_canonical_cues

    # Glossary & tiered translation
    ensure_glossary_schema: Callable[..., dict[str, Any]] = ensure_glossary_schema
    compute_glossary_fingerprint: Callable[..., str] = compute_glossary_fingerprint
    audit_final_cues: Callable[..., dict[str, Any]] = audit_final_cues
    audit_policy_version: Callable[[], str] = audit_policy_version
    refresh_cached_review: Callable[..., dict[str, Any]] = refresh_cached_review
    repair_tier1_group_terminology: Callable[..., dict[str, Any]] = repair_tier1_group_terminology
    review_cues: Callable[..., Any] = review_cues
    is_glossary_frozen_for_range: Callable[..., bool] = is_glossary_frozen_for_range
    build_global_pass0_glossary: Callable[..., dict[str, Any]] = (
        build_global_pass0_glossary
    )
    extract_or_load_glossary: Callable[..., dict[str, Any]] = extract_or_load_glossary
    enrich_chunk_glossary_before_translate: Callable[
        ..., list[dict[str, Any]]
    ] = enrich_chunk_glossary_before_translate
    load_story_context: Callable[..., tuple[str, str, list[dict[str, Any]]]] = (
        load_story_context
    )
    seed_story_premise: Callable[..., dict[str, Any]] = seed_story_premise
    llm_transport: Any = None
    translate_cues_in_blocks: Callable[..., list[dict[str, Any]]] = (
        translate_cues_in_blocks
    )
    reflect_polish_cues: Callable[..., list[dict[str, Any]]] = reflect_polish_cues
    voice_speech_rate_sps: dict[str, float] = field(
        default_factory=lambda: dict(VOICE_SPEECH_RATE_SPS)
    )

    # Dubbing & A/V sync
    resolve_voice: Callable[[str], str] = resolve_voice
    sync_cues_and_assemble: Callable[..., tuple[list[dict[str, Any]], Path]] = (
        sync_cues_and_assemble
    )

    # Rendering & verification
    resolve_video_encoder: Callable[..., dict[str, Any]] = resolve_video_encoder
    load_editable_overrides: Callable[..., dict[int, dict[str, Any]]] = (
        load_editable_overrides
    )
    write_editable_cues: Callable[..., Path] = write_editable_cues
    mix_audio: Callable[..., Path] = mix_audio
    generate_subtitles: Callable[..., tuple[Path, Path, list[dict[str, Any]]]] = (
        generate_subtitles
    )
    render_chunk_outputs: Callable[..., tuple[Path, Path]] = render_chunk_outputs
    verify_and_build_review_html: Callable[..., tuple[dict[str, Any], Path]] = (
        verify_and_build_review_html
    )

    # Optional coordinator/stage overrides for isolated flow testing & CLI overrides
    prepare_chunk_stage: Callable[..., dict[str, Any]] | None = None
    execute_chunk_stage: Callable[..., dict[str, Any]] | None = None
    dub_mix_and_render: Callable[..., dict[str, Any]] | None = None
    run_single_chunk: Callable[..., dict[str, Any]] | None = None
    is_chunk_completed: Callable[..., bool] | None = None
    resolve_cli_llm_configs: (
        Callable[..., tuple[LLMConfig, LLMConfig | None, LLMConfig]] | None
    ) = None
    resolve_cli_audio_config: Callable[..., AudioMixConfig] | None = None
    resolve_chunk_target: Callable[..., dict[str, Any]] | None = None
    resolve_full_source_path: Callable[..., Path | None] | None = None
    recompute_auto_status: Callable[..., str] | None = None


DEFAULT_DEPS = PipelineDependencies()


def resolve_deps(deps: PipelineDependencies | None) -> PipelineDependencies:
    return deps if deps is not None else DEFAULT_DEPS


def execute_stage(
    manifest: JobManifest,
    spec: StageSpec,
    operation: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    manifest.set_state(spec.key, "running", input_fp=spec.fingerprint())
    manifest.save()
    try:
        result = operation(*args, **kwargs)
    except Exception as exc:
        manifest.set_state(
            spec.key,
            "failed",
            input_fp=spec.fingerprint(),
            metadata={"error_type": type(exc).__name__},
        )
        manifest.save()
        raise
    manifest.record_success(spec)
    manifest.save()
    return result


def _record_stage_failure(function: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(function)
    def guarded(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except Exception as exc:
            job_dir = kwargs.get("job_dir", args[0] if args else None)
            chunk = kwargs.get("chunk", args[1] if len(args) > 1 else {})
            if job_dir is not None and isinstance(chunk, dict):
                path = Path(job_dir) / "job_manifest.json"
                if path.is_file():
                    d = resolve_deps(kwargs.get("deps"))
                    manifest = JobManifest(Path(job_dir), d.read_json(path))
                    prefix = str(chunk.get("chunk_id", "")) + ":"
                    for key, entry in list(manifest.data["stages"].items()):
                        if key.startswith(prefix) and entry["status"] == "running":
                            manifest.set_state(
                                key,
                                "failed",
                                input_fp=entry.get("input_fp"),
                                metadata={"error_type": type(exc).__name__},
                            )
                    manifest.save()
            raise

    return guarded


def _resolve_cli_llm_configs(
    args: argparse.Namespace,
    *,
    deps: PipelineDependencies | None = None,
) -> tuple[LLMConfig, LLMConfig | None, LLMConfig]:
    d = resolve_deps(deps)
    app = d.load_app_config(getattr(args, "config", None))
    overrides: dict[str, dict[str, Any]] = {}
    names = {f.name for f in fields(StageLLMParams)} | {
        "base_url",
        "model",
        "api_key_env",
        "timeout",
        "user_agent",
        "supports_temperature",
        "enable_thinking_false",
        "thinking_protocol",
        "enabled",
    }
    for role, prefix in (
        ("tier1", "llm"),
        ("tier2", "tier2"),
        ("fallback", "fallback"),
    ):
        overrides[role] = {
            name: getattr(args, f"{prefix}_{name}", None) for name in names
        }
    return d.resolve_app_llm_configs(app, overrides)


def _resolve_cli_runtime(
    args: argparse.Namespace,
    *,
    deps: PipelineDependencies | None = None,
) -> RuntimeConfig:
    d = resolve_deps(deps)
    app = d.load_app_config(getattr(args, "config", None))
    args._source_caption_config = resolve_caption_config(args, app=app)
    overrides = {
        f.name: getattr(args, "audio_preset" if f.name == "preset" else f.name, None)
        for f in fields(AudioMixConfig)
        if f.name != "bgm_mode"
    }
    explicit = getattr(args, "_explicit_bgm_mode", None)
    if explicit is True or (
        explicit is None and getattr(args, "bgm_mode", None) not in (None, "auto")
    ):
        overrides["bgm_mode"] = args.bgm_mode
    explicit_fields = getattr(args, "_explicit_production", set())
    production: dict[str, dict[str, Any]] = {"tts": {}, "subtitle": {}, "audio": {}}
    for attr, key, default in (
        ("voice", "voice", "tech"),
        ("tts_provider", "provider", "edge"),
        ("tts_rate", "rate", "+0%"),
    ):
        value = getattr(args, attr, default)
        if attr in explicit_fields or value != default:
            production["tts"][key] = value
    for attr in ("sub_box", "bilingual", "both_subs", "no_sub", "no_term_notes"):
        if attr in explicit_fields or getattr(args, attr, False):
            if attr == "sub_box":
                production["subtitle"]["sub_box"] = args.sub_box
            elif attr == "no_term_notes":
                production["subtitle"]["enable_term_notes"] = not args.no_term_notes
            else:
                production["subtitle"]["mode"] = {
                    "bilingual": "bilingual",
                    "both_subs": "both",
                    "no_sub": "none",
                }[attr]
    if (
        "audio_consistency" in explicit_fields
        or getattr(args, "audio_consistency", "global") != "global"
    ):
        production["audio"]["audio_consistency"] = args.audio_consistency
    runtime = resolve_runtime_config(
        app,
        profile=getattr(args, "profile", None),
        channel=getattr(args, "channel", None),
        overrides=production,
        audio_overrides=overrides,
    )
    args._runtime_config = runtime
    return runtime


def resolve_caption_config(args: argparse.Namespace, *, app: AppConfig | None = None) -> SourceCaptionConfig:
    """Explicit CLI > TOML > saved Job configuration; omitted local provenance is auto."""
    values = dict(vars(app.source_caption)) if app else {}
    sidecar = getattr(args, "source_caption", None)
    provenance = getattr(args, "caption_provenance", None)
    if sidecar is not None:
        values["sidecar"] = sidecar
        values["provenance"] = provenance or "auto"
    elif provenance is not None:
        values["provenance"] = provenance
    if getattr(args, "no_source_caption", False):
        values["enabled"] = False
    if values.get("sidecar") and app and app.project_root and not Path(values["sidecar"]).is_absolute():
        values["sidecar"] = str(app.project_root / values["sidecar"])
    return SourceCaptionConfig(**values)


def _resolve_cli_audio_config(
    args: argparse.Namespace,
    *,
    deps: PipelineDependencies | None = None,
) -> AudioMixConfig:
    return _resolve_cli_runtime(args, deps=deps).audio


def _with_runtime_args(
    args: argparse.Namespace, runtime: RuntimeConfig
) -> argparse.Namespace:
    resolved = argparse.Namespace(**vars(args))
    style = runtime.style_profile
    resolved.voice, resolved.tts_provider, resolved.tts_rate = (
        style.tts.voice,
        style.tts.provider,
        style.tts.rate,
    )
    resolved.sub_box, resolved.no_term_notes = (
        style.subtitle.sub_box,
        not style.subtitle.enable_term_notes,
    )
    resolved.bilingual, resolved.both_subs, resolved.no_sub = (
        style.subtitle.mode == "bilingual",
        style.subtitle.mode == "both",
        style.subtitle.mode == "none",
    )
    resolved.audio_consistency = runtime.audio_consistency
    resolved._runtime_config = runtime
    return resolved


def _resolve_cli_llm_config(
    *,
    llm_base_url: str | None = None,
    llm_model: str | None = None,
    llm_api_key_env: str | None = None,
    app_config: AppConfig | None = None,
    deps: PipelineDependencies | None = None,
) -> LLMConfig:
    d = resolve_deps(deps)
    api_key: str | None = None
    if llm_api_key_env:
        api_key = os.environ.get(llm_api_key_env, "").strip()
        if not api_key:
            d.log(
                f"WARNING: --llm-api-key-env '{llm_api_key_env}' is unset or empty"
            )
    return d.resolve_llm_config(
        base_url=llm_base_url,
        api_key=api_key,
        model=llm_model,
        app_config=app_config,
    )


def _resolve_cli_tier2_config(
    *,
    tier2_base_url: str | None = None,
    tier2_model: str | None = None,
    tier2_api_key_env: str | None = None,
    fallback_cfg: LLMConfig | None = None,
    app_config: AppConfig | None = None,
    deps: PipelineDependencies | None = None,
) -> LLMConfig | None:
    d = resolve_deps(deps)
    api_key: str | None = None
    if tier2_api_key_env:
        api_key = os.environ.get(tier2_api_key_env, "").strip()
        if not api_key:
            d.log(
                f"WARNING: --tier2-api-key-env '{tier2_api_key_env}' is unset or empty"
            )
    return d.resolve_tier2_config(
        tier2_base_url=tier2_base_url,
        tier2_api_key=api_key,
        tier2_model=tier2_model,
        fallback_base_url=fallback_cfg.base_url if fallback_cfg else None,
        fallback_api_key=fallback_cfg.api_key if fallback_cfg else None,
        app_config=app_config,
    )
