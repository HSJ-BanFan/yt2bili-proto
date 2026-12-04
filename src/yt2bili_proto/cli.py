"""CLI entry point for yt2bili-proto: plan, run-chunk, run-all, re-render, stitch."""

from __future__ import annotations

import argparse
import contextlib
import concurrent.futures
import json
import io
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import fields
from pathlib import Path
from typing import Any

from .config import (
    AUDIO_BGM_MODES, AUDIO_PRESETS, AUDIO_PRESET_ALIASES, AudioMixConfig,
    THINKING_LEVELS, THINKING_PROTOCOLS,
    AppConfig, StageLLMParams, load_app_config, resolve_app_llm_configs,
    resolve_audio_mix_config, sanitize_audio_config_for_report, sanitize_llm_config_for_report,
)
from .asr import build_asr_initial_prompt, build_canonical_cues, transcribe_chunk_auto
from .dubber import VOICE_PRESETS, resolve_voice, sync_cues_and_assemble
from .media import (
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
from .render import (
    generate_subtitles,
    load_editable_overrides,
    mix_audio,
    render_chunk_outputs,
    resolve_video_encoder,
    verify_and_build_review_html,
    write_editable_cues,
)
from .translator import (
    LLMCallTracker,
    LLMConfig,
    VOICE_SPEECH_RATE_SPS,
    build_global_pass0_glossary,
    compute_glossary_fingerprint,
    enrich_chunk_glossary_before_translate,
    ensure_glossary_schema,
    extract_or_load_glossary,
    is_glossary_frozen_for_range,
    load_story_context,
    reflect_polish_cues,
    resolve_llm_config,
    resolve_tier2_config,
    translate_cues_in_blocks,
)
from .utils import ensure_dir, ffprobe_media, ms_to_hms, parse_timestamp_to_ms, read_json, write_json

DEFAULT_JOBS_ROOT = Path(__file__).resolve().parents[2] / "jobs"


from functools import wraps
from .pipeline import runner
from .pipeline import publish_flow
from .bilibili.feedback import cmd_feedback_fetch

cmd_publish_prepare = publish_flow.cmd_publish_prepare
cmd_publish_validate = publish_flow.cmd_publish_validate
cmd_publish = publish_flow.cmd_publish
cmd_post_publish = publish_flow.cmd_post_publish

def _route(function):
    @wraps(function)
    def invoke(*args, **kwargs):
        with runner.pipeline_services(globals()):
            return function(*args, **kwargs)
    return invoke

_log = _route(runner._log)
_resolve_cli_llm_configs = _route(runner._resolve_cli_llm_configs)
_resolve_cli_audio_config = _route(runner._resolve_cli_audio_config)
_resolve_cli_llm_config = _route(runner._resolve_cli_llm_config)
_resolve_cli_tier2_config = _route(runner._resolve_cli_tier2_config)
_resolve_chunk_target = _route(runner._resolve_chunk_target)
_recompute_auto_status = _route(runner._recompute_auto_status)
_resolve_full_source_path = _route(runner._resolve_full_source_path)
_is_chunk_completed = _route(runner._is_chunk_completed)
cmd_plan = _route(runner.cmd_plan)
_dub_mix_and_render = _route(runner._dub_mix_and_render)
_prepare_chunk_stage = _route(runner._prepare_chunk_stage)
_execute_chunk_stage = _route(runner._execute_chunk_stage)
_run_single_chunk = _route(runner._run_single_chunk)
cmd_run_chunk = _route(runner.cmd_run_chunk)
cmd_run_all = _route(runner.cmd_run_all)
cmd_re_render = _route(runner.cmd_re_render)
cmd_stitch = _route(runner.cmd_stitch)

class _ExplicitBgmModeAction(argparse.Action):
    def __call__(self, parser: argparse.ArgumentParser, namespace: argparse.Namespace,
                 values: Any, option_string: str | None = None) -> None:
        setattr(namespace, self.dest, values)
        namespace._explicit_bgm_mode = True


class _ProductionAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, True if self.nargs == 0 else values)
        namespace._explicit_production = {*getattr(namespace, "_explicit_production", ()), self.dest}


def _add_identity_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--profile", default=None, help="Account-independent Style Profile name or TOML path")
    p.add_argument("--channel", default=None, help="Configured publishing Channel name")


def _add_audio_mix_flags(p: argparse.ArgumentParser) -> None:
    group = p.add_argument_group("audio mix overrides")
    group.add_argument(
        "--audio-preset", default=None,
        choices=[*AUDIO_PRESETS, *AUDIO_PRESET_ALIASES],
        help="Mix style (default: wilderness; discovery and dub-only are aliases)",
    )
    for name in (
        "orig-weight", "dub-weight", "bgm-weight", "duck-threshold", "duck-ratio",
        "duck-attack-ms", "duck-release-ms", "duck-knee", "orig-vocal-cut-db", "target-lufs",
    ):
        group.add_argument(f"--{name}", type=float, default=None)
    p.set_defaults(_explicit_bgm_mode=False)
    group.add_argument(
        "--bgm-mode", default="auto", action=_ExplicitBgmModeAction, choices=AUDIO_BGM_MODES,
        help="BGM handling (default: config/environment, otherwise job-wide auto detection)",
    )
    group.add_argument(
        "--audio-consistency",
        choices=["global", "per-chunk"],
        default="global",
        action=_ProductionAction,
        help="Auto BGM policy: lock one mode per job or detect per chunk (default: global)",
    )


def _add_dub_render_flags(p: argparse.ArgumentParser) -> None:
    _add_identity_flags(p)
    p.add_argument("--reset-human-edits", action="store_true", help="Explicitly discard locked human Cue edits")
    _add_audio_mix_flags(p)
    presets_txt = "/".join(VOICE_PRESETS.keys())
    p.add_argument(
        "--voice",
        default="tech",
        action=_ProductionAction,
        help=f"Voice preset ({presets_txt}) or full Edge-TTS voice ID (default: tech)",
    )
    p.add_argument("--tts-provider", default="edge", action=_ProductionAction, help="Pluggable TTS adapter provider (default: edge)")
    p.add_argument("--tts-rate", default="+0%", action=_ProductionAction, help="Base TTS speaking rate (e.g. +0%%, +5%%)")
    p.add_argument(
        "--tts-concurrency",
        type=int,
        default=3,
        help="Max concurrent async TTS synthesis requests (default: 3)",
    )
    subtitle_group = p.add_argument_group("subtitle outputs")
    subtitle_group.add_argument("--bilingual", action=_ProductionAction, nargs=0, default=False, help="Render strict 2-line ZH+EN bilingual hardsubs")
    subtitle_group.add_argument(
        "--both-subs",
        action=_ProductionAction, nargs=0, default=False,
        help="Render BOTH strict 1-line output_dub_sub.mp4 and strict 2-line output_dub_bilingual.mp4",
    )
    subtitle_group.add_argument("--no-sub", action=_ProductionAction, nargs=0, default=False, help="Render only output_dub_clean.mp4 without subtitles")
    p.add_argument("--sub-box", action=_ProductionAction, nargs=0, default=False, help="Use semi-opaque dark box behind subtitles")
    p.add_argument(
        "--no-term-notes",
        action=_ProductionAction, nargs=0, default=False,
        help="Disable visual-only ASS NOTE overlays for retained English domain terms",
    )
    p.add_argument(
        "--video-encoder",
        default="auto",
        choices=["auto", "nvenc", "qsv", "mf", "x264", "x264-medium"],
        help="H.264 encoder for hardsub rendering (default: auto -> probes NVENC then x264 veryfast)",
    )


def _add_llm_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=None, help="Hermetic TOML path (otherwise YT2BILI_CONFIG or ./yt2bili.toml + ./yt2bili.local.toml)")
    for prefix in ("llm", "tier2", "fallback"):
        group = p.add_argument_group(f"{prefix} LLM overrides")
        for name in ("base-url", "model", "api-key-env", "user-agent"):
            group.add_argument(f"--{prefix}-{name}", default=None)
        for name in ("timeout", "temperature"):
            group.add_argument(f"--{prefix}-{name}", type=float, default=None)
        for name in ("max-tokens", "max-tokens-per-cue", "max-tokens-offset", "max-tokens-cap", "retries", "max-batch-size", "max-cues-per-batch"):
            group.add_argument(f"--{prefix}-{name}", type=int, default=None)
        if prefix == "tier2":
            group.add_argument(
                "--tier2-max-concurrency", type=int, default=None,
                help="Concurrent same-round group rewrite batches (default: 2; 1 runs serially)",
            )
        for name in ("supports-temperature", "enable-thinking-false"):
            group.add_argument(f"--{prefix}-{name}", action=argparse.BooleanOptionalAction, default=None)
        group.add_argument(
            f"--{prefix}-thinking-level",
            default=None,
            choices=list(THINKING_LEVELS),
            help="Managed thinking level (auto|off|on|minimal|low|medium|high|xhigh|max)",
        )
        group.add_argument(
            f"--{prefix}-thinking-protocol",
            default=None,
            choices=list(THINKING_PROTOCOLS),
            help="Wire protocol for thinking_level (auto|openai_effort|openrouter|chat_template|deepseek_thinking|none)",
        )
    p.add_argument("--tier2-enabled", action=argparse.BooleanOptionalAction, default=None)


def _add_render_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--diarizer", default=None, choices=["pause_turn", "pyannote"],
                   help="Optional speaker assignment; pause_turn is an offline pause heuristic")
    p.add_argument(
        "--asr-engine",
        default="auto",
        choices=["auto", "parakeet", "whisper"],
        help="ASR engine: auto (Parakeet-TDT ONNX for EN/EU, faster-whisper for CJK/other), parakeet, or whisper",
    )
    p.add_argument(
        "--asr-model",
        default="small",
        help="faster-whisper fallback/CJK model (tiny|base|small|medium|turbo|large-v3-turbo)",
    )
    p.add_argument("--asr-device", default="auto", choices=["auto", "cpu", "cuda"])
    _add_dub_render_flags(p)
    p.add_argument("--max-height", type=int, default=1080)
    p.add_argument("--no-scene-detect", action="store_true")
    p.add_argument("--force-glossary", action="store_true", help="Regenerate job glossary.json even if cached")
    _add_llm_flags(p)
    p.add_argument(
        "--two-pass-reflect",
        action="store_true",
        help="Run an extra dedicated reflection polish pass after Tier-1 translation (disabled by default for speed/economy)",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="yt2bili-proto",
        description="Batch YouTube-to-Chinese dubbing, bidirectional A/V sync, and strict single-line hardsub prototype",
    )
    parser.add_argument("--jobs-dir", default=str(DEFAULT_JOBS_ROOT))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Probe metadata, detect full-audio silences, and generate lossless chunk plan")
    p_plan.add_argument("source", help="YouTube URL or local video path")
    p_plan.add_argument("--job", required=True)
    p_plan.add_argument("--target-chunk-sec", type=int, default=180)
    p_plan.add_argument("--max-chunk-sec", type=int, default=300)
    p_plan.add_argument(
        "--no-full-audio",
        action="store_true",
        help="Skip downloading full audio and silence-snapped boundary detection",
    )
    p_plan.add_argument(
        "--no-asr-boundary-snap",
        action="store_true",
        help="Skip local continuous-audio ASR + RMS boundary refinement before chunk slicing",
    )

    p_rc = sub.add_parser("run-chunk", help="Run full ASR -> 4-step translate -> sync dub -> hardsub pipeline on one batch")
    p_rc.add_argument("--job", required=True)
    p_rc.add_argument("--chunk", type=int, default=0)
    p_rc.add_argument("--range", default=None, help="Optional custom range e.g. 40:15-42:28")
    _add_render_flags(p_rc)

    p_ra = sub.add_parser(
        "run-all",
        help="Run multiple batches sequentially with single-download fast-cut, auto-resume, staggered prefetch & living context",
    )
    p_ra.add_argument("--job", required=True)
    p_ra.add_argument("--from-chunk", type=int, default=0)
    p_ra.add_argument("--to-chunk", type=int, default=None)
    p_ra.add_argument(
        "--no-full-source",
        action="store_true",
        help="Disable one-time full_source.mp4 download (fall back to per-chunk yt-dlp downloads)",
    )
    p_ra.add_argument(
        "--force-rerun",
        action="store_true",
        help="Ignore auto-resume checks and re-run chunks even if already completed cleanly",
    )
    p_ra.add_argument(
        "--no-prefetch",
        action="store_true",
        help="Disable background IO/CPU staggered prefetch of next chunk's slice + ASR",
    )
    p_ra.add_argument(
        "--no-global-glossary-pass",
        action="store_true",
        help="Disable Pass-0 full-range ASR pre-scan and global frozen glossary blueprint",
    )
    _add_render_flags(p_ra)

    p_rr = sub.add_parser(
        "re-render",
        help="Fast incremental re-dub and re-render from cues_editable.json without re-running ASR/translation",
    )
    p_rr.add_argument("--job", required=True)
    p_rr.add_argument("--chunk", type=int, default=0)
    p_rr.add_argument("--range", default=None, help="Optional custom range matching an existing custom chunk dir")
    _add_dub_render_flags(p_rr)
    _add_llm_flags(p_rr)

    p_st = sub.add_parser("stitch", help="Concatenate completed batches back into a zero-drift full video")
    p_st.add_argument("--job", required=True)
    _add_identity_flags(p_st)
    p_st.add_argument("--config", default=None, help="Hermetic TOML configuration path")
    p_st.add_argument("--clean", action="store_true", help="Stitch clean (no-hardsub) outputs instead")
    p_st.add_argument("--bilingual", action="store_true", help="Stitch bilingual hardsub outputs (output_dub_bilingual.mp4)")

    sub.add_parser("mcp-serve", help="Serve the stateless publishing MCP tools over stdio")
    for command in ("publish-prepare", "publish-validate", "publish", "post-publish"):
        p = sub.add_parser(command, help="Agent-First publishing file contracts and safety gates")
        p.add_argument("--job", required=True)
        p.add_argument("--jobs-root", default=None, help="Job root (defaults to --jobs-dir)")
        _add_identity_flags(p)
        p.add_argument("--config", default=None, help="Hermetic TOML configuration path")
        p.add_argument("--json", action="store_true", help="One JSON object on stdout; diagnostic logs on stderr")
        if command == "publish-prepare":
            p.add_argument("--emit-context-pack", action=argparse.BooleanOptionalAction, default=True)
            p.add_argument("--skip-keyframes", action="store_true")
            p.add_argument("--force", action="store_true", help="Explicitly replace human-edited plan files")
        elif command in ("publish", "post-publish"):
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--dry-run", action="store_true")
            mode.add_argument("--exec", action="store_true", help="Execute an explicitly authorized upload")
            p.add_argument("--confirm-public", action="store_true", help="Separate explicit public-release authorization")
            p.add_argument("--only", default=None, help="Comma-separated post-publish substeps")
            if command == "publish":
                p.add_argument("--cover-backend", default=None, choices=["html_playwright", "pillow_template", "external_gen"])
                p.add_argument("--post-publish", action="store_true", help="Chain post-publish after a verified upload")
            else:
                p.add_argument("--refresh-catalog", action="store_true")

    p = sub.add_parser("feedback-fetch", help="Read public comments and danmaku with optional Job timeline alignment")
    p.add_argument("--bvid", default=None)
    p.add_argument("--aid", type=int, default=None)
    p.add_argument("--job", default=None, help="Read-only Job reference; otherwise online-only")
    p.add_argument("--jobs-root", default=None, help="Job root (defaults to --jobs-dir)")
    p.add_argument("--since", default=None, help="ISO-8601 or Unix epoch seconds; naive dates use UTC")
    p.add_argument("--max-comment-pages", type=int, default=5)
    p.add_argument("--json", action="store_true", help="One JSON object on stdout; diagnostic logs on stderr")

    args = parser.parse_args()
    if args.cmd == "mcp-serve":
        from .mcp_server import run_stdio_server
        run_stdio_server()
        return
    if args.cmd in ("publish-prepare", "publish-validate", "publish", "post-publish", "feedback-fetch"):
        logs = io.StringIO()
        with contextlib.redirect_stdout(logs), contextlib.redirect_stderr(logs):
            try:
                out = {"publish-prepare": cmd_publish_prepare, "publish-validate": cmd_publish_validate,
                       "publish": cmd_publish, "post-publish": cmd_post_publish,
                       "feedback-fetch": cmd_feedback_fetch}[args.cmd](args)
            except Exception:
                out = publish_flow.operation_failed(args.cmd, args.job)
        if logs.getvalue():
            print(publish_flow.sanitize_report(logs.getvalue()), file=sys.stderr)
        print(json.dumps(publish_flow.sanitize_report(out), ensure_ascii=True, allow_nan=False))
        if not out.get("ok"):
            raise SystemExit(2)
        return
    if args.cmd == "plan":
        out = cmd_plan(args)
    elif args.cmd == "run-chunk":
        out = cmd_run_chunk(args)
    elif args.cmd == "run-all":
        out = cmd_run_all(args)
    elif args.cmd == "re-render":
        out = cmd_re_render(args)
    elif args.cmd == "stitch":
        out = cmd_stitch(args)
    else:
        raise ValueError(args.cmd)

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
