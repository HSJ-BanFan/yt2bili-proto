"""Pass-0 global glossary blueprint and staggered background chunk prefetch."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import concurrent.futures
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

from ..config import AudioMixConfig, LLMConfig, RuntimeConfig
from ..glossary import resolve_glossary_pack
from ..llm import LLMCallTracker
from .deps import PipelineDependencies, _supported_kwargs, resolve_deps


def _normalize_pack_ref_name(ref: str) -> str:
    """Resolve a pack name or TOML path to the canonical pack name stored in glossary.json."""
    raw = str(ref or "").strip()
    if not raw:
        return ""
    try:
        return resolve_glossary_pack(raw).name
    except Exception:
        if raw.lower().endswith(".toml") or "/" in raw or "\\" in raw:
            return Path(raw).stem
        return raw


@dataclass(slots=True)
class Pass0PrelimState:
    use_global_pass0: bool
    glossary_path: Path
    existing_gd: dict[str, Any] | None
    prev_glossary_fp: str | None
    prev_frozen_range: Any
    existing_frozen_covers: bool
    missing_extra_packs: tuple[str, ...]
    prelim_fp: str | None


def resolve_pass0_prelim_state(
    job_dir: Path,
    target_chunks: list[dict[str, Any]],
    *,
    no_global_glossary_pass: bool,
    force_glossary: bool,
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] = (),
    deps: PipelineDependencies | None = None,
) -> Pass0PrelimState:
    d = resolve_deps(deps)
    use_global_pass0 = (not no_global_glossary_pass) and len(target_chunks) > 1
    glossary_path = job_dir / "glossary.json"
    existing_gd: dict[str, Any] | None = None
    if glossary_path.exists():
        try:
            existing_gd = d.ensure_glossary_schema(d.read_json(glossary_path))
        except Exception:
            existing_gd = None

    prev_glossary_fp = (
        d.compute_glossary_fingerprint(existing_gd)
        if existing_gd is not None
        else None
    )
    prev_frozen_range = (
        existing_gd.get("frozen_range") if existing_gd is not None else None
    )
    existing_packs = (
        {str(p) for p in (existing_gd.get("glossary_packs") or []) if str(p)}
        if existing_gd
        else set()
    )
    candidate_refs: list[str] = list(extra_glossary_packs or ())
    if existing_packs and glossary_packs:
        # Check profile packs when glossary.json already records applied glossary_packs,
        # preserving reuse for synthetic/legacy fixtures that omit glossary_packs.
        candidate_refs = [*glossary_packs, *candidate_refs]
    missing_extra_packs = tuple(
        dict.fromkeys(
            name
            for ref in candidate_refs
            if (name := _normalize_pack_ref_name(str(ref)))
            and name not in existing_packs
        )
    )
    existing_frozen_covers = (
        existing_gd is not None
        and d.is_glossary_frozen_for_range(existing_gd, target_chunks)
        and not force_glossary
        and not missing_extra_packs
    )

    if use_global_pass0 and existing_frozen_covers:
        prelim_fp: str | None = prev_glossary_fp
    elif (
        not use_global_pass0
        and not force_glossary
        and not missing_extra_packs
        and existing_gd is not None
        and bool(existing_gd.get("frozen"))
    ):
        prelim_fp = prev_glossary_fp
    elif force_glossary or use_global_pass0 or missing_extra_packs:
        prelim_fp = "__pending_glossary_rebuild__"
    else:
        prelim_fp = None

    return Pass0PrelimState(
        use_global_pass0=use_global_pass0,
        glossary_path=glossary_path,
        existing_gd=existing_gd,
        prev_glossary_fp=prev_glossary_fp,
        prev_frozen_range=prev_frozen_range,
        existing_frozen_covers=existing_frozen_covers,
        missing_extra_packs=missing_extra_packs,
        prelim_fp=prelim_fp,
    )


def run_pass0_global_blueprint(
    job_dir: Path,
    target_chunks: list[dict[str, Any]],
    *,
    start: int,
    end: int,
    meta: dict[str, Any],
    args: argparse.Namespace,
    runtime_config: RuntimeConfig | None,
    llm_cfg: LLMConfig | None,
    tier2_cfg: LLMConfig | None,
    fallback_cfg: LLMConfig | None,
    audio_cfg: AudioMixConfig,
    requested_bgm_mode: str,
    audio_consistency: str,
    effective_bgm_mode_override: str | None,
    full_source_path: Path | None,
    any_pending: bool,
    prelim: Pass0PrelimState,
    skip_flags: list[bool],
    prepare_chunk_fn: Callable[..., dict[str, Any]],
    is_completed_fn: Callable[..., bool],
    cli_stage_config_fn: Callable[..., dict[str, Any]],
    glossary_packs: Sequence[str] | None = None,
    extra_glossary_packs: Sequence[str] = (),
    hermetic: bool = False,
    deps: PipelineDependencies | None = None,
) -> tuple[
    dict[int, dict[str, Any]],
    dict[str, Any] | None,
    bool,
    str | None,
    str | None,
    list[bool],
]:
    """Execute or reuse the Pass-0 global glossary blueprint across target chunks."""
    d = resolve_deps(deps)
    prepped_by_pos: dict[int, dict[str, Any]] = {}
    pass0_summary: dict[str, Any] | None = None
    pass0_active = False
    active_glossary_fp: str | None = (
        prelim.prelim_fp if prelim.prelim_fp != "__pending_glossary_rebuild__" else None
    )

    if not prelim.use_global_pass0:
        return (
            prepped_by_pos,
            pass0_summary,
            pass0_active,
            active_glossary_fp,
            effective_bgm_mode_override,
            skip_flags,
        )

    if prelim.existing_frozen_covers and prelim.existing_gd is not None:
        pass0_active = True
        active_glossary_fp = prelim.prev_glossary_fp
        d.log(
            f"[Pass-0] Reusing frozen global glossary ({len(prelim.existing_gd.get('glossary') or {})} terms, "
            f"scope={prelim.existing_gd.get('scope')}, fp={active_glossary_fp})"
        )
        pass0_summary = {
            "ran": False,
            "reused_frozen": True,
            "scope": prelim.existing_gd.get("scope"),
            "frozen": bool(prelim.existing_gd.get("frozen")),
            "term_count": len(prelim.existing_gd.get("glossary") or {}),
            "frozen_range": prelim.existing_gd.get("frozen_range"),
            "glossary_fingerprint": active_glossary_fp,
        }
        return (
            prepped_by_pos,
            pass0_summary,
            pass0_active,
            active_glossary_fp,
            effective_bgm_mode_override,
            skip_flags,
        )

    if not (any_pending or args.force_glossary or prelim.missing_extra_packs):
        return (
            prepped_by_pos,
            pass0_summary,
            pass0_active,
            active_glossary_fp,
            effective_bgm_mode_override,
            skip_flags,
        )

    frozen_pack_seed_only = (
        prelim.existing_gd is not None
        and d.is_glossary_frozen_for_range(prelim.existing_gd, target_chunks)
        and not args.force_glossary
        and bool(prelim.missing_extra_packs)
    )

    if frozen_pack_seed_only:
        d.log(
            f"[Pass-0] Seeding missing Glossary Pack(s) {list(prelim.missing_extra_packs)} "
            f"into frozen glossary.json without re-running ASR ..."
        )
        pass0_chunks_input: list[tuple[dict[str, Any], list[dict[str, Any]]]] = [
            (ch, []) for ch in target_chunks
        ]
    else:
        d.log(
            f"[Pass-0 Phase 1/2] Preparing audio-first slice & local ASR across {len(target_chunks)} target chunk(s) "
            f"(chunks {start}..{end}) ..."
        )
        pass0_cues_by_pos: dict[int, list[dict[str, Any]]] = {}
        for pos, ch in enumerate(target_chunks):
            prep_p0 = prepare_chunk_fn(
                job_dir,
                ch,
                meta=meta,
                asr_engine=args.asr_engine,
                asr_model=args.asr_model,
                asr_device=args.asr_device,
                diarizer=getattr(args, "diarizer", None),
                max_height=args.max_height,
                detect_scene_cuts=not args.no_scene_detect,
                force_glossary=bool(args.force_glossary),
                full_source_path=full_source_path,
                audio_only=True,
            )
            pass0_cues_by_pos[pos] = prep_p0["cues"]
            if not prep_p0.get("audio_only", False):
                prepped_by_pos[pos] = prep_p0

        if audio_consistency == "global" and effective_bgm_mode_override is None:
            mode_after_p0 = d.resolve_job_bgm_mode(
                job_dir,
                bgm_mode=requested_bgm_mode,
                audio_consistency=audio_consistency,
                full_source_path=full_source_path
                or (Path(meta["source"]) if meta.get("source_type") == "local" else None),
            )
            if (job_dir / "bgm_decision.json").exists():
                effective_bgm_mode_override = (
                    "none"
                    if (mode_after_p0 == "duck-original" and audio_cfg.orig_weight <= 0)
                    else mode_after_p0
                )

        d.log(
            "[Pass-0 Phase 2/2] Global statistical recall + LLM 4-way classification & freeze ..."
        )
        pass0_chunks_input = [
            (ch, pass0_cues_by_pos[pos]) for pos, ch in enumerate(target_chunks)
        ]

    pass0_tracker = LLMCallTracker()
    tone_kwargs = (
        {"tone": runtime_config.style_profile.tone}
        if runtime_config and runtime_config.tone_active
        else {}
    )
    pack_kwargs = _supported_kwargs(
        d.build_global_pass0_glossary,
        {
            "glossary_packs": glossary_packs,
            "extra_glossary_packs": tuple(extra_glossary_packs or ()),
            "hermetic": bool(hermetic),
        },
    )
    pass0_gd = d.build_global_pass0_glossary(
        pass0_chunks_input,
        meta=meta,
        glossary_path=prelim.glossary_path,
        force=bool(args.force_glossary),
        llm_config=llm_cfg,
        tracker=pass0_tracker,
        from_chunk=start,
        to_chunk=end,
        **tone_kwargs,
        **pack_kwargs,
    )
    pass0_active = True
    active_glossary_fp = d.compute_glossary_fingerprint(pass0_gd)
    pass0_usage = pass0_tracker.summary()
    d.log(
        f"[Pass-0] Froze glossary.json ({len(pass0_gd.get('glossary') or {})} terms, "
        f"scope={pass0_gd.get('scope')}, fp={active_glossary_fp}, calls={pass0_usage['total_calls']})"
    )
    pass0_summary = {
        "ran": True,
        "reused_frozen": False,
        "scope": pass0_gd.get("scope"),
        "frozen": bool(pass0_gd.get("frozen")),
        "term_count": len(pass0_gd.get("glossary") or {}),
        "frozen_range": pass0_gd.get("frozen_range"),
        "glossary_fingerprint": active_glossary_fp,
        "llm_usage": pass0_usage,
    }

    skip_flags = [
        (not args.force_rerun and not getattr(args, "reset_human_edits", False))
        and is_completed_fn(
            job_dir / "chunks" / ch["chunk_id"],
            bilingual=args.bilingual,
            both_subs=args.both_subs,
            no_sub=getattr(args, "no_sub", False),
            expected_chunk=ch,
            expected_stage_config=cli_stage_config_fn(
                args,
                ch,
                llm_config=llm_cfg,
                tier2_config=tier2_cfg,
                fallback_config=fallback_cfg,
                audio_config=audio_cfg,
                effective_mode=effective_bgm_mode_override,
                full_source_path=full_source_path,
            ),
            expected_glossary_fingerprint=active_glossary_fp,
            expected_bgm_mode=effective_bgm_mode_override,
        )
        for ch in target_chunks
    ]

    glossary_changed = (prelim.prev_glossary_fp != active_glossary_fp) or (
        prelim.prev_frozen_range != pass0_gd.get("frozen_range")
    )
    annotated_terms_path = job_dir / "annotated_terms.json"
    if glossary_changed and annotated_terms_path.exists():
        try:
            raw_am = d.read_json(annotated_terms_path)
            if isinstance(raw_am, dict):
                rerun_indices = {
                    int(ch.get("chunk_index", start + p_idx))
                    for p_idx, ch in enumerate(target_chunks)
                    if not skip_flags[p_idx]
                }
                cleaned_am = {
                    str(k): int(v)
                    for k, v in raw_am.items()
                    if int(v) not in rerun_indices
                }
                if cleaned_am != raw_am:
                    d.write_json(annotated_terms_path, cleaned_am)
                    d.log(
                        f"[Pass-0] Cleaned stale annotated_terms.json entries for rerun chunks {sorted(rerun_indices)} "
                        f"({len(raw_am)} -> {len(cleaned_am)})"
                    )
        except Exception:
            pass

    return (
        prepped_by_pos,
        pass0_summary,
        pass0_active,
        active_glossary_fp,
        effective_bgm_mode_override,
        skip_flags,
    )


def compute_next_pending_indices(skip_flags: list[bool]) -> list[int | None]:
    next_pending_after: list[int | None] = [None] * len(skip_flags)
    nxt: int | None = None
    for idx in range(len(skip_flags) - 1, -1, -1):
        next_pending_after[idx] = nxt
        if not skip_flags[idx]:
            nxt = idx
    return next_pending_after


class ChunkPrefetcher:
    """Single-worker background prefetcher passing explicit dependencies without ContextVar."""

    def __init__(
        self,
        *,
        enabled: bool,
        target_chunks: list[dict[str, Any]],
        skip_flags: list[bool],
        prepped_by_pos: dict[int, dict[str, Any]],
        prepare_chunk_fn: Callable[..., dict[str, Any]],
        deps: PipelineDependencies,
    ) -> None:
        self._target_chunks = target_chunks
        self._prepped_by_pos = prepped_by_pos
        self._prepare_chunk_fn = prepare_chunk_fn
        self._deps = deps
        self._next_pending_after = compute_next_pending_indices(skip_flags)
        need_bg = enabled and any(
            (not skip_flags[i]) and (i not in prepped_by_pos)
            for i in range(len(target_chunks))
        )
        self._executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1) if need_bg else None
        )
        self._futures: dict[int, Future[dict[str, Any]]] = {}

    def __enter__(self) -> ChunkPrefetcher:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)

    def resolve_or_prepare(
        self,
        pos: int,
        *,
        job_dir: Path,
        chunk: dict[str, Any],
        meta: dict[str, Any],
        args: argparse.Namespace,
        force_glossary: bool,
        full_source_path: Path | None,
    ) -> tuple[dict[str, Any], bool, float]:
        cid = chunk["chunk_id"]
        if pos in self._prepped_by_pos:
            return self._prepped_by_pos.pop(pos), False, 0.0
        if pos in self._futures:
            fut = self._futures.pop(pos)
            t_wait = time.perf_counter()
            prep = fut.result()
            wait_s = round(time.perf_counter() - t_wait, 3)
            self._deps.log(
                f"[{cid}] Joined prefetched prep (wait={wait_s}s, bg_prep={prep['prep_elapsed_s']}s)"
            )
            return prep, True, wait_s
        prep = self._prepare_chunk_fn(
            job_dir,
            chunk,
            meta=meta,
            asr_engine=args.asr_engine,
            asr_model=args.asr_model,
            asr_device=args.asr_device,
            diarizer=getattr(args, "diarizer", None),
            max_height=args.max_height,
            detect_scene_cuts=not args.no_scene_detect,
            force_glossary=force_glossary,
            full_source_path=full_source_path,
        )
        return prep, False, 0.0

    def schedule_next(
        self,
        pos: int,
        *,
        current_cid: str,
        job_dir: Path,
        meta: dict[str, Any],
        args: argparse.Namespace,
        full_source_path: Path | None,
    ) -> Callable[[], None] | None:
        next_pos = self._next_pending_after[pos]
        if (
            self._executor is None
            or next_pos is None
            or next_pos in self._prepped_by_pos
            or next_pos in self._futures
        ):
            return None

        next_ch = self._target_chunks[next_pos]
        self._deps.log(
            f"[prefetch] Scheduling background prepare (slice + ASR) for {next_ch['chunk_id']} "
            f"while {current_cid} runs LLM/TTS IO ..."
        )
        fut = self._executor.submit(
            self._prepare_chunk_fn,
            job_dir,
            next_ch,
            meta=meta,
            asr_engine=args.asr_engine,
            asr_model=args.asr_model,
            asr_device=args.asr_device,
            diarizer=getattr(args, "diarizer", None),
            max_height=args.max_height,
            detect_scene_cuts=not args.no_scene_detect,
            force_glossary=False,
            full_source_path=full_source_path,
        )
        self._futures[next_pos] = fut
        log_fn = self._deps.log

        def _drain_before_render() -> None:
            if not fut.done():
                t_drain = time.perf_counter()
                concurrent.futures.wait([fut])
                log_fn(
                    f"[{current_cid}] Waited {round(time.perf_counter() - t_drain, 3)}s for background prep "
                    "to avoid CPU contention during FFmpeg render"
                )

        return _drain_before_render
