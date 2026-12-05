"""Tests for explicit PipelineDependencies injection, glossary-pack CLI wiring, and glossary promote."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import threading
from unittest.mock import patch

import pytest

from yt2bili_proto import cli
from yt2bili_proto.config import AudioMixConfig, LLMConfig
from yt2bili_proto.glossary import load_glossary_pack
from yt2bili_proto.pipeline import (
    PipelineDependencies,
    chunk_flow,
    pass0_flow,
    plan_flow,
    runner,
    stitch_flow,
)
from yt2bili_proto.utils import read_json, write_json


def _make_job(tmp_path: Path, name: str = "demo_job", *, num_chunks: int = 2) -> tuple[Path, Path, dict, list[dict]]:
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / name
    job_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(tmp_path / "source.mp4"),
        "source_type": "local",
        "title": "Demo Title",
        "duration_ms": num_chunks * 5000,
        "has_manual_subtitles": False,
        "language": "en",
    }
    chunks = [
        {
            "chunk_index": i,
            "chunk_id": f"chunk_{i:03d}",
            "title": f"Part {i}",
            "source_start_ms": i * 5000,
            "source_end_ms": (i + 1) * 5000,
            "duration_ms": 5000,
            "strategy": "fixed",
            "snapped_to_silence": False,
        }
        for i in range(num_chunks)
    ]
    write_json(job_dir / "meta.json", meta)
    write_json(job_dir / "chunks.json", chunks)
    return jobs_dir, job_dir, meta, chunks


def _fake_prep_dict(chunk_dir: Path, chunk: dict) -> dict:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    src = chunk_dir / "source.mp4"
    src.write_bytes(b"synthetic-mp4")
    cues = [
        {
            "id": 1,
            "sentence_id": 1,
            "start_ms": 0,
            "end_ms": 2000,
            "text_en": "Using SceneTree and LLM tools in Godot.",
        }
    ]
    return {
        "chunk_dir": chunk_dir,
        "source_video": src,
        "src_info": {
            "path": str(src),
            "duration_ms": 5000,
            "video_duration_ms": 5000,
            "audio_duration_ms": 5000,
            "width": 1280,
            "height": 720,
            "fps": 30.0,
            "has_video": True,
            "has_audio": True,
        },
        "scenes": [],
        "asr_data": {"provider": "synthetic", "model_size": "tiny", "words": []},
        "cues": cues,
        "bgm_profile": {"recommended_mode": "none"},
        "used_full_source": False,
        "prep_elapsed_s": 0.01,
        "audio_only": False,
    }


def _run_chunk_args(jobs_dir: Path, job: str, **overrides) -> argparse.Namespace:
    base = dict(
        jobs_dir=str(jobs_dir),
        job=job,
        chunk=0,
        range=None,
        asr_engine="auto",
        asr_model="small",
        asr_device="cpu",
        diarizer=None,
        voice="tech",
        tts_provider="edge",
        tts_rate="+0%",
        tts_concurrency=2,
        bgm_mode="none",
        audio_consistency="global",
        bilingual=False,
        both_subs=False,
        no_sub=False,
        sub_box=False,
        no_term_notes=False,
        video_encoder="x264",
        max_height=720,
        no_scene_detect=True,
        force_glossary=False,
        glossary_packs=None,
        two_pass_reflect=False,
        reset_human_edits=False,
        force_rerun=False,
        config=None,
        profile=None,
        channel=None,
        llm_base_url=None,
        llm_model=None,
        llm_api_key_env=None,
        tier2_base_url=None,
        tier2_model=None,
        tier2_api_key_env=None,
        fallback_base_url=None,
        fallback_model=None,
        fallback_api_key_env=None,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def _run_all_args(jobs_dir: Path, job: str, **overrides) -> argparse.Namespace:
    base = vars(_run_chunk_args(jobs_dir, job))
    base.update(
        from_chunk=0,
        to_chunk=None,
        no_full_source=True,
        force_rerun=True,
        no_prefetch=False,
        no_global_glossary_pass=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


def test_zero_contextvar_or_service_magic_in_pipeline_and_cli() -> None:
    root = Path(__file__).resolve().parents[1] / "src" / "yt2bili_proto"
    targets = [
        root / "cli.py",
        root / "pipeline" / "__init__.py",
        root / "pipeline" / "deps.py",
        root / "pipeline" / "plan_flow.py",
        root / "pipeline" / "pass0_flow.py",
        root / "pipeline" / "chunk_flow.py",
        root / "pipeline" / "stitch_flow.py",
        root / "pipeline" / "runner.py",
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        assert "pipeline_services" not in text, f"Found pipeline_services in {path.name}"
        assert "_service(" not in text, f"Found _service( in {path.name}"
        assert "ContextVar(" not in text, f"Found ContextVar( in {path.name}"
        assert "copy_context(" not in text, f"Found copy_context( in {path.name}"
    assert not hasattr(runner, "pipeline_services")
    assert not hasattr(runner, "_service")


def test_plan_flow_explicit_deps_zero_monkeypatch(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    full_audio = tmp_path / "full_audio.m4a"
    full_audio.write_bytes(b"audio")
    events: list[str] = []

    def fake_meta(source: str) -> dict:
        events.append(f"meta:{source}")
        return {
            "source": source,
            "source_type": "local",
            "title": "Plan Test",
            "duration_ms": 12_000,
            "has_manual_subtitles": False,
            "language": "en",
        }

    def fake_dl_audio(meta: dict, job_dir: Path) -> Path:
        events.append("download_audio")
        return full_audio

    def fake_silences(path: Path, **kw) -> list[dict[str, int]]:
        events.append("silences")
        return [{"start_ms": 5900, "end_ms": 6300}]

    def fake_plan_chunks(meta: dict, **kw) -> list[dict]:
        events.append("plan_chunks")
        return [
            {
                "chunk_index": 0,
                "chunk_id": "chunk_000",
                "title": "C0",
                "source_start_ms": 0,
                "source_end_ms": 6000,
                "duration_ms": 6000,
                "snapped_to_silence": True,
            },
            {
                "chunk_index": 1,
                "chunk_id": "chunk_001",
                "title": "C1",
                "source_start_ms": 6000,
                "source_end_ms": 12000,
                "duration_ms": 6000,
                "snapped_to_silence": True,
            },
        ]

    def fake_refine(chunks: list[dict], **kw):
        events.append("refine")
        return chunks, [{"boundary": 0, "status": "safe", "visual_cut_aligned": False, "search_stage": 1}]

    deps = PipelineDependencies(
        log=lambda _msg: None,
        fetch_source_metadata=fake_meta,
        download_full_audio=fake_dl_audio,
        detect_silences=fake_silences,
        plan_chunks=fake_plan_chunks,
        refine_chunk_boundaries_with_asr=fake_refine,
    )
    args = argparse.Namespace(
        jobs_dir=str(jobs_dir),
        job="plan_job",
        source="demo.mp4",
        target_chunk_sec=180,
        max_chunk_sec=300,
        no_full_audio=False,
        no_asr_boundary_snap=False,
    )
    out = plan_flow.cmd_plan(args, deps=deps)
    assert out["ok"] is True
    assert out["command"] == "plan"
    assert out["chunk_count"] == 2
    assert out["boundary_summary"]["safe"] == 1
    assert events == ["meta:demo.mp4", "download_audio", "silences", "plan_chunks", "refine"]
    assert (jobs_dir / "plan_job" / "chunks.json").is_file()
    assert (jobs_dir / "plan_job" / "job_manifest.json").is_file()


def test_stitch_flow_explicit_deps_zero_monkeypatch(tmp_path: Path, monkeypatch) -> None:
    jobs_dir, job_dir, _meta, _chunks = _make_job(tmp_path, "stitch_job", num_chunks=1)
    stitched_out = job_dir / "stitched_dub_sub.mp4"
    stitch_calls: list[dict] = []

    def fake_stitch(jdir: Path, *, hardsub: bool, bilingual: bool) -> Path:
        stitch_calls.append({"job_dir": jdir, "hardsub": hardsub, "bilingual": bilingual})
        stitched_out.write_bytes(b"mp4")
        write_json(
            jdir / "stitch_report.json",
            {
                "audio_stitch_mode": "pcm_zero_drift",
                "bilingual": bilingual,
                "subtitle_variant": "zh_single",
                "av_delta_ms": 0,
                "stitched_chunks": ["chunk_000"],
                "missing_chunks": [],
            },
        )
        write_json(jdir / "timeline_map.json", {"version": 1, "chunks": []})
        return stitched_out

    deps = PipelineDependencies(log=lambda _msg: None, stitch_chunks=fake_stitch)
    args = argparse.Namespace(
        jobs_dir=str(jobs_dir),
        job="stitch_job",
        config=None,
        profile=None,
        channel=None,
        clean=False,
        bilingual=False,
    )
    out = stitch_flow.cmd_stitch(args, deps=deps)
    assert out["ok"] is True
    assert out["command"] == "stitch"
    assert out["output"] == str(stitched_out)
    assert out["audio_stitch_mode"] == "pcm_zero_drift"
    assert stitch_calls == [{"job_dir": job_dir, "hardsub": True, "bilingual": False}]
    manifest_path = job_dir / "job_manifest.json"
    first_fp = read_json(manifest_path)["stages"]["S9"]["input_fp"]
    stitch_flow.cmd_stitch(args, deps=deps)
    assert read_json(manifest_path)["stages"]["S9"]["input_fp"] == first_fp
    from yt2bili_proto import media
    monkeypatch.setattr(media, "PCM_STITCH_POLICY", "new-test-policy")
    stitch_flow.cmd_stitch(args, deps=deps)
    assert read_json(manifest_path)["stages"]["S9"]["input_fp"] != first_fp
    assert len(stitch_calls) == 3


def test_chunk_flow_explicit_deps_and_background_prefetch_thread(tmp_path: Path) -> None:
    jobs_dir, job_dir, _meta, chunks = _make_job(tmp_path, "prefetch_job", num_chunks=2)
    prep_threads: list[tuple[str, int]] = []
    executed_ids: list[str] = []

    def fake_prepare(jdir: Path, ch: dict, **kw) -> dict:
        prep_threads.append((ch["chunk_id"], threading.get_ident()))
        return _fake_prep_dict(jdir / "chunks" / ch["chunk_id"], ch)

    def fake_execute(jdir: Path, ch: dict, *, prep: dict, before_render_wait=None, **kw) -> dict:
        executed_ids.append(ch["chunk_id"])
        if before_render_wait is not None:
            before_render_wait()
        return {"ok": True, "chunk_id": ch["chunk_id"], "chunk_title": ch["title"]}

    deps = PipelineDependencies(
        log=lambda _msg: None,
        resolve_cli_llm_configs=lambda _a: (LLMConfig(model="demo"), None, LLMConfig(model="fb")),
        resolve_job_bgm_mode=lambda *a, **k: "none",
        prepare_chunk_stage=fake_prepare,
        execute_chunk_stage=fake_execute,
    )
    args = _run_all_args(
        jobs_dir,
        "prefetch_job",
        no_global_glossary_pass=True,
        no_prefetch=False,
    )
    main_tid = threading.get_ident()
    out = chunk_flow.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out["ok"] is True
    assert out["executed"] == 2
    assert executed_ids == ["chunk_000", "chunk_001"]
    assert out["results"][1]["prefetched"] is True
    # Background worker thread received the injected prepare_chunk_stage without ContextVar!
    chunk1_tids = [tid for cid, tid in prep_threads if cid == "chunk_001"]
    assert chunk1_tids and chunk1_tids[0] != main_tid


def test_cli_glossary_pack_flag_repeatable_on_run_chunk_and_run_all() -> None:
    parser = cli._build_parser()
    rc = parser.parse_args(
        [
            "run-chunk",
            "--job",
            "j1",
            "--glossary-pack",
            "gamedev_godot",
            "--glossary-pack",
            "custom.toml",
        ]
    )
    assert rc.glossary_packs == ["gamedev_godot", "custom.toml"]

    ra = parser.parse_args(
        [
            "run-all",
            "--job",
            "j1",
            "--glossary-pack",
            "ai_coding",
            "--glossary-pack",
            "gaming_acg",
        ]
    )
    assert ra.glossary_packs == ["ai_coding", "gaming_acg"]

    rc_default = parser.parse_args(["run-chunk", "--job", "j1"])
    assert rc_default.glossary_packs is None


def test_run_chunk_wires_style_profile_packs_extra_packs_and_hermetic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_dir, job_dir, _meta, chunks = _make_job(tmp_path, "pack_chunk_job", num_chunks=1)
    cfg_path = tmp_path / "hermetic.toml"
    cfg_path.write_text("", encoding="utf-8")
    monkeypatch.delenv("YT2BILI_CONFIG", raising=False)

    captured_glossary_calls: list[dict] = []

    def fake_extract_glossary(
        meta,
        sample_cues,
        glossary_path,
        *,
        force=False,
        llm_config=None,
        tracker=None,
        tone=None,
        glossary_packs=None,
        extra_glossary_packs=None,
        hermetic=False,
    ):
        captured_glossary_calls.append(
            {
                "glossary_packs": glossary_packs,
                "extra_glossary_packs": extra_glossary_packs,
                "hermetic": hermetic,
            }
        )
        gd = {"glossary": {}, "frozen": True, "scope": "chunk"}
        write_json(glossary_path, gd)
        return gd

    def fake_translate(cues, *, out_path, **kw):
        out = [{**c, "en_clean": c["text_en"], "zh_draft": "演示。", "zh_initial": "演示。"} for c in cues]
        write_json(out_path, {"cues": out})
        return out

    deps = PipelineDependencies(
        log=lambda _msg: None,
        resolve_cli_llm_configs=lambda _a: (LLMConfig(model="demo"), None, LLMConfig(model="fb")),
        resolve_job_bgm_mode=lambda *a, **k: "none",
        prepare_chunk_stage=lambda jd, ch, **kw: _fake_prep_dict(jd / "chunks" / ch["chunk_id"], ch),
        extract_or_load_glossary=fake_extract_glossary,
        translate_cues_in_blocks=fake_translate,
        dub_mix_and_render=lambda **kw: {"ok": True, "chunk_id": kw["chunk"]["chunk_id"]},
    )

    args = _run_chunk_args(
        jobs_dir,
        "pack_chunk_job",
        profile="gaming_commentary",
        glossary_packs=["ai_coding", "custom.toml"],
        config=str(cfg_path),
    )
    out = chunk_flow.cmd_run_chunk(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out["ok"] is True
    assert captured_glossary_calls == [
        {
            "glossary_packs": ("base", "gamedev_godot", "gaming_acg"),
            "extra_glossary_packs": ("ai_coding", "custom.toml"),
            "hermetic": True,
        }
    ]


def test_run_all_wires_glossary_packs_and_hermetic_into_pass0_and_narrow_fake_safe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    jobs_dir, job_dir, _meta, _chunks = _make_job(tmp_path, "pack_all_job", num_chunks=2)
    cfg_path = tmp_path / "hermetic.toml"
    cfg_path.write_text("", encoding="utf-8")
    monkeypatch.setenv("YT2BILI_CONFIG", str(cfg_path))

    pass0_calls: list[dict] = []
    exec_calls: list[dict] = []

    def fake_pass0(
        chunks_cues,
        *,
        meta,
        glossary_path=None,
        force=False,
        llm_config=None,
        tracker=None,
        from_chunk=None,
        to_chunk=None,
        tone=None,
        glossary_packs=None,
        extra_glossary_packs=None,
        hermetic=False,
    ):
        pass0_calls.append(
            {
                "glossary_packs": glossary_packs,
                "extra_glossary_packs": extra_glossary_packs,
                "hermetic": hermetic,
            }
        )
        gd = {
            "scope": "global_pass0",
            "frozen": True,
            "frozen_range": {"from_chunk": from_chunk, "to_chunk": to_chunk, "chunk_ids": ["chunk_000", "chunk_001"]},
            "glossary_packs": list(glossary_packs or ()) + list(extra_glossary_packs or ()),
            "glossary": {"SceneTree": "SceneTree"},
        }
        if glossary_path is not None:
            write_json(glossary_path, gd)
        return gd

    def fake_exec(jdir: Path, ch: dict, *, prep: dict, **kw) -> dict:
        exec_calls.append(
            {
                "chunk_id": ch["chunk_id"],
                "glossary_packs": kw.get("glossary_packs"),
                "extra_glossary_packs": kw.get("extra_glossary_packs"),
                "hermetic": kw.get("hermetic"),
            }
        )
        return {"ok": True, "chunk_id": ch["chunk_id"], "chunk_title": ch["title"]}

    deps = PipelineDependencies(
        log=lambda _msg: None,
        resolve_cli_llm_configs=lambda _a: (LLMConfig(model="demo"), None, LLMConfig(model="fb")),
        resolve_job_bgm_mode=lambda *a, **k: "none",
        prepare_chunk_stage=lambda jd, ch, **kw: _fake_prep_dict(jd / "chunks" / ch["chunk_id"], ch),
        build_global_pass0_glossary=fake_pass0,
        execute_chunk_stage=fake_exec,
    )
    args = _run_all_args(
        jobs_dir,
        "pack_all_job",
        profile="tech_walkthrough",
        glossary_packs=["gamedev_godot"],
        no_prefetch=True,
    )
    out = chunk_flow.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out["ok"] is True
    assert pass0_calls == [
        {
            "glossary_packs": ("base", "ai_coding"),
            "extra_glossary_packs": ("gamedev_godot",),
            "hermetic": True,
        }
    ]
    assert len(exec_calls) == 2
    assert all(c["glossary_packs"] == ("base", "ai_coding") for c in exec_calls)
    assert all(c["extra_glossary_packs"] == ("gamedev_godot",) for c in exec_calls)
    assert all(c["hermetic"] is True for c in exec_calls)

    # Also verify narrow fake signatures (without glossary_packs/hermetic/**kwargs) do NOT TypeError
    narrow_called: list[str] = []

    def narrow_pass0(
        chunks_cues,
        *,
        meta,
        glossary_path=None,
        force=False,
        llm_config=None,
        tracker=None,
        from_chunk=None,
        to_chunk=None,
        tone=None,
    ):
        narrow_called.append("pass0")
        return {"scope": "global_pass0", "frozen": True, "glossary": {}}

    deps_narrow = PipelineDependencies(
        log=lambda _msg: None,
        resolve_cli_llm_configs=lambda _a: (LLMConfig(model="demo"), None, LLMConfig(model="fb")),
        resolve_job_bgm_mode=lambda *a, **k: "none",
        prepare_chunk_stage=lambda jd, ch, **kw: _fake_prep_dict(jd / "chunks" / ch["chunk_id"], ch),
        build_global_pass0_glossary=narrow_pass0,
        execute_chunk_stage=fake_exec,
    )
    args_narrow = _run_all_args(
        jobs_dir,
        "pack_all_job",
        profile="tech_walkthrough",
        glossary_packs=["gamedev_godot"],
        force_glossary=True,
        no_prefetch=True,
    )
    out_narrow = chunk_flow.cmd_run_all(
        args_narrow, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps_narrow
    )
    assert out_narrow["ok"] is True
    assert narrow_called == ["pass0"]


def _invoke_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    exit_code = 0
    with (
        patch.object(sys, "argv", ["yt2bili-proto", *argv]),
        patch.object(sys, "stdout", stdout),
        patch.object(sys, "stderr", stderr),
    ):
        try:
            cli.main()
        except SystemExit as exc:
            exit_code = int(exc.code) if isinstance(exc.code, int) else 1
    return exit_code, stdout.getvalue(), stderr.getvalue()


def test_cli_glossary_promote_dry_run_terms_write_conflicts_and_json(tmp_path: Path) -> None:
    jobs_root = tmp_path / "jobs"
    job_dir = jobs_root / "promo_job"
    job_dir.mkdir(parents=True)
    write_json(
        job_dir / "glossary.json",
        {
            "version": 2,
            "glossary": {
                "Tool Calling": "工具调用",
                "NodePath": "NodePath",
            },
            "term_entries": {
                "Tool Calling": {
                    "source": "Tool Calling",
                    "target": "工具调用",
                    "policy": "translate",
                    "strictness": "hard",
                    "status": "confirmed",
                    "origin": "human",
                },
                "NodePath": {
                    "source": "NodePath",
                    "target": "NodePath",
                    "policy": "keep_with_note",
                    "strictness": "hard",
                    "note": "节点路径",
                    "status": "confirmed",
                    "origin": "manual",
                },
                "DraftTerm": {
                    "source": "DraftTerm",
                    "target": "草稿",
                    "policy": "translate",
                    "strictness": "soft",
                    "status": "proposed",
                    "origin": "llm",
                },
            },
        },
    )
    target_toml = tmp_path / "custom_pack.toml"

    # 1. Default mode is dry-run: does NOT create file, emits single valid JSON line on stdout
    code, out, err = _invoke_cli(
        [
            "glossary",
            "promote",
            "--job",
            "promo_job",
            "--jobs-root",
            str(jobs_root),
            "--to",
            str(target_toml),
            "--json",
        ]
    )
    assert code == 0, f"stderr={err} stdout={out}"
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["ok"] is True
    assert payload["mode"] == "dry-run"
    assert payload["written"] is False
    assert payload["summary"]["added_count"] == 2
    assert payload["summary"]["skipped_unconfirmed_count"] == 1
    assert not target_toml.exists()

    # 2. --terms filters subset and --write atomically writes valid TOML
    code_w, out_w, err_w = _invoke_cli(
        [
            "glossary",
            "promote",
            "--job",
            "promo_job",
            "--jobs-root",
            str(jobs_root),
            "--to",
            str(target_toml),
            "--terms",
            "Tool Calling",
            "--write",
            "--json",
        ]
    )
    assert code_w == 0, f"stderr={err_w} stdout={out_w}"
    payload_w = json.loads(out_w.strip())
    assert payload_w["ok"] is True
    assert payload_w["mode"] == "write"
    assert payload_w["written"] is True
    assert Path(payload_w["written_path"]) == target_toml.resolve()
    assert target_toml.is_file()
    loaded = load_glossary_pack(target_toml)
    assert [e.source for e in loaded.entries] == ["Tool Calling"]
    assert loaded.entries[0].target == "工具调用"

    # 3. Conflict on --write without --allow-conflicts blocks with exit code 2 and preserves TOML
    write_json(
        job_dir / "glossary.json",
        {
            "version": 2,
            "glossary": {"Tool Calling": "函数工具调用"},
            "term_entries": {
                "Tool Calling": {
                    "source": "Tool Calling",
                    "target": "函数工具调用",
                    "policy": "translate",
                    "strictness": "hard",
                    "status": "confirmed",
                    "origin": "human",
                }
            },
        },
    )
    code_c, out_c, _ = _invoke_cli(
        [
            "glossary",
            "promote",
            "--job",
            "promo_job",
            "--jobs-root",
            str(jobs_root),
            "--to",
            str(target_toml),
            "--write",
            "--json",
        ]
    )
    assert code_c == 2
    payload_c = json.loads(out_c.strip())
    assert payload_c["ok"] is False
    assert payload_c["written"] is False
    assert payload_c["summary"]["conflict_count"] == 1
    assert load_glossary_pack(target_toml).entries[0].target == "工具调用"

    # 4. --write --allow-conflicts overwrites cleanly
    code_a, out_a, _ = _invoke_cli(
        [
            "glossary",
            "promote",
            "--job",
            "promo_job",
            "--jobs-root",
            str(jobs_root),
            "--to",
            str(target_toml),
            "--write",
            "--allow-conflicts",
            "--json",
        ]
    )
    assert code_a == 0
    payload_a = json.loads(out_a.strip())
    assert payload_a["ok"] is True
    assert payload_a["written"] is True
    assert load_glossary_pack(target_toml).entries[0].target == "函数工具调用"

    # 5. Plain text dry-run (no --json) prints human-readable diff cleanly
    code_txt, out_txt, _ = _invoke_cli(
        [
            "glossary",
            "promote",
            "--job",
            "promo_job",
            "--jobs-root",
            str(jobs_root),
            "--to",
            str(target_toml),
            "--dry-run",
        ]
    )
    assert code_txt == 0
    assert "Glossary Promotion Plan" in out_txt


def test_pass0_custom_pack_and_profile_switch_verify_inputs_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass-0 verifies synthetic source input, activates packs and reuses exact builds."""
    jobs_dir, job_dir, _meta, chunks = _make_job(tmp_path, "frozen_pack_job", num_chunks=2)
    cfg_path = tmp_path / "hermetic.toml"
    cfg_path.write_text("", encoding="utf-8")
    monkeypatch.delenv("YT2BILI_CONFIG", raising=False)

    custom_pack = tmp_path / "my_custom_terms.toml"
    custom_pack.write_text(
        'name = "studio_terms"\n'
        'version = "1.0"\n'
        '[translate]\n'
        '"RenderGraph" = { target = "渲染图", strictness = "hard" }\n',
        encoding="utf-8",
    )

    write_json(
        job_dir / "glossary.json",
        {
            "version": 2,
            "scope": "global_pass0",
            "frozen": True,
            "frozen_range": {
                "from_chunk": 0,
                "to_chunk": 1,
                "chunk_ids": ["chunk_000", "chunk_001"],
            },
            "glossary_packs": ["base", "ai_coding"],
            "glossary": {"Agent": "智能体"},
        },
    )

    pass0_prep_calls: list[str] = []
    exec_calls: list[str] = []
    completed_fps: dict[str, str] = {}

    def fake_prepare(jdir: Path, ch: dict, *, audio_only: bool = False, **kw) -> dict:
        if audio_only:
            pass0_prep_calls.append(ch["chunk_id"])
        prep = _fake_prep_dict(jdir / "chunks" / ch["chunk_id"], ch)
        prep["cues"][0]["text_en"] += " RenderGraph."
        return prep

    def fake_execute(jdir: Path, ch: dict, *, prep: dict, **kw) -> dict:
        exec_calls.append(ch["chunk_id"])
        gd = json.loads((jdir / "glossary.json").read_text(encoding="utf-8"))
        from yt2bili_proto.glossary import compute_glossary_fingerprint, ensure_glossary_schema

        completed_fps[ch["chunk_id"]] = compute_glossary_fingerprint(ensure_glossary_schema(gd))
        return {"ok": True, "chunk_id": ch["chunk_id"], "chunk_title": ch["title"]}

    def fake_is_completed(chunk_dir: Path, *, expected_glossary_fingerprint=None, **kw) -> bool:
        cid = chunk_dir.name
        return (
            cid in completed_fps
            and expected_glossary_fingerprint is not None
            and completed_fps[cid] == expected_glossary_fingerprint
        )

    class OfflineTransport:
        def complete(self, prompt, **kwargs):
            requested = json.loads(prompt.split("全片候选词：\n", 1)[1])
            return json.dumps({"decisions": [{"candidate_id": c["candidate_id"], "source": c["term"],
                                              "action": "ignore"} for c in requested]})

    from yt2bili_proto.translation.tier1 import build_global_pass0_glossary

    deps = PipelineDependencies(
        log=lambda _msg: None,
        build_global_pass0_glossary=lambda *a, **k: build_global_pass0_glossary(*a, **k, llm_client=OfflineTransport()),
        resolve_cli_llm_configs=lambda _a: (LLMConfig(model="demo"), None, LLMConfig(model="fb")),
        resolve_job_bgm_mode=lambda *a, **k: "none",
        prepare_chunk_stage=fake_prepare,
        execute_chunk_stage=fake_execute,
        is_chunk_completed=fake_is_completed,
    )

    # (i) Run 1 with --glossary-pack <tmp>/my_custom_terms.toml (name="studio_terms"):
    #     must seed the custom pack with ZERO Pass-0 audio_only ASR calls.
    args_custom = _run_all_args(
        jobs_dir,
        "frozen_pack_job",
        profile="tech_walkthrough",
        glossary_packs=[str(custom_pack)],
        config=str(cfg_path),
        force_rerun=False,
        no_prefetch=True,
    )
    out1 = chunk_flow.cmd_run_all(args_custom, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out1["ok"] is True
    assert pass0_prep_calls == ["chunk_000", "chunk_001"]
    assert out1["glossary_pass0"]["ran"] is True
    assert out1["glossary_pass0"]["reused_frozen"] is False
    seeded_gd = json.loads((job_dir / "glossary.json").read_text(encoding="utf-8"))
    assert "studio_terms" in seeded_gd["glossary_packs"]
    assert seeded_gd["glossary"]["RenderGraph"] == "渲染图"
    assert exec_calls == ["chunk_000", "chunk_001"]

    # (i-resume) Run 2 with the exact same .toml path must resolve name="studio_terms",
    #            see missing_extra_packs == (), reuse frozen glossary, and skip both chunks!
    prelim_resume = pass0_flow.resolve_pass0_prelim_state(
        job_dir,
        chunks,
        no_global_glossary_pass=False,
        force_glossary=False,
        glossary_packs=("base", "ai_coding"),
        extra_glossary_packs=(str(custom_pack),),
        deps=deps,
    )
    assert prelim_resume.missing_extra_packs == ()
    assert prelim_resume.existing_frozen_covers is False

    exec_calls.clear()
    out2 = chunk_flow.cmd_run_all(args_custom, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out2["ok"] is True
    assert pass0_prep_calls == ["chunk_000", "chunk_001"] * 2
    assert out2["glossary_pass0"]["ran"] is False
    assert out2["glossary_pass0"]["reused_frozen"] is True
    assert out2["skipped"] == 2
    assert out2["executed"] == 0
    assert exec_calls == []

    # (ii) Switch --profile to gaming_commentary on frozen glossary with ["base", "ai_coding", "studio_terms"]:
    #      must detect missing profile packs ("gamedev_godot", "gaming_acg"), seed with ZERO Pass-0 ASR calls,
    #      and then reuse frozen on the next resume!
    prelim_switch = pass0_flow.resolve_pass0_prelim_state(
        job_dir,
        chunks,
        no_global_glossary_pass=False,
        force_glossary=False,
        glossary_packs=("base", "gamedev_godot", "gaming_acg"),
        extra_glossary_packs=(),
        deps=deps,
    )
    assert prelim_switch.missing_extra_packs == ("gamedev_godot", "gaming_acg")
    assert prelim_switch.existing_frozen_covers is False

    args_gaming = _run_all_args(
        jobs_dir,
        "frozen_pack_job",
        profile="gaming_commentary",
        glossary_packs=None,
        config=str(cfg_path),
        force_rerun=False,
        no_prefetch=True,
    )
    out3 = chunk_flow.cmd_run_all(args_gaming, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out3["ok"] is True
    assert pass0_prep_calls == ["chunk_000", "chunk_001"] * 3
    assert out3["glossary_pass0"]["ran"] is True
    assert out3["glossary_pass0"]["reused_frozen"] is False
    switched_gd = json.loads((job_dir / "glossary.json").read_text(encoding="utf-8"))
    assert "gamedev_godot" in switched_gd["glossary_packs"]
    assert "gaming_acg" in switched_gd["glossary_packs"]
    assert exec_calls == ["chunk_000", "chunk_001"]

    exec_calls.clear()
    out4 = chunk_flow.cmd_run_all(args_gaming, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert out4["ok"] is True
    assert pass0_prep_calls == ["chunk_000", "chunk_001"] * 4
    assert out4["glossary_pass0"]["ran"] is False
    assert out4["glossary_pass0"]["reused_frozen"] is True
    assert out4["skipped"] == 2
    assert exec_calls == []
