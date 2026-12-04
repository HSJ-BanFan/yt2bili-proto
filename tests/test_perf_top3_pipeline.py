"""Behavioral tests for Top-3 structural video pipeline optimizations.

Covers:
1. Audio-first Pass-0 glossary pre-scan + restored staggered background prefetch (zero duplicate ASR).
2. Single-stage direct-source video rendering & mixing (eliminating CRF17 intermediate source.mp4).
3. Duration-rewrite & re-TTS churn reduction (calibrated Tier-1 budgets, pre-TTS coherence gate,
   rubberband-aware natural deadband, Round-2 high-risk gating, and low-risk vs high-risk Tier-2 routing).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from yt2bili_proto import cli, dubber, media, render, translator
from yt2bili_proto.config import AudioMixConfig, LLMConfig
from yt2bili_proto.pipeline import runner
from yt2bili_proto.utils import read_json, write_json


def _write_pcm_wav(path: Path, duration_ms: int, sample_rate: int = 16000, channels: int = 1) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(round(sample_rate * duration_ms / 1000.0)))
    samples = np.zeros(frames * channels, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return path


def _base_run_all_args(jobs_dir: Path, job: str = "perf_job", **overrides) -> argparse.Namespace:
    defaults = dict(
        jobs_dir=str(jobs_dir),
        job=job,
        from_chunk=0,
        to_chunk=1,
        no_full_source=False,
        force_rerun=False,
        no_prefetch=False,
        no_global_glossary_pass=False,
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
        max_height=1080,
        no_scene_detect=False,
        force_glossary=False,
        reset_human_edits=False,
        config=None,
        profile=None,
        channel=None,
        llm_base_url="http://127.0.0.1:9999/v1",
        llm_model="tier1-m",
        llm_api_key_env=None,
        tier2_base_url=None,
        tier2_model=None,
        tier2_api_key_env=None,
        fallback_base_url=None,
        fallback_model=None,
        fallback_api_key_env=None,
        two_pass_reflect=False,
    )
    defaults.update(overrides)
    return argparse.Namespace(**defaults)


def test_detect_silences_excludes_video_stream_with_vn_and_audio_map(tmp_path, monkeypatch):
    video = tmp_path / "input.mp4"
    video.write_bytes(b"mp4")
    captured: list[list[str]] = []

    def fake_run_cmd(argv, **kwargs):
        captured.append(list(argv))
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="",
            stderr="[silencedetect @ 0] silence_start: 1.200\n[silencedetect @ 0] silence_end: 1.800 | silence_duration: 0.600\n",
        )

    monkeypatch.setattr(media, "run_cmd", fake_run_cmd)
    spans = media.detect_silences(video)
    assert spans == [{"start_ms": 1200, "end_ms": 1800, "mid_ms": 1500}]
    cmd = captured[0]
    assert "-vn" in cmd
    assert "-map" in cmd
    map_target = cmd[cmd.index("-map") + 1]
    assert map_target.startswith("0:a:0")


def test_pass0_runs_audio_first_without_video_prep_and_restores_background_prefetch(tmp_path):
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "perf_job"
    job_dir.mkdir(parents=True)

    full_source = job_dir / "full_source.mp4"
    full_source.write_bytes(b"0" * 200_000)
    full_audio = _write_pcm_wav(job_dir / "full_audio.wav", duration_ms=10_000)

    meta = {
        "video_id": "v_perf",
        "title": "Perf Demo",
        "source_type": "local",
        "source": str(full_source),
        "full_audio_path": str(full_audio),
        "language": "en",
        "duration_ms": 10_000,
        "chapters": [],
    }
    chunks = [
        {
            "chunk_index": 0,
            "chunk_id": "chunk_000",
            "title": "Part 0",
            "source_start_ms": 0,
            "source_end_ms": 5000,
            "duration_ms": 5000,
        },
        {
            "chunk_index": 1,
            "chunk_id": "chunk_001",
            "title": "Part 1",
            "source_start_ms": 5000,
            "source_end_ms": 10_000,
            "duration_ms": 5000,
        },
    ]
    write_json(job_dir / "meta.json", meta)
    write_json(job_dir / "chunks.json", chunks)

    timeline: list[tuple[str, str]] = []
    asr_calls: list[str] = []
    scene_calls: list[str] = []

    def fake_extract_chunk_audio(full_a: Path, ch: dict, wav_out: Path) -> Path:
        timeline.append(("audio_slice", ch["chunk_id"]))
        return _write_pcm_wav(wav_out, duration_ms=int(ch["duration_ms"]))

    def fake_prepare_media(meta_d, ch, cdir, **kwargs) -> Path:
        timeline.append(("video_media_slice", ch["chunk_id"]))
        p = cdir / "source.mp4"
        p.write_bytes(b"0" * 20_000)
        return p

    def fake_detect_scenes(vpath: Path, *args, **kwargs) -> list[int]:
        cid = vpath.parent.name if vpath.name == "source.mp4" else f"seek_{kwargs.get('start_ms', 0)}"
        scene_calls.append(cid)
        timeline.append(("detect_scenes", cid))
        return [2400]

    def fake_asr(wav_p: Path, out_json: Path, **kwargs) -> dict:
        cid = wav_p.parent.name
        asr_calls.append(cid)
        timeline.append(("asr", cid))
        payload = {
            "provider": "onnx-asr-parakeet",
            "model_size": "nemo-parakeet-tdt-0.6b-v3:int8",
            "device_used": "cpu",
            "compute_type": "int8",
            "elapsed_s": 0.05,
            "words": [
                {"word": "Testing", "start_ms": 100, "end_ms": 600},
                {"word": "DiagramEngine", "start_ms": 650, "end_ms": 1400},
                {"word": "now.", "start_ms": 1450, "end_ms": 1900},
            ],
        }
        write_json(out_json, payload)
        return payload

    def fake_pass0_glossary(chunks_cues, **kwargs):
        # At Pass-0 time, NO video slicing or scene detection should have occurred!
        assert not any(ev[0] in ("video_media_slice", "detect_scenes") for ev in timeline), (
            f"Pass-0 prematurely ran video prep before glossary freeze: {timeline}"
        )
        timeline.append(("pass0_freeze", str(len(chunks_cues))))
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "frozen_range": {
                    "from_chunk": 0,
                    "to_chunk": 1,
                    "chunk_ids": ["chunk_000", "chunk_001"],
                },
                "glossary": {"DiagramEngine": "DiagramEngine"},
            }
        )
        if kwargs.get("glossary_path") is not None:
            write_json(kwargs["glossary_path"], gd)
        return gd

    def fake_execute(jdir: Path, ch: dict, *, prep: dict, before_render_wait=None, **kwargs):
        timeline.append(("execute", ch["chunk_id"]))
        # Scene-aware final prep must be ready before execute runs
        assert prep.get("scenes") == [2400]
        assert not prep.get("audio_only", False)
        if before_render_wait is not None:
            before_render_wait()
        return {
            "ok": True,
            "chunk_id": ch["chunk_id"],
            "chunk_title": ch["title"],
            "sync_metrics": {"needs_review_cues": 0, "overflow_cues": 0, "truncated_tail_cues": 0},
        }

    services = {
        "download_full_source": lambda m, jd, **kw: full_source,
        "extract_chunk_audio_from_full": fake_extract_chunk_audio,
        "prepare_chunk_media": fake_prepare_media,
        "detect_scenes": fake_detect_scenes,
        "transcribe_chunk_auto": fake_asr,
        "ffprobe_media": lambda p: {
            "path": str(p),
            "duration_ms": 10_000 if Path(p).name == "full_source.mp4" else 5000,
            "video_duration_ms": 10_000 if Path(p).name == "full_source.mp4" else 5000,
            "audio_duration_ms": 10_000 if Path(p).name == "full_source.mp4" else 5000,
            "width": 1920,
            "height": 1080,
            "fps": 60.0,
            "has_video": True,
            "has_audio": True,
        },
        "build_global_pass0_glossary": fake_pass0_glossary,
        "_execute_chunk_stage": fake_execute,
    }

    args = _base_run_all_args(jobs_dir)
    with runner.pipeline_services(services):
        out = runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"))

    assert out["ok"] is True
    assert out["executed"] == 2
    assert out["glossary_pass0"]["ran"] is True
    # ASR must run AT MOST ONCE per chunk (during Pass-0), never duplicated during deferred video prep!
    assert asr_calls == ["chunk_000", "chunk_001"]
    # Chunk 1's deferred video/scene prep MUST have been prefetched in background while Chunk 0 executed!
    assert out["results"][1]["prefetched"] is True


def _make_synthetic_mp4(path: Path, duration_s: float = 4.0, fps: int = 60, width: int = 640, height: int = 360) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_s}",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration_s}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(path),
        ],
        check=True,
    )
    return path


def test_single_stage_direct_source_skips_crf17_intermediate_and_stitches_cleanly(tmp_path):
    job_dir = tmp_path / "jobs" / "single_stage_job"
    job_dir.mkdir(parents=True)
    full_source = _make_synthetic_mp4(job_dir / "full_source.mp4", duration_s=4.0, fps=60)
    # Ensure >100KB so _resolve_full_source_path auto-detects full_source.mp4 as well
    if full_source.stat().st_size <= 100_000:
        full_source = _make_synthetic_mp4(job_dir / "full_source.mp4", duration_s=4.0, fps=60, width=1280, height=720)

    meta = {
        "video_id": "v_single",
        "title": "Single Stage Demo",
        "source_type": "local",
        "source": str(full_source),
        "language": "en",
        "duration_ms": 4000,
        "chapters": [],
    }
    chunks = [
        {
            "chunk_index": 0,
            "chunk_id": "chunk_000",
            "title": "Part 0",
            "source_start_ms": 0,
            "source_end_ms": 2000,
            "duration_ms": 2000,
        },
        {
            "chunk_index": 1,
            "chunk_id": "chunk_001",
            "title": "Part 1",
            "source_start_ms": 2000,
            "source_end_ms": 4000,
            "duration_ms": 2000,
        },
    ]
    write_json(job_dir / "meta.json", meta)
    write_json(job_dir / "chunks.json", chunks)

    def forbid_crf17_slice(*args, **kwargs):
        raise AssertionError("prepare_chunk_media must NOT be called when direct full_source is available")

    def fake_asr(wav_p: Path, out_json: Path, **kwargs) -> dict:
        payload = {
            "provider": "onnx-asr-parakeet",
            "model_size": "nemo-parakeet-tdt-0.6b-v3:int8",
            "device_used": "cpu",
            "compute_type": "int8",
            "elapsed_s": 0.01,
            "words": [
                {"word": "Hello", "start_ms": 100, "end_ms": 700},
                {"word": "world.", "start_ms": 750, "end_ms": 1500},
            ],
        }
        write_json(out_json, payload)
        return payload

    def fake_sync(cues, *, chunk_dir: Path, chunk_duration_ms: int, **kwargs):
        dub_wav = _write_pcm_wav(chunk_dir / "dub_master.wav", duration_ms=chunk_duration_ms, sample_rate=48000, channels=1)
        synced = [
            {
                **c,
                "en_clean": c.get("en_clean") or c.get("text_en") or "Hello world.",
                "zh_initial": "你好世界。",
                "final_zh": "你好世界。",
                "actual_start_ms": 100,
                "actual_end_ms": 1500,
                "final_tts_ms": 1400,
                "applied_tempo": 1.0,
                "sync_status": "natural",
            }
            for c in cues
        ]
        write_json(chunk_dir / "synced_cues.json", synced)
        return synced, dub_wav

    services = {
        "prepare_chunk_media": forbid_crf17_slice,
        "transcribe_chunk_auto": fake_asr,
        "extract_or_load_glossary": lambda meta_d, cues_l, gpath, **kw: (
            write_json(gpath, {"glossary": {}, "frozen": True, "scope": "global_pass0"})
            or {"glossary": {}, "frozen": True, "scope": "global_pass0"}
        ),
        "translate_cues_in_blocks": lambda cues_l, *, out_path, **kw: (
            write_json(out_path, {"cues": [{**c, "en_clean": c["text_en"], "zh_draft": "你好世界。", "zh_initial": "你好世界。"} for c in cues_l]})
            or [{**c, "en_clean": c["text_en"], "zh_draft": "你好世界。", "zh_initial": "你好世界。"} for c in cues_l]
        ),
        "sync_cues_and_assemble": fake_sync,
    }

    with runner.pipeline_services(services):
        for ch in chunks:
            res = runner._run_single_chunk(
                job_dir,
                ch,
                meta=meta,
                asr_model="small",
                asr_device="cpu",
                voice="tech",
                tts_provider="edge",
                tts_rate="+0%",
                bgm_mode="duck-original",
                bilingual=False,
                both_subs=False,
                sub_box=False,
                max_height=720,
                detect_scene_cuts=True,
                full_source_path=full_source,
                video_encoder="x264",
                audio_config=AudioMixConfig(bgm_mode="duck-original", orig_weight=0.14),
            )
            cdir = job_dir / "chunks" / ch["chunk_id"]
            assert res["ok"] is True
            # No CRF17 intermediate source.mp4 and no redundant clean MP4 during hardsub render!
            assert not (cdir / "source.mp4").exists()
            assert (cdir / "source_meta.json").is_file()
            assert not (cdir / "output_dub_clean.mp4").exists()
            assert (cdir / "output_dub_sub.mp4").is_file()
            assert abs(res["media"]["source_duration_ms"] - 2000) <= 40
            assert abs(res["media"]["sub_duration_ms"] - 2000) <= 60
            review_html = (cdir / "review.html").read_text(encoding="utf-8")
            assert "../../full_source.mp4#t=" in review_html

        # Verify cmd_re_render also works cleanly without chunk_dir/source.mp4!
        rr_args = argparse.Namespace(
            jobs_dir=str(tmp_path / "jobs"),
            job="single_stage_job",
            chunk=1,
            range=None,
            voice="tech",
            tts_provider="edge",
            tts_rate="+0%",
            tts_concurrency=2,
            bgm_mode="duck-original",
            audio_consistency="global",
            bilingual=False,
            both_subs=False,
            no_sub=False,
            sub_box=False,
            no_term_notes=False,
            video_encoder="x264",
            reset_human_edits=False,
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
        rr_out = runner.cmd_re_render(rr_args, audio_config=AudioMixConfig(bgm_mode="duck-original", orig_weight=0.14))
        assert rr_out["ok"] is True
        assert rr_out["command"] == "re-render"

        # Verify lossless stitch_chunks over the single-stage chunk outputs
        stitched = media.stitch_chunks(job_dir, hardsub=True, bilingual=False)
        stitch_rep = read_json(job_dir / "stitch_report.json")
        assert stitched.is_file()
        assert stitch_rep["audio_stitch_mode"] == "pcm_zero_drift"
        assert stitch_rep["missing_chunks"] == []
        assert abs(stitch_rep["media_info"]["duration_ms"] - 4000) <= 80
        assert (stitch_rep["av_delta_ms"] or 0) <= 40

        # Verify zero decode errors and exact 240-frame continuity (4.0s @ 60fps) on stitched MP4
        dec_proc = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(stitched), "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert dec_proc.returncode == 0
        assert dec_proc.stderr.strip() == ""
        probe_frames = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,time_base",
                "-of",
                "json",
                str(stitched),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        v_meta = json.loads(probe_frames.stdout)["streams"][0]
        assert int(v_meta["nb_read_frames"]) == 240
        assert v_meta["time_base"] == "1/90000"


def test_estimate_cue_syllable_budget_calibrates_prosody_and_code_tokens_without_overshoot():
    plain_cue = {
        "id": 1,
        "base_window_ms": 1800,
        "allowed_window_ms": 1800,
        "text_en": "Now let us look at this part.",
    }
    code_cue = {
        "id": 2,
        "base_window_ms": 1800,
        "allowed_window_ms": 1800,
        "text_en": "Update GLOSSARY.md with TypeScript ADR.",
    }
    lo_plain, hi_plain = translator.estimate_cue_syllable_budget(plain_cue, voice_sps=4.55)
    lo_code, hi_code = translator.estimate_cue_syllable_budget(code_cue, voice_sps=4.55)

    # Old formula overshot 1800ms * 4.55 = 8.19 -> hi=9; calibrated budget must stay <= 8
    assert lo_plain <= hi_plain <= 8
    # Code/acronym-dense English leaves room for slower bilingual articulation
    assert hi_code <= hi_plain
    assert lo_code <= hi_code


def test_pre_tts_gate_repairs_adjacent_duplicate_and_continuation_ellipsis_before_tts(tmp_path, monkeypatch):
    gd = translator.ensure_glossary_schema({"scope": "global_pass0", "frozen": True, "glossary": {}})
    cues = [
        {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2400, "base_window_ms": 2400, "text_en": "This is pretty um"},
        {"id": 2, "sentence_id": 2, "start_ms": 2450, "end_ms": 5000, "base_window_ms": 2550, "text_en": "This is pretty much what I had in mind."},
        {"id": 3, "sentence_id": 3, "start_ms": 5100, "end_ms": 7500, "base_window_ms": 2400, "text_en": "Everything else stays clean and simple."},
    ]
    stages_called: list[str] = []

    def fake_llm(prompt: str, **kwargs):
        stage = kwargs.get("stage", "")
        stages_called.append(stage)
        if stage == "translate_budgeted":
            # Reproduce the exact 33:27-33:31 adjacent duplicate defect from BV1xjkHzFEvo
            return json.dumps(
                {
                    "summary": "符合预期。",
                    "cues": [
                        {"id": 1, "en": "This is pretty um", "zh": "这跟我之前脑子里想的差不多。"},
                        {"id": 2, "en": "This is pretty much what I had in mind.", "zh": "这和我之前脑子里想的差不多。"},
                        {"id": 3, "en": "Everything else stays clean and simple.", "zh": "其余部分都保持干净简单。"},
                    ],
                },
                ensure_ascii=False,
            )
        if stage == "tier1_term_repair":
            # Must target only the violating duplicate cue/group, not clean id=3
            assert "Everything else stays clean and simple." not in prompt
            return json.dumps(
                [{"id": 2, "zh": "整体效果基本符合我原本的设想。"}],
                ensure_ascii=False,
            )
        raise AssertionError(f"Unexpected stage: {stage}")

    monkeypatch.setattr(translator, "_call_llm_api", fake_llm)
    out = translator.translate_cues_in_blocks(
        cues,
        meta={"title": "Demo"},
        chunk={"chunk_index": 0, "chunk_id": "chunk_000", "title": "C0"},
        glossary_data=gd,
        out_path=tmp_path / "translated_cues.json",
        llm_config=LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="t1"),
    )
    assert stages_called == ["translate_budgeted", "tier1_term_repair"]
    assert out[0]["zh_initial"] != out[1]["zh_initial"]
    assert out[1]["zh_initial"] == "整体效果基本符合我原本的设想。"
    assert out[2]["zh_initial"] == "其余部分都保持干净简单。"


def test_dubber_skips_mild_rubberband_safe_jitter_and_stops_round2_once_within_comfort_bounds(tmp_path, monkeypatch):
    durations = {
        "轻微偏快但完全自然。": 1650,     # 1650 / 1500 = 1.10x (within 1.12x & +30ms over 1.08x=1620ms) -> skip Tier-2!
        "轻微偏短慢放即饱满。": 1620,     # 1620 / 2000 = 0.81x (0.88x slowdown -> 1841ms = 92% fill) -> skip Tier-2!
        "这条初始译文明显太长超出了窗口上限。": 2400,  # 2400 / 1500 = 1.60x -> triggers Round 1!
        "首轮精修后落入舒适区。": 1690,   # 1690 / 1500 = 1.127x (<= 1.15x, 0 overflow, coherent) -> must NOT fire Round 2!
    }
    synth_calls: list[str] = []

    class FakeTTS:
        provider_name = "fake"

        def synthesize(self, text: str, cache_dir: Path) -> dubber.TTSResult:
            synth_calls.append(text)
            dur = durations[text]
            p = _write_pcm_wav(cache_dir / f"{abs(hash(text))}.wav", duration_ms=dur, sample_rate=48000)
            return dubber.TTSResult(p, dur, 0)

        def synthesize_batch(self, texts: list[str], cache_dir: Path, max_concurrency: int = 3):
            return {t: self.synthesize(t, cache_dir) for t in dict.fromkeys(texts)}

    tier2_batches: list[list[int]] = []

    def fake_rewrite_groups(flagged_groups, **kwargs):
        tier2_batches.append([int(c["id"]) for g in flagged_groups for c in g["cues"]])
        return {3: "首轮精修后落入舒适区。"}

    def fake_rb(src: Path, dst: Path, tempo: float):
        in_ms = dubber.wav_duration_ms(src)
        out_ms = max(1, int(round(in_ms / tempo)))
        return _write_pcm_wav(dst, duration_ms=out_ms, sample_rate=48000), out_ms

    monkeypatch.setattr(dubber, "apply_rubberband_tempo", fake_rb)
    cues = [
        {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 1500, "base_window_ms": 1500, "allowed_window_ms": 1500,
         "text_en": "Slightly fast sentence.", "en_clean": "Slightly fast sentence.", "zh_initial": "轻微偏快但完全自然。"},
        {"id": 2, "sentence_id": 2, "start_ms": 1600, "end_ms": 3600, "base_window_ms": 2000, "allowed_window_ms": 2000,
         "text_en": "Slightly short sentence.", "en_clean": "Slightly short sentence.", "zh_initial": "轻微偏短慢放即饱满。"},
        {"id": 3, "sentence_id": 3, "start_ms": 3700, "end_ms": 5200, "base_window_ms": 1500, "allowed_window_ms": 1500,
         "text_en": "Very long overflowing sentence.", "en_clean": "Very long overflowing sentence.",
         "zh_initial": "这条初始译文明显太长超出了窗口上限。"},
    ]
    rewriter = Mock()
    rewriter.rewrite_groups.side_effect = fake_rewrite_groups
    rewriter.rewrite_single.side_effect = AssertionError("fallback must not fire when cues fit within max_tempo")

    synced, _ = dubber.sync_cues_and_assemble(
        cues,
        chunk_dir=tmp_path,
        chunk_duration_ms=5500,
        glossary={},
        tts_adapter=FakeTTS(),
        timing_rewriter=rewriter,
        tier2_config=LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="t2"),
        max_rewrites=2,
    )
    # Only cue 3 should enter Tier-2, and ONLY for Round 1 (Round 2 skipped once <=1.15x & coherent)!
    assert tier2_batches == [[3]]
    assert synced[0]["used_homura"] is False
    assert synced[1]["used_homura"] is False
    assert synced[2]["final_zh"] == "首轮精修后落入舒适区。"
    assert not any(c["timing_overflow"] for c in synced)


def test_dubber_pre_tts_rejects_syllable_regression_without_synthesizing_candidate_audio(tmp_path, monkeypatch):
    synthesized_texts: list[str] = []

    class FakeTTS:
        provider_name = "fake"

        def synthesize(self, text: str, cache_dir: Path) -> dubber.TTSResult:
            synthesized_texts.append(text)
            dur = 2300
            p = _write_pcm_wav(cache_dir / f"{abs(hash(text))}.wav", duration_ms=dur, sample_rate=48000)
            return dubber.TTSResult(p, dur, 0)

        def synthesize_batch(self, texts: list[str], cache_dir: Path, max_concurrency: int = 3):
            return {t: self.synthesize(t, cache_dir) for t in dict.fromkeys(texts)}

    monkeypatch.setattr(
        dubber,
        "apply_rubberband_tempo",
        lambda s, d, t: (_write_pcm_wav(d, max(1, int(round(2300 / t))), sample_rate=48000), max(1, int(round(2300 / t)))),
    )
    bad_longer_cand = "这是一段不但没有缩短反而变得更冗长更啰嗦的候选译文。"
    rewriter = Mock()
    rewriter.rewrite_groups.return_value = {1: bad_longer_cand}
    rewriter.rewrite_single.return_value = "短译文。"

    cues = [
        {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 1400, "base_window_ms": 1400, "allowed_window_ms": 1400,
         "text_en": "Keep this concise.", "en_clean": "Keep this concise.", "zh_initial": "请把这句话说得简短些。"}
    ]
    synced, _ = dubber.sync_cues_and_assemble(
        cues,
        chunk_dir=tmp_path,
        chunk_duration_ms=1600,
        glossary={},
        tts_adapter=FakeTTS(),
        timing_rewriter=rewriter,
        tier2_config=LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="t2"),
        max_rewrites=1,
    )
    # The longer "shorten" candidate must NEVER be sent to TTS synthesis!
    assert bad_longer_cand not in synthesized_texts
    assert any(h.get("reason") == "candidate_syllable_regression" for h in synced[0]["rewrite_history"])


def test_batch_rewrite_groups_isolates_high_risk_semantic_from_low_risk_timing_and_caps_tokens(monkeypatch):
    calls: list[dict] = []

    def fake_call_llm(prompt: str, **kwargs):
        payload_part = prompt.split("待精修整句组：\n", 1)[1]
        groups_sent = json.loads(payload_part)
        ids = [int(c["id"]) for g in groups_sent for c in g["cues"]]
        calls.append(
            {
                "ids": ids,
                "max_tokens": kwargs.get("max_tokens"),
                "llm_config": kwargs.get("llm_config"),
            }
        )
        zh_by_id = {1: "精修通过。", 2: "构建完后，", 3: "运行快多了。", 4: "省下40帧。"}
        return json.dumps([{"id": cid, "zh": zh_by_id[cid]} for cid in ids], ensure_ascii=False)

    monkeypatch.setattr(translator, "_call_llm_api", fake_call_llm)
    high_cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", api_key="k", model="o4-mini")
    low_cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", api_key="k", model="gpt-4.1-mini")
    groups = [
        # Low-risk 1-cue timing group (no coherence issues, no hard terms, no digits/negations/pronouns)
        {
            "sentence_id": 1,
            "coherence_issues": [],
            "cues": [
                {"id": 1, "en_clean": "Simple timing trim.", "zh_current": "简单缩字。", "direction": "shorten",
                 "measured_ms": 1900, "base_ms": 1400, "allowed_ms": 1400, "target_syl": 4}
            ],
        },
        # High-risk multi-cue group with coherence issue
        {
            "sentence_id": 2,
            "coherence_issues": ["continuation_ellipsis:0"],
            "cues": [
                {"id": 2, "en_clean": "When we build this,", "zh_current": "当我们构建它……", "direction": "coherence",
                 "measured_ms": 1500, "base_ms": 1500, "allowed_ms": 1500, "target_syl": 6},
                {"id": 3, "en_clean": "it runs much faster.", "zh_current": "它跑得快多了。", "direction": "shorten",
                 "measured_ms": 1900, "base_ms": 1400, "allowed_ms": 1400, "target_syl": 5},
            ],
        },
        # High-risk 1-cue group containing numeric literal (must NOT be downgraded to low-risk!)
        {
            "sentence_id": 3,
            "coherence_issues": [],
            "cues": [
                {"id": 4, "en_clean": "Save 40 frames.", "zh_current": "一下子省下整整四十帧。", "direction": "shorten",
                 "measured_ms": 1900, "base_ms": 1400, "allowed_ms": 1400, "target_syl": 5}
            ],
        },
    ]
    out = translator.batch_rewrite_groups_tier2(
        groups, glossary={}, tier2_config=high_cfg, low_risk_config=low_cfg
    )
    assert set(out) == {1, 2, 3, 4}
    assert len(calls) == 2
    low_call = next(c for c in calls if c["ids"] == [1])
    high_call = next(c for c in calls if c["ids"] == [2, 3, 4])
    assert low_call["max_tokens"] < 4096
    assert low_call["llm_config"].model == "gpt-4.1-mini"
    assert low_call["llm_config"].thinking_level == high_cfg.thinking_level
    assert high_call["max_tokens"] == 8192
    assert high_call["llm_config"].model == "o4-mini"


def test_render_chunk_outputs_places_setpts_before_ass_filter_on_direct_seek(tmp_path, monkeypatch):
    captured_cmds: list[list[str]] = []

    def fake_run_cmd(argv, **kwargs):
        captured_cmds.append(list(argv))
        Path(argv[-1]).write_bytes(b"0" * 60_000)
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(render, "run_cmd", fake_run_cmd)
    monkeypatch.setattr(
        render,
        "resolve_video_encoder",
        lambda _: {"name": "x264", "codec": "libx264", "args": ["-c:v", "libx264"], "hardware": False},
    )
    ass_path = tmp_path / "subtitles.ass"
    ass_path.write_text("[Script Info]\n", encoding="utf-8")
    stale_clean = tmp_path / "output_dub_clean.mp4"
    stale_clean.write_bytes(b"stale")

    _, sub_mp4 = render.render_chunk_outputs(
        source_video=tmp_path / "full_source.mp4",
        mix_wav=tmp_path / "mix_final.wav",
        ass_path=ass_path,
        chunk_dir=tmp_path,
        skip_clean=True,
        video_encoder="x264",
        source_start_ms=2000,
        source_duration_ms=2000,
        max_height=720,
    )
    assert sub_mp4.is_file()
    assert not stale_clean.exists()
    assert len(captured_cmds) == 1
    cmd = captured_cmds[0]
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "setsar=1" in vf_arg
    assert vf_arg.index("setpts=PTS-STARTPTS") < vf_arg.index("ass=")


def test_pre_tts_gate_catches_boundary_duplicate_and_checks_next_neighbor(tmp_path, monkeypatch):
    gd = translator.ensure_glossary_schema({"scope": "global_pass0", "frozen": True, "glossary": {}})
    cues = [
        {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 1800, "base_window_ms": 1800, "text_en": "This design actually can"},
        {"id": 2, "sentence_id": 1, "start_ms": 1820, "end_ms": 3600, "base_window_ms": 1780, "text_en": "help teams ship faster."},
        {"id": 3, "sentence_id": 2, "start_ms": 3700, "end_ms": 5600, "base_window_ms": 1900, "text_en": "Everything else stays clean."},
    ]
    stages: list[str] = []

    def fake_llm(prompt: str, **kwargs):
        st = kwargs.get("stage", "")
        stages.append(st)
        if st == "translate_budgeted":
            return json.dumps(
                {
                    "summary": "提速。",
                    "cues": [
                        {"id": 1, "en": "This design actually can", "zh": "这个设计其实能"},
                        {"id": 2, "en": "help teams ship faster.", "zh": "能帮团队更快交付。"},
                        {"id": 3, "en": "Everything else stays clean.", "zh": "其余部分保持干净利落。"},
                    ],
                },
                ensure_ascii=False,
            )
        if st == "tier1_term_repair":
            assert "boundary_duplicate:" in prompt
            return json.dumps(
                [
                    {"id": 1, "zh": "这个设计其实可以"},
                    {"id": 2, "zh": "帮团队更快完成交付。"},
                ],
                ensure_ascii=False,
            )
        raise AssertionError(f"Unexpected stage: {st}")

    monkeypatch.setattr(translator, "_call_llm_api", fake_llm)
    out = translator.translate_cues_in_blocks(
        cues,
        meta={"title": "Demo"},
        chunk={"chunk_index": 0, "chunk_id": "chunk_000", "title": "C0"},
        glossary_data=gd,
        out_path=tmp_path / "translated_cues.json",
        llm_config=LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="t1"),
    )
    assert stages == ["translate_budgeted", "tier1_term_repair"]
    assert out[0]["zh_initial"] == "这个设计其实可以"
    assert out[1]["zh_initial"] == "帮团队更快完成交付。"


def test_rerun_with_new_asr_model_or_max_height_never_duplicates_pass0_asr(tmp_path):
    jobs_dir = tmp_path / "jobs"
    job_dir = jobs_dir / "rerun_job"
    job_dir.mkdir(parents=True)

    full_source = job_dir / "full_source.mp4"
    full_source.write_bytes(b"A" * 200_000)
    full_audio = _write_pcm_wav(job_dir / "full_audio.wav", duration_ms=10_000)

    meta = {
        "video_id": "v_rerun",
        "title": "Rerun Demo",
        "source_type": "local",
        "source": str(full_source),
        "full_audio_path": str(full_audio),
        "language": "en",
        "duration_ms": 10_000,
        "chapters": [],
    }
    chunks = [
        {"chunk_index": 0, "chunk_id": "chunk_000", "title": "P0", "source_start_ms": 0, "source_end_ms": 5000, "duration_ms": 5000},
        {"chunk_index": 1, "chunk_id": "chunk_001", "title": "P1", "source_start_ms": 5000, "source_end_ms": 10_000, "duration_ms": 5000},
    ]
    write_json(job_dir / "meta.json", meta)
    write_json(job_dir / "chunks.json", chunks)

    asr_calls: list[tuple[str, str]] = []

    def fake_asr(wav_p: Path, out_json: Path, *, model_size: str = "small", **kwargs) -> dict:
        cid = wav_p.parent.name
        asr_calls.append((cid, model_size))
        payload = {
            "provider": "synthetic",
            "model_size": model_size,
            "device_used": "cpu",
            "compute_type": "int8",
            "elapsed_s": 0.01,
            "words": [{"word": f"Word_{model_size}", "start_ms": 100, "end_ms": 800}],
        }
        write_json(out_json, payload)
        return payload

    def fake_pass0_glossary(chunks_cues, **kwargs):
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "frozen_range": {"from_chunk": 0, "to_chunk": 1, "chunk_ids": ["chunk_000", "chunk_001"]},
                "glossary": {},
            }
        )
        if kwargs.get("glossary_path") is not None:
            write_json(kwargs["glossary_path"], gd)
        return gd

    services = {
        "download_full_source": lambda m, jd, **kw: full_source,
        "extract_chunk_audio_from_full": lambda fa, ch, wo: _write_pcm_wav(wo, duration_ms=int(ch["duration_ms"])),
        "detect_scenes": lambda vp, *a, **kw: [2000],
        "transcribe_chunk_auto": fake_asr,
        "ffprobe_media": lambda p: {
            "path": str(p),
            "duration_ms": 10_000,
            "video_duration_ms": 10_000,
            "audio_duration_ms": 10_000,
            "width": 1920,
            "height": 1080,
            "fps": 30.0,
            "has_video": True,
            "has_audio": True,
        },
        "build_global_pass0_glossary": fake_pass0_glossary,
        "_execute_chunk_stage": lambda jdir, ch, *, prep, before_render_wait=None, **kw: (
            (before_render_wait() if before_render_wait else None)
            or {"ok": True, "chunk_id": ch["chunk_id"], "chunk_title": ch["title"], "sync_metrics": {"needs_review_cues": 0}}
        ),
    }

    with runner.pipeline_services(services):
        # 1. Initial run: ASR runs once per chunk
        runner.cmd_run_all(_base_run_all_args(jobs_dir, job="rerun_job", max_height=1080, asr_model="small"), audio_config=AudioMixConfig(bgm_mode="none"))
        assert asr_calls == [("chunk_000", "small"), ("chunk_001", "small")]

        # 2. Rerun with changed max_height=720: video/scenes refresh, ZERO new ASR calls!
        asr_calls.clear()
        runner.cmd_run_all(
            _base_run_all_args(jobs_dir, job="rerun_job", max_height=720, asr_model="small", force_glossary=True),
            audio_config=AudioMixConfig(bgm_mode="none"),
        )
        assert asr_calls == []

        # 3. Rerun with changed asr_model="medium": Pass-0 runs ASR once per chunk and deferred video prep reuses it (2 calls, never 4!)
        asr_calls.clear()
        runner.cmd_run_all(
            _base_run_all_args(jobs_dir, job="rerun_job", max_height=720, asr_model="medium", force_glossary=True),
            audio_config=AudioMixConfig(bgm_mode="none"),
        )
        assert asr_calls == [("chunk_000", "medium"), ("chunk_001", "medium")]
        cues_0 = read_json(job_dir / "chunks" / "chunk_000" / "cues.json")
        assert "Word_medium" in cues_0[0]["text_en"]


def test_replacing_full_source_bytes_invalidates_media_fingerprint_and_manifest_freshness(tmp_path):
    import os

    job_dir = tmp_path / "job_fp"
    job_dir.mkdir(parents=True)
    full_source = job_dir / "full_source.mp4"
    full_source.write_bytes(b"A" * 150_000)
    orig_stat = full_source.stat()

    meta = {"source_type": "local", "source": str(full_source), "video_id": "v1", "language": "en"}
    chunk = {"chunk_index": 0, "chunk_id": "chunk_000", "title": "P0", "source_start_ms": 0, "source_end_ms": 2000, "duration_ms": 2000}
    write_json(job_dir / "meta.json", meta)
    write_json(job_dir / "chunks.json", [chunk])

    fp1 = media.compute_chunk_media_fingerprint(meta, chunk, full_source_path=full_source)
    assert "content_digest" in fp1["source_stat"]
    assert "mtime_ns" not in fp1["source_stat"]

    # Replace bytes with identical file size and restore identical mtime_ns -> digest MUST still change!
    full_source.write_bytes(b"B" * 150_000)
    os.utime(full_source, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    fp2 = media.compute_chunk_media_fingerprint(meta, chunk, full_source_path=full_source)
    assert fp2["fingerprint"] != fp1["fingerprint"]



