"""Offline Issue27 behavior using explicit dependencies and temporary synthetic jobs."""

from collections import Counter
from pathlib import Path
import threading
import time

import pytest

from yt2bili_proto.config import AudioMixConfig, LLMConfig
from yt2bili_proto.glossary import ensure_glossary_schema
from yt2bili_proto.pipeline import PipelineDependencies, chunk_flow, runner
from yt2bili_proto.pipeline.manifest import JobManifest, input_fingerprint
from yt2bili_proto.rendering.review_report import verify_and_build_review_html
from yt2bili_proto.translation.semantic import SEMANTIC_REVIEW_POLICY
from yt2bili_proto.utils import read_json, write_json
from test_pipeline_deps_and_cli import _make_job, _run_all_args
from test_pipeline_deps_and_cli import _run_chunk_args


def completed_job(
    tmp_path, count=1, source_text="We open the editor.", extra_cue=False
):
    jobs, job, meta, chunks = _make_job(tmp_path, num_chunks=count)
    Path(meta["source"]).write_bytes(b"source" * 20000)
    calls = Counter()
    gd = ensure_glossary_schema({"glossary": {}, "frozen": True})
    write_json(job / "glossary.json", gd)
    cfg = LLMConfig(
        base_url="http://synthetic.invalid/v1", api_key="", model="synthetic"
    )
    args = _run_all_args(
        jobs,
        job.name,
        force_rerun=False,
        no_prefetch=True,
        no_global_glossary_pass=True,
    )

    def probe(path):
        calls["probe"] += 1
        return dict(
            duration_ms=5000,
            video_duration_ms=5000,
            audio_duration_ms=5000,
            width=1280,
            height=720,
            fps=30,
            has_video=True,
            has_audio=True,
        )

    def prepare(jdir, chunk, **kw):
        calls["prepare"] += 1
        cd = jdir / "chunks" / chunk["chunk_id"]
        cd.mkdir(parents=True, exist_ok=True)
        text = (
            source_text(chunk["chunk_index"]) if callable(source_text) else source_text
        )
        cue = dict(
            id=1,
            sentence_id=1,
            start_ms=0,
            end_ms=2000,
            text_en=text,
            en_clean=text,
        )
        for name, data in (
            ("asr_words.json", {"words": []}),
            ("cues.json", [cue]),
            ("bgm_profile.json", {"recommended_mode": "none"}),
        ):
            if not (cd / name).exists():
                write_json(cd / name, data)
        if extra_cue and len(read_json(cd / "cues.json")) == 1:
            write_json(
                cd / "cues.json",
                [
                    cue,
                    dict(
                        id=2,
                        sentence_id=2,
                        start_ms=2300,
                        end_ms=4300,
                        text_en="We save the file.",
                        en_clean="We save the file.",
                    ),
                ],
            )
        from yt2bili_proto.pipeline.captions import chunk_caption
        chunk_caption(kw["meta"], chunk, read_json(cd / "asr_words.json"), cd)
        (cd / "audio_16k.wav").write_bytes(b"audio" * 1000)
        (cd / "source.mp4").write_bytes(b"video" * 20000)
        config = chunk_flow._cli_stage_config(
            args,
            chunk,
            llm_config=cfg,
            tier2_config=cfg,
            fallback_config=cfg,
            audio_config=AudioMixConfig(bgm_mode="none"),
            effective_mode="none",
            deps=deps,
        )
        manifest = JobManifest.load(jdir)
        for spec in runner.chunk_stage_specs(jdir, cd, config=config)[:4]:
            manifest.record_success(spec)
        manifest.save()
        return dict(
            chunk_dir=cd,
            source_video=cd / "source.mp4",
            src_info=probe(cd / "source.mp4"),
            asr_data=read_json(cd / "asr_words.json"),
            cues=read_json(cd / "cues.json"),
            bgm_profile=read_json(cd / "bgm_profile.json"),
            prep_elapsed_s=0,
        )

    def translate(cues, **kw):
        calls["llm"] += 1
        result = [
            dict(c, zh_initial="我们打开编辑器。" if c["id"] == 1 else "我们保存文件。")
            for c in cues
        ]
        write_json(kw["out_path"], {"cues": result})
        return result

    def sync(cues, **kw):
        calls["tts"] += 1
        result = [
            dict(
                c,
                final_zh=c["zh_initial"],
                final_tts_ms=2000,
                semantic_review={"status": "pass"},
            )
            for c in cues
        ]
        cd = kw["chunk_dir"]
        write_json(cd / "semantic_review.json", {"policy": SEMANTIC_REVIEW_POLICY})
        write_json(cd / "synced_cues.json", result)
        (cd / "dub_master.wav").write_bytes(b"dub" * 1000)
        return result, cd / "dub_master.wav"

    def mix(**kw):
        calls["mix"] += 1
        kw["out_wav"].write_bytes(b"mix" * 1000)
        return kw["out_wav"]

    def subtitles(cues, **kw):
        calls["subtitle"] += 1
        cd = kw["chunk_dir"]
        srt, ass = cd / "subtitles.srt", cd / "subtitles.ass"
        srt.write_text("synthetic", encoding="utf-8")
        ass.write_text("synthetic", encoding="utf-8")
        return srt, ass, []

    def render(**kw):
        calls["encode"] += 1
        cd = kw["chunk_dir"]
        out = cd / kw.get("sub_filename", "output_dub_sub.mp4")
        out.write_bytes(bytes([calls["encode"] % 256]) * 60000)
        return cd / "output_dub_clean.mp4", out

    deps = PipelineDependencies(
        log=lambda msg: None,
        resolve_cli_llm_configs=lambda args: (cfg, cfg, cfg),
        prepare_chunk_stage=prepare,
        ffprobe_media=probe,
        extract_or_load_glossary=lambda *a, **kw: read_json(job / "glossary.json"),
        translate_cues_in_blocks=translate,
        sync_cues_and_assemble=sync,
        mix_audio=mix,
        generate_subtitles=subtitles,
        render_chunk_outputs=render,
        resolve_video_encoder=lambda name: {"name": "x264", "codec": "libx264"},
        verify_and_build_review_html=lambda **kw: verify_and_build_review_html(
            **kw, ffprobe_fn=probe
        ),
    )
    runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    calls.clear()
    return args, job, chunks, calls, deps


def test_unrelated_glossary_increment_revalidates_without_media_work(tmp_path):
    from dataclasses import replace

    args, job, chunks, calls, deps = completed_job(
        tmp_path,
        count=3,
        source_text=lambda index: (
            "We open VS Code." if index == 2 else "We open the editor."
        ),
    )
    before = [
        input_fingerprint(
            [
                job / "chunks" / ch["chunk_id"] / name
                for name in ("dub_master.wav", "mix_final.wav", "output_dub_sub.mp4")
            ]
        )
        for ch in chunks[:2]
    ]
    generation_fp = read_json(job / "chunks/chunk_000/sync_report.json")[
        "glossary_fingerprint"
    ]
    gd = read_json(job / "glossary.json")
    gd["glossary"]["VS Code"] = "VS Code"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))
    (job / "chunks/chunk_002/output_dub_sub.mp4").unlink()
    executed = []

    def pending_chunk(jdir, chunk, **kw):
        assert chunk["chunk_id"] == "chunk_002"
        executed.append(chunk["chunk_id"])
        return {"ok": True, "sync_metrics": {"needs_review_cues": 0}}

    deps = replace(deps, execute_chunk_stage=pending_chunk)
    out = runner.cmd_run_all(
        args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
    )
    assert calls["llm"] == calls["tts"] == calls["mix"] == calls["encode"] == 0
    assert out["skipped"] == 2
    assert out["executed"] == 1 and executed == ["chunk_002"]
    assert calls["prepare"] == calls["probe"] == 1
    for i, ch in enumerate(chunks[:2]):
        cd = job / "chunks" / ch["chunk_id"]
        assert (
            input_fingerprint(
                [
                    cd / name
                    for name in (
                        "dub_master.wav",
                        "mix_final.wav",
                        "output_dub_sub.mp4",
                    )
                ]
            )
            == before[i]
        )
        report = read_json(cd / "sync_report.json")
        assert report["generation_glossary_fingerprint"] == generation_fp
        assert report["revalidated_glossary_fingerprint"] != generation_fp


def test_glossary_only_resume_refreshes_production_seal_without_media_work(tmp_path):
    import hashlib

    args, job, chunks, calls, deps = completed_job(tmp_path)
    cd = job / "chunks" / chunks[0]["chunk_id"]
    before = read_json(cd / "production_binding.json")
    gd = read_json(job / "glossary.json")
    gd["glossary"]["Unrelated term"] = "无关术语"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))

    out = runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)

    assert out["skipped"] == 1
    assert calls["llm"] == calls["tts"] == calls["mix"] == calls["encode"] == 0
    after = read_json(cd / "production_binding.json")
    assert after["artifacts"]["glossary.json"] == hashlib.sha256((job / "glossary.json").read_bytes()).hexdigest()
    report_key = "chunks/chunk_000/sync_report.json"
    assert after["artifacts"][report_key] == hashlib.sha256((cd / "sync_report.json").read_bytes()).hexdigest()
    assert after["artifacts"][report_key] != before["artifacts"][report_key]
    for name in ("dub_master.wav", "mix_final.wav", "output_dub_sub.mp4", "semantic_review.json", "source.mp4"):
        key = "chunks/chunk_000/" + name
        assert after["artifacts"][key] == before["artifacts"][key]
    assert after["analysis_source_binding"] == before["analysis_source_binding"]
    assert after["caption_source_binding"] == before["caption_source_binding"]
    assert after["semantic_input_binding"] != before["semantic_input_binding"]


@pytest.mark.parametrize("mutation", ["semantic_review", "media", "source", "caption", "missing_seal", "invalid_seal"])
def test_glossary_resume_does_not_reseal_changed_retained_evidence(tmp_path, mutation):
    from dataclasses import replace

    args, job, chunks, calls, deps = completed_job(tmp_path)
    cd = job / "chunks" / chunks[0]["chunk_id"]
    seal_path = cd / "production_binding.json"
    if mutation == "semantic_review":
        semantic = read_json(cd / "semantic_review.json")
        semantic["changed_review"] = "not regenerated"
        write_json(cd / "semantic_review.json", semantic)
    elif mutation == "media":
        (cd / "output_dub_sub.mp4").write_bytes(b"replacement" * 6000)
    elif mutation == "source":
        Path(read_json(job / "meta.json")["source"]).write_bytes(b"replacement source")
    elif mutation == "caption":
        from types import SimpleNamespace
        from yt2bili_proto.source_captions import RawSourceCaption

        deps = replace(deps, source_caption_fetcher=SimpleNamespace(fetch=lambda *a, **kw:
            RawSourceCaption("1\n00:00:00,000 --> 00:00:01,000\nChanged caption.", "en", "manual", "srt")))
    elif mutation == "missing_seal":
        seal_path.unlink()
    else:
        seal_path.write_text("{}", encoding="utf-8")
    expected = seal_path.read_bytes() if seal_path.exists() else None
    gd = read_json(job / "glossary.json")
    gd["glossary"]["Unrelated term"] = "无关术语"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))

    def regeneration_required(*args, **kwargs):
        raise RuntimeError("Regeneration boundary reached")

    deps = replace(deps, prepare_chunk_stage=regeneration_required, execute_chunk_stage=regeneration_required)
    try:
        runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    except (ValueError, RuntimeError) as exc:
        assert "Regeneration boundary reached" in str(exc) or "Source bytes changed" in str(exc)
    assert (seal_path.read_bytes() if seal_path.exists() else None) == expected
    assert calls["llm"] == calls["tts"] == calls["mix"] == calls["encode"] == 0


def test_policy_upgrade_revalidates_and_does_not_trust_old_report(tmp_path):
    args, job, chunks, calls, deps = completed_job(tmp_path)
    from dataclasses import replace

    deps = replace(deps, audit_policy_version=lambda: "synthetic-upgrade")
    out = runner.cmd_run_all(
        args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
    )
    assert out["skipped"] == 1
    assert calls["llm"] == calls["tts"] == calls["encode"] == 0
    assert (
        read_json(job / "chunks/chunk_000/sync_report.json")["audit_policy_version"]
        == "synthetic-upgrade"
    )


def test_violating_final_repairs_only_affected_group_and_healthy_tts_is_cached(
    tmp_path,
):
    from dataclasses import replace
    from yt2bili_proto.dubbing import TTSResult, sync_cues_and_assemble
    from test_perf_top3_pipeline import _write_pcm_wav
    from semantic_fixtures import passing_semantic_review

    args, job, chunks, calls, deps = completed_job(
        tmp_path, source_text="We open VS Code.", extra_cue=True
    )
    cd = job / "chunks/chunk_000"
    old = read_json(cd / "synced_cues.json")
    healthy = old[1]
    gd = read_json(job / "glossary.json")
    gd["glossary"]["VS Code"] = "VS Code"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))
    repaired_groups, reviewed_groups, synthesized = [], [], []

    def repair(group, **kw):
        repaired_groups.append([c["id"] for c in group])
        kw["block_out"][1] = (kw["block_out"][1][0], "我们打开 VS Code。")
        return {"accepted": True, "sentence_id": 1}

    def review(cues, **kw):
        reviewed_groups.append(kw["review_group_ids"])
        return passing_semantic_review(cues, **kw)

    class CachedTTS:
        provider_name = "synthetic"

        def __init__(self):
            self.healthy_path = _write_pcm_wav(
                cd / "cached-healthy.wav", 2000, sample_rate=48000
            )

        def synthesize_batch(self, texts, cache_dir, **kw):
            result = {}
            for text in texts:
                if text != healthy["final_zh"]:
                    synthesized.append(text)
                path = (
                    self.healthy_path
                    if text == healthy["final_zh"]
                    else _write_pcm_wav(
                        cache_dir / "repaired.wav", 2000, sample_rate=48000
                    )
                )
                result[text] = TTSResult(path, 2000, 0)
            return result

    adapter = CachedTTS()
    deps = replace(
        deps,
        repair_tier1_group_terminology=repair,
        review_cues=review,
        sync_cues_and_assemble=lambda cues, **kw: sync_cues_and_assemble(
            cues, **kw, tts_adapter=adapter
        ),
    )
    out = runner.cmd_run_all(
        args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
    )
    assert out["executed"] == 1
    assert calls["llm"] == 0
    assert repaired_groups == [[1]]
    assert reviewed_groups == [{"1"}]
    assert synthesized == ["我们打开 VS Code。"]
    result = read_json(cd / "synced_cues.json")
    assert result[0]["final_zh"] == "我们打开 VS Code。"
    assert result[1]["final_zh"] == healthy["final_zh"]
    assert read_json(cd / "sync_report.json")["term_hard_violations"] == []


def test_failed_targeted_repair_never_dubs_or_encodes(tmp_path):
    from dataclasses import replace

    args, job, chunks, calls, deps = completed_job(
        tmp_path, source_text="We open VS Code."
    )
    gd = read_json(job / "glossary.json")
    gd["glossary"]["VS Code"] = "VS Code"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))
    deps = replace(
        deps, repair_tier1_group_terminology=lambda *a, **kw: {"accepted": False}
    )
    with pytest.raises(ValueError, match="Unsafe cue translation"):
        runner.cmd_run_all(
            args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
        )
    assert calls["llm"] == calls["tts"] == calls["encode"] == 0
    assert (
        JobManifest.load(job).data["stages"]["chunk_000:S7_dub"]["status"]
        == "needs_review"
    )


def test_legacy_zero_violation_report_is_rechecked_against_current_rules(tmp_path):
    args, job, chunks, calls, deps = completed_job(
        tmp_path, source_text="We open 20 files."
    )
    cd = job / "chunks/chunk_000"
    report = read_json(cd / "sync_report.json")
    report["term_hard_violations"] = []
    report["sync_metrics"]["term_hard_violations"] = 0
    write_json(cd / "sync_report.json", report)
    manifest = JobManifest.load(job)
    manifest.data.pop("chunk_identities", None)
    for spec in runner.chunk_stage_specs(job, cd)[-1:]:
        saved_config = manifest.data["stages"][spec.key]["metadata"]["config"]
        from yt2bili_proto.pipeline.manifest import StageSpec

        manifest.record_success(
            StageSpec(
                spec.key, spec.inputs, spec.outputs, saved_config, spec.dependencies
            )
        )
    # Write this synthetic legacy snapshot directly, without merging current identity records.
    write_json(job / "job_manifest.json", manifest.data)
    assert not runner._is_chunk_completed(
        cd, bilingual=False, both_subs=False, deps=deps
    )
    assert calls["llm"] == calls["tts"] == calls["encode"] == 0


def test_subtitle_style_only_encodes(tmp_path):
    from dataclasses import replace

    args, job, chunks, calls, deps = completed_job(tmp_path)
    runtime = (
        args._runtime_config
        if hasattr(args, "_runtime_config")
        else chunk_flow._resolve_cli_runtime(args, deps=deps)
    )
    args._runtime_config = replace(
        runtime,
        profile_explicit=True,
        style_profile=replace(
            runtime.style_profile,
            subtitle=replace(runtime.style_profile.subtitle, zh_fontsize=71),
        ),
    )
    runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert calls["llm"] == calls["tts"] == calls["mix"] == 0
    assert calls["subtitle"] == calls["encode"] == 1


def test_direct_re_render_revalidates_before_reusing_cached_media(tmp_path):
    args, job, chunks, calls, deps = completed_job(tmp_path)
    gd = read_json(job / "glossary.json")
    gd["glossary"]["VS Code"] = "VS Code"
    write_json(job / "glossary.json", ensure_glossary_schema(gd))
    out = runner.cmd_re_render(
        _run_chunk_args(Path(args.jobs_dir), job.name),
        audio_config=AudioMixConfig(bgm_mode="none"),
        deps=deps,
    )
    assert out["skipped"]
    assert calls["llm"] == calls["tts"] == calls["mix"] == calls["encode"] == 0
    assert (
        read_json(job / "chunks/chunk_000/sync_report.json")["audit_status"] == "passed"
    )


def parallel_job(tmp_path, failure=None, delay=0.1):
    jobs, job, meta, chunks = _make_job(tmp_path)
    meta.update(source_type="youtube", source="https://synthetic.invalid/video")
    audio = job / "source_audio.wav"
    audio.write_bytes(b"audio" * 1000)
    meta["full_audio_path"] = str(audio)
    write_json(job / "meta.json", meta)
    args = _run_all_args(jobs, job.name, no_full_source=False, no_prefetch=True)
    events = []
    download_started = threading.Event()
    pass0_started = threading.Event()

    def download(meta, directory, **kw):
        events.append(("download_start", time.perf_counter()))
        download_started.set()
        path = directory / "full_source.mp4"
        path.write_bytes(b"partial")
        time.sleep(delay)
        if failure == "download":
            raise RuntimeError("synthetic download failure")
        path.write_bytes(b"video" * 30000)
        events.append(("download_end", time.perf_counter()))
        return path

    def prepare(jdir, chunk, **kw):
        if kw.get("audio_only"):
            if not pass0_started.is_set():
                events.append(("pass0_start", time.perf_counter()))
                pass0_started.set()
                assert download_started.wait(1)
                time.sleep(delay)
                if failure == "pass0":
                    raise RuntimeError("synthetic Pass-0 failure")
                events.append(("pass0_end", time.perf_counter()))
            return {"cues": [], "audio_only": True}
        assert (job / "full_source.mp4").stat().st_size == 150000
        return {"prep_elapsed_s": 0}

    def glossary(chunks_cues, **kw):
        gd = ensure_glossary_schema({"glossary": {}, "frozen": True})
        write_json(kw["glossary_path"], gd)
        return gd

    deps = PipelineDependencies(
        log=lambda s: None,
        download_full_source=download,
        prepare_chunk_stage=prepare,
        build_global_pass0_glossary=glossary,
        resolve_cli_llm_configs=lambda args: (None, None, None),
        is_chunk_completed=lambda *a, **kw: False,
        ffprobe_media=lambda p: dict(duration_ms=10000, has_video=True, has_audio=True),
        execute_chunk_stage=lambda *a, **kw: {
            "ok": True,
            "sync_metrics": {"needs_review_cues": 0},
        },
    )
    return args, job, events, deps


def test_download_really_overlaps_audio_pass0(tmp_path):
    args, job, events, deps = parallel_job(tmp_path)
    out = runner.cmd_run_all(
        args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
    )
    times = dict(events)
    assert times["pass0_start"] < times["download_end"]
    assert times["download_start"] < times["pass0_end"]
    assert out["full_source_hidden_wait_s"] > 0
    assert not list(job.glob(".full-source-*"))
    stage = JobManifest.load(job).data["stages"]["full_source"]
    assert stage["status"] == "succeeded"
    assert stage["metadata"]["media_digest"] == input_fingerprint(
        (job / "full_source.mp4",)
    )


def test_download_join_does_not_invalidate_audio_pass0_asr(tmp_path):
    from dataclasses import replace
    from test_perf_top3_pipeline import _write_pcm_wav

    args, job, events, deps = parallel_job(tmp_path)
    asr_calls = []

    def asr(path, output, **kw):
        asr_calls.append(path.parent.name)
        result = {
            "provider": "synthetic",
            "words": [{"word": "Hello", "start_ms": 0, "end_ms": 1500}],
        }
        write_json(output, result)
        return result

    deps = replace(
        deps,
        prepare_chunk_stage=None,
        transcribe_chunk_auto=asr,
        extract_chunk_audio_from_full=lambda source, chunk, output: _write_pcm_wav(
            output, chunk["duration_ms"]
        ),
        ffprobe_media=lambda p: dict(
            duration_ms=10000,
            has_video=True,
            has_audio=True,
            width=1280,
            height=720,
            fps=30,
        ),
        detect_scenes=lambda *a, **kw: [],
        detect_bgm_profile=lambda *a, **kw: {"recommended_mode": "none"},
    )
    runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    assert asr_calls == ["chunk_000", "chunk_001"]


def test_no_local_audio_keeps_download_serial(tmp_path):
    args, job, events, deps = parallel_job(tmp_path)
    meta = read_json(job / "meta.json")
    meta.pop("full_audio_path")
    write_json(job / "meta.json", meta)
    runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    times = dict(events)
    assert times["download_end"] <= times["pass0_start"]


def test_changed_cached_source_cannot_reuse_verified_manifest_digest(tmp_path):
    args, job, events, deps = parallel_job(tmp_path)
    runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)
    before = read_json(job / "job_manifest.json")["stages"]["full_source"]
    (job / "full_source.mp4").write_bytes(b"other" * 30000)
    with pytest.raises(RuntimeError, match="changed since its verified download"):
        runner.cmd_run_all(
            args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
        )
    assert read_json(job / "job_manifest.json")["stages"]["full_source"] == before
    assert not list(job.glob(".full-source-*"))


@pytest.mark.parametrize("failure", ["download", "pass0"])
def test_download_or_pass0_failure_leaves_no_success_cache(tmp_path, failure):
    args, job, events, deps = parallel_job(tmp_path, failure)
    with pytest.raises(RuntimeError, match="synthetic"):
        runner.cmd_run_all(
            args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
        )
    assert not (job / "full_source.mp4").exists()
    assert not list(job.glob(".full-source-*"))
    assert not any(t.name.startswith("full-source") for t in threading.enumerate())
