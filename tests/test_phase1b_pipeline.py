"""Offline acceptance for Job lifecycle, edit protection and production wiring."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
import wave
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from yt2bili_proto import asr, cli, dubber, render, translator
from yt2bili_proto.config import (
    AppConfig,
    AudioMixConfig,
    ConfigError,
    LLMConfig,
    load_app_config,
    resolve_runtime_config,
)
from yt2bili_proto.pipeline import JobManifest, StageSpec
from yt2bili_proto.pipeline import runner
from yt2bili_proto.pipeline.registries import (
    AudioMixer,
    PluginRegistry,
    SubtitleStyler,
    TTSProvider,
    TimingRewriter,
    audio_mixer_registry,
    subtitle_styler_registry,
    timing_rewriter_registry,
    tts_registry,
)
from yt2bili_proto.pipeline.timeline import (
    build_timeline_map,
    map_source_ms_to_stitched_ms,
    synthesize_timeline_map_from_job,
)
from yt2bili_proto.profiles import ChannelConfig, SubtitleProfileConfig
from yt2bili_proto.utils import read_json, write_json


def test_manifest_lazy_legacy_inference_and_uncertain_recovery(tmp_path):
    write_json(tmp_path / "meta.json", {})
    write_json(tmp_path / "chunks.json", [])
    write_json(tmp_path / "glossary.json", {})
    write_json(
        tmp_path / "chunk_000" / "sync_report.json",
        {"sync_metrics": {"needs_review_cues": 1}},
    )
    write_json(tmp_path / "stitch_report.json", {})
    manifest = JobManifest.load(tmp_path)
    assert not (tmp_path / "job_manifest.json").exists()
    assert manifest.data["stages"]["S0"]["status"] == "succeeded"
    assert manifest.data["stages"]["glossary"]["status"] == "succeeded"
    assert manifest.data["stages"]["chunk_000:S8"]["status"] == "needs_review"
    assert manifest.data["stages"]["S9"]["status"] == "succeeded"
    assert not manifest.is_fresh(StageSpec("S0", outputs=(tmp_path / "meta.json",)))
    manifest.set_state("publish", "awaiting_human", substeps={"upload": "pending"})
    manifest.set_state("work", "running")
    manifest.save()
    loaded = JobManifest.load(tmp_path)
    assert loaded.data["stages"]["work"]["status"] == "uncertain"
    assert loaded.data["stages"]["publish"]["status"] == "awaiting_human"


def test_freshness_uses_bytes_outputs_and_config_not_mtime(tmp_path):
    source, target = tmp_path / "in", tmp_path / "out"
    source.write_text("a")
    target.write_text("b")
    spec = StageSpec("stage", (source,), (target,), {"gain": 1})
    manifest = JobManifest.load(tmp_path)
    manifest.record_success(spec)
    assert manifest.is_fresh(spec)
    assert not manifest.is_fresh(replace(spec, config={"gain": 2}))
    source.write_text("x")
    assert not manifest.is_fresh(spec)
    source.write_text("a")
    target.write_text("y")
    assert not manifest.is_fresh(spec)
    target.write_text("b")
    assert manifest.is_fresh(spec)
    target.unlink()
    assert not manifest.is_fresh(spec)


def test_manifest_concurrent_chunk_updates_merge_without_losing_history(tmp_path):
    left, right = JobManifest.load(tmp_path), JobManifest.load(tmp_path)
    left.set_state("chunk_000:S7", "succeeded")
    right.set_state("chunk_001:S7", "failed")
    left.save()
    right.save()
    data = JobManifest.load(tmp_path).data
    assert data["stages"]["chunk_000:S7"]["status"] == "succeeded"
    assert data["stages"]["chunk_001:S7"]["status"] == "failed"


def test_failed_stage_is_recorded_and_never_fresh(tmp_path):
    manifest = JobManifest.load(tmp_path)
    spec = StageSpec("S7", outputs=(tmp_path / "missing",))

    def fail():
        raise RuntimeError("synthetic failure")

    with pytest.raises(RuntimeError):
        runner.execute_stage(manifest, spec, fail)
    assert JobManifest.load(tmp_path).data["stages"]["S7"]["status"] == "failed"


@pytest.fixture
def timeline_job(tmp_path):
    chunks = [
        {"chunk_id": "chunk_000", "source_start_ms": 1000, "source_end_ms": 5000},
        {"chunk_id": "chunk_001", "source_start_ms": 5000, "source_end_ms": 9000},
    ]
    write_json(tmp_path / "chunks.json", chunks)
    write_json(
        tmp_path / "meta.json",
        {"chapters": [{"title": "Topic", "start_ms": 3000, "end_ms": 9000}]},
    )
    for chunk, duration in zip(chunks, (4100, 3900)):
        directory = tmp_path / "chunks" / chunk["chunk_id"]
        write_json(
            directory / "sync_report.json", {"media": {"sub_duration_ms": duration}}
        )
        (directory / "output_dub_sub.mp4").write_bytes(b"chunk")
    (tmp_path / "stitched_dub_sub.mp4").write_bytes(b"stitched")
    return tmp_path


def test_timeline_drift_mapping_chapters_and_probe_only_legacy_synthesis(
    timeline_job, monkeypatch
):
    probe = Mock(return_value={"video_duration_ms": 8000, "audio_duration_ms": 7998})
    monkeypatch.setattr(
        subprocess, "run", Mock(side_effect=AssertionError("no re-encoding"))
    )
    timeline = synthesize_timeline_map_from_job(timeline_job, ffprobe_fn=probe)
    assert timeline["schema_version"] == 1
    assert timeline["total_source_planned_ms"] == 8000
    assert timeline["total_stitched_audio_ms"] == 7998
    assert [c["drift_ms"] for c in timeline["chunks"]] == [100, -100]
    assert map_source_ms_to_stitched_ms(timeline, 3000) == 2050
    assert map_source_ms_to_stitched_ms(timeline, 5000) == 4100
    assert map_source_ms_to_stitched_ms(timeline, 9000) == 8000
    chapter = timeline["chapters_mapped"][0]
    assert chapter["platform_from_sec"] == 2.05
    assert chapter["platform_to_sec"] == 8.0
    probe.assert_called_once_with(timeline_job / "stitched_dub_sub.mp4")
    assert read_json(timeline_job / "timeline_map.json") == timeline


def test_timeline_does_not_map_omitted_chunks_to_fake_source_time(timeline_job):
    timeline = build_timeline_map(
        timeline_job,
        stitched_video=timeline_job / "stitched.mp4",
        subtitle_variant="zh_single",
        chunk_ids=["chunk_001"],
        media_info={"video_duration_ms": 3900, "audio_duration_ms": 3900},
    )
    assert timeline["total_source_planned_ms"] == 8000
    assert map_source_ms_to_stitched_ms(timeline, 5000) == 0
    with pytest.raises(ValueError):
        map_source_ms_to_stitched_ms(timeline, 3000)
    assert timeline["chapters_mapped"][0]["source_start_ms"] == 5000


def test_locked_edits_survive_regeneration_and_explicit_reset(tmp_path):
    path = tmp_path / "cues_editable.json"
    original = [
        {
            "id": 1,
            "text_en": "Use API",
            "en_clean": "Use API",
            "final_zh": "使用 API",
            "speaker_id": "host",
        }
    ]
    write_json(tmp_path / "synced_cues_auto.json", original)
    render.write_editable_cues(original, path)
    entries = read_json(path)
    entries[0]["zh"] = "我的人工译文"
    write_json(path, entries)
    regenerated = [{**original[0], "final_zh": "新自动译文"}]
    render.write_editable_cues(regenerated, path, overwrite=True)
    assert read_json(path)[0]["zh"] == "我的人工译文"
    assert read_json(path)[0]["human_locked"] is True
    assert read_json(path)[0]["speaker_id"] == "host"
    render.write_editable_cues(
        regenerated, path, overwrite=True, reset_human_edits=True
    )
    assert read_json(path)[0]["zh"] == "新自动译文"
    assert read_json(path)[0]["human_locked"] is False


def test_hard_term_warning_is_structured_and_visible_without_blocking_render(
    tmp_path, monkeypatch
):
    cue = {
        "id": 1,
        "text_en": "Use API",
        "en_clean": "Use API",
        "final_zh": "用接口",
        "human_locked": True,
        "start_ms": 0,
        "end_ms": 1000,
        "actual_start_ms": 0,
        "actual_end_ms": 1000,
        "final_tts_ms": 1000,
    }
    glossary = translator.ensure_glossary_schema(
        {
            "glossary": {"API": "API"},
            "term_entries": {
                "api": {
                    "source": "API",
                    "target": "API",
                    "strictness": "hard",
                    "status": "confirmed",
                    "policy": "keep",
                }
            },
        }
    )
    warnings = runner.human_glossary_warnings([cue], glossary)
    assert warnings[0]["code"] == "human_locked_hard_glossary_conflict"
    assert warnings[0]["cue_id"] == 1
    info = dict(
        duration_ms=1000,
        video_duration_ms=1000,
        audio_duration_ms=1000,
        width=640,
        height=360,
        fps=30,
    )
    monkeypatch.setattr(render, "ffprobe_media", lambda _: info)
    video = tmp_path / "output_dub_sub.mp4"
    video.write_bytes(b"video")
    report, review = render.verify_and_build_review_html(
        meta={},
        chunk={
            "chunk_id": "chunk_000",
            "title": "Topic",
            "source_start_ms": 0,
            "source_end_ms": 1000,
        },
        glossary_data=glossary,
        synced_cues=[cue],
        source_video=video,
        clean_mp4=video,
        sub_mp4=video,
        chunk_dir=tmp_path,
        bgm_mode="none",
        voice="tech",
        asr_model="synthetic",
        subtitle_cards=[],
    )
    assert report["human_edit_warnings"] == warnings
    assert "Human-locked Glossary warnings" in review.read_text(encoding="utf-8")
    assert report["media"]["sub_av_delta_ms"] == 0


def test_registry_protocols_duplicate_unknown_and_dubber_import_boundary(tmp_path):
    registry = PluginRegistry[str]()
    registry.register("test", lambda: "result")
    assert registry.create("test") == "result"
    with pytest.raises(ValueError):
        registry.register("test", lambda: "other")
    with pytest.raises(ValueError):
        registry.create("missing")
    assert isinstance(
        tts_registry.create("edge", voice="zh-CN-YunxiNeural", rate="+0%"), TTSProvider
    )
    assert isinstance(audio_mixer_registry.create("ffmpeg"), AudioMixer)
    assert isinstance(
        subtitle_styler_registry.create("strict_single_line_ass"), SubtitleStyler
    )
    assert isinstance(timing_rewriter_registry.create("translator"), TimingRewriter)
    tree = ast.parse(Path(dubber.__file__).read_text(encoding="utf-8"))
    assert not any(
        isinstance(n, ast.ImportFrom) and n.module == "translator" for n in tree.body
    )
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import yt2bili_proto.dubber; assert 'yt2bili_proto.translator' not in sys.modules",
        ],
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr


def test_config_layering_channel_orthogonality_secrets_and_hermetic_path(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "yt2bili.toml").write_text(
        '[profile]\nname="science_explainer"\n[tts]\nrate="+4%"\n[audio]\norig_weight=0.3\n',
        encoding="utf-8",
    )
    (tmp_path / "yt2bili.local.toml").write_text(
        'default_channel="test"\n[channels.test]\ncookie_file="never-read.json"\n[tts]\nrate="+5%"\n',
        encoding="utf-8",
    )
    app = load_app_config()
    runtime = resolve_runtime_config(app)
    assert runtime.style_profile.name == "science_explainer"
    assert runtime.style_profile.tts.voice == "news"
    assert runtime.style_profile.tts.rate == "+5%"
    assert runtime.audio.orig_weight == 0.3
    assert runtime.channel.name == "test"
    monkeypatch.setenv("YT2BILI_TTS_RATE", "+6%")
    runtime = resolve_runtime_config(app, overrides={"tts": {"rate": "+7%"}})
    assert runtime.style_profile.tts.rate == "+7%"
    assert (
        resolve_runtime_config(load_app_config(tmp_path / "yt2bili.toml")).channel
        is None
    )
    (tmp_path / "bad.toml").write_text(
        '[channels.test]\ncookie="secret"', encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_app_config(tmp_path / "bad.toml")
    (tmp_path / "bad.toml").write_text(
        '[llm.tier1]\napi_key="secret"', encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_app_config(tmp_path / "bad.toml")
    (tmp_path / "bad.toml").write_text("[subtitle]\ntypo=1", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_app_config(tmp_path / "bad.toml")


def test_two_style_profiles_and_explicit_default_flags_resolve_deterministically(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    for name in ("science_explainer", "fast_entertainment"):
        runtime = resolve_runtime_config(profile=name)
        assert runtime == resolve_runtime_config(profile=name)
    science = resolve_runtime_config(profile="science_explainer")
    fast = resolve_runtime_config(profile="fast_entertainment")
    assert science.style_profile.tts != fast.style_profile.tts
    assert science.style_profile.tone != fast.style_profile.tone
    assert resolve_runtime_config().audio == AudioMixConfig()
    parser = argparse.ArgumentParser()
    cli._add_render_flags(parser)
    args = parser.parse_args(
        ["--profile", "science_explainer", "--voice", "tech", "--tts-rate", "+0%"]
    )
    cli._resolve_cli_audio_config(args)
    assert args.voice == "tech"
    assert args.tts_rate == "+0%"
    args.profile = "fast_entertainment"
    cli._resolve_cli_audio_config(args)
    assert args._runtime_config.style_profile.name == "fast_entertainment"
    assert args._runtime_config.style_profile.tts.voice == "tech"


def test_subtitle_profile_fields_reach_ass_and_card_limits(tmp_path):
    profile = SubtitleProfileConfig(
        font_family="Example Font",
        zh_fontsize=42,
        en_fontsize=24,
        max_zh_width=8,
        max_en_width=24,
        sub_box=True,
        outline=2,
        shadow=1,
        margin_v=77,
        enable_term_notes=False,
        note_anchor="top_right",
        note_margin_r=123,
    )
    _, ass, cards = render.generate_subtitles(
        [
            {
                "id": 1,
                "final_zh": "这是一个足够长的中文测试句子",
                "en_clean": "This is a long test sentence",
                "start_ms": 0,
                "end_ms": 3000,
            }
        ],
        chunk_dir=tmp_path,
        subtitle_profile=profile,
        bilingual=True,
    )
    text = ass.read_text(encoding="utf-8")
    assert "Style: ZH,Example Font,42," in text
    assert "Style: EN,Example Font,24," in text
    assert ",3,2,1,2,90,90,77,1" in text
    assert ",9,48,123," in text
    assert len(cards) > 1


class OfflinePipeline:
    """Real orchestrator with deterministic, disk-producing offline services."""

    def __init__(self, job: Path):
        self.job = job
        self.chunk = {
            "chunk_id": "chunk_000",
            "chunk_index": 0,
            "title": "Topic",
            "source_start_ms": 0,
            "source_end_ms": 4000,
            "duration_ms": 4000,
        }
        self.meta = {
            "title": "Example",
            "source_type": "url",
            "source": "https://example.invalid/video",
        }
        self.info = dict(
            duration_ms=4000,
            video_duration_ms=4000,
            audio_duration_ms=4000,
            width=640,
            height=360,
            fps=30,
            has_audio=True,
        )
        self.counts = Counter()
        self.sync_kwargs = []
        write_json(job / "meta.json", self.meta)
        write_json(job / "chunks.json", [self.chunk])
        self.cue = dict(
            id=1,
            sentence_id=1,
            text_en="Hello",
            en_clean="Hello",
            start_ms=0,
            end_ms=4000,
            base_window_ms=4000,
            allowed_window_ms=4000,
            speaker_id="host",
        )

    def media(self, meta, chunk, directory, **kwargs):
        self.counts["media"] += 1
        path = directory / "source.mp4"
        path.write_bytes(b"source")
        return path

    def extract(self, source, path):
        self.counts["extract"] += 1
        path.write_bytes(b"audio")
        return path

    def asr(self, wav, path, **kwargs):
        self.counts["asr"] += 1
        data = {"words": [], "provider": "synthetic"}
        write_json(path, data)
        return data

    def glossary(self, meta, cues, path, **kwargs):
        self.counts["glossary"] += 1
        data = {"glossary": {}, "frozen": True}
        write_json(path, data)
        return data

    def translate(self, cues, *, out_path, **kwargs):
        self.counts["translate"] += 1
        result = [{**cue, "zh_initial": "你好", "zh_draft": "你好"} for cue in cues]
        write_json(out_path, {"cues": result})
        return result

    def sync(self, cues, *, chunk_dir, **kwargs):
        self.counts["dub"] += 1
        self.sync_kwargs.append(kwargs)
        result = []
        for cue in cues:
            override = (kwargs.get("editable_overrides") or {}).get(cue["id"], {})
            result.append(
                {
                    **cue,
                    "final_zh": override.get("zh", cue["zh_initial"]),
                    "human_locked": bool(override.get("human_locked")),
                    "actual_start_ms": 0,
                    "actual_end_ms": 4000,
                    "final_tts_ms": 4000,
                    "semantic_review": {"status": "skipped"},
                }
            )
        path = chunk_dir / "dub_master.wav"
        path.write_text(
            json.dumps({"voice": kwargs["voice"], "cues": result}, sort_keys=True)
        )
        write_json(chunk_dir / "synced_cues.json", result)
        from yt2bili_proto.translation.semantic import SEMANTIC_REVIEW_POLICY
        write_json(chunk_dir / "semantic_review.json", {"policy": SEMANTIC_REVIEW_POLICY, "reviews": []})
        return result, path

    def mix(self, *, out_wav, dub_master_wav, audio_config, **kwargs):
        self.counts["mix"] += 1
        out_wav.write_bytes(
            dub_master_wav.read_bytes()
            + json.dumps(asdict(audio_config), sort_keys=True).encode()
        )
        return out_wav

    def subtitles(self, cues, *, chunk_dir, output_stem, **kwargs):
        self.counts["subtitle"] += 1
        srt, ass = chunk_dir / f"{output_stem}.srt", chunk_dir / f"{output_stem}.ass"
        srt.write_text("subtitles")
        ass.write_text("subtitles")
        return srt, ass, []

    def render(
        self, *, chunk_dir, mix_wav, sub_filename="output_dub_sub.mp4", **kwargs
    ):
        self.counts["render"] += 1
        clean, sub = chunk_dir / "output_dub_clean.mp4", chunk_dir / sub_filename
        clean.write_bytes(mix_wav.read_bytes() * 300)
        sub.write_bytes(mix_wav.read_bytes() * 300)
        return clean, sub

    def verify(self, *, chunk_dir, chunk, bgm_mode, **kwargs):
        report = {
            "media": {"sub_duration_ms": 4000},
            "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0},
            "chunk": chunk,
            "config": {"bgm_mode": bgm_mode},
        }
        write_json(chunk_dir / "sync_report.json", report)
        review = chunk_dir / "review.html"
        review.write_text("review")
        return report, review

    def run(self, runtime=None, audio=None, **options):
        runtime = runtime or resolve_runtime_config()
        deps = runner.PipelineDependencies(
            prepare_chunk_media=self.media,
            extract_audio_16k=self.extract,
            detect_scenes=lambda _: [],
            transcribe_chunk_auto=self.asr,
            build_canonical_cues=lambda *a, **k: [self.cue],
            ffprobe_media=lambda _: self.info,
            detect_bgm_profile=lambda *a, **k: {
                "recommended_mode": "none",
                "bg_rms_db": -60,
                "speech_rms_db": -20,
                "bg_to_speech_db": -40,
            },
            extract_or_load_glossary=self.glossary,
            translate_cues_in_blocks=self.translate,
            sync_cues_and_assemble=self.sync,
            mix_audio=self.mix,
            generate_subtitles=self.subtitles,
            render_chunk_outputs=self.render,
            verify_and_build_review_html=self.verify,
            resolve_video_encoder=lambda _: {"name": "synthetic", "codec": "h264"},
        )
        return runner._run_single_chunk(
            self.job,
            self.chunk,
            meta=self.meta,
            asr_model="small",
            asr_device="cpu",
            voice=runtime.style_profile.tts.voice,
            tts_provider="edge",
            tts_rate=runtime.style_profile.tts.rate,
            bgm_mode="none",
            bilingual=False,
            both_subs=False,
            sub_box=False,
            max_height=1080,
            detect_scene_cuts=True,
            runtime_config=runtime,
            audio_config=audio or runtime.audio,
            deps=deps,
            **options,
        )


def test_actual_orchestrator_minimal_audio_subtitle_and_deleted_mix_reruns(tmp_path):
    pipeline = OfflinePipeline(tmp_path)
    pipeline.run()
    first = pipeline.counts.copy()
    pipeline.run(audio=replace(AudioMixConfig(), orig_weight=0.2))
    assert pipeline.counts["translate"] == first["translate"]
    assert pipeline.counts["dub"] == first["dub"]
    assert pipeline.counts["asr"] == first["asr"]
    assert pipeline.counts["mix"] == first["mix"] + 1
    previous = pipeline.counts.copy()
    runtime = resolve_runtime_config()
    runtime = replace(
        runtime,
        style_profile=replace(
            runtime.style_profile,
            subtitle=replace(runtime.style_profile.subtitle, font_family="New Font"),
        ),
        tone_active=True,
    )
    # Keep the Tone Card inactive for script/dubbing; change only subtitle appearance.
    runtime = replace(runtime, tone_active=False)
    pipeline.run(runtime=runtime, audio=replace(AudioMixConfig(), orig_weight=0.2))
    assert pipeline.counts["dub"] == previous["dub"]
    assert pipeline.counts["mix"] == previous["mix"]
    assert pipeline.counts["render"] == previous["render"] + 1
    previous = pipeline.counts.copy()
    (tmp_path / "chunks" / "chunk_000" / "mix_final.wav").unlink()
    pipeline.run(runtime=runtime, audio=replace(AudioMixConfig(), orig_weight=0.2))
    assert pipeline.counts["asr"] == previous["asr"]
    assert pipeline.counts["translate"] == previous["translate"]
    assert pipeline.counts["dub"] == previous["dub"]
    assert pipeline.counts["mix"] == previous["mix"] + 1


def test_actual_orchestrator_detects_human_edit_and_preserves_it_on_glossary_rerun(
    tmp_path,
):
    pipeline = OfflinePipeline(tmp_path)
    pipeline.run()
    path = tmp_path / "chunks" / "chunk_000" / "cues_editable.json"
    editable = read_json(path)
    editable[0]["zh"] = "人工译文"
    write_json(path, editable)
    previous = pipeline.counts.copy()
    pipeline.run()
    assert pipeline.counts["asr"] == previous["asr"]
    assert pipeline.counts["translate"] == previous["translate"]
    assert pipeline.counts["dub"] == previous["dub"] + 1
    assert read_json(path)[0]["human_locked"] is True
    pipeline.run(force_glossary=True)
    synced = read_json(path.parent / "synced_cues.json")[0]
    assert synced["final_zh"] == "人工译文"
    assert synced["human_locked"] is True
    assert synced["speaker_id"] == "host"
    pipeline.run(reset_human_edits=True, force_glossary=True)
    assert read_json(path)[0]["human_locked"] is False
    assert read_json(path)[0]["zh"] == "你好"


def test_profile_tts_sync_settings_reach_dubbing_and_tone_changes_translation_cache(
    tmp_path,
):
    pipeline = OfflinePipeline(tmp_path)
    science = resolve_runtime_config(profile="science_explainer")
    pipeline.run(runtime=science)
    actual = pipeline.sync_kwargs[-1]
    assert actual["voice"] == "zh-CN-YunyangNeural"
    for field in (
        "min_fill_ratio",
        "comfort_tempo",
        "min_tempo",
        "max_tempo",
        "max_slide_ms",
    ):
        assert actual[field] == getattr(science.style_profile.sync, field)
    assert actual["voice_sps"] == science.style_profile.tts.voice_sps
    assert isinstance(actual["timing_rewriter"], TimingRewriter)
    first = pipeline.counts.copy()
    pipeline.run(runtime=resolve_runtime_config(profile="fast_entertainment"))
    assert pipeline.counts["asr"] == first["asr"]
    assert pipeline.counts["translate"] == first["translate"] + 1
    assert pipeline.counts["dub"] == first["dub"] + 1


def test_tone_card_reaches_system_message_and_translation_retains_speaker(
    tmp_path, monkeypatch
):
    captured = []

    def llm(prompt, **kwargs):
        captured.append((prompt, kwargs))
        return json.dumps(
            {"new_terms": {}, "cues": [{"id": 1, "en": "Hello", "zh": "你好"}]}
        )

    monkeypatch.setattr(translator, "_call_llm_api", llm)
    tone = resolve_runtime_config(profile="science_explainer").style_profile.tone
    cue = {
        "id": 1,
        "text_en": "Hello",
        "start_ms": 0,
        "end_ms": 1000,
        "speaker_id": "host",
    }
    result = translator.translate_cues_in_blocks(
        [cue],
        meta={},
        chunk={},
        glossary_data={"glossary": {}},
        out_path=tmp_path / "translated.json",
        tone=tone,
    )
    assert result[0]["speaker_id"] == "host"
    assert "<tone_card>" in captured[0][1]["system_prompt"]
    assert tone.persona in captured[0][1]["system_prompt"]
    previous = len(captured)
    translator.translate_cues_in_blocks(
        [cue],
        meta={},
        chunk={},
        glossary_data={"glossary": {}},
        out_path=tmp_path / "translated.json",
        tone=replace(tone, persona="不同口吻"),
    )
    assert len(captured) > previous


def test_asr_cue_serialization_preserves_reserved_speaker_slot():
    words = [
        {"word": "Hello", "start_ms": 0, "end_ms": 500, "speaker_id": "host"},
        {"word": "world.", "start_ms": 500, "end_ms": 1000, "speaker_id": "host"},
    ]
    cues = asr.build_canonical_cues({"words": words}, chunk_duration_ms=1500)
    assert cues[0]["speaker_id"] == "host"
    assert all(word["speaker_id"] == "host" for word in cues[0]["words"])
    assert (
        asr.build_canonical_cues(
            {
                "words": [
                    {k: v for k, v in w.items() if k != "speaker_id"} for w in words
                ]
            },
            chunk_duration_ms=1500,
        )[0]["speaker_id"]
        is None
    )


def test_injected_timing_rewriter_is_used_by_real_dubber(tmp_path, monkeypatch):
    def wav(path, duration):
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(48000)
            stream.writeframes(b"\0\0" * (duration * 48))
        return path

    class Adapter:
        provider_name = "synthetic"

        def synthesize(self, text, cache_dir):
            return self.synthesize_batch([text], cache_dir)[text]

        def synthesize_batch(self, texts, cache_dir, max_concurrency=3):
            results = {}
            for i, text in enumerate(dict.fromkeys(texts)):
                duration = 800 if text == "简短的译文" else 2400
                path = wav(cache_dir / f"{i}_{duration}.wav", duration)
                results[text] = dubber.TTSResult(path, duration, 0)
            return results

    rewriter = Mock(spec=TimingRewriter)
    rewriter.rewrite_single.return_value = "简短的译文"
    rewriter.rewrite_groups.return_value = {1: "简短的译文"}
    monkeypatch.setattr(dubber, "check_group_coherence", lambda *a, **k: (True, []))
    monkeypatch.setattr(dubber, "check_semantic_integrity", lambda *a, **k: (True, []))
    monkeypatch.setattr(
        dubber,
        "audit_group_terminology",
        lambda *a, **k: {"ok": True, "hard_issues": [], "soft_warnings": []},
    )

    def rubberband(source, target, tempo):
        duration = round(dubber.wav_duration_ms(source) / tempo)
        return wav(target, duration), duration

    monkeypatch.setattr(dubber, "apply_rubberband_tempo", rubberband)
    cue = {
        "id": 1,
        "text_en": "A test sentence",
        "zh_initial": "这是一段特别特别长的配音稿",
        "start_ms": 0,
        "end_ms": 1000,
        "speaker_id": "host",
    }
    synced, master = dubber.sync_cues_and_assemble(
        [cue],
        chunk_dir=tmp_path,
        chunk_duration_ms=1500,
        glossary={},
        tts_adapter=Adapter(),
        timing_rewriter=rewriter,
        max_rewrites=1,
        timing_rewrite_enabled=True,
    )
    assert rewriter.rewrite_single.called
    assert synced[0]["final_zh"] == "简短的译文"
    assert synced[0]["speaker_id"] == "host"
    assert master.is_file()


def test_manifest_resume_rejects_missing_intermediate_and_human_edit(tmp_path):
    pipeline = OfflinePipeline(tmp_path)
    pipeline.run()
    directory = tmp_path / "chunks" / "chunk_000"
    assert runner._is_chunk_completed(directory, bilingual=False, both_subs=False)
    editable = read_json(directory / "cues_editable.json")
    editable[0]["zh"] = "人工编辑"
    write_json(directory / "cues_editable.json", editable)
    assert not runner._is_chunk_completed(directory, bilingual=False, both_subs=False)
    pipeline.run()
    assert runner._is_chunk_completed(directory, bilingual=False, both_subs=False)
    (directory / "mix_final.wav").unlink()
    assert not runner._is_chunk_completed(directory, bilingual=False, both_subs=False)
