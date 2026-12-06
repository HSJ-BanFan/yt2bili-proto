"""Offline acceptance with synthetic media, credential references and transports."""

from __future__ import annotations

import builtins
import copy
import io
import json
import os
import socket
import subprocess
import sys
import wave
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from urllib import request

import numpy as np
import pytest
from semantic_fixtures import passing_semantic_review
from production_fixtures import attest_external_media, synthetic_media_probe
from yt2bili_proto.quality import gate as production_gate

from test_bilibili_publish import FakePublisher, FakeWeb
from test_phase1b_pipeline import OfflinePipeline
from yt2bili_proto import cli, dubber, mcp_server
from yt2bili_proto.bilibili.catalog import BiliCatalogCache
from yt2bili_proto.bilibili.post_publish import SUBSTEPS
from yt2bili_proto.bilibili.publisher import PublishAttemptResult
from yt2bili_proto.bilibili.web_client import HumanVerificationRequiredError
from yt2bili_proto.config import AppConfig, ConfigError, LLMConfig, resolve_runtime_config
from yt2bili_proto.cover import CoverBuilderRegistry, PillowTemplateCoverBuilder
from yt2bili_proto.diarization import (
    PauseTurnDiarizer, PyannoteDiarizer, SpeakerSegment, assign_speakers_to_cues,
)
from yt2bili_proto.pipeline import JobManifest, SpeakerDiarizer, TTSProvider, diarizer_registry, tts_registry
from yt2bili_proto.pipeline import publish_flow as flow, runner


def write(job, name, value):
    (job / name).write_text(json.dumps(value), encoding="utf-8")


def read(job, name):
    return json.loads((job / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for name in tuple(os.environ):
        if name.startswith("YT2BILI_") or name in {"FISH_AUDIO_API_KEY", "HF_TOKEN"}:
            monkeypatch.delenv(name)
    forbidden = Mock(side_effect=AssertionError("Live network and subprocess calls are forbidden"))
    monkeypatch.setattr(request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    original_open = Path.open

    def guarded(path, *args, **kwargs):
        if path.name == "never-read-private.json":
            raise AssertionError("Cookie reads are forbidden")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    return forbidden


@pytest.fixture
def job(tmp_path, monkeypatch):
    job = tmp_path / "synthetic_job"
    job.mkdir()
    write(job, "meta.json", {"title": "Offline tutorial", "webpage_url": "https://www.youtube.com/watch?v=synthetic"})
    write(job, "timeline_map.json", {"schema_version": 1, "total_stitched_video_ms": 60000,
        "stitched_video": "stitched_dub_sub.mp4", "chapters_mapped": [
            {"title": "Start", "platform_from_sec": 0, "platform_to_sec": 30},
            {"title": "End", "platform_from_sec": 30, "platform_to_sec": 60}]})
    (job / "stitched_dub_sub.mp4").write_bytes(b"synthetic-video")
    attest_external_media(job, [job / "stitched_dub_sub.mp4"])
    monkeypatch.setattr(production_gate, "ffprobe_media", synthetic_media_probe)
    flow.publish_prepare(job, resolve_runtime_config(AppConfig()), skip_keyframes=True)
    plan = read(job, "publish_plan.json")
    plan.update(human_type2=1011, collection={"season_id": 1, "section_id": 2, "episode_ids": [3]})
    write(job, "publish_plan.json", plan)
    spec = read(job, "cover_spec.json")
    spec["backend"] = "pillow_template"
    write(job, "cover_spec.json", spec)
    write(job, "publish_receipt.json", {"schema_version": 1, "status": "succeeded", "aid": 7, "bvid": "BVsynthetic"})
    return job


@pytest.fixture
def config(tmp_path):
    path = tmp_path / "synthetic.toml"
    path.write_text('default_channel = "test"\n[channels.test]\ncookie_file = "never-read-private.json"\nallowed_tids = [231]\n', encoding="utf-8")
    return path


def runtime(config):
    return flow.resolve_publish_job(SimpleNamespace(jobs_root=config.parent, job="synthetic_job",
        config=str(config), channel=None, profile=None))[1]


def invoke(monkeypatch, capsys, job, command, *flags):
    monkeypatch.setattr(sys, "argv", ["yt2bili-proto", command, "--job", job.name,
        "--jobs-root", str(job.parent), "--json", *flags])
    try:
        cli.main()
        code = 0
    except SystemExit as error:
        code = error.code
    output = capsys.readouterr()
    assert output.out.count("\n") == 1
    return code, json.loads(output.out), output.err


@pytest.mark.parametrize("flags", [(), ("--dry-run",)])
def test_post_publish_cli_dry_run(monkeypatch, capsys, job, config, offline, flags):
    before = {name: (job / name).read_bytes() for name in ("publish_receipt.json", "job_manifest.json")}
    code, data, _ = invoke(monkeypatch, capsys, job, "post-publish", "--config", str(config), *flags)
    assert code == 0 and data["status"] == "dry_run"
    assert set(data["substeps"]) == set(SUBSTEPS)
    assert all(s["status"] == "planned" for s in data["substeps"].values())
    assert before == {name: (job / name).read_bytes() for name in before}
    assert "never-read-private" not in json.dumps(data) and str(job.parent) not in json.dumps(data)
    offline.assert_not_called()


def test_mutually_exclusive_modes(monkeypatch, capsys, job):
    monkeypatch.setattr(sys, "argv", ["yt2bili-proto", "post-publish", "--job", job.name, "--exec", "--dry-run"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "not allowed" in capsys.readouterr().err


def test_visibility_gate_and_all_substeps_persist(job, config):
    web, publisher = FakeWeb(), FakePublisher()
    result = flow.post_publish(job, runtime(config), exec=True, web_client=web, publisher=publisher)
    assert result["status"] == "blocked"
    assert web.status["is_only_self"] == 1
    assert result["substeps"]["human_type2"]["status"] == "succeeded"
    assert "submit" not in web.calls and "post_comment" not in web.calls
    assert JobManifest.load(job).data["stages"]["post_publish"]["status"] == "blocked"
    result = flow.post_publish(job, runtime(config), exec=True, confirm_public=True, web_client=web, publisher=publisher)
    assert result["status"] == "succeeded"
    assert all(result["substeps"][step]["status"] == "succeeded" for step in SUBSTEPS)
    assert read(job, "publish_receipt.json") == result["receipt"]
    stage = read(job, "job_manifest.json")["stages"]["post_publish"]
    assert stage["status"] == "succeeded" and stage["substeps"] == result["substeps"]
    before = copy.deepcopy(web.calls), copy.deepcopy(publisher.calls)
    assert flow.post_publish(job, runtime(config), exec=True, confirm_public=True,
        web_client=web, publisher=publisher)["status"] == "succeeded"
    assert (web.calls, publisher.calls) == before


def test_only_filter_and_unknown_rejection(monkeypatch, capsys, job, config):
    web = FakeWeb()
    result = flow.post_publish(job, runtime(config), exec=True, only_substeps={"human_type2"}, web_client=web)
    assert result["ok"] and set(result["substeps"]) == {"human_type2"}
    with pytest.raises(ValueError, match="Unknown"):
        flow.post_publish(job, runtime(config), only_substeps={"unknown"})
    code, result, _ = invoke(monkeypatch, capsys, job, "post-publish", "--only", "unknown")
    assert code == 2 and result["status"] == "blocked"
    code, result, _ = invoke(monkeypatch, capsys, job, "post-publish", "--only", " human_type2,pinned_comment ")
    assert code == 0 and set(result["substeps"]) == {"human_type2", "pinned_comment"}


@pytest.mark.parametrize("failure", ["fail_submit", "fail_post", "fail_pin"])
def test_human_pause_and_resume_without_duplicates(job, config, failure):
    web, publisher = FakeWeb(), FakePublisher()
    setattr(web, failure, HumanVerificationRequiredError(-352))
    first = flow.post_publish(job, runtime(config), exec=True, confirm_public=True, web_client=web, publisher=publisher)
    assert first["status"] == "awaiting_human"
    assert read(job, "job_manifest.json")["stages"]["post_publish"]["status"] == "awaiting_human"
    edits_before = [call for call in web.calls if isinstance(call, tuple) and call[0] == "edit"]
    second = flow.post_publish(job, runtime(config), exec=True, confirm_public=True, web_client=web, publisher=publisher)
    assert second["status"] == "succeeded" and "refresh_cookies" in web.calls
    assert edits_before == [call for call in web.calls if isinstance(call, tuple) and call[0] == "edit"]
    assert len(web.comments) == 1 and web.comments[0]["is_top"]
    assert publisher.calls.count("add") == 1
    if failure == "fail_pin":
        assert web.calls.count("post_comment") == 1


def test_refresh_catalog_dry_and_exec(job, config, offline):
    web = FakeWeb()
    web.fetch_human_type2_list = Mock(return_value=[{"id": 1011, "name": "Software"}])
    web.fetch_viewpoint_rule = Mock(return_value={"max_count": 10})
    dry = flow.post_publish(job, runtime(config), refresh_catalog=True, web_client=web)
    assert dry["catalog_refresh"] == "planned" and not (job / "bili_catalog.json").exists()
    web.fetch_human_type2_list.assert_not_called()
    live = flow.post_publish(job, runtime(config), exec=True, refresh_catalog=True, only_substeps={"human_type2"}, web_client=web)
    assert live["catalog_refresh"] == "succeeded"
    assert BiliCatalogCache(job / "bili_catalog.json").load()["human_type2"][0]["id"] == 1011
    assert not list(job.glob(".bili_catalog.json.*.tmp"))
    offline.assert_not_called()


def test_refresh_catalog_human_pause(job, config):
    web = FakeWeb()
    web.fetch_human_type2_list = Mock(side_effect=HumanVerificationRequiredError(-352))
    first = flow.post_publish(job, runtime(config), exec=True, refresh_catalog=True, web_client=web)
    assert first["status"] == "awaiting_human"
    web.fetch_human_type2_list = Mock(return_value=[])
    web.fetch_viewpoint_rule = Mock(return_value={})
    second = flow.post_publish(job, runtime(config), exec=True, refresh_catalog=True, only_substeps={"human_type2"}, web_client=web)
    assert second["ok"]


def upload_adapters(monkeypatch, status="succeeded"):
    web, publisher = FakeWeb(), FakePublisher()
    publisher.upload = Mock(return_value=PublishAttemptResult(status, aid=7 if status == "succeeded" else None,
                                                            bvid="BVsynthetic" if status == "succeeded" else None))
    registry = CoverBuilderRegistry()
    registry.register(PillowTemplateCoverBuilder())
    monkeypatch.setattr(flow, "BiliupCliPublisher", lambda: publisher)
    monkeypatch.setattr(flow, "BiliWebClient", lambda ref: web)
    monkeypatch.setattr(flow.CoverBuilderRegistry, "default", lambda **kw: registry)
    return web, publisher


def test_uncertain_upload_reconciles_even_when_local_quality_is_stale(job, config):
    write(job, "publish_receipt.json", {"schema_version": 1, "status": "uncertain", "attempt_title": "Prior title",
        "attempt_source": "https://example.invalid/source", "attempt_started_unix": 123})
    (job / "stitched_dub_sub.mp4").write_bytes(b"changed after upload")
    publisher = SimpleNamespace(
        reconcile_uncertain_upload=Mock(return_value=PublishAttemptResult("succeeded", aid=7, bvid="BVsynthetic")),
        upload=Mock(side_effect=AssertionError("A stale Job must not upload.")))
    result = flow.publish(job, runtime(config), exec=True, publisher=publisher)
    assert result["status"] == "succeeded"
    publisher.reconcile_uncertain_upload.assert_called_once()
    publisher.upload.assert_not_called()
    assert read(job, "publish_receipt.json")["status"] == "succeeded"


def test_public_release_blocks_stale_production_before_remote_calls(job, config):
    (job / "stitched_dub_sub.mp4").write_bytes(b"changed after upload")
    web, publisher = FakeWeb(), FakePublisher()
    result = flow.post_publish(job, runtime(config), exec=True, confirm_public=True, web_client=web, publisher=publisher)
    assert result["status"] == "blocked"
    assert web.calls == [] and publisher.calls == []


def test_publish_chaining_cli(monkeypatch, capsys, job, config):
    (job / "publish_receipt.json").unlink()
    web, publisher = upload_adapters(monkeypatch)
    code, result, _ = invoke(monkeypatch, capsys, job, "publish", "--config", str(config),
                             "--exec", "--confirm-public", "--post-publish")
    assert code == 0 and result["receipt"]["status"] == "succeeded"
    assert result["post_publish"]["status"] == "succeeded" and len(web.comments) == 1
    publisher.upload.assert_called_once()
    assert not flow._HELD_PUBLISH_LOCKS.get()
    code, result, _ = invoke(monkeypatch, capsys, job, "publish", "--config", str(config),
                             "--exec", "--confirm-public", "--post-publish")
    assert code == 0 and publisher.upload.call_count == 1 and len(web.comments) == 1


@pytest.mark.parametrize("status", ["uncertain", "awaiting_human", "blocked"])
def test_chain_stops_unverified_upload(monkeypatch, job, config, status):
    (job / "publish_receipt.json").unlink()
    web, publisher = upload_adapters(monkeypatch, status)
    if status == "blocked":
        plan = read(job, "publish_plan.json")
        plan["human_type2"] = None
        write(job, "publish_plan.json", plan)
    result = flow.publish(job, runtime(config), exec=True, confirm_public=True, run_post_publish_after=True)
    assert result["status"] == status and "post_publish" not in result
    assert not web.calls


def test_chain_dry_without_receipt_and_only(monkeypatch, capsys, job, config, offline):
    (job / "publish_receipt.json").unlink()
    code, result, _ = invoke(monkeypatch, capsys, job, "publish", "--config", str(config),
                             "--post-publish", "--only", "human_type2,native_chapters")
    assert code == 0 and result["status"] == result["post_publish"]["status"] == "dry_run"
    assert set(result["post_publish"]["substeps"]) == {"human_type2", "native_chapters"}
    assert not (job / "publish_receipt.json").exists()
    offline.assert_not_called()


def test_post_uncertain_does_not_reupload(monkeypatch, job, config):
    web, publisher = upload_adapters(monkeypatch)
    web.fail_poll = TimeoutError()
    first = flow.publish(job, runtime(config), exec=True, confirm_public=True, run_post_publish_after=True)
    assert first["status"] == "uncertain" and read(job, "publish_receipt.json")["upload_status"] == "succeeded"
    second = flow.publish(job, runtime(config), exec=True, confirm_public=True, run_post_publish_after=True)
    assert second["ok"] and publisher.upload.call_count == 0
    assert web.calls.count("submit") == 1 and len(web.comments) == 1


def test_post_requires_channel_and_reconciled_upload(job):
    result = flow.post_publish(job, resolve_runtime_config(AppConfig()), exec=True)
    assert result["status"] == "blocked"
    assert JobManifest.load(job).data["stages"]["post_publish"]["status"] == "blocked"


def test_unreconciled_upload_receipt_is_preserved(job, config):
    receipt = {"status": "uncertain", "attempt_title": "Synthetic upload"}
    write(job, "publish_receipt.json", receipt)
    web = FakeWeb()
    result = flow.post_publish(job, runtime(config), exec=True, web_client=web)
    assert result["status"] == "blocked" and not web.calls
    assert read(job, "publish_receipt.json") == receipt


def test_speaker_assignment_cues_words_and_no_mutation():
    cues = [{"id": 1, "start_ms": 0, "end_ms": 1000, "text_en": "unchanged", "locked": True,
             "words": [{"start_ms": 0, "end_ms": 400, "word": "one"}, {"start_ms": 800, "end_ms": 1000, "word": "two"}]},
            {"id": 2, "start_ms": 2000, "end_ms": 2400}]
    saved = copy.deepcopy(cues)
    result = assign_speakers_to_cues(cues, [SpeakerSegment(0, 800, "SPEAKER_00"), SpeakerSegment(800, 1100, "SPEAKER_01")])
    assert cues == saved and result[0]["speaker_id"] == "SPEAKER_00"
    assert [word["speaker_id"] for word in result[0]["words"]] == ["SPEAKER_00", "SPEAKER_01"]
    assert result[1]["speaker_id"] is None
    assert result[0]["text_en"] == "unchanged" and result[0]["locked"] is True
    with pytest.raises(ValueError):
        assign_speakers_to_cues(cues, [], min_overlap_ratio=1.1)


def test_overlap_union_threshold_ties_and_pause_registry():
    cue = [{"start_ms": 0, "end_ms": 1000}]
    segments = [SpeakerSegment(0, 300, "A"), SpeakerSegment(200, 600, "A"), SpeakerSegment(600, 1000, "B")]
    assert assign_speakers_to_cues(cue, segments)[0]["speaker_id"] == "A"
    assert assign_speakers_to_cues(cue, segments, min_overlap_ratio=.7)[0]["speaker_id"] is None
    provider = diarizer_registry.create("pause_turn", pause_ms=500)
    assert isinstance(provider, SpeakerDiarizer)
    turns = provider.diarize(cues=[{"start_ms": a, "end_ms": b} for a, b in [(0, 400), (500, 800), (1400, 1800), (2400, 2600)]])
    assert [turn.speaker_id for turn in turns] == ["SPEAKER_00", "SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    assert isinstance(diarizer_registry.create("pyannote"), PyannoteDiarizer)


def test_lazy_pyannote_missing_and_injected(monkeypatch):
    original = builtins.__import__
    def missing(name, *args, **kwargs):
        if name.startswith("pyannote"):
            raise ImportError()
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", missing)
    provider = PyannoteDiarizer()
    with pytest.raises(ConfigError, match="uv add pyannote.audio"):
        provider.diarize(Path("synthetic.wav"))
    pipeline = Mock(return_value=SimpleNamespace(speaker_diarization=[(SimpleNamespace(start=.1, end=1.2), "SPEAKER_00")]))
    assert PyannoteDiarizer(pipeline=pipeline).diarize(Path("synthetic.wav")) == [SpeakerSegment(100, 1200, "SPEAKER_00")]


def wav_bytes(duration=.9, rate=48000):
    data = io.BytesIO()
    samples = (np.sin(np.arange(round(rate * duration)) * .06) * 3000).astype("<i2")
    with wave.open(data, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(samples.tobytes())
    return data.getvalue()


def test_pause_audio_fallback(tmp_path):
    path = tmp_path / "synthetic.wav"
    path.write_bytes(wav_bytes())
    segments = PauseTurnDiarizer().diarize(path)
    assert segments and all(segment.speaker_id == "SPEAKER_00" for segment in segments)


@pytest.mark.parametrize("name", ["fish-audio", "fish_audio"])
def test_fish_registry_http_cache_and_no_key_leak(monkeypatch, tmp_path, name):
    secret = "synthetic-fish-secret-value"
    monkeypatch.setenv("FISH_AUDIO_API_KEY", secret)
    transport = Mock(return_value=wav_bytes(rate=44100))
    provider = tts_registry.create(name, voice="fish-voice", rate="+6%", transport=transport)
    assert isinstance(provider, TTSProvider)
    result = provider.synthesize("你好", tmp_path)
    wire = transport.call_args.args[0]
    payload = json.loads(wire.data)
    assert payload["reference_id"] == "fish-voice" and payload["prosody"]["speed"] == 1.06
    with wave.open(str(result.wav_path), "rb") as stream:
        assert stream.getframerate() == 48000 and stream.getnchannels() == 1
    monkeypatch.delenv("FISH_AUDIO_API_KEY")
    assert provider.synthesize_batch(["你好", "你好"], tmp_path)["你好"].duration_ms == result.duration_ms
    transport.assert_called_once()
    assert all(secret.encode() not in path.read_bytes() and secret not in path.name for path in tmp_path.iterdir())
    assert isinstance(dubber.get_tts_adapter(name), dubber.FishAudioTTSAdapter)


def test_fish_missing_key_and_transport_failure_redacted(monkeypatch, tmp_path, capsys):
    transport = Mock()
    provider = dubber.FishAudioTTSAdapter(transport=transport)
    with pytest.raises(ConfigError, match="FISH_AUDIO_API_KEY"):
        provider.synthesize("hello", tmp_path)
    transport.assert_not_called()
    secret = "synthetic-secret-value"
    monkeypatch.setenv("FISH_AUDIO_API_KEY", secret)
    transport.side_effect = RuntimeError("Authorization: Bearer " + secret)
    with pytest.raises(RuntimeError) as error:
        provider.synthesize("hello", tmp_path)
    assert secret not in str(error.value) and not capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_fish_pcm_decoder_and_voice_cache_separation(monkeypatch, tmp_path):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", "synthetic-key")
    samples = (np.ones(48000) * 2000).astype("<i2")
    transport = Mock(return_value=samples.tobytes())
    first = dubber.FishAudioTTSAdapter(voice="A", audio_format="pcm", sample_rate=48000, transport=transport)
    second = dubber.FishAudioTTSAdapter(voice="B", audio_format="pcm", sample_rate=48000, transport=transport)
    assert first.synthesize("same", tmp_path).wav_path != second.synthesize("same", tmp_path).wav_path
    decoder = Mock(return_value=np.ones(48000, dtype=np.float32) * .1)
    custom = dubber.FishAudioTTSAdapter(voice="C", transport=lambda *a, **k: b"custom", audio_decoder=decoder)
    assert custom.synthesize("same", tmp_path).duration_ms > 0
    decoder.assert_called_once_with(b"custom")


def test_podcast_speaker_voice_routing_end_to_end(monkeypatch, tmp_path):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", "synthetic-key")
    base = resolve_runtime_config(AppConfig(), profile="podcast_interview")
    style = replace(base.style_profile, tts=replace(base.style_profile.tts,
        provider="fish-audio", speaker_voices={"SPEAKER_00": "tech", "SPEAKER_01": "female"}))
    requests = []
    def transport(req, **kwargs):
        requests.append(json.loads(req.data))
        return wav_bytes()
    default = dubber.FishAudioTTSAdapter(voice=dubber.resolve_voice("news"), transport=transport)
    factory = Mock(side_effect=lambda voice: dubber.FishAudioTTSAdapter(voice=voice, transport=transport))
    cues = [{"id": i + 1, "start_ms": i * 1200, "end_ms": i * 1200 + 1000,
             "text_en": "Hello.", "zh_initial": "你好", "speaker_id": speaker}
            for i, speaker in enumerate(["SPEAKER_00", "SPEAKER_01", None, "unknown", "SPEAKER_00"])]
    synced, master = dubber.sync_cues_and_assemble(cues, chunk_dir=tmp_path, chunk_duration_ms=6000,
        glossary={}, voice="news", tts_provider="fish-audio", tts_adapter=default,
        speaker_voices=style.tts.speaker_voices, tts_adapter_factory=factory, max_rewrites=0)
    expected = [dubber.resolve_voice(voice) for voice in ["tech", "female", "news", "news", "tech"]]
    assert [cue["tts_voice"] for cue in synced] == expected
    assert [cue["speaker_id"] for cue in synced] == [cue["speaker_id"] for cue in cues]
    assert all(cue["tts_provider"] == "fish-audio" for cue in synced)
    assert set(req["reference_id"] for req in requests) == set(expected)
    assert len(requests) == 3 and factory.call_count == 2 and master.is_file()
    config = runner._production_stage_config(runtime=replace(base, style_profile=style))
    assert config["dubbing"]["speaker_voices"] == style.tts.speaker_voices


def test_diarization_and_profile_mapping_reach_actual_runner(tmp_path):
    pipeline = OfflinePipeline(tmp_path)
    base = resolve_runtime_config(AppConfig(), profile="podcast_interview")
    style = replace(base.style_profile, tts=replace(base.style_profile.tts,
        speaker_voices={"SPEAKER_00": "tech", "SPEAKER_01": "female"}))
    pipeline.run(runtime=replace(base, style_profile=style), diarizer="pause_turn")
    directory = pipeline.job / "chunks" / pipeline.chunk["chunk_id"]
    assert read(directory, "cues.json")[0]["speaker_id"] == "SPEAKER_00"
    assert read(directory, "synced_cues.json")[0]["speaker_id"] == "SPEAKER_00"
    assert pipeline.sync_kwargs[-1]["speaker_voices"] == style.tts.speaker_voices


@pytest.mark.parametrize("tier2", [False, True])
def test_speaker_mapping_persists_through_timing_rewrites(monkeypatch, tmp_path, tier2):
    monkeypatch.setenv("FISH_AUDIO_API_KEY", "synthetic-key")
    requests = []
    def transport(req, **kwargs):
        payload = json.loads(req.data)
        requests.append((payload["reference_id"], payload["text"]))
        return wav_bytes(duration=.9 if payload["text"] == "简短的译文" else 2.4)
    factory = Mock(side_effect=lambda voice: dubber.FishAudioTTSAdapter(voice=voice, transport=transport))
    unused_default = dubber.FishAudioTTSAdapter(voice=dubber.resolve_voice("tech"),
        transport=Mock(side_effect=AssertionError("Mapped speakers must use their factory adapter")))
    rewriter = Mock()
    rewriter.rewrite_groups.return_value = {1: "简短的译文", 2: "简短的译文"}
    rewriter.rewrite_single.return_value = "简短的译文"
    monkeypatch.setattr(dubber, "check_group_coherence", lambda *a, **k: (True, []))
    monkeypatch.setattr(dubber, "check_semantic_integrity", lambda *a, **k: (True, []))
    cues = [{"id": i + 1, "text_en": "A test sentence.", "zh_initial": "这是一段特别特别长的配音稿",
             "start_ms": i * 1200, "end_ms": i * 1200 + 1000, "speaker_id": f"SPEAKER_{i:02d}"}
            for i in range(2)]
    synced, _ = dubber.sync_cues_and_assemble(cues, chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=unused_default, voice="tech", tts_provider="fish-audio",
        speaker_voices={"SPEAKER_00": "tech", "SPEAKER_01": "female"}, tts_adapter_factory=factory,
        timing_rewriter=rewriter, max_rewrites=1, max_slide_ms=0, timing_rewrite_enabled=True,
        rewrite_hooks=dubber.SyncRewriteHooks(review_cues=passing_semantic_review),
        tier2_config=LLMConfig(model="synthetic") if tier2 else None)
    assert [cue["final_zh"] for cue in synced] == ["简短的译文", "简短的译文"]
    assert factory.call_count == 2 and len(requests) == 4
    assert {voice for voice, text in requests if text == "简短的译文"} == {
        dubber.resolve_voice("tech"), dubber.resolve_voice("female")}
    assert unused_default.transport.call_count == 0


@pytest.mark.parametrize("command,options", [
    ("publish-prepare", {"skip_keyframes": True}), ("publish-validate", {}),
    ("publish", {}), ("post-publish", {}), ("publish", {"run_post_publish_after": True}),
])
def test_mcp_cli_exact_parity(monkeypatch, capsys, job, config, offline, command, options):
    flags = ["--config", str(config)]
    if options.get("skip_keyframes"):
        flags.append("--skip-keyframes")
    if options.get("run_post_publish_after"):
        flags.append("--post-publish")
    _, cli_report, _ = invoke(monkeypatch, capsys, job, command, *flags)
    args = {"job": job.name, "jobs_root": str(job.parent), "config": str(config), **options}
    response = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
        "params": {"name": "yt2bili_" + command.replace("-", "_"), "arguments": args}})
    assert response["result"]["structuredContent"] == json.loads(response["result"]["content"][0]["text"]) == cli_report
    assert str(job.parent) not in json.dumps(response) and "never-read-private" not in json.dumps(response)
    offline.assert_not_called()


@pytest.mark.parametrize("command", ["publish-validate", "publish", "post-publish"])
def test_mcp_cli_failure_parity(monkeypatch, capsys, job, command):
    plan = read(job, "publish_plan.json")
    plan["desc"] = "Authorization: Bearer synthetic-token /tmp/private/cookie.txt"
    write(job, "publish_plan.json", plan)
    _, cli_report, _ = invoke(monkeypatch, capsys, job, command)
    report = mcp_server.call_tool("yt2bili_" + command.replace("-", "_"), {"job": job.name, "jobs_root": str(job.parent)})
    assert report == cli_report and report["ok"] is False
    assert "synthetic-token" not in json.dumps(report) and "/tmp/private" not in json.dumps(report)


def test_rpc_lifecycle_invalid_messages_and_stdio(monkeypatch, capsys):
    response = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": "init", "method": "initialize",
        "params": {"protocolVersion": "2025-03-26"}})
    assert response["result"]["protocolVersion"] == "2025-03-26"
    assert response["result"]["capabilities"] == {"tools": {}}
    assert mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    tools = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert len(tools) == 4 and all(tool["inputSchema"]["required"] == ["job"] for tool in tools)
    assert mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "ping"})["result"] == {}
    assert mcp_server.handle_jsonrpc_message([])["error"]["code"] == -32600
    assert mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "nope"})["error"]["code"] == -32601
    assert mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "nope"}})["error"]["code"] == -32602
    monkeypatch.setattr(sys, "stdin", io.StringIO('not-json\n{"jsonrpc":"2.0","method":"notifications/initialized"}\n{"jsonrpc":"2.0","id":1,"method":"ping"}\n'))
    mcp_server.run_stdio_server()
    responses = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(responses) == 2 and responses[0]["error"]["code"] == -32700 and responses[1]["result"] == {}


def test_mcp_exception_and_dependency_logs_sanitized(monkeypatch, capsys, job):
    def noisy(*args, **kwargs):
        print("Authorization: Bearer synthetic-token /tmp/private/cookie.txt")
        raise RuntimeError("private error")
    monkeypatch.setattr(flow, "publish", noisy)
    report = mcp_server.call_tool("yt2bili_publish", {"job": job.name, "jobs_root": str(job.parent)})
    captured = capsys.readouterr()
    assert not captured.out and "synthetic-token" not in captured.err
    assert report == flow.operation_failed("publish", job.name)


def test_mcp_live_injections_delegate_to_shared_services(monkeypatch, job, config):
    web, publisher = FakeWeb(), FakePublisher()
    response = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "yt2bili_post_publish", "arguments": {"job": job.name, "jobs_root": str(job.parent),
                   "config": str(config), "exec": True, "confirm_public": True}}}, web_client=web, publisher=publisher)
    assert response["result"]["structuredContent"]["status"] == "succeeded"
    assert read(job, "publish_receipt.json")["substeps"]["pinned_comment"]["status"] == "succeeded"


@pytest.mark.parametrize("arguments", [{"job": "x", "exec": "false"}, {"job": "x", "confirm_public": 1},
    {"job": "x", "force": "false"}, {"job": 1}, {"job": "x", "only_substeps": [1]}, {"job": "x", "unexpected": True}])
def test_mcp_rejects_malformed_transport_arguments(arguments, offline):
    response = mcp_server.handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "yt2bili_publish", "arguments": arguments}})
    assert response["error"]["code"] == -32602
    offline.assert_not_called()


@pytest.mark.parametrize("function", [flow.publish, flow.post_publish])
def test_shared_services_reject_truthy_authorization_flags(function, job):
    with pytest.raises(ValueError, match="booleans"):
        function(job, resolve_runtime_config(AppConfig()), exec="false")
