"""Behavioral regressions for semantic review and video-clock PCM placement."""

import json
import subprocess
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from yt2bili_proto import media
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.utils import read_json, write_json


def cues():
    return [{"id": 1, "sentence_id": 10, "text_en": "Do not delete the file.",
             "en_clean": "Do not delete the file.", "zh_initial": "删除这个文件。"}]


def reviewer_response(prompt, status="pass", **changes):
    group = json.loads(prompt)["groups"][0]
    response = {"group_id": group["group_id"], "draft_hash": group["draft_hash"],
                "status": status, "reason": "Negation must be preserved.", "corrections": []}
    if status == "corrected":
        response["corrections"] = [{"cue_id": 1, "source_quote": "Do not delete",
            "original_target": group["cues"][0]["target"], "target": "不要删除这个文件。",
            "error_category": "negation", "reason": "The target reverses the instruction."}]
    response.update(changes)
    return json.dumps({"groups": [response]}, ensure_ascii=False)


def test_review_rechecks_correction_and_preserves_source():
    from yt2bili_proto.translation.semantic import review_cues
    calls = []

    def client(prompt, **kwargs):
        calls.append(json.loads(prompt))
        return reviewer_response(prompt, "corrected" if len(calls) == 1 else "pass")

    result = review_cues(cues(), glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client)
    assert result.cues[0]["zh_initial"] == "不要删除这个文件。"
    assert result.cues[0]["text_en"] == "Do not delete the file."
    assert result.outcomes[0].status == "corrected"
    assert len(calls) == 2


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unknown", "stale", "original", "quote", "locked", "empty", "failure"])
def test_review_invalid_responses_never_pass(fault):
    from yt2bili_proto.translation.semantic import review_cues
    source = cues()
    if fault == "locked":
        source[0]["human_locked"] = True

    def client(prompt, **kwargs):
        if fault == "failure":
            raise TimeoutError("synthetic timeout")
        obj = json.loads(reviewer_response(prompt, "corrected"))
        if fault == "missing": obj["groups"] = []
        if fault == "duplicate": obj["groups"] *= 2
        if fault == "unknown": obj["groups"][0]["group_id"] = "unknown"
        if fault == "stale": obj["groups"][0]["draft_hash"] = "old"
        if fault == "original": obj["groups"][0]["corrections"][0]["original_target"] = "old target"
        if fault == "quote": obj["groups"][0]["corrections"][0]["source_quote"] = "invented evidence"
        if fault == "empty": return ""
        return json.dumps(obj)

    result = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client)
    assert result.outcomes[0].status == "request_failure"
    assert result.cues[0]["zh_initial"] == source[0]["zh_initial"]
    assert result.cues[0]["needs_review"]


def test_uncertain_source_and_skipped_review_are_honest():
    from yt2bili_proto.translation.semantic import review_cues
    result = review_cues(cues(), glossary_data={}, llm_config=LLMConfig(model="synthetic"),
                         llm_client=lambda p, **kw: reviewer_response(p, "source_uncertain"))
    assert result.outcomes[0].status == "source_uncertain"
    assert result.cues[0]["needs_review"]
    skipped = review_cues(cues(), glossary_data={}, llm_config=None)
    assert skipped.outcomes[0].status == "skipped"
    assert skipped.cues[0]["semantic_review"]["status"] == "skipped"


def test_unverified_correction_is_retained_and_loop_is_bounded():
    from yt2bili_proto.translation.semantic import review_cues
    calls = []
    def client(p, **kw):
        calls.append(p)
        return reviewer_response(p, "corrected" if len(calls) == 1 else "source_uncertain")
    result = review_cues(cues(), glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client)
    assert result.outcomes[0].status == "source_uncertain"
    assert result.cues[0]["zh_initial"] == cues()[0]["zh_initial"]
    assert len(calls) == 2


def test_semantic_cache_rebinds_context_config_and_policy(tmp_path, monkeypatch):
    from yt2bili_proto.translation import semantic
    calls = []
    def client(p, **kw):
        calls.append(p)
        return reviewer_response(p)
    def run(source=None, config=None):
        return semantic.review_cues(source or cues(), glossary_data={},
            llm_config=config or LLMConfig(model="synthetic"), llm_client=client,
            cache_path=tmp_path / "audit-cache.json")
    run(); run()
    assert len(calls) == 1
    source = cues(); source[0]["en_clean"] += " This is conditional."
    run(source); assert len(calls) == 2
    run(config=LLMConfig(model="other-synthetic")); assert len(calls) == 3
    monkeypatch.setattr(semantic, "SEMANTIC_REVIEW_POLICY", "new-policy")
    run(); assert len(calls) == 4
    record = read_json(tmp_path / "audit-cache.json")
    record["responses"]["1"][0] = json.dumps({"groups": []})
    write_json(tmp_path / "audit-cache.json", record)
    result = run()
    assert result.outcomes[0].status == "request_failure"


def test_semantic_context_preserves_raw_low_confidence_and_prior_referent():
    from yt2bili_proto.translation.semantic import review_cues
    source = cues()
    source[0].update(en_clean="Do not remove the file.", low_conf_words=["delete"], exact_identifiers=["file.txt"])
    previous = [{"id": 9, "text_en": "The file is the artifact we just created.", "en_clean": "The file is the artifact we just created."}]
    observed = []
    def client(p, **kw):
        observed.append(json.loads(p)["groups"][0])
        return reviewer_response(p)
    review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client,
        context={"prev_context_cues": previous, "story_summary": "Derived summary"})
    assert observed[0]["cues"][0]["raw_en"] == "Do not delete the file."
    assert observed[0]["cues"][0]["en_clean"] == "Do not remove the file."
    assert observed[0]["cues"][0]["low_conf_words"] == ["delete"]
    assert observed[0]["cues"][0]["exact_identifiers"] == ["file.txt"]
    assert observed[0]["prior_context"]["prev_context_cues"] == previous


def test_correction_cannot_bypass_existing_number_gate():
    from yt2bili_proto.translation.semantic import review_cues
    source = cues(); source[0].update(text_en="Do not delete these 12 files.", en_clean="Do not delete these 12 files.", zh_initial="删除这12个文件。")
    calls = []
    def client(p, **kw):
        calls.append(p)
        obj = json.loads(reviewer_response(p, "corrected" if len(calls) == 1 else "pass"))
        if len(calls) == 1:
            correction = obj["groups"][0]["corrections"][0]
            correction["source_quote"] = "Do not delete"
            correction["target"] = "不要删除这些文件。"
        return json.dumps(obj)
    result = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client)
    assert result.outcomes[0].status == "request_failure"
    assert result.cues[0]["zh_initial"] == "删除这12个文件。"


def test_sync_audits_fitting_group_before_tts(tmp_path):
    from functools import partial
    from test_dubbing_subpackage import InMemoryTTSAdapter
    from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble
    from yt2bili_proto.translation.semantic import review_cues
    source = cues(); source[0].update(start_ms=0, end_ms=1000)
    calls = []
    def client(p, **kw):
        calls.append(p)
        return reviewer_response(p, "corrected" if len(calls) == 1 else "pass")
    adapter = InMemoryTTSAdapter({"不要删除这个文件。": 950, "删除这个文件。": 950})
    synced, _ = sync_cues_and_assemble(source, chunk_dir=tmp_path, chunk_duration_ms=1000,
        glossary={}, max_rewrites=0, tts_adapter=adapter,
        tier2_config=LLMConfig(model="synthetic"),
        rewrite_hooks=SyncRewriteHooks(review_cues=partial(review_cues, llm_client=client)))
    assert adapter.calls == ["不要删除这个文件。"]
    assert synced[0]["final_zh"] == adapter.calls[0]
    assert synced[0]["semantic_review"]["status"] == "corrected"


def test_sync_rejects_semantically_unverified_duration_improvement(tmp_path):
    from functools import partial
    from test_dubbing_subpackage import InMemoryTTSAdapter
    from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble
    from yt2bili_proto.translation.semantic import review_cues
    source = [{"id": 1, "sentence_id": 10, "text_en": "Open the file.",
        "en_clean": "Open the file.", "zh_initial": "打开这个文件并继续操作。", "start_ms": 0, "end_ms": 1000}]
    def client(p, **kw):
        target = json.loads(p)["groups"][0]["cues"][0]["target"]
        return reviewer_response(p, "source_uncertain" if target == "关闭文件。" else "pass")
    adapter = InMemoryTTSAdapter({source[0]["zh_initial"]: 1500, "关闭文件。": 900})
    hooks = SyncRewriteHooks(review_cues=partial(review_cues, llm_client=client),
        rewrite_groups=lambda *a, **kw: {1: "关闭文件。"},
        rewrite_single=lambda **kw: "关闭文件。",
        check_semantic_integrity=lambda *a, **kw: (True, []),
        check_group_coherence=lambda *a, **kw: (True, []),
        check_adjacent_cue_coherence=lambda *a, **kw: (True, []),
        audit_group_terminology=lambda *a, **kw: {})
    with pytest.raises(RuntimeError, match="placement"):
        sync_cues_and_assemble(source, chunk_dir=tmp_path, chunk_duration_ms=1000,
            glossary={}, max_rewrites=1, tts_adapter=adapter, tier2_config=LLMConfig(model="synthetic"), rewrite_hooks=hooks,
            timing_rewrite_enabled=True)
    synced = read_json(tmp_path / "synced_cues.json")
    assert not (tmp_path / "dub_master.wav").exists()
    assert "关闭文件。" not in adapter.calls
    assert synced[0]["final_zh"] == source[0]["zh_initial"]
    assert any(not h["accepted"] and "semantic_review" in h["reason"] for h in synced[0]["rewrite_history"])


def make_job(root: Path, *, audio_ms=230, count=4):
    chunks = []
    for index in range(count):
        cid = f"chunk_{index:03d}"
        directory = root / "chunks" / cid
        directory.mkdir(parents=True)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
            "color=c=blue:s=64x64:r=30000/1001", "-frames:v", "7", "-c:v", "libx264",
            "-pix_fmt", "yuv420p", str(directory / "output_dub_sub.mp4")], check=True, capture_output=True)
        samples = np.zeros(round(48000 * audio_ms / 1000), dtype=np.int16)
        samples[480:528] = 20000
        with wave.open(str(directory / "mix_final.wav"), "wb") as stream:
            stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
            stream.writeframes(samples.tobytes())
        chunks.append({"chunk_id": cid, "source_start_ms": index * 230, "source_end_ms": (index + 1) * 230})
    write_json(root / "chunks.json", chunks)
    return chunks


def packet_pts(path):
    obj = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_packets", "-show_entries", "packet=pts,duration,data_hash:stream=time_base",
        "-show_streams", "-show_data_hash", "sha256", "-of", "json", str(path)],
        check=True, capture_output=True, text=True).stdout)
    base = Fraction(obj["streams"][0]["time_base"])
    return sorted((Fraction(p["pts"]) * base, p["data_hash"]) for p in obj["packets"])


def test_stitch_places_pcm_on_video_clock_and_keeps_packets(tmp_path):
    chunks = make_job(tmp_path)
    output = media.stitch_chunks(tmp_path)
    packets = packet_pts(output)
    with wave.open(str(tmp_path / "stitched_mix.wav"), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
    starts = np.flatnonzero((samples != 0) & np.r_[True, samples[:-1] == 0])
    assert len(starts) == len(chunks)
    for i, chunk in enumerate(chunks):
        video_start = packets[i * 7][0]
        audio_start = Fraction(int(starts[i]) - 480, 48000)
        assert abs(video_start - audio_start) <= Fraction(1, 48000)
        original = packet_pts(tmp_path / "chunks" / chunk["chunk_id"] / "output_dub_sub.mp4")
        assert [p[1] for p in packets[i * 7:(i + 1) * 7]] == [p[1] for p in original]
    timeline = read_json(tmp_path / "timeline_map.json")
    assert "video_start_pts" in timeline
    assert timeline["chunks"][1]["stitched_start_ms"] == round(float(packets[7][0]) * 1000)


def test_stitch_rejects_long_audio_without_trimming(tmp_path):
    make_job(tmp_path, audio_ms=800, count=1)
    with pytest.raises(ValueError):
        media.stitch_chunks(tmp_path)


def test_stitch_silent_tail_overflow_and_channel_normalization(tmp_path):
    chunks = make_job(tmp_path, audio_ms=240, count=2)
    wav = tmp_path / "chunks" / chunks[1]["chunk_id"] / "mix_final.wav"
    with wave.open(str(wav), "rb") as stream:
        mono = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(np.repeat(mono[:, None], 2, axis=1).tobytes())
    media.stitch_chunks(tmp_path)
    with wave.open(str(tmp_path / "stitched_mix.wav"), "rb") as stream:
        assert stream.getnchannels() == 2
        assert stream.getnframes() == round(Fraction(14 * 1001, 30000) * 48000)
        stereo = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16).reshape(-1, 2)
    assert np.array_equal(stereo[:, 0], stereo[:, 1])
    assert np.count_nonzero(stereo[:, 0]) == 96


def test_stitch_refuses_even_short_voiced_overflow(tmp_path):
    make_job(tmp_path, audio_ms=240, count=1)
    wav = tmp_path / "chunks" / "chunk_000" / "mix_final.wav"
    with wave.open(str(wav), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16).copy()
    samples[-10:] = 10000
    with wave.open(str(wav), "wb") as stream:
        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        stream.writeframes(samples.tobytes())
    with pytest.raises(ValueError):
        media.stitch_chunks(tmp_path)


def test_stitch_final_177ms_exact_silent_tail_is_safe(tmp_path):
    make_job(tmp_path, audio_ms=411, count=1)
    media.stitch_chunks(tmp_path)
    with wave.open(str(tmp_path / "stitched_mix.wav"), "rb") as stream:
        samples = np.frombuffer(stream.readframes(stream.getnframes()), dtype=np.int16)
    assert np.count_nonzero(samples) == 48
    assert len(samples) == round(Fraction(7 * 1001, 30000) * 48000)
    clock = read_json(tmp_path / "stitch_report.json")["media_info"]["stitch_timing"][0]
    assert clock["tail_adjustment_samples"] < -8000


def test_stitch_missing_pcm_fallback_is_explicit(tmp_path):
    make_job(tmp_path, count=1)
    (tmp_path / "chunks" / "chunk_000" / "mix_final.wav").unlink()
    assert media.stitch_chunks(tmp_path).exists()
    report = read_json(tmp_path / "stitch_report.json")
    assert report["audio_stitch_mode"] == "stream_copy"
    assert report["stitched_mix_wav"] is None


def test_legacy_completed_chunk_cannot_skip_new_semantic_policy(tmp_path):
    from yt2bili_proto.pipeline.runner import _is_chunk_completed
    from yt2bili_proto.translation.semantic import SEMANTIC_REVIEW_POLICY
    directory = tmp_path / "chunks" / "chunk_000"
    directory.mkdir(parents=True)
    (directory / "output_dub_sub.mp4").write_bytes(bytes(60000))
    write_json(directory / "sync_report.json", {"sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0}})
    assert not _is_chunk_completed(directory, bilingual=False, both_subs=False,
        expected_stage_config={"dubbing": {"semantic_review_policy": SEMANTIC_REVIEW_POLICY}})


def test_direct_timing_apis_expose_pending_review_and_explicit_audit():
    from yt2bili_proto.translation.tier2 import batch_rewrite_groups_tier2, rewrite_cue_for_timing
    cfg = LLMConfig(model="synthetic")
    group = [{"sentence_id": 1, "cues": [{"id": 1, "text_en": "Open the file.",
        "en_clean": "Open the file.", "zh_current": "打开这个文件。", "direction": "shorten", "target_syl": 4}]}]
    def rewrite_client(p, **kw):
        return json.dumps({"cues": [{"id": 1, "zh": "打开文件。"}]})
    candidate = batch_rewrite_groups_tier2(group, glossary={}, tier2_config=cfg, llm_client=rewrite_client)
    assert candidate == {1: "打开文件。"}
    assert candidate.semantic_review["status"] == "pending"
    reviewed = batch_rewrite_groups_tier2(group, glossary={}, tier2_config=cfg, llm_client=rewrite_client,
        semantic_config=cfg, semantic_client=lambda p, **kw: reviewer_response(p, "source_uncertain"))
    assert reviewed == {}
    assert reviewed.semantic_review["groups"][0]["status"] == "source_uncertain"
    text = rewrite_cue_for_timing(text_en="Open the file.", zh_initial="打开这个文件。",
        target_syllables=4, glossary={}, llm_client=lambda p, **kw: '{"zh":"打开文件。"}')
    assert text == "打开文件。"
    assert text.semantic_review["status"] == "pending"


def resume_pipeline(root, *, correct=True):
    from functools import partial
    from test_phase1b_pipeline import OfflinePipeline
    from test_dubbing_subpackage import InMemoryTTSAdapter
    from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble
    from yt2bili_proto.translation.semantic import review_cues
    pipeline = OfflinePipeline(root)
    pipeline.cue.update(text_en="Do not delete the file.", en_clean="Do not delete the file.")
    calls = []
    adapter = InMemoryTTSAdapter({"删除这个文件。": 3950, "不要删除这个文件。": 3950, "人工确认的译文。": 3950})
    def translate(cues, *, out_path, **kwargs):
        result = [dict(c, zh_initial="删除这个文件。", zh_draft="删除这个文件。") for c in cues]
        write_json(out_path, {"cues": result})
        return result
    def client(prompt, **kwargs):
        group = json.loads(prompt)["groups"][0]
        calls.append(group)
        status = "corrected" if correct and group["cues"][0]["target"] != "不要删除这个文件。" else "pass"
        return reviewer_response(prompt, status)
    def sync(cues, **kwargs):
        return sync_cues_and_assemble(cues, **kwargs, tts_adapter=adapter, max_rewrites=0,
            rewrite_hooks=SyncRewriteHooks(review_cues=partial(review_cues, llm_client=client)))
    pipeline.translate, pipeline.sync = translate, sync
    return pipeline, calls, adapter


@pytest.mark.parametrize("force_rerun", [False, True])
def test_resume_internal_passthrough_does_not_lock_semantic_correction(tmp_path, force_rerun):
    pipeline, calls, adapter = resume_pipeline(tmp_path)
    pipeline.run(tier2_config=None)
    directory = pipeline.job / "chunks" / "chunk_000"
    editable = read_json(directory / "cues_editable.json")
    assert not editable[0]["human_locked"] and not editable[0]["locked"]
    pipeline.run(tier2_config=LLMConfig(model="synthetic"), force_rerun=force_rerun)
    final = read_json(directory / "synced_cues.json")[0]
    assert calls[0]["cues"][0]["locked"] is False
    assert final["final_zh"] == "不要删除这个文件。"
    assert final["semantic_review"]["status"] == "corrected"
    assert not final["human_locked"] and not final["manual_override"]
    assert adapter.calls[-1] == final["final_zh"]


@pytest.mark.parametrize("explicit_lock", [False, True])
def test_resume_preserves_genuinely_edited_or_locked_cue(tmp_path, explicit_lock):
    pipeline, calls, adapter = resume_pipeline(tmp_path)
    pipeline.run(tier2_config=None)
    directory = pipeline.job / "chunks" / "chunk_000"
    editable = read_json(directory / "cues_editable.json")
    editable[0].update(zh="人工确认的译文。", human_locked=explicit_lock, locked=explicit_lock)
    write_json(directory / "cues_editable.json", editable)
    pipeline.run(tier2_config=LLMConfig(model="synthetic"))
    final = read_json(directory / "synced_cues.json")[0]
    assert calls[0]["cues"][0]["locked"] is True
    assert final["final_zh"] == "人工确认的译文。"
    assert final["human_locked"]
    assert final["semantic_review"]["status"] == "request_failure"
    assert adapter.calls[-1] == final["final_zh"]


def test_resume_effective_semantic_request_extras_trigger_audit(tmp_path):
    pipeline, calls, adapter = resume_pipeline(tmp_path, correct=False)
    cfg1 = LLMConfig(model="synthetic", extra_body={"seed": 1, "provider_option": "never-log-raw-extra"})
    cfg2 = LLMConfig(model="synthetic", extra_body={"seed": 2, "provider_option": "never-log-raw-extra"})
    pipeline.run(tier2_config=cfg1)
    before = len(calls)
    first_stage = read_json(pipeline.job / "job_manifest.json")["stages"]["chunk_000:S7_dub"]["input_fp"]
    pipeline.run(tier2_config=cfg2)
    assert len(calls) > before
    stage = read_json(pipeline.job / "job_manifest.json")["stages"]["chunk_000:S7_dub"]
    assert stage["input_fp"] != first_stage
    metadata = json.dumps(stage["metadata"]["config"])
    assert "never-log-raw-extra" not in metadata and '"seed"' not in metadata
    stable_calls = len(calls)
    pipeline.run(tier2_config=cfg2)
    assert len(calls) == stable_calls


def test_previous_chunk_context_preserves_complete_group_and_invalidates_resume(tmp_path):
    pipeline, calls, _ = resume_pipeline(tmp_path, correct=False)
    pipeline.chunk.update(chunk_id="chunk_001", chunk_index=1)
    previous = [{"id": 100, "sentence_id": 9, "text_en": "Earlier topic."}]
    previous.extend(
        {"id": 101 + index, "sentence_id": 10, "text_en": text,
         "en_clean": text, "final_zh": "原有译文。"}
        for index, text in enumerate([
            "The file belongs to the lesson.", "Keep that file.",
            "It is still needed.", "This is the artifact.",
        ])
    )
    previous_path = tmp_path / "chunks" / "chunk_000" / "synced_cues.json"
    write_json(previous_path, previous)
    cfg = LLMConfig(model="synthetic")
    pipeline.run(tier2_config=cfg)
    assert calls[0]["prior_context"]["prev_context_cues"] == previous[1:]
    before = len(calls)
    previous[1]["text_en"] = "The file belongs to the course."
    write_json(previous_path, previous)
    pipeline.run(tier2_config=cfg)
    assert len(calls) > before
    assert calls[-1]["prior_context"]["prev_context_cues"][0]["text_en"] == previous[1]["text_en"]
