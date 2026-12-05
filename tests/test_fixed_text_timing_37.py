"""Fixed text timing acceptance with injected services and real PCM artifacts."""

from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
import wave

import numpy as np
import pytest

from semantic_fixtures import passing_semantic_review
from test_dubbing_subpackage import InMemoryTTSAdapter, _pure_python_rubberband
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.dubbing import SyncRewriteHooks, TTSAdapter, TTSResult, sync_cues_and_assemble
from yt2bili_proto.dubbing.audio_ops import _read_mono_f32, _write_mono_s16
from yt2bili_proto.profiles import SyncProfileConfig, ProfileConfigError
from yt2bili_proto.utils import read_json


def hooks_for(calls, **overrides):
    def rewrite(*args, **kwargs):
        calls["rewrite"] += 1
        return {} if args else "候选改文。"

    def review(*args, **kwargs):
        calls["review"] += 1
        return passing_semantic_review(*args, **kwargs)

    return SyncRewriteHooks(**dict(dict(
        rewrite_groups=rewrite, rewrite_single=rewrite, review_cues=review,
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {},
    ), **overrides))


def cue(text="请检查代码注释。", **overrides):
    return dict(dict(id=1, sentence_id=1, start_ms=0, end_ms=1000,
                     text_en="Review code comments.", zh_initial=text), **overrides)


def assemble_or_reject(cues, *, expected_failure=False, **kwargs):
    if not expected_failure:
        return sync_cues_and_assemble(cues, **kwargs)
    with pytest.raises(RuntimeError, match="placement"):
        sync_cues_and_assemble(cues, **kwargs)
    chunk_dir = kwargs["chunk_dir"]
    assert not (chunk_dir / "dub_master.wav").exists()
    result = read_json(chunk_dir / "synced_cues.json")
    assert any(c["placement_status"] == "failed" for c in result)
    assert all(c["truncated_tail_ms"] == 0 for c in result)
    for c in result:
        assert len(_read_mono_f32(Path(c["final_wav"]))) == c["actual_end_sample"] - c["actual_start_sample"]
    return result, chunk_dir / "dub_master.wav"


@pytest.mark.parametrize("duration", [1140, 300, 1800])
def test_ordinary_timing_keeps_text_and_synthesizes_once(tmp_path, duration):
    calls = Counter()
    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: duration})
    tempos = []

    def rubberband(src, dst, tempo):
        tempos.append(tempo)
        return _pure_python_rubberband(src, dst, tempo)

    synced, _ = assemble_or_reject(
        [source], chunk_dir=tmp_path, chunk_duration_ms=2500, glossary={},
        tts_adapter=adapter, rubberband_fn=rubberband,
        rewrite_hooks=hooks_for(calls), tier2_config=LLMConfig(model="synthetic"),
        max_slide_ms=0,
        expected_failure=duration == 1800,
    )
    assert calls == Counter(review=1), "Ordinary timing must not translate or review candidates"
    assert adapter.calls == [source["zh_initial"]]
    assert synced[0]["final_zh"] == source["zh_initial"]
    if duration == 300:
        assert tempos == [], "A short sentence keeps its natural pause"
    elif duration == 1140:
        assert synced[0]["final_tts_ms"] <= 1000
    else:
        assert synced[0]["needs_review"]
        assert synced[0]["applied_tempo"] <= 1.18


@pytest.mark.parametrize("duration", [1140, 300, 1800])
def test_real_ffmpeg_fixed_text_replay(tmp_path, duration):
    calls = Counter()
    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: duration})
    result, master = assemble_or_reject(
        [source], chunk_dir=tmp_path, chunk_duration_ms=2500, glossary={},
        tts_adapter=adapter, rewrite_hooks=hooks_for(calls), tier2_config=LLMConfig(model="synthetic"),
        expected_failure=duration == 1800,
    )
    output = result[0]
    with wave.open(output["final_wav"], "rb") as stream:
        measured_ms = round(stream.getnframes() * 1000 / stream.getframerate())
        assert len(stream.readframes(stream.getnframes())) == stream.getnframes() * 2
    assert measured_ms == output["final_tts_ms"]
    assert master.is_file() == (duration != 1800)
    assert calls == Counter(review=1)
    assert output["final_zh"] == source["zh_initial"]
    if duration == 1140:
        assert measured_ms <= 1000 and output["timing_adaptation"]["state"] == "fixed_text"
    elif duration == 300:
        assert measured_ms == 300 and output["applied_tempo"] == 1
    else:
        assert output["timing_adaptation"]["state"] == "cannot_fit" and output["needs_review"]


def test_only_digital_edge_silence_removed_internal_pause_preserved(tmp_path):
    class PaddedTTS(TTSAdapter):
        def synthesize(self, text, cache_dir):
            samples = np.full(48000, 0.02, np.float32)
            samples[14400:19200] = 0  # An internal 100ms pause stays intact.
            samples = np.concatenate([np.zeros(4800), samples, np.zeros(9600)])
            path = cache_dir / "padded.wav"
            _write_mono_s16(path, samples)
            return TTSResult(path, 1300, 0, [dict(text=text, start_ms=100, end_ms=1100, duration_ms=1000)])

    result, _ = sync_cues_and_assemble([cue(end_ms=1100)], chunk_dir=tmp_path,
        chunk_duration_ms=1500, glossary={}, tts_adapter=PaddedTTS(),
        rewrite_hooks=hooks_for(Counter()))
    assert result[0]["pre_tempo_ms"] == 1040
    assert result[0]["leading_trim_ms"] == 85
    assert result[0]["applied_tempo"] == 1
    assert len(_read_mono_f32(Path(result[0]["final_wav"]))) == 49920


@pytest.mark.parametrize("locked,movable,declared,expected", [
    (False, True, 1500, 1300), (False, False, 1500, 1000),
    (True, True, 1500, 1000), (False, True, 1000, 1000),
])
def test_only_declared_silence_and_never_scene_or_locked_boundary(tmp_path, locked, movable, declared, expected):
    texts = ["第一句。", "第二句。"]
    sources = [cue(texts[0], human_locked=locked, boundary_movable_after=movable,
                   allowed_window_ms=declared, group_end_ms=2500),
               cue(texts[1], id=2, start_ms=1300, end_ms=2500)]
    result, _ = sync_cues_and_assemble(sources, chunk_dir=tmp_path, chunk_duration_ms=2700,
        glossary={}, tts_adapter=InMemoryTTSAdapter(dict(zip(texts, [1100, 1100]))),
        rewrite_hooks=hooks_for(Counter()), rubberband_fn=_pure_python_rubberband)
    assert result[0]["allowed_window_ms"] == expected
    assert [(c["start_ms"], c["end_ms"]) for c in result] == [(0, 1000), (1300, 2500)]
    assert all(c["boundary_slid_ms"] == 0 for c in result)


def test_source_uncertain_stops_rewrites_and_remains_reviewable(tmp_path):
    calls = Counter()

    def uncertain(*args, **kwargs):
        calls["review"] += 1
        result = passing_semantic_review(*args, **kwargs)
        result.outcomes = [replace(o, status="source_uncertain", reason="Missing source evidence") for o in result.outcomes]
        for c in result.cues:
            c["semantic_review"] = asdict(result.outcomes[0])
        return result

    source = cue(source_uncertain=True)
    result, _ = assemble_or_reject([source], chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=InMemoryTTSAdapter({source["zh_initial"]: 1800}),
        rewrite_hooks=hooks_for(calls, review_cues=uncertain),
        tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True, expected_failure=True)
    assert calls == Counter(review=1)
    assert result[0]["timing_adaptation"]["stop_reason"] == "source_uncertain"
    assert result[0]["needs_review"]


def test_exceptional_rejected_candidate_reviewed_once_and_never_synthesized(tmp_path):
    calls, cache_paths = Counter(), []
    source = cue()
    candidate = "检查注释。"

    def rewrite(*args, **kwargs):
        calls["rewrite"] += 1
        assert kwargs["tier2_config"].timeout <= 15
        return {1: candidate}

    def review(*args, **kwargs):
        cache_paths.append(kwargs.get("cache_path"))
        result = passing_semantic_review(*args, **kwargs)
        calls["review"] += 1
        if kwargs.get("review_group_ids"):
            result.outcomes = [replace(o, status="request_failure", reason="Bad response") for o in result.outcomes]
        return result

    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800})
    result, _ = assemble_or_reject([source], chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        rewrite_hooks=hooks_for(calls, rewrite_groups=rewrite, review_cues=review),
        tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True,
        max_rewrites=2, rewrite_call_budget=4, expected_failure=True)
    assert calls["review"] == 2 and calls["rewrite"] <= 3
    assert all(p == tmp_path / "semantic_review_cache.json" for p in cache_paths)
    assert adapter.calls == [source["zh_initial"]]
    assert result[0]["final_zh"] == source["zh_initial"]


@pytest.mark.parametrize("budget", [0, 1, 2])
def test_both_routes_share_call_budget_and_no_unreviewed_text_committed(tmp_path, budget):
    calls = Counter()
    source = cue()

    def rewrite(*args, **kwargs):
        calls["rewrite"] += 1
        return {1: "检查注释。"} if args else "检查注释。"

    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800, "检查注释。": 900})
    result, _ = assemble_or_reject([source], chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        rewrite_hooks=hooks_for(calls, rewrite_groups=rewrite, rewrite_single=rewrite),
        tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True,
        max_rewrites=10, rewrite_call_budget=budget, expected_failure=budget < 2)
    assert calls["rewrite"] + calls["review"] - 1 <= budget
    assert (result[0]["final_zh"] == "检查注释。") == (budget == 2)
    assert adapter.calls == ([source["zh_initial"], "检查注释。"] if budget == 2 else [source["zh_initial"]])


def test_elapsed_budget_stops_candidate_review_and_new_tts(tmp_path, monkeypatch):
    from yt2bili_proto.dubbing import sync
    now, calls = [100.0], Counter()
    monkeypatch.setattr(sync.time, "monotonic", lambda: now[0])

    def rewrite(*args, **kwargs):
        calls["rewrite"] += 1
        now[0] += 31
        return {1: "检查注释。"}

    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800})
    result, _ = assemble_or_reject([source], chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        rewrite_hooks=hooks_for(calls, rewrite_groups=rewrite),
        tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True, expected_failure=True)
    assert calls == Counter(review=1, rewrite=1)
    assert adapter.calls == [source["zh_initial"]]
    assert result[0]["timing_adaptation"]["stop_reason"] == "rewrite_budget_exhausted"


@pytest.mark.parametrize("field,value", [("timing_rewrite_enabled", 1), ("rewrite_call_budget", -1),
    ("rewrite_call_budget", True), ("rewrite_budget_seconds", float("inf"))])
def test_profile_rejects_invalid_quality_budget(field, value):
    with pytest.raises(ProfileConfigError):
        SyncProfileConfig(**{field: value})


def test_zero_max_rewrites_keeps_existing_disable_semantics(tmp_path):
    calls = Counter()
    source = cue()
    result, _ = assemble_or_reject([source], chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=InMemoryTTSAdapter({source["zh_initial"]: 1800}),
        rewrite_hooks=hooks_for(calls), rubberband_fn=_pure_python_rubberband,
        tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True, max_rewrites=0,
        expected_failure=True)
    assert calls == Counter(review=1)
    assert result[0]["final_zh"] == source["zh_initial"]


def test_coherence_repair_is_independent_of_default_fixed_timing(tmp_path):
    calls = Counter()
    source, fixed = cue("请检查代码评论。"), "请检查代码注释。"
    adapter = InMemoryTTSAdapter({source["zh_initial"]: 900, fixed: 900})

    def coherent(en, zh, **kwargs):
        return (True, []) if zh[0] == fixed else (False, ["wrong_term"])

    result, _ = sync_cues_and_assemble([source], chunk_dir=tmp_path, chunk_duration_ms=1500,
        glossary={}, tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        rewrite_hooks=hooks_for(calls, rewrite_groups=lambda *a, **k: {1: fixed},
                               check_group_coherence=coherent), tier2_config=LLMConfig(model="synthetic"))
    assert result[0]["final_zh"] == fixed
    assert adapter.calls == [source["zh_initial"], fixed] and calls["review"] == 2


def test_locked_text_cannot_fit_tail_is_rejected_before_canvas(tmp_path):
    calls = Counter()
    source = cue(human_locked=True)
    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800})
    with pytest.raises(RuntimeError):
        sync_cues_and_assemble([source], chunk_dir=tmp_path, chunk_duration_ms=1000,
            glossary={}, tts_adapter=adapter, rewrite_hooks=hooks_for(calls),
            rubberband_fn=_pure_python_rubberband, tier2_config=LLMConfig(model="synthetic"),
            timing_rewrite_enabled=True)
    assert calls == Counter(review=1)
    assert adapter.calls == [source["zh_initial"]]
    assert not (tmp_path / "dub_master.wav").exists()
    persisted = read_json(tmp_path / "synced_cues.json")[0]
    assert persisted["placement_status"] == "failed"
    assert persisted["truncated_tail_ms"] == 0
    assert persisted["tail_overflow_ms"] > 0
    expected_ms = round(1800 / persisted["applied_tempo"])
    assert len(_read_mono_f32(Path(persisted["final_wav"]))) == expected_ms * 48
    assert persisted["actual_end_sample"] - persisted["actual_start_sample"] == expected_ms * 48


def test_adjacent_no_gap_does_not_borrow_spoken_window(tmp_path):
    texts = ["第一句。", "第二句。"]
    sources = [cue(texts[0], boundary_movable_after=True, allowed_window_ms=1500),
               cue(texts[1], id=2, start_ms=1000, end_ms=2000)]
    result, _ = sync_cues_and_assemble(sources, chunk_dir=tmp_path, chunk_duration_ms=2500,
        glossary={}, tts_adapter=InMemoryTTSAdapter(dict(zip(texts, [1140, 900]))),
        rewrite_hooks=hooks_for(Counter()))
    assert result[0]["allowed_window_ms"] == 1000
    assert result[0]["actual_end_ms"] <= result[1]["actual_start_ms"]
    assert not any(c["truncated_tail_ms"] for c in result)


@pytest.mark.parametrize("change", ["voice", "model", "layout", "quality"])
def test_audio_cache_identity_binds_voice_model_layout_and_quality(tmp_path, change):
    paths = []

    class RecordingTTS(InMemoryTTSAdapter):
        def synthesize(self, text, cache_dir):
            paths.append(cache_dir)
            return super().synthesize(text, cache_dir)

    source = cue()
    adapter = RecordingTTS({source["zh_initial"]: 900})
    kwargs = dict(chunk_dir=tmp_path, chunk_duration_ms=2000, glossary={}, tts_adapter=adapter,
                  rewrite_hooks=hooks_for(Counter()), tier2_config=LLMConfig(model="first"))
    sync_cues_and_assemble([source], **kwargs)
    sync_cues_and_assemble([source], **kwargs)
    assert paths[0] == paths[1]
    if change == "voice":
        kwargs["voice"] = "female"
    elif change == "model":
        kwargs["tier2_config"] = LLMConfig(model="second")
    elif change == "layout":
        source = dict(source, end_ms=1100)
    else:
        kwargs["max_tempo"] = 1.15
    sync_cues_and_assemble([source], **kwargs)
    assert paths[2] != paths[0]
