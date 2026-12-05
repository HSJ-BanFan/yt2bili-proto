"""Direct unit tests for ``yt2bili_proto.dubbing`` submodules and ``SyncRewriteHooks`` injection."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from semantic_fixtures import passing_semantic_review

from yt2bili_proto import dubber, dubbing
from yt2bili_proto.config import ConfigError, LLMConfig
from yt2bili_proto.dubbing import (
    SAMPLE_RATE,
    VOICE_PRESETS,
    EdgeTTSAdapter,
    FishAudioTTSAdapter,
    SyncRewriteHooks,
    TTSAdapter,
    TTSResult,
    apply_rubberband_tempo,
    get_tts_adapter,
    resolve_voice,
    slide_group_boundaries,
    sync_cues_and_assemble,
)
from yt2bili_proto.dubbing import adapters, audio_ops, slider, sync


def _make_speech_samples(duration_ms: int, amplitude: float = 0.25) -> np.ndarray:
    count = max(1, int(round(SAMPLE_RATE * duration_ms / 1000.0)))
    t = np.arange(count, dtype=np.float32) / float(SAMPLE_RATE)
    return (np.sin(2.0 * np.pi * 220.0 * t) * amplitude).astype(np.float32)


def _write_test_wav(path: Path, duration_ms: int, amplitude: float = 0.2) -> Path:
    audio_ops._write_mono_s16(path, _make_speech_samples(duration_ms, amplitude=amplitude))
    return path


class InMemoryTTSAdapter(TTSAdapter):
    """Deterministic test TTSAdapter using explicit duration lookup without monkeypatching."""

    provider_name = "in-memory"

    def __init__(self, durations_ms: dict[str, int], *, voice: str = "tech") -> None:
        self.durations_ms = dict(durations_ms)
        self.voice = resolve_voice(voice)
        self.calls: list[str] = []

    def synthesize(self, text: str, cache_dir: Path) -> TTSResult:
        self.calls.append(text)
        dur = self.durations_ms.get(text, max(350, len(text) * 180))
        wav_path = _write_test_wav(
            cache_dir / f"{self.voice}_{abs(hash(text))}_{dur}.wav",
            dur,
        )
        mid = dur // 2
        boundaries = [
            {"text": text[: max(1, len(text) // 2)], "start_ms": 0, "end_ms": mid, "duration_ms": mid},
            {
                "text": text[max(1, len(text) // 2) :],
                "start_ms": mid,
                "end_ms": dur,
                "duration_ms": dur - mid,
            },
        ]
        return TTSResult(
            wav_path=wav_path,
            duration_ms=dur,
            leading_trim_ms=12,
            word_boundaries=boundaries,
        )


def _pure_python_rubberband(in_wav: Path, out_wav: Path, tempo: float) -> tuple[Path, int]:
    samples = audio_ops._read_mono_f32(in_wav)
    in_ms = int(round(len(samples) * 1000.0 / SAMPLE_RATE))
    out_ms = max(1, int(round(in_ms / tempo)))
    _write_test_wav(out_wav, out_ms)
    return out_wav, out_ms


def test_dubbing_import_boundary_and_sync_no_lazy_proxies() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; "
                "import yt2bili_proto.dubbing; "
                "import yt2bili_proto.dubbing.sync; "
                "assert 'yt2bili_proto.translator' not in sys.modules"
            ),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    sync_tree = ast.parse(Path(sync.__file__).read_text(encoding="utf-8"))
    top_func_names = {n.name for n in sync_tree.body if isinstance(n, ast.FunctionDef)}
    legacy_proxies = {
        "audit_group_terminology",
        "batch_rewrite_cues_tier2",
        "batch_rewrite_groups_tier2",
        "check_adjacent_cue_coherence",
        "check_group_coherence",
        "check_semantic_integrity",
        "rewrite_cue_for_timing",
    }
    assert top_func_names.isdisjoint(legacy_proxies)
    assert "sync_cues_and_assemble" in top_func_names

    assert dubber.TTSAdapter is adapters.TTSAdapter
    assert dubber.TTSResult is adapters.TTSResult
    assert dubber.EdgeTTSAdapter is EdgeTTSAdapter
    assert dubber.FishAudioTTSAdapter is FishAudioTTSAdapter
    assert dubber.SyncRewriteHooks is SyncRewriteHooks
    assert dubber._slide_group_boundaries is slider._slide_group_boundaries
    assert dubber._trim_dead_air_numpy is audio_ops._trim_dead_air_numpy
    assert apply_rubberband_tempo is audio_ops.apply_rubberband_tempo


def test_audio_ops_wav_roundtrip_trim_and_boundary_scaling(tmp_path: Path) -> None:
    mono_path = tmp_path / "mono.wav"
    stereo_path = tmp_path / "stereo.wav"
    raw = np.array([-1.2, -0.5, 0.0, 0.5, 1.2], dtype=np.float32)
    audio_ops._write_mono_s16(mono_path, raw)
    restored = audio_ops._read_mono_f32(mono_path)
    assert len(restored) == len(raw)
    assert float(np.max(np.abs(restored))) <= 0.985
    assert np.allclose(restored[1:4], [-0.5, 0.0, 0.5], atol=1e-3)

    audio_ops._write_stereo_s16(stereo_path, _make_speech_samples(100))
    with wave.open(str(stereo_path), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == SAMPLE_RATE

    lead_silence = np.zeros(int(SAMPLE_RATE * 0.100), dtype=np.float32)  # 100ms
    speech_a = _make_speech_samples(120, amplitude=0.2)
    mid_pause = np.zeros(int(SAMPLE_RATE * 0.080), dtype=np.float32)  # 80ms internal pause
    speech_b = _make_speech_samples(100, amplitude=0.2)
    trail_silence = np.zeros(int(SAMPLE_RATE * 0.150), dtype=np.float32)  # 150ms
    composite = np.concatenate([lead_silence, speech_a, mid_pause, speech_b, trail_silence])

    trimmed, lead_trim_ms = audio_ops._trim_dead_air_numpy(
        composite, threshold=0.004, lead_pad_ms=15, trail_pad_ms=25
    )
    assert 80 <= lead_trim_ms <= 90  # ~100ms minus 15ms lead pad
    expected_ms = 15 + 120 + 80 + 100 + 25
    actual_ms = int(round(len(trimmed) * 1000.0 / SAMPLE_RATE))
    assert abs(actual_ms - expected_ms) <= 3

    empty_trimmed, empty_lead = audio_ops._trim_dead_air_numpy(np.array([], dtype=np.float32))
    assert len(empty_trimmed) == 0 and empty_lead == 0

    scaled = audio_ops._scale_word_boundaries(
        [
            {"text": "状态", "start_ms": 0, "end_ms": 400, "duration_ms": 400},
            {"text": "机", "start_ms": 400, "end_ms": 1000, "duration_ms": 600},
        ],
        tempo=1.25,
        final_duration_ms=780,
    )
    assert scaled[0] == {"text": "状态", "start_ms": 0, "end_ms": 320, "duration_ms": 320}
    assert scaled[1] == {"text": "机", "start_ms": 320, "end_ms": 780, "duration_ms": 460}


def test_adapters_voice_presets_batch_dedup_and_fish_injected_transport(tmp_path: Path) -> None:
    assert resolve_voice("") == VOICE_PRESETS["tech"]
    assert resolve_voice("  FEMALE ") == VOICE_PRESETS["female"]
    assert resolve_voice("custom-voice-id") == "custom-voice-id"

    adapter = InMemoryTTSAdapter({"你好": 500, "世界": 600})
    batch = adapter.synthesize_batch(["你好", "世界", "你好"], tmp_path)
    assert set(batch.keys()) == {"你好", "世界"}
    assert adapter.calls == ["你好", "世界"]

    assert isinstance(get_tts_adapter("edge"), EdgeTTSAdapter)
    assert isinstance(get_tts_adapter("fish-audio"), FishAudioTTSAdapter)
    with pytest.raises(NotImplementedError):
        get_tts_adapter("azure-f0")
    with pytest.raises(ValueError):
        get_tts_adapter("nonexistent-provider")
    with pytest.raises(ConfigError):
        FishAudioTTSAdapter(rate="fast")

    # Test FishAudioTTSAdapter 44.1kHz WAV decode + resampling via explicit constructor seams
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        t = np.arange(22050, dtype=np.float32) / 44100.0
        pcm = (np.sin(2.0 * np.pi * 300.0 * t) * 8000).astype("<i2")
        wf.writeframes(pcm.tobytes())
    fish = FishAudioTTSAdapter(voice="ref-1", rate="+10%", sample_rate=44100)
    decoded = fish._decode(buf.getvalue())
    assert abs(len(decoded) - 24000) <= 2


def test_slider_dp_boundary_sliding_locks_and_pure_helpers() -> None:
    assert slider._min_shorten_syllables(900) == 2
    assert slider._min_shorten_syllables(1300) == 3
    assert slider._min_shorten_syllables(1800) == 5

    gold = slider._sync_fit_rank(950, 1000, 1000)
    speedup = slider._sync_fit_rank(1140, 1000, 1000)
    overflow = slider._sync_fit_rank(1300, 1000, 1000)
    assert gold[0] == 5 and speedup[0] == 3 and overflow[0] == 0

    group = [
        {
            "start_ms": 0,
            "end_ms": 1000,
            "base_window_ms": 1000,
            "allowed_ms": 1000,
            "best_ms": 1320,
            "boundary_movable_after": True,
            "manual_override": False,
        },
        {
            "start_ms": 1050,
            "end_ms": 2550,
            "base_window_ms": 1500,
            "allowed_ms": 1500,
            "best_ms": 1100,
            "boundary_movable_after": False,
            "manual_override": False,
        },
    ]
    deltas_first = slide_group_boundaries(group, max_slide_ms=350)
    assert deltas_first[0] > 0
    assert group[0]["start_ms"] == 0
    assert group[1]["end_ms"] == 2550
    # Internal 50ms gap preserved
    assert group[1]["start_ms"] - group[0]["end_ms"] == 50
    assert group[0]["end_ms"] <= 1350

    # Re-sliding must anchor to orig_* and never drift past max_slide_ms
    snapshot_end = group[0]["end_ms"]
    slide_group_boundaries(group, max_slide_ms=350)
    assert group[0]["end_ms"] == snapshot_end

    # Locked cues freeze touching boundaries at delta == 0
    locked_group = [
        {
            "start_ms": 0,
            "end_ms": 1000,
            "base_window_ms": 1000,
            "allowed_ms": 1000,
            "best_ms": 1400,
            "boundary_movable_after": True,
            "locked": True,
        },
        {
            "start_ms": 1000,
            "end_ms": 2400,
            "base_window_ms": 1400,
            "allowed_ms": 1400,
            "best_ms": 900,
            "boundary_movable_after": False,
        },
    ]
    assert slide_group_boundaries(locked_group, max_slide_ms=350) == [0, 0]
    assert locked_group[0]["end_ms"] == 1000


def test_sync_cues_and_assemble_tier2_via_explicit_sync_rewrite_hooks(tmp_path: Path) -> None:
    adapter = InMemoryTTSAdapter(
        {
            "这是一个过长的第一子句译文，明显超出了原片说话时长": 2200,
            "精简后的第一子句。": 1150,
            "人工锁定的第二子句。": 1100,
        }
    )
    tier2_payloads: list[list[dict[str, Any]]] = []
    rb_calls: list[float] = []

    def fake_rewrite_groups(flagged_groups: list[dict[str, Any]], **kwargs: Any) -> dict[int, str]:
        tier2_payloads.append(flagged_groups)
        return {1: "精简后的第一子句。"}

    def fake_rewrite_single(**kwargs: Any) -> str:
        raise AssertionError("Single-Cue fallback should not run after Tier-2 converges")

    hooks = SyncRewriteHooks(
        rewrite_groups=fake_rewrite_groups,
        rewrite_single=fake_rewrite_single,
        review_cues=passing_semantic_review,
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {
            "ok": True,
            "hard_issues": [],
            "soft_warnings": ["soft_term:sprite"],
            "soft_warning_details": [{"source": "sprite", "expected": "精灵图"}],
        },
    )

    def tracked_rb(src: Path, dst: Path, tempo: float) -> tuple[Path, int]:
        rb_calls.append(tempo)
        return _pure_python_rubberband(src, dst, tempo)

    cues = [
        {
            "id": 1,
            "sentence_id": 10,
            "start_ms": 0,
            "end_ms": 1200,
            "base_window_ms": 1200,
            "allowed_window_ms": 1200,
            "boundary_movable_after": True,
            "text_en": "First clause with sprite,",
            "en_clean": "First clause with sprite,",
            "zh_initial": "这是一个过长的第一子句译文，明显超出了原片说话时长",
        },
        {
            "id": 2,
            "sentence_id": 10,
            "start_ms": 1250,
            "end_ms": 2500,
            "base_window_ms": 1250,
            "allowed_window_ms": 1250,
            "boundary_movable_after": False,
            "human_locked": True,
            "text_en": "and locked second clause.",
            "en_clean": "and locked second clause.",
            "zh_initial": "人工锁定的第二子句。",
        },
    ]

    synced, master_wav = sync_cues_and_assemble(
        cues,
        chunk_dir=tmp_path,
        chunk_duration_ms=2700,
        glossary={"sprite": "精灵图"},
        rewrite_hooks=hooks,
        rubberband_fn=tracked_rb,
        tts_adapter=adapter,
        tier2_config=LLMConfig(base_url="http://127.0.0.1:9/v1", api_key="", model="test-tier2"),
        max_rewrites=2,
        timing_rewrite_enabled=True,
    )

    assert len(tier2_payloads) == 1
    sent_cues = tier2_payloads[0][0]["cues"]
    assert sent_cues[0]["direction"] == "shorten" and sent_cues[0]["locked"] is False
    assert sent_cues[1]["locked"] is True

    assert synced[0]["final_zh"] == "精简后的第一子句。"
    assert synced[0]["rewrite_provider"] == "tier2:test-tier2"
    assert synced[0]["needs_review"] is False
    assert synced[0]["term_soft_warnings"] == [{"source": "sprite", "expected": "精灵图"}]
    assert synced[1]["final_zh"] == "人工锁定的第二子句。"
    assert synced[1]["manual_override"] is True
    assert rb_calls == []

    assert master_wav.is_file()
    with wave.open(str(master_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == SAMPLE_RATE
        assert abs(wf.getnframes() - int(round(2.7 * SAMPLE_RATE))) <= 2

    persisted = json.loads((tmp_path / "synced_cues.json").read_text(encoding="utf-8"))
    assert [c["final_zh"] for c in persisted] == ["精简后的第一子句。", "人工锁定的第二子句。"]
    assert all(
        synced[0]["actual_start_ms"] <= wb["start_ms"] <= wb["end_ms"] <= synced[0]["actual_end_ms"]
        for wb in synced[0]["word_boundaries"]
    )


def test_sync_fallback_semantic_rejection_then_acceptance_and_speaker_routing(tmp_path: Path) -> None:
    voice_adapters: dict[str, InMemoryTTSAdapter] = {}

    def make_adapter(voice: str) -> TTSAdapter:
        inst = InMemoryTTSAdapter(
            {
                "原始过长译文需要单句回退缩短": 2300,
                "丢数字坏稿": 1000,
                "保留3个节点的短译文。": 1180,
            },
            voice=voice,
        )
        voice_adapters[voice] = inst
        return inst

    default_adapter = InMemoryTTSAdapter({"默认声音": 900}, voice="news")
    candidates = iter(["丢数字坏稿", "保留3个节点的短译文。"])

    def fake_single_rewrite(**kwargs: Any) -> str:
        return next(candidates)

    def fake_semantic_guard(
        en_clean: str,
        zh_initial: str,
        cand_zh: str,
        **kwargs: Any,
    ) -> tuple[bool, list[str]]:
        if "3" not in cand_zh:
            return False, ["missing_number:3"]
        return True, []

    hooks = SyncRewriteHooks(
        rewrite_groups=lambda *a, **k: {},
        rewrite_single=fake_single_rewrite,
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=fake_semantic_guard,
        audit_group_terminology=lambda *a, **k: {"ok": True, "soft_warning_details": []},
    )

    cues = [
        {
            "id": 1,
            "sentence_id": 1,
            "start_ms": 0,
            "end_ms": 1250,
            "base_window_ms": 1250,
            "allowed_window_ms": 1250,
            "speaker_id": "SPEAKER_01",
            "text_en": "Keep 3 nodes.",
            "en_clean": "Keep 3 nodes.",
            "zh_initial": "原始过长译文需要单句回退缩短",
        }
    ]

    synced, _ = sync_cues_and_assemble(
        cues,
        chunk_dir=tmp_path,
        chunk_duration_ms=1600,
        glossary={},
        voice="news",
        speaker_voices={"SPEAKER_01": "female"},
        tts_adapter=default_adapter,
        tts_adapter_factory=make_adapter,
        rewrite_hooks=hooks,
        rubberband_fn=_pure_python_rubberband,
        tier2_config=None,
        max_rewrites=2,
        timing_rewrite_enabled=True,
        rewrite_call_budget=3,
    )

    cue0 = synced[0]
    assert cue0["final_zh"] == "保留3个节点的短译文。"
    assert cue0["tts_voice"] == resolve_voice("female")
    assert default_adapter.calls == []
    # Rejected candidate ("丢数字坏稿") must never be synthesized by TTS
    female_calls = voice_adapters[resolve_voice("female")].calls
    assert "丢数字坏稿" not in female_calls
    assert [h["accepted"] for h in cue0["rewrite_history"]] == [False, True]
    assert cue0["rewrite_history"][0]["reason"] == "missing_number:3"


def test_sync_unrecoverable_overflow_caps_rubberband_and_marks_needs_review(tmp_path: Path) -> None:
    adapter = InMemoryTTSAdapter({"无法缩短的超长配音句子": 2400})
    applied_tempos: list[float] = []

    def capture_rb(src: Path, dst: Path, tempo: float) -> tuple[Path, int]:
        applied_tempos.append(tempo)
        return _pure_python_rubberband(src, dst, tempo)

    hooks = SyncRewriteHooks(
        rewrite_groups=lambda *a, **k: {},
        rewrite_single=lambda **k: "无法缩短的超长配音句子",
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {"ok": True, "soft_warning_details": []},
    )

    with pytest.raises(RuntimeError, match="placement"):
        dubbing.sync_cues_and_assemble(
            [
                {
                    "id": 1,
                    "sentence_id": 1,
                    "start_ms": 0,
                    "end_ms": 1200,
                    "base_window_ms": 1200,
                    "allowed_window_ms": 1200,
                    "text_en": "Long cue.",
                    "en_clean": "Long cue.",
                    "zh_initial": "无法缩短的超长配音句子",
                }
            ],
            chunk_dir=tmp_path,
            chunk_duration_ms=2200,
            glossary={},
            rewrite_hooks=hooks,
            rubberband_fn=capture_rb,
            tts_adapter=adapter,
            max_tempo=1.18,
            max_rewrites=0,
        )

    synced = json.loads((tmp_path / "synced_cues.json").read_text(encoding="utf-8"))
    assert not (tmp_path / "dub_master.wav").exists()
    assert len(applied_tempos) == 1
    assert abs(applied_tempos[0] - 1.18) < 1e-6
    assert synced[0]["timing_overflow"] is True
    assert synced[0]["needs_review"] is True
    assert synced[0]["sync_status"] == "needs_review"
    assert "overflow:" in synced[0]["infeasible_reason"]


def test_edge_adapter_cache_hit_and_partial_sync_rewrite_hooks_resolution(tmp_path: Path) -> None:
    edge = EdgeTTSAdapter(voice="tech", rate="+0%")
    _, _, wav_path, meta_path = edge._cache_paths("缓存命中测试", tmp_path)
    # Must exceed 1000 bytes for EdgeTTSAdapter._load_cached validity check
    _write_test_wav(wav_path, 450)
    meta_path.write_text(
        json.dumps(
            {
                "provider": "edge",
                "voice": edge.voice,
                "rate": "+0%",
                "text": "缓存命中测试",
                "duration_ms": 450,
                "leading_trim_ms": 15,
                "word_boundaries": [
                    {"text": "缓存命中测试", "start_ms": 0, "end_ms": 450, "duration_ms": 450}
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    res = edge.synthesize("缓存命中测试", tmp_path)
    assert res.wav_path == wav_path
    assert res.duration_ms == 450
    assert res.leading_trim_ms == 15

    custom_fn = lambda *a, **k: {1: "ok"}
    partial = SyncRewriteHooks(rewrite_groups=custom_fn).resolved()
    assert partial.rewrite_groups is custom_fn
    assert callable(partial.rewrite_single)
    assert callable(partial.check_group_coherence)
    assert callable(partial.check_adjacent_cue_coherence)
    assert callable(partial.check_semantic_integrity)
    assert callable(partial.audit_group_terminology)


def test_sync_editable_overrides_collision_guard_and_tail_preservation(tmp_path: Path) -> None:
    adapter = InMemoryTTSAdapter(
        {
            "手动覆盖第一句": 1080,
            "紧随其后的第二句超出片尾": 900,
        }
    )
    hooks = SyncRewriteHooks(
        rewrite_groups=lambda *a, **k: {},
        rewrite_single=lambda **k: "",
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {"ok": True, "soft_warning_details": []},
    )
    cues = [
        {
            "id": 1,
            "sentence_id": 1,
            "start_ms": 0,
            "end_ms": 1000,
            "base_window_ms": 1000,
            "allowed_window_ms": 1000,
            "text_en": "First.",
            "zh_initial": "自动初稿第一句",
        },
        {
            "id": 2,
            "sentence_id": 2,
            "start_ms": 1090,
            "end_ms": 1750,
            "base_window_ms": 660,
            "allowed_window_ms": 660,
            "text_en": "Second.",
            "zh_initial": "紧随其后的第二句超出片尾",
        },
    ]
    with pytest.raises(RuntimeError, match="placement"):
        sync_cues_and_assemble(
            cues,
            chunk_dir=tmp_path,
            chunk_duration_ms=1600,
            glossary={},
            editable_overrides={"1": {"zh": "手动覆盖第一句", "en_clean": "First edited.", "human_locked": True}},  # type: ignore[dict-item]
            rewrite_hooks=hooks,
            rubberband_fn=_pure_python_rubberband,
            tts_adapter=adapter,
            max_rewrites=0,
        )
    synced = json.loads((tmp_path / "synced_cues.json").read_text(encoding="utf-8"))
    assert synced[0]["final_zh"] == "手动覆盖第一句"
    assert synced[0]["en_clean"] == "First edited."
    assert synced[0]["manual_override"] is True
    assert synced[0]["sync_status"] == "manual"
    assert synced[1]["truncated_tail_ms"] == 0
    assert synced[1]["tail_overflow_ms"] > 0
    assert synced[1]["needs_review"] is True
    assert "tail_overflow:" in synced[1]["infeasible_reason"]
    assert not (tmp_path / "dub_master.wav").exists()

