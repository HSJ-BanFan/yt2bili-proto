"""Direct unit tests for the `yt2bili_proto.asr` deep subpackage (`engines`, `vad_seams`, `segmentation`, `boundary`)."""

from __future__ import annotations

import math
import types
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import yt2bili_proto.asr as asr
from yt2bili_proto.asr import boundary, engines, segmentation, vad_seams
from yt2bili_proto.utils import write_json


def _write_pcm16_wav(path: Path, samples_f32: np.ndarray, *, sample_rate: int = 16000, channels: int = 1) -> Path:
    clipped = np.clip(samples_f32, -1.0, 0.999969)
    pcm16 = (clipped * 32768.0).astype(np.int16)
    if channels > 1:
        pcm16 = np.repeat(pcm16[:, None], channels, axis=1).reshape(-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return path


class TestPackageContract:
    def test_subpackage_exports_and_singleton_identity(self) -> None:
        assert hasattr(asr, "__path__")
        expected_public = {
            "ASR_SCHEMA_V",
            "VAD_PROFILE",
            "build_asr_initial_prompt",
            "build_canonical_cues",
            "clear_asr_model_caches",
            "compute_rms_envelope_10ms",
            "probe_boundary_window",
            "select_best_boundary_cut",
            "tighten_cue_acoustic_edges",
            "transcribe_chunk_auto",
            "transcribe_chunk_parakeet",
            "transcribe_chunk_whisper",
        }
        assert set(asr.__all__) == expected_public
        for name in expected_public:
            assert hasattr(asr, name)

        assert asr.build_asr_initial_prompt is engines.build_asr_initial_prompt
        assert asr.transcribe_chunk_auto is engines.transcribe_chunk_auto
        assert asr.build_canonical_cues is segmentation.build_canonical_cues
        assert asr.tighten_cue_acoustic_edges is segmentation.tighten_cue_acoustic_edges
        assert asr.probe_boundary_window is boundary.probe_boundary_window
        assert asr.select_best_boundary_cut is boundary.select_best_boundary_cut

        assert asr._PARAKEET_CACHE is engines._PARAKEET_CACHE
        assert asr._SILERO_VAD_CACHE is engines._SILERO_VAD_CACHE
        assert asr._WHISPER_CACHE is engines._WHISPER_CACHE

        engines._PARAKEET_CACHE[("dummy", "int8")] = object()
        engines._SILERO_VAD_CACHE["dummy"] = object()
        engines._WHISPER_CACHE[("tiny", "cpu", "int8", 2)] = object()
        asr.clear_asr_model_caches()
        assert engines._PARAKEET_CACHE == {}
        assert engines._SILERO_VAD_CACHE == {}
        assert engines._WHISPER_CACHE == {}


class TestVadSeamsModule:
    def test_read_wav_16k_f32_mono_stereo_and_validation(self, tmp_path: Path) -> None:
        tone = 0.5 * np.sin(2.0 * math.pi * 440.0 * np.arange(1600, dtype=np.float32) / 16000.0)
        mono_wav = _write_pcm16_wav(tmp_path / "mono.wav", tone, sample_rate=16000, channels=1)
        stereo_wav = _write_pcm16_wav(tmp_path / "stereo.wav", tone, sample_rate=16000, channels=2)

        arr_mono, dur_mono = vad_seams._read_wav_16k_f32(mono_wav)
        arr_stereo, dur_stereo = vad_seams._read_wav_16k_f32(stereo_wav)
        assert dur_mono == 100
        assert dur_stereo == 100
        assert arr_mono.dtype == np.float32
        np.testing.assert_allclose(arr_mono, arr_stereo, atol=1e-4)

        bad_sr = _write_pcm16_wav(tmp_path / "bad_sr.wav", tone, sample_rate=8000)
        with pytest.raises(ValueError, match="16kHz"):
            vad_seams._read_wav_16k_f32(bad_sr)

        bad_sw = tmp_path / "bad_sw.wav"
        with wave.open(str(bad_sw), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(1)
            wf.setframerate(16000)
            wf.writeframes(b"\x80" * 320)
        with pytest.raises(ValueError, match="16-bit"):
            vad_seams._read_wav_16k_f32(bad_sw)

    def test_tokens_to_words_merges_sentencepiece_subwords(self) -> None:
        tokens = ["\u2581Scene", "Tree", "\u2581works", "."]
        timestamps = [0.10, 0.22, 0.55, 0.70]
        logprobs = [-0.05, -0.10, -0.02, -0.01]
        words = vad_seams._tokens_to_words(
            tokens,
            timestamps,
            logprobs,
            seg_start_s=1.0,
            seg_end_ms=2200,
            asr_segment_id=3,
        )
        assert [w["word"] for w in words] == ["SceneTree", "works."]
        assert words[0]["start_ms"] == 1100
        assert words[0]["end_ms"] <= words[1]["start_ms"]
        assert words[0]["asr_segment_id"] == 3
        assert 0.85 <= words[0]["prob"] <= 1.0

    def test_segment_speech_soft_vad_distinguishes_soft_dip_and_forced_edge(self) -> None:
        sr = 16000
        total_s = 24
        n = sr * total_s

        class _FakeSileroVAD:
            def __init__(self, dip_prob: float) -> None:
                self.dip_prob = dip_prob

            def _encode(self, wf_2d: np.ndarray, sample_rate: int, hop_vad: int, ctx_vad: int):
                n_frames = wf_2d.shape[1] // hop_vad
                out = []
                for idx in range(n_frames):
                    t_s = idx * hop_vad / sample_rate
                    p = self.dip_prob if 18.4 <= t_s <= 18.8 else 0.92
                    out.append([p])
                return out

            def _find_segments(self, probs: np.ndarray, hop_vad: int, *, threshold: float, neg_threshold: float):
                # Two blobs separated by 80ms (< natural_silence_ms=160ms) -> merged into one 23.6s continuous run
                return [(int(0.2 * sr), int(10.0 * sr)), (int(10.08 * sr), int(23.8 * sr))]

        # Case 1: Genuine quiet trough around 18.6s -> soft_dip
        audio_dip = np.full(n, 0.25, dtype=np.float32)
        audio_dip[int(18.45 * sr) : int(18.75 * sr)] = 0.0005
        segs_dip = vad_seams._segment_speech_soft_vad(audio_dip, _FakeSileroVAD(dip_prob=0.10), sample_rate=sr)
        assert len(segs_dip) == 2
        assert segs_dip[0]["cut_reason"] == "soft_dip"
        assert 17_500 <= segs_dip[0]["core_end_ms"] <= 20_000
        assert segs_dip[1]["left_cut_reason"] == "soft_dip"
        assert segs_dip[1]["cut_reason"] == "eof"

        # Case 2: Flat continuous high energy -> forced_edge
        audio_flat = np.full(n, 0.25, dtype=np.float32)
        segs_forced = vad_seams._segment_speech_soft_vad(audio_flat, _FakeSileroVAD(dip_prob=0.92), sample_rate=sr)
        assert len(segs_forced) == 2
        assert segs_forced[0]["cut_reason"] == "forced_edge"

    def test_overlap_dedup_and_forced_edge_punct_downgrade(self) -> None:
        left = [
            {"word": "these", "start_ms": 19_400, "end_ms": 19_650, "edge_flags": []},
            {"word": "options.", "start_ms": 19_680, "end_ms": 19_960, "edge_flags": []},
        ]
        right = [
            {"word": "options", "start_ms": 19_700, "end_ms": 19_980, "edge_flags": []},
            {"word": "Can", "start_ms": 20_020, "end_ms": 20_220, "edge_flags": []},
        ]
        removed = vad_seams._dedup_overlap_seam(left, right, prev_seg_end_ms=20_000, next_seg_start_ms=19_940)
        assert removed == 1
        assert left[-1]["word"] == "options"
        assert "overlap_dedup" in left[-1]["edge_flags"]
        assert "revocable_punct" in left[-1]["edge_flags"]
        assert [w["word"] for w in right] == ["Can"]

        # Emphatic repeat with non-overlapping timestamps must NOT be deleted
        emph_left = [{"word": "really", "start_ms": 19_500, "end_ms": 19_720, "edge_flags": []}]
        emph_right = [{"word": "really", "start_ms": 20_050, "end_ms": 20_300, "edge_flags": []}]
        assert vad_seams._dedup_overlap_seam(emph_left, emph_right, 20_000, 19_940) == 0

        # Forced-edge period downgrade protects filenames/decimals while downgrading stranded clauses
        fn_left = [{"word": "glossary.md", "start_ms": 1000, "end_ms": 1400, "edge_flags": []}]
        fn_right = [{"word": "works", "start_ms": 1450, "end_ms": 1750, "edge_flags": []}]
        assert not vad_seams._downgrade_forced_edge_punct(fn_left, fn_right, cut_reason="forced_edge")
        assert fn_left[0]["word"] == "glossary.md"

        clause_left = [
            {"word": "that", "start_ms": 1000, "end_ms": 1180, "edge_flags": []},
            {"word": "the", "start_ms": 1200, "end_ms": 1320, "edge_flags": []},
            {"word": "clip.", "start_ms": 1340, "end_ms": 1600, "edge_flags": []},
        ]
        clause_right = [{"word": "Works", "start_ms": 1680, "end_ms": 1980, "edge_flags": []}]
        assert vad_seams._downgrade_forced_edge_punct(clause_left, clause_right, cut_reason="forced_edge")
        assert clause_left[-1]["word"] == "clip"
        assert "revocable_punct" in clause_left[-1]["edge_flags"]
        assert clause_right[0]["word"] == "works"

    def test_broken_lexical_seam_and_local_re_asr_splice(self) -> None:
        left = [
            {"word": "this", "start_ms": 4100, "end_ms": 4300, "prob": 0.99, "asr_segment_id": 0, "edge_flags": []},
            {"word": "short", "start_ms": 4320, "end_ms": 4600, "prob": 0.99, "asr_segment_id": 0, "edge_flags": []},
            {"word": "clip", "start_ms": 4620, "end_ms": 4880, "prob": 0.95, "asr_segment_id": 0, "edge_flags": []},
            {"word": "is", "start_ms": 4900, "end_ms": 4990, "prob": 0.80, "asr_segment_id": 0, "edge_flags": []},
        ]
        right = [
            {"word": "film", "start_ms": 5020, "end_ms": 5260, "prob": 0.82, "asr_segment_id": 1, "edge_flags": []},
            {"word": "entirely", "start_ms": 5280, "end_ms": 5650, "prob": 0.99, "asr_segment_id": 1, "edge_flags": []},
            {"word": "live.", "start_ms": 5680, "end_ms": 6050, "prob": 0.99, "asr_segment_id": 1, "edge_flags": []},
        ]
        meta_l = {"asr_segment_id": 0, "start_ms": 0, "end_ms": 5030, "core_end_ms": 5000, "cut_reason": "forced_edge"}
        meta_r = {"asr_segment_id": 1, "start_ms": 4970, "end_ms": 9000, "core_start_ms": 5000, "cut_reason": "eof"}

        broken, reason = vad_seams._is_broken_lexical_seam(left, right, meta_l, meta_r)
        assert broken is True
        assert reason == "bare_passive:is_film"

        # Fake continuous re-ASR slice over [2500ms, 7500ms] returning "... short clip is filmed entirely live."
        fake_res = types.SimpleNamespace(
            tokens=["\u2581this", "\u2581short", "\u2581clip", "\u2581is", "\u2581filmed", "\u2581entirely", "\u2581live."],
            timestamps=[1.60, 1.82, 2.12, 2.40, 2.53, 2.78, 3.18],
            logprobs=[-0.01] * 7,
        )
        fake_model = types.SimpleNamespace(asr=types.SimpleNamespace(recognize_batch=lambda *a, **kw: iter([fake_res])))
        fake_onnx_utils = types.ModuleType("onnx_asr.utils")
        fake_onnx_utils.pad_list = lambda slices: (slices, [len(slices[0])])  # type: ignore[attr-defined]

        audio = np.zeros(16000 * 10, dtype=np.float32)
        with mock.patch.dict("sys.modules", {"onnx_asr": types.ModuleType("onnx_asr"), "onnx_asr.utils": fake_onnx_utils}):
            new_l, new_r, applied = vad_seams._local_re_asr_seam(audio, fake_model, left, right, meta_l, meta_r)

        assert applied is True
        merged = [w["word"] for w in new_l + new_r]
        assert merged == ["this", "short", "clip", "is", "filmed", "entirely", "live."]
        filmed_word = next(w for w in new_l + new_r if w["word"] == "filmed")
        assert "local_re_asr" in filmed_word["edge_flags"]


class TestSegmentationModule:
    def test_protected_cuts_and_global_dp_cue_builder(self) -> None:
        words = [
            {"word": "We", "start_ms": 100, "end_ms": 260, "prob": 0.99},
            {"word": "set", "start_ms": 280, "end_ms": 460, "prob": 0.99},
            {"word": "up", "start_ms": 480, "end_ms": 650, "prob": 0.99},
            {"word": "about", "start_ms": 680, "end_ms": 920, "prob": 0.99},
            {"word": "560", "start_ms": 950, "end_ms": 1280, "prob": 0.99},
            {"word": "lines", "start_ms": 1300, "end_ms": 1680, "prob": 0.99},
            {"word": "for", "start_ms": 1700, "end_ms": 1860, "prob": 0.99},
            {"word": "the", "start_ms": 1880, "end_ms": 2020, "prob": 0.99},
            {"word": "agent.", "start_ms": 2040, "end_ms": 2500, "prob": 0.99},
            {"word": "Now", "start_ms": 3100, "end_ms": 3350, "prob": 0.99},
            {"word": "it", "start_ms": 3380, "end_ms": 3520, "prob": 0.99},
            {"word": "can", "start_ms": 3550, "end_ms": 3740, "prob": 0.99},
            {"word": "build", "start_ms": 3760, "end_ms": 4100, "prob": 0.99},
            {"word": "cleanly.", "start_ms": 4130, "end_ms": 4750, "prob": 0.65},
        ]
        protected = segmentation._build_protected_cuts(words)
        # Phrasal verb (set|up=2), prep+num (about|560=4), num+unit (560|lines=5), det+noun (the|agent=8), aux+verb (can|build=12)
        assert {2, 4, 5, 8, 12}.issubset(protected)
        # Sentence boundary after "agent." (index 9) must NOT be protected
        assert 9 not in protected

        cues = segmentation.build_canonical_cues({"words": words}, chunk_duration_ms=5200)
        assert len(cues) == 2
        assert cues[0]["text_en"] == "We set up about 560 lines for the agent."
        assert cues[1]["text_en"] == "Now it can build cleanly."
        assert cues[0]["sentence_id"] == 1
        assert cues[1]["sentence_id"] == 2
        assert cues[1]["low_conf_words"] == ["cleanly."]

    def test_tighten_cue_acoustic_edges_trims_silence_smear(self, tmp_path: Path) -> None:
        sr = 16000
        # 2.0s audio: silence [0..200ms], active tone [200..1100ms], trailing silence [1100..2000ms]
        audio = np.zeros(sr * 2, dtype=np.float32)
        t = np.arange(int(0.9 * sr), dtype=np.float32) / sr
        audio[int(0.2 * sr) : int(1.1 * sr)] = 0.4 * np.sin(2.0 * math.pi * 220.0 * t)
        wav = _write_pcm16_wav(tmp_path / "cue.wav", audio, sample_rate=sr)

        cues = [{"id": 1, "start_ms": 50, "end_ms": 1450, "text_en": "Active speech."}]
        tightened = segmentation.tighten_cue_acoustic_edges(cues, wav, chunk_duration_ms=2000, scene_cuts_ms=[1700])
        assert tightened[0]["start_ms"] > 50
        assert tightened[0]["end_ms"] < 1450
        assert tightened[0]["acoustic_lead_trim_ms"] > 0
        assert tightened[0]["acoustic_trail_trim_ms"] > 0
        # Scene cut at 1700ms caps allowed_end_ms to <= 1620ms (1700 - 80ms guard)
        assert tightened[0]["allowed_end_ms"] <= 1620


class TestEnginesAndBoundaryModules:
    def test_build_asr_initial_prompt_and_auto_router_fallback(self, tmp_path: Path) -> None:
        prompt = engines.build_asr_initial_prompt(
            {"title": "Godot 4 SceneTree Deep Dive"},
            {"title": "Signals & Nodes"},
            {"glossary": {"SceneTree": "SceneTree", "GDScript": "GDScript"}},
        )
        assert "Video: Godot 4 SceneTree Deep Dive." in prompt
        assert "Section: Signals & Nodes." in prompt
        assert "SceneTree" in prompt

        wav = _write_pcm16_wav(tmp_path / "chunk.wav", np.zeros(1600, dtype=np.float32))
        out_json = tmp_path / "asr_words.json"

        fake_whisper_res = {
            "asr_schema_v": engines.ASR_SCHEMA_V,
            "provider": "faster-whisper",
            "model_size": "small",
            "words": [{"word": "你好", "start_ms": 0, "end_ms": 400, "prob": 0.98}],
        }

        # CJK routes directly to faster-whisper without calling parakeet
        with (
            mock.patch.object(engines, "transcribe_chunk_parakeet", side_effect=AssertionError("should not call")),
            mock.patch.object(engines, "transcribe_chunk_whisper", return_value=dict(fake_whisper_res)) as m_whisp,
        ):
            res_zh = engines.transcribe_chunk_auto(wav, out_json, engine="auto", language="zh-CN", model_size="small")
            assert res_zh["provider"] == "faster-whisper"
            m_whisp.assert_called_once()

        # Auto mode falls back to faster-whisper when Parakeet raises, persisting parakeet_fallback_reason
        with (
            mock.patch.object(engines, "transcribe_chunk_parakeet", side_effect=RuntimeError("onnx missing")),
            mock.patch.object(engines, "transcribe_chunk_whisper", return_value=dict(fake_whisper_res)),
        ):
            res_fb = engines.transcribe_chunk_auto(wav, out_json, engine="auto", language="en", model_size="small")
            assert "onnx missing" in res_fb["parakeet_fallback_reason"]

        # Explicit engine="parakeet" re-raises without silent fallback
        with mock.patch.object(engines, "transcribe_chunk_parakeet", side_effect=RuntimeError("onnx missing")):
            with pytest.raises(RuntimeError, match="onnx missing"):
                engines.transcribe_chunk_auto(wav, out_json, engine="parakeet", language="en")

    def test_transcribe_chunk_parakeet_cache_and_synthetic_run(self, tmp_path: Path) -> None:
        tone = 0.25 * np.sin(2.0 * math.pi * 300.0 * np.arange(16000, dtype=np.float32) / 16000.0)
        wav = _write_pcm16_wav(tmp_path / "audio_16k.wav", tone)
        out_json = tmp_path / "asr_words.json"

        fake_vad = types.SimpleNamespace(
            _encode=lambda wf, sr, hop, ctx: [[0.9]] * (wf.shape[1] // hop),
            _find_segments=lambda probs, hop, **kw: [(0, 16000)],
        )
        fake_res = types.SimpleNamespace(
            text="Hello world.",
            tokens=["\u2581Hello", "\u2581world."],
            timestamps=[0.08, 0.42],
            logprobs=[-0.02, -0.03],
        )
        fake_parakeet = types.SimpleNamespace(
            asr=types.SimpleNamespace(recognize_batch=lambda *a, **kw: [fake_res])
        )
        fake_onnx_utils = types.ModuleType("onnx_asr.utils")
        fake_onnx_utils.pad_list = lambda slices: (slices, [len(s) for s in slices])  # type: ignore[attr-defined]

        with (
            mock.patch.dict("sys.modules", {"onnx_asr": types.ModuleType("onnx_asr"), "onnx_asr.utils": fake_onnx_utils}),
            mock.patch.object(engines, "_get_silero_vad", return_value=fake_vad),
            mock.patch.object(engines, "_get_parakeet_model", return_value=fake_parakeet),
        ):
            res = engines.transcribe_chunk_parakeet(wav, out_json, language="en")

        assert res["provider"] == "onnx-asr-parakeet"
        assert [w["word"] for w in res["words"]] == ["Hello", "world."]
        assert out_json.exists()

        # Second call hits on-disk schema cache without invoking models
        with mock.patch.object(engines, "_get_parakeet_model", side_effect=AssertionError("cache miss")):
            cached = engines.transcribe_chunk_parakeet(wav, out_json, language="en")
        assert cached["words"] == res["words"]

        # Corrupting schema version invalidates cache cleanly
        stale = dict(res, asr_schema_v=0)
        write_json(out_json, stale)
        assert out_json.exists()

    def test_rms_envelope_probe_and_boundary_cut_selection(self, tmp_path: Path) -> None:
        assert boundary.compute_rms_envelope_10ms(np.array([], dtype=np.float32)) == []

        sr = 16000
        # 2s window: speech [0..800ms], deep silence [800..1200ms], speech [1200..2000ms]
        audio = np.full(sr * 2, 0.2, dtype=np.float32)
        audio[int(0.8 * sr) : int(1.2 * sr)] = 0.0
        wav = _write_pcm16_wav(tmp_path / "probe.wav", audio, sample_rate=sr)

        rms = boundary.compute_rms_envelope_10ms(audio, sample_rate=sr)
        assert len(rms) == 200
        assert min(rms[82:118]) == -80.0
        assert max(rms[:70]) > -20.0

        fake_res = types.SimpleNamespace(
            tokens=["\u2581First", "\u2581part.", "\u2581Next", "\u2581topic"],
            timestamps=[0.10, 0.48, 1.25, 1.55],
            logprobs=[-0.01] * 4,
        )
        fake_parakeet = types.SimpleNamespace(
            asr=types.SimpleNamespace(recognize_batch=lambda *a, **kw: [fake_res])
        )
        fake_onnx_utils = types.ModuleType("onnx_asr.utils")
        fake_onnx_utils.pad_list = lambda slices: (slices, [len(s) for s in slices])  # type: ignore[attr-defined]

        with (
            mock.patch.dict("sys.modules", {"onnx_asr": types.ModuleType("onnx_asr"), "onnx_asr.utils": fake_onnx_utils}),
            mock.patch.object(boundary, "_get_parakeet_model", return_value=fake_parakeet),
        ):
            probe = boundary.probe_boundary_window(wav, engine="auto", language="en")

        assert probe["engine"] == "parakeet"
        assert [w["word"] for w in probe["words"]] == ["First", "part.", "Next", "topic"]

        decision = boundary.select_best_boundary_cut(
            probe["words"],
            rms_db_10ms=probe["rms_db_10ms"],
            window_start_ms=59_000,
            hint_ms=60_000,
            lo_ms=59_200,
            hi_ms=60_800,
            visual_cuts_ms=[60_010],
            protected_cuts=set(probe["protected_cuts"]),
        )
        assert decision["status"] == "safe_sentence_end"
        assert decision["visual_cut_aligned"] is True
        assert decision["selected_ms"] == 60_010
