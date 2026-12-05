"""Final audio acceptance uses real PCM and FFmpeg, without live TTS or LLMs."""

import json
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from semantic_fixtures import passing_semantic_review

from yt2bili_proto.dubbing import SyncRewriteHooks, TTSAdapter, TTSResult, sync_cues_and_assemble
from yt2bili_proto.dubbing.audio_ops import SAMPLE_RATE, _read_mono_f32, _write_mono_s16


class PulseTTS(TTSAdapter):
    provider_name = "offline-pulse"

    def __init__(self, durations):
        self.durations = durations

    def synthesize(self, text, cache_dir):
        duration = self.durations[text]
        samples = np.zeros(duration * 48, dtype=np.float32)
        # Audible pulses near both ends expose discarded speech.
        for start in (10, duration - 30):
            t = np.arange(20 * 48) / SAMPLE_RATE
            samples[start * 48:(start + 20) * 48] = .3 * np.sin(2 * np.pi * 440 * t)
        path = cache_dir / f"{text}.wav"
        _write_mono_s16(path, samples)
        return TTSResult(path, duration, 0, [{"text": text, "start_ms": 10,
            "end_ms": duration - 10, "duration_ms": duration - 20}])


def hooks():
    def forbidden(*args, **kwargs):
        raise AssertionError("No live rewrite may run in final-placement acceptance")

    return SyncRewriteHooks(rewrite_groups=forbidden, rewrite_single=forbidden,
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {"ok": True},
        review_cues=passing_semantic_review)


def cue(cid, start, end, **extra):
    return {"id": cid, "sentence_id": cid, "start_ms": start, "end_ms": end,
        "text_en": f"Source {cid}.", "zh_initial": f"speech{cid}", **extra}


def run(cues, durations, tmp_path, chunk_ms, **kwargs):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg required for actual audio acceptance")
    return sync_cues_and_assemble(cues, chunk_dir=tmp_path, chunk_duration_ms=chunk_ms,
        glossary={}, rewrite_hooks=hooks(), tts_adapter=PulseTTS(durations),
        max_rewrites=0, max_slide_ms=0, **kwargs)


def test_real_rubberband_drift_is_repaired_without_losing_end_pulses(tmp_path):
    # Declared duration can be optimistic. Placement must inspect the actual PCM.
    class DriftTTS(PulseTTS):
        def synthesize(self, text, cache_dir):
            result = super().synthesize(text, cache_dir)
            return TTSResult(result.wav_path, 1000 if text == "speech1" else 1200,
                0, result.word_boundaries)

    synced, master = sync_cues_and_assemble(
        [cue(1, 0, 1000, sentence_id=1, boundary_movable_after=True),
         cue(2, 1000, 2200, sentence_id=1)], chunk_dir=tmp_path,
        chunk_duration_ms=2200, glossary={}, rewrite_hooks=hooks(),
        tts_adapter=DriftTTS({"speech1": 1080, "speech2": 1100}), max_rewrites=0,
    )
    assert synced[0]["final_tts_ms"] == 1080
    assert synced[1]["final_tts_ms"] == 1100
    assert synced[0]["actual_end_ms"] <= synced[1]["actual_start_ms"]
    with wave.open(str(master), "rb") as wf:
        samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, 2)[:, 0]
    for c in synced:
        offset = c["actual_start_sample"]
        expected = _read_mono_f32(Path(c["final_wav"]))
        assert np.max(np.abs(samples[offset + len(expected) - 30 * 48:offset + len(expected) - 10 * 48])) > 1000


@pytest.mark.parametrize("overlap", [971, 1220, 1186])
def test_large_actual_collision_fails_with_both_affected_ids(tmp_path, overlap):
    with pytest.raises(RuntimeError, match="placement"):
        run([cue(4, 0, 1000), cue(5, 1000, 2000)],
            {"speech4": 1000 + overlap, "speech5": 1000}, tmp_path, 2400, max_tempo=1.0)
    persisted = json.loads((tmp_path / "synced_cues.json").read_text())
    assert all(c["needs_review"] for c in persisted)
    assert all(c["overlap_cue_ids"] for c in persisted)
    assert "overlap:" in persisted[1]["infeasible_reason"]
    assert not (tmp_path / "dub_master.wav").exists()
    assert len(_read_mono_f32(Path(persisted[0]["final_wav"]))) == (1000 + overlap) * 48


def test_voiced_tail_is_preserved_and_no_stale_master_survives(tmp_path):
    (tmp_path / "dub_master.wav").write_bytes(b"stale master")
    with pytest.raises(RuntimeError, match="placement"):
        run([cue(31, 0, 1000, human_locked=True)], {"speech31": 1694},
            tmp_path, 1000, max_tempo=1.0)
    persisted = json.loads((tmp_path / "synced_cues.json").read_text())[0]
    assert persisted["human_locked"] and persisted["needs_review"]
    assert persisted["truncated_tail_ms"] == 0
    assert persisted["tail_overflow_ms"] == 694
    assert persisted["actual_end_ms"] == 1694
    assert len(_read_mono_f32(Path(persisted["final_wav"]))) == 1694 * 48
    assert not (tmp_path / "dub_master.wav").exists()


def test_locked_start_is_fixed_and_collision_cannot_be_hidden_by_manual_status(tmp_path):
    with pytest.raises(RuntimeError, match="placement"):
        run([cue(1, 0, 1200, human_locked=True), cue(2, 1000, 2000, human_locked=True)],
            {"speech1": 1200, "speech2": 1000}, tmp_path, 2000, max_tempo=1.0)
    persisted = json.loads((tmp_path / "synced_cues.json").read_text())
    assert [c["actual_start_ms"] for c in persisted] == [0, 1000]
    assert all(c["needs_review"] for c in persisted)


def test_real_ffmpeg_speedup_preserves_pulses_and_complete_sample_clock(tmp_path):
    synced, master = run([cue(1, 0, 1200)], {"speech1": 1300}, tmp_path, 1200)
    assert 1 < synced[0]["applied_tempo"] <= 1.18
    assert not synced[0]["needs_review"]
    with wave.open(str(master), "rb") as wf:
        assert wf.getnframes() == 1200 * 48
    assert synced[0]["actual_end_sample"] - synced[0]["actual_start_sample"] == len(
        _read_mono_f32(Path(synced[0]["final_wav"])))
