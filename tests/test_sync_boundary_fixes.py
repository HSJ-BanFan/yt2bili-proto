"""Regression coverage for trim bit preservation and nested semantic deadlines."""

from collections import Counter
import json
from pathlib import Path
import wave

import numpy as np
import pytest

from test_dubbing_subpackage import InMemoryTTSAdapter
from test_fixed_text_timing_37 import cue, hooks_for
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.dubbing import TTSAdapter, TTSResult, sync_cues_and_assemble
from yt2bili_proto.translation.semantic import review_cues
from yt2bili_proto.utils import read_json


def read_pcm(path):
    with wave.open(str(path), "rb") as stream:
        return np.frombuffer(stream.readframes(stream.getnframes()), np.int16)


@pytest.mark.parametrize("quiet", [1, -1])
def test_real_trim_preserves_one_lsb_tail_and_rejects_unsafe_master(tmp_path, quiet):
    raw = np.concatenate([np.zeros(4800, np.int16), np.full(43200, 3276, np.int16),
        np.full(4800, quiet, np.int16), np.zeros(4800, np.int16)])

    class ExactTTS(TTSAdapter):
        def synthesize(self, text, cache_dir):
            path = cache_dir / "raw.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(48000)
                stream.writeframes(raw.tobytes())
            return TTSResult(path, 1200, 0, [])

    (tmp_path / "dub_master.wav").write_bytes(b"stale derived master")
    failed = False
    try:
        sync_cues_and_assemble([cue()], chunk_dir=tmp_path, chunk_duration_ms=1000,
            glossary={}, tts_adapter=ExactTTS(), rewrite_hooks=hooks_for(Counter()),
            max_rewrites=0, max_tempo=1, max_slide_ms=0)
    except RuntimeError as exc:
        assert "placement" in str(exc)
        failed = True
    result = read_json(tmp_path / "synced_cues.json")[0]
    final = read_pcm(Path(result["final_wav"]))
    assert np.count_nonzero(final == quiet) == 4800
    np.testing.assert_array_equal(final, raw[4080:54000])
    assert np.flatnonzero(final)[-1] == 48719
    assert failed and result["placement_status"] == "failed"
    assert result["actual_end_sample"] - result["actual_start_sample"] == 49920
    assert result["silent_tail_trimmed_samples"] == result["truncated_tail_ms"] == 0
    assert not (tmp_path / "dub_master.wav").exists()


def passed(prompt):
    return {"groups": [dict(group_id=g["group_id"], draft_hash=g["draft_hash"],
        status="pass", reason="Injected bound judgment only", corrections=[])
        for g in json.loads(prompt)["groups"]]}


def test_nested_semantic_transports_obey_group_deadline(tmp_path, monkeypatch):
    from yt2bili_proto.dubbing import sync
    clock, calls, counts = [100.0], [], Counter()
    monkeypatch.setattr(sync.time, "monotonic", lambda: clock[0])
    deadline = 130.0

    def transport(prompt, **kwargs):
        index = len(calls)
        calls.append(dict(start=clock[0], timeout=kwargs["timeout"], retries=kwargs["retries"]))
        response = passed(prompt)
        if index == 0:
            return json.dumps(response)
        clock[0] += min(12, kwargs["timeout"])
        if index in (1, 3):
            return "invalid JSON"
        if index == 2:
            group = json.loads(prompt)["groups"][0]
            response["groups"][0].update(status="corrected", corrections=[dict(cue_id=1,
                original_target=group["cues"][0]["target"], target="请检查注释。",
                source_quote=group["raw_en"], error_category="meaning", reason="Bound correction")])
        return json.dumps(response)

    def review(*args, **kwargs):
        return review_cues(*args, **kwargs, llm_client=transport)

    def rewrite(*args, **kwargs):
        counts["rewrite"] += 1
        return {1: "检查注释。"} if args else "检查注释。"

    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800})
    with pytest.raises(RuntimeError, match="placement"):
        sync_cues_and_assemble([source], chunk_dir=tmp_path, chunk_duration_ms=1000,
            glossary={}, tts_adapter=adapter, rewrite_hooks=hooks_for(counts,
                review_cues=review, rewrite_groups=rewrite, rewrite_single=rewrite),
            tier2_config=LLMConfig(model="synthetic"), timing_rewrite_enabled=True,
            rewrite_call_budget=2, rewrite_budget_seconds=30, max_rewrites=1)
    candidate_calls = calls[1:]
    assert [c["start"] for c in candidate_calls] == [100, 112, 124]
    assert [c["timeout"] for c in candidate_calls] == [30, 18, 6]
    assert all(c["start"] < deadline and c["timeout"] <= deadline - c["start"] for c in candidate_calls)
    assert all(c["retries"] == 1 for c in candidate_calls)
    assert clock[0] == deadline
    result = read_json(tmp_path / "synced_cues.json")[0]
    assert result["timing_adaptation"]["stop_reason"] == "rewrite_budget_exhausted"
    reviews = read_json(tmp_path / "semantic_review.json")["reviews"]
    assert "rewrite_budget_exhausted" in reviews[-1]["groups"][0]["reason"]
    assert reviews[-1]["groups"][0]["status"] == "request_failure"
    assert result["final_zh"] == source["zh_initial"]
    assert counts["rewrite"] == 1 and adapter.calls == [source["zh_initial"]]
    assert not (tmp_path / "dub_master.wav").exists()
