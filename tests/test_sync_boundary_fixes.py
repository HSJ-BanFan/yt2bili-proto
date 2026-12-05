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
    (tmp_path / "fixed-proof.json").write_text(json.dumps(dict(
        quiet_value=quiet, input_frames=len(raw), final_frames=len(final),
        one_lsb_samples=int(np.count_nonzero(final == quiet)), last_nonzero=int(np.flatnonzero(final)[-1]),
        placement_status=result["placement_status"], master_exists=False), indent=2), encoding="utf-8")


def passed(prompt):
    return {"groups": [dict(group_id=g["group_id"], draft_hash=g["draft_hash"],
        status="pass", reason="Injected bound judgment only", corrections=[])
        for g in json.loads(prompt)["groups"]]}


@pytest.mark.parametrize("honor_timeout", [True, False])
def test_nested_semantic_transports_obey_group_deadline(tmp_path, monkeypatch, honor_timeout):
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
        clock[0] += min(12, kwargs["timeout"]) if honor_timeout else 12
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
    assert clock[0] == (deadline if honor_timeout else 136)
    result = read_json(tmp_path / "synced_cues.json")[0]
    assert result["timing_adaptation"]["stop_reason"] == "rewrite_budget_exhausted"
    reviews = read_json(tmp_path / "semantic_review.json")["reviews"]
    assert "rewrite_budget_exhausted" in reviews[-1]["groups"][0]["reason"]
    assert reviews[-1]["groups"][0]["status"] == "request_failure"
    assert result["final_zh"] == source["zh_initial"]
    assert counts["rewrite"] == 1 and adapter.calls == [source["zh_initial"]]
    assert not (tmp_path / "dub_master.wav").exists()
    (tmp_path / "fixed-proof.json").write_text(json.dumps(dict(deadline=deadline,
        honor_timeout=honor_timeout, finished=clock[0], transports=calls,
        stop_reason=result["timing_adaptation"]["stop_reason"], master_exists=False,
        candidate_status=reviews[-1]["groups"][0]["status"],
        candidate_reason=reviews[-1]["groups"][0]["reason"]), indent=2), encoding="utf-8")


def test_trim_round_trips_every_int16_value_and_endpoints(tmp_path):
    values = np.arange(-32768, 32768, dtype=np.int16)
    raw = np.concatenate([np.zeros(4800, np.int16), values, np.zeros(4800, np.int16)])

    class ExactTTS(TTSAdapter):
        def synthesize(self, text, cache_dir):
            path = cache_dir / "all-values.wav"
            with wave.open(str(path), "wb") as stream:
                stream.setnchannels(1)
                stream.setsampwidth(2)
                stream.setframerate(48000)
                stream.writeframes(raw.tobytes())
            return TTSResult(path, round(len(raw) / 48), 0, [])

    result, _ = sync_cues_and_assemble([cue(end_ms=2000)], chunk_dir=tmp_path,
        chunk_duration_ms=2000, glossary={}, tts_adapter=ExactTTS(), rewrite_hooks=hooks_for(Counter()))
    final = read_pcm(Path(result[0]["final_wav"]))
    np.testing.assert_array_equal(final, np.concatenate([np.zeros(720, np.int16), values, np.zeros(1200, np.int16)]))
    assert result[0]["applied_tempo"] == 1


@pytest.mark.parametrize("failure", [False, True])
def test_runtime_deadline_is_not_persistent_semantic_identity(tmp_path, failure):
    calls = []

    def client(prompt, **kwargs):
        calls.append(kwargs["timeout"])
        response = passed(prompt)
        if failure:
            response["groups"][0]["draft_hash"] = "stale"
        return json.dumps(response)

    kwargs = dict(glossary_data={}, llm_config=LLMConfig(model="synthetic"), llm_client=client,
        cache_path=tmp_path / "cache.json")
    first = review_cues([cue()], **kwargs, remaining_seconds=lambda: 20)
    repeat = review_cues([cue()], **kwargs, remaining_seconds=lambda: 0)
    assert first.cache_key == repeat.cache_key
    assert calls == [20]
    assert [o.status for o in first.outcomes] == [o.status for o in repeat.outcomes]
    assert first.accepted == (not failure)
    changed = review_cues([cue(end_ms=1100)], **kwargs, remaining_seconds=lambda: 5)
    assert changed.cache_key != first.cache_key
    assert calls == [20, 5]


def test_batch_recovery_stops_later_singletons_when_deadline_expires():
    clock, calls = [100.0], []
    source = [cue(), cue(id=2, sentence_id=2, start_ms=1000, end_ms=2000)]

    def client(prompt, **kwargs):
        calls.append(dict(start=clock[0], timeout=kwargs["timeout"], groups=len(json.loads(prompt)["groups"])))
        clock[0] += 10
        return "invalid JSON"

    result = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
        llm_client=client, remaining_seconds=lambda: max(0, 120 - clock[0]))
    assert calls == [dict(start=100, timeout=20, groups=2), dict(start=110, timeout=10, groups=1)]
    assert all(o.status == "request_failure" for o in result.outcomes)
    assert "rewrite_budget_exhausted" in result.outcomes[1].reason


def test_legacy_review_hook_without_remaining_keyword_still_works(tmp_path):
    calls = []

    def legacy(cues, *, glossary_data, llm_config, tracker, tone, context, cache_path, review_group_ids=None):
        calls.append(llm_config.timeout)
        return review_cues(cues, glossary_data=glossary_data, llm_config=llm_config,
            tracker=tracker, tone=tone, context=context, cache_path=cache_path,
            review_group_ids=review_group_ids, llm_client=lambda prompt, **kwargs: json.dumps(passed(prompt)))

    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: 1800, "检查注释。": 900})
    result, master = sync_cues_and_assemble([source], chunk_dir=tmp_path, chunk_duration_ms=1000,
        glossary={}, tts_adapter=adapter, rewrite_hooks=hooks_for(Counter(), review_cues=legacy,
            rewrite_groups=lambda *a, **k: {1: "检查注释。"}), tier2_config=LLMConfig(model="synthetic"),
        timing_rewrite_enabled=True, max_rewrites=1)
    assert master.exists() and result[0]["final_zh"] == "检查注释。"
    assert len(calls) == 2 and calls[1] <= 15
