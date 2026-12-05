"""Combined service and artifact contracts with real local PCM."""

from collections import Counter
import json

import pytest

from test_dubbing_subpackage import InMemoryTTSAdapter
from test_fixed_text_timing_37 import cue, hooks_for
from yt2bili_proto import dubber
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.translation.semantic import review_cues


@pytest.mark.parametrize("fault", ["stale", "source_uncertain"])
def test_underflow_is_timing_warning_and_failed_semantic_group_reuses_cache(tmp_path, fault):
    calls = Counter()
    sources = [cue("检查注释。"), cue("打开文件。", id=2, sentence_id=2, start_ms=1000, end_ms=2000)]

    def review(*args, **kwargs):
        def transport(prompt, **unused):
            calls["transport"] += 1
            groups = json.loads(prompt)["groups"]
            return json.dumps({"groups": [dict(group_id=g["group_id"],
                draft_hash="stale" if g["group_id"] == "2" and fault == "stale" else g["draft_hash"],
                status="source_uncertain" if g["group_id"] == "2" and fault == "source_uncertain" else "pass",
                reason="Synthetic binding acceptance only", corrections=[])
                for g in groups]})
        return review_cues(*args, **kwargs, llm_client=transport)

    adapter = InMemoryTTSAdapter({s["zh_initial"]: 300 for s in sources})
    kwargs = dict(chunk_dir=tmp_path, chunk_duration_ms=2000, glossary={}, tts_adapter=adapter,
        tier2_config=LLMConfig(model="synthetic"), rewrite_hooks=hooks_for(calls, review_cues=review))
    first, master = dubber.sync_cues_and_assemble(sources, **kwargs)
    repeated, _ = dubber.sync_cues_and_assemble(sources, **kwargs)
    assert calls == Counter(transport=1)
    assert master.is_file()
    assert first[0]["semantic_review"]["status"] == repeated[0]["semantic_review"]["status"] == "pass"
    status = "request_failure" if fault == "stale" else "source_uncertain"
    assert first[1]["semantic_review"]["status"] == repeated[1]["semantic_review"]["status"] == status
    assert first[0]["timing_underflow"] and first[0]["needs_review"]
    assert first[0]["infeasible_reason"].startswith("underflow:")
    assert "semantic_review" not in first[0]["infeasible_reason"]
    assert "semantic_review:" + status in first[1]["infeasible_reason"]
    assert all(c["placement_status"] == "placed" and c["truncated_tail_ms"] == 0 for c in first)
    assert first[0]["actual_end_sample"] <= first[1]["actual_start_sample"]
    assert adapter.calls == [s["zh_initial"] for s in sources] * 2


@pytest.mark.parametrize("field,value", [("timing_rewrite_enabled", True),
    ("rewrite_call_budget", 3), ("rewrite_budget_seconds", 20)])
def test_facade_forwards_timing_settings_and_invalidates_audio_cache(tmp_path, field, value):
    paths = []

    class RecordingTTS(InMemoryTTSAdapter):
        def synthesize(self, text, cache_dir):
            paths.append(cache_dir)
            return super().synthesize(text, cache_dir)

    source, calls = cue(), Counter()
    kwargs = dict(chunk_dir=tmp_path, chunk_duration_ms=1000, glossary={},
        tts_adapter=RecordingTTS({source["zh_initial"]: 900}), rewrite_hooks=hooks_for(calls))
    dubber.sync_cues_and_assemble([source], **kwargs)
    result, _ = dubber.sync_cues_and_assemble([source], **kwargs, **{field: value})
    assert paths[0] != paths[1]
    assert result[0]["timing_adaptation"]["state"] == "fixed_text"
    report_field = {"rewrite_call_budget": "call_budget", "rewrite_budget_seconds": "budget_seconds"}.get(field)
    if report_field:
        assert result[0]["timing_adaptation"][report_field] == value
    assert result[0]["final_zh"] == source["zh_initial"]
    assert not calls["rewrite"]
