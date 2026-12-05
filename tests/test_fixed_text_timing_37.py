"""Fixed text timing acceptance with injected services and real PCM artifacts."""

from collections import Counter

import pytest

from semantic_fixtures import passing_semantic_review
from test_dubbing_subpackage import InMemoryTTSAdapter, _pure_python_rubberband
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble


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


@pytest.mark.parametrize("duration", [1140, 300, 1800])
def test_ordinary_timing_keeps_text_and_synthesizes_once(tmp_path, duration):
    calls = Counter()
    source = cue()
    adapter = InMemoryTTSAdapter({source["zh_initial"]: duration})
    tempos = []

    def rubberband(src, dst, tempo):
        tempos.append(tempo)
        return _pure_python_rubberband(src, dst, tempo)

    synced, _ = sync_cues_and_assemble(
        [source], chunk_dir=tmp_path, chunk_duration_ms=2500, glossary={},
        tts_adapter=adapter, rubberband_fn=rubberband,
        rewrite_hooks=hooks_for(calls), tier2_config=LLMConfig(model="synthetic"),
        max_slide_ms=0,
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
