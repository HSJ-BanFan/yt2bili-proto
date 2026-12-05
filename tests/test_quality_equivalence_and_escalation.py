"""Issue 26 acceptance through real gates and injected transport/audio adapters."""

import json
import inspect
from collections import Counter
from dataclasses import replace

import pytest

from yt2bili_proto.config import LLMConfig, StageLLMParams, stage_call_kwargs
from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble
from yt2bili_proto.glossary.packs import base_keep_acronyms
from yt2bili_proto.profiles import ToneCardConfig
from yt2bili_proto.translation.coherence import check_group_coherence, TranslationCoherenceError
from yt2bili_proto.translation.tier1 import translate_cues_in_blocks
from test_dubbing_subpackage import InMemoryTTSAdapter, _pure_python_rubberband
from semantic_fixtures import passing_semantic_review


def group_check(en, zh, **kwargs):
    supported = inspect.signature(check_group_coherence).parameters
    return check_group_coherence(en, zh, **{k: v for k, v in kwargs.items() if k in supported})


@pytest.mark.parametrize("en,zh", [
    ("same UI", "同一个界面"), ("OS", "操作系统"),
    ("40% off this week", "本周六折优惠"), ("20% off", "八折优惠"),
    ("25% off", "七五折优惠"), ("50% off", "半价优惠"), ("Yeah.", "对。"),
])
def test_controlled_equivalence(en, zh):
    ok, issues = group_check([en], [zh], source_windows_ms=[400])
    assert ok, issues


@pytest.mark.parametrize("en,zh,issue", [
    ("We need to refactor the entire database layer today.", "对。", "short_sibling"),
    ("40 files", "文件", "group_dropped_number:40"),
    ("API", "接口", "group_dropped_acronym:API"),
    ("40 files", "六折文件", "group_dropped_number:40"),
    ("Yeah.", "对。", "short_sibling"),
])
def test_equivalence_negative(en, zh, issue):
    windows = [2000] if en == "Yeah." else [400]
    ok, issues = group_check([en], [zh], source_windows_ms=windows)
    assert not ok and any(i.startswith(issue) for i in issues), issues


def test_base_and_current_style_keep():
    assert not ({"UI", "UX", "URL", "OS", "DB", "FPS", "QA"} & base_keep_acronyms())
    assert not check_group_coherence(["UI"], ["界面"], tone=ToneCardConfig(acronym_keep=("UI",)))[0]
    assert check_group_coherence(["API"], ["接口"], tone=ToneCardConfig(acronym_keep=()))[0]
    assert not check_group_coherence(["UI"], ["界面"], glossary_data={"UI": "UI"})[0]


def test_stage_timeout():
    cfg = LLMConfig(timeout=60)
    assert stage_call_kwargs(cfg, "tier1_term_repair")["timeout"] == 18
    assert stage_call_kwargs(cfg, "translate_block")["timeout"] == 60
    cfg = replace(cfg, stage_overrides={"tier1_term_repair": StageLLMParams(timeout=2.5)})
    assert stage_call_kwargs(cfg, "tier1_term_repair")["timeout"] == 2.5


class RepairTransport:
    def __init__(self, draft, repaired):
        self.draft, self.repaired, self.calls = draft, repaired, []

    def complete(self, prompt, **kwargs):
        self.calls.append(kwargs)
        if kwargs["stage"] == "tier1_term_repair":
            assert kwargs["timeout"] == 18 and kwargs["retry_on_timeout"] is False
            raise TimeoutError("synthetic timeout")
        if kwargs["tier"] == "tier2":
            assert kwargs["retries"] == 1
            return json.dumps([{"id": 1, "zh": self.repaired, "original_target": self.draft}])
        return json.dumps({"new_terms": {}, "cues": [{"id": 1, "en": "Review code comments.", "zh": self.draft}]})


@pytest.mark.parametrize("rescue", [True, False, None])
def test_hard_text_timeout_escalates_once(tmp_path, rescue):
    transport = RepairTransport("请检查代码评论。", "请检查代码注释。" if rescue else "请检查代码评论。")
    kwargs = dict(
        meta={}, chunk={}, glossary_data={"glossary": {"code comments": "代码注释"}, "frozen": True},
        out_path=tmp_path / "translated.json", llm_config=LLMConfig(), llm_client=transport,
        tier2_config=LLMConfig(model="synthetic-tier2") if rescue is not None else None,
    )
    cue = {"id": 1, "text_en": "Review code comments.", "start_ms": 0, "end_ms": 1600}
    if "tier2_config" not in inspect.signature(translate_cues_in_blocks).parameters:
        kwargs.pop("tier2_config")
    if rescue:
        assert translate_cues_in_blocks([cue], **kwargs)[0]["zh_initial"] == "请检查代码注释。"
    else:
        with pytest.raises(TranslationCoherenceError):
            translate_cues_in_blocks([cue], **kwargs)
    assert sum(c["stage"] == "tier1_term_repair" for c in transport.calls) == 1
    assert sum(c["tier"] == "tier2" for c in transport.calls) == (rescue is not None)


def test_pure_estimate_reaches_dubbing_without_repair(tmp_path):
    draft = "请检查代码注释并且仔细核对每一个关键细节和全部说明。"
    transport = RepairTransport(draft, "")
    extra = {"tier2_config": LLMConfig(model="synthetic-tier2")} if "tier2_config" in inspect.signature(translate_cues_in_blocks).parameters else {}
    result = translate_cues_in_blocks(
        [{"id": 1, "text_en": "Review code comments.", "start_ms": 0, "end_ms": 400}],
        meta={}, chunk={}, glossary_data={"glossary": {}, "frozen": True},
        out_path=tmp_path / "translated.json", llm_client=transport,
        llm_config=LLMConfig(), **extra,
    )
    assert result[0]["zh_initial"] == draft
    assert all(c["tier"] != "tier2" and c["stage"] != "tier1_term_repair" for c in transport.calls)


@pytest.mark.parametrize("repair", [True, False])
def test_three_cues_freeze_healthy_audio_and_review(tmp_path, repair):
    draft, good = "第一条过长译文需要修复处理。", "第一句精简。"
    second, third = "第二句健康。", "第三句健康。"
    adapter = InMemoryTTSAdapter({draft: 2400, good: 1100, second: 1100, third: 1100})
    requests = []

    def rewrite(groups, **kwargs):
        requests.extend(groups)
        return {1: {"zh": good, "original_target": draft}} if repair else {}

    hooks = SyncRewriteHooks(
        review_cues=passing_semantic_review,
        rewrite_groups=rewrite, rewrite_single=lambda **k: "",
        check_group_coherence=lambda en, zh, **k: (zh[0] == good, [] if zh[0] == good else ["short_sibling:0:1<2"]),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []),
        audit_group_terminology=lambda *a, **k: {"ok": True},
    )
    cues = [dict(id=i+1, sentence_id=1, start_ms=i*1500, end_ms=i*1500+1200,
                 text_en=f"Clause {i+1}.", zh_initial=z) for i, z in enumerate([draft, second, third])]
    synced, _ = sync_cues_and_assemble(
        cues, chunk_dir=tmp_path, chunk_duration_ms=4800, glossary={}, rewrite_hooks=hooks,
        tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        tier2_config=LLMConfig(model="synthetic-tier2"), max_rewrites=1,
    )
    assert requests[0]["cues"][0]["original_target"] == draft
    assert [c["direction"] for c in requests[0]["cues"]][1:] == ["ok", "ok"]
    assert Counter(adapter.calls)[second] == Counter(adapter.calls)[third] == 1
    assert [c["needs_review"] for c in synced] == [not repair, False, False]
