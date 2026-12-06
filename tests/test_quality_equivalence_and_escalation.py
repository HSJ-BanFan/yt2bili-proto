"""Issue 26 acceptance through real gates and injected transport/audio adapters."""

import json
import inspect
from collections import Counter
from dataclasses import replace

import pytest

from yt2bili_proto.config import LLMConfig, StageLLMParams, stage_call_kwargs
from yt2bili_proto.config import ConfigError, load_app_config, sanitize_llm_config_for_report
from yt2bili_proto.llm.client import UrllibLLMClient
from yt2bili_proto.glossary import packs, load_glossary_pack, seed_glossary_from_packs
from yt2bili_proto.dubbing import SyncRewriteHooks, sync_cues_and_assemble
from yt2bili_proto.glossary.packs import base_keep_acronyms
from yt2bili_proto.profiles import ToneCardConfig
from yt2bili_proto.translation.coherence import check_group_coherence, TranslationCoherenceError
from yt2bili_proto.translation.tier1 import translate_cues_in_blocks
from yt2bili_proto.translation.tier1 import repair_tier1_group_terminology
from yt2bili_proto.translation.tier2 import batch_rewrite_groups_tier2
from test_dubbing_subpackage import InMemoryTTSAdapter, _pure_python_rubberband
from semantic_fixtures import passing_semantic_review


def group_check(en, zh, **kwargs):
    supported = inspect.signature(check_group_coherence).parameters
    return check_group_coherence(en, zh, **{k: v for k, v in kwargs.items() if k in supported})


@pytest.mark.parametrize("en,zh", [
    ("same UI", "同一个界面"), ("OS", "操作系统"),
    ("40% off this week", "本周六折优惠"), ("20% off", "八折优惠"),
    ("25% off", "七五折优惠"), ("50% off", "半价优惠"), ("Yeah.", "对。"),
    ("50% of users", "半数用户"), ("half of the files", "一半文件"), ("API", "调用API接口"),
])
def test_controlled_equivalence(en, zh):
    ok, issues = group_check([en], [zh], source_windows_ms=[400])
    assert ok, issues


@pytest.mark.parametrize("en,zh,issue", [
    ("We need to refactor the entire database layer today.", "对。", "short_sibling"),
    ("40 files", "文件", "group_dropped_number:40"),
    ("API", "接口", "group_dropped_acronym:API"),
    ("40 files", "六折文件", "group_dropped_number:40"),
    ("40% off and 40 files", "六折文件", "group_dropped_number:40"),
    ("40% off", "二十六折", "group_dropped_number:40"),
    ("half of the files", "文件", "group_dropped_number:half"),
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


@pytest.mark.parametrize("timeout", [0, -1, True, float("inf"), float("nan")])
def test_invalid_stage_timeouts(timeout):
    with pytest.raises(ConfigError):
        stage_call_kwargs(LLMConfig(stage_overrides={"tier1_term_repair": StageLLMParams(timeout=timeout)}), "tier1_term_repair")


def test_toml_stage_timeout_and_sanitized_report(tmp_path):
    path = tmp_path / "synthetic.toml"
    path.write_text("[llm.stages.tier1_term_repair]\ntimeout = 3.5\n", encoding="utf-8")
    cfg = LLMConfig(stage_overrides=load_app_config(path).stages)
    assert stage_call_kwargs(cfg, "tier1_term_repair")["timeout"] == 3.5
    assert sanitize_llm_config_for_report(cfg)["stages"]["tier1_term_repair"]["timeout"] == 3.5


def test_real_transport_timeout_performs_zero_retries(monkeypatch):
    attempts = []

    def timeout(request, *, timeout):
        attempts.append(timeout)
        raise TimeoutError("synthetic")

    monkeypatch.setattr("urllib.request.urlopen", timeout)
    monkeypatch.setattr("time.sleep", lambda *a: pytest.fail("Timeout must not back off"))
    with pytest.raises(RuntimeError, match="synthetic"):
        UrllibLLMClient().complete("synthetic", llm_config=LLMConfig(retries=4), stage="tier1_term_repair", retry_on_timeout=False)
    assert attempts == [18]


def test_base_fallback_matches_file_and_default_profile(tmp_path, monkeypatch):
    real = load_glossary_pack(packs._BUILTIN_GLOSSARIES_DIR / "base.toml")
    monkeypatch.setattr(packs, "_BUILTIN_GLOSSARIES_DIR", tmp_path / "missing")
    fallback = packs._parse_pack_dict({"name": "base", "keep": packs._BASE_KEEP})
    assert fallback.entries == real.entries
    data = {}
    seed_glossary_from_packs(data, packs=("base",), project_root=tmp_path, user_config_dir=tmp_path, hermetic=True)
    assert check_group_coherence(["same UI", "OS"], ["同一个界面", "操作系统"], glossary_data=data)[0]


@pytest.mark.parametrize("source,target", [("40 files", "四十一个文件"), ("4000 files", "三千个文件"), ("version 4.12", "版本四点一三")])
def test_normal_numbers_do_not_gain_discount_or_approximate_equivalence(source, target):
    assert not check_group_coherence([source], [target])[0]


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
    repaired = "请检查代码注释。"
    adapter = InMemoryTTSAdapter({draft: 1400, repaired: 360})
    requests = []

    def rewrite(groups, **kwargs):
        requests.extend(groups)
        return {1: {"zh": repaired, "original_target": draft}}

    synced, _ = sync_cues_and_assemble(result, chunk_dir=tmp_path, chunk_duration_ms=700, glossary={},
        tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        rewrite_hooks=SyncRewriteHooks(rewrite_groups=rewrite, rewrite_single=lambda **k: pytest.fail("Already fits"),
                                      review_cues=passing_semantic_review),
        tier2_config=LLMConfig(model="synthetic-tier2"), max_rewrites=1,
        timing_rewrite_enabled=True)
    assert len(requests) == 1 and adapter.calls == [draft, repaired]
    assert synced[0]["final_zh"] == repaired and not synced[0]["needs_review"]


@pytest.mark.parametrize("repair", [True, False, "stale", "extra"])
def test_three_cues_freeze_healthy_audio_and_review(tmp_path, repair):
    draft, good = "第一条过长译文需要修复处理。", "第一句精简。"
    second, third = "第二句健康。", "第三句健康。"
    adapter = InMemoryTTSAdapter({draft: 2400, good: 1100, second: 1100, third: 1100})
    requests = []

    def rewrite(groups, **kwargs):
        requests.extend(groups)
        if not repair:
            return {}
        updates = {1: {"zh": good, "original_target": "陈旧译文" if repair == "stale" else draft}}
        if repair == "extra":
            updates[2] = {"zh": "被额外改写的健康句。", "original_target": second}
        return updates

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
    def assemble():
        return sync_cues_and_assemble(
            cues, chunk_dir=tmp_path, chunk_duration_ms=4800, glossary={}, rewrite_hooks=hooks,
            tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
            tier2_config=LLMConfig(model="synthetic-tier2"), max_rewrites=1,
        )

    success = repair is True or repair == "extra"
    if success:
        synced, _ = assemble()
    else:
        with pytest.raises(RuntimeError, match="placement"):
            assemble()
        synced = json.loads((tmp_path / "synced_cues.json").read_text(encoding="utf-8"))
        assert not (tmp_path / "dub_master.wav").exists()
        assert synced[1]["overlap_cue_ids"] == [1]
    assert requests[0]["cues"][0]["original_target"] == draft
    assert [c["direction"] for c in requests[0]["cues"]][1:] == ["ok", "ok"]
    assert Counter(adapter.calls)[second] == Counter(adapter.calls)[third] == 1
    assert [c["needs_review"] for c in synced] == [not success, not success, False]
    assert [c["final_zh"] for c in synced][1:] == [second, third]
    assert "被额外改写的健康句。" not in adapter.calls
    if repair == "stale":
        assert good not in adapter.calls


@pytest.mark.parametrize("reply", ["missing", "stale", "fresh"])
def test_sparse_tier2_update_requires_original_target(reply):
    first, second = "需要修改的第一句。", "健康第二句。"
    groups = [{"sentence_id": 1, "cues": [
        dict(id=1, en_clean="First clause.", zh_current=first, original_target=first, direction="coherence", mutable=True),
        dict(id=2, en_clean="Second clause.", zh_current=second, original_target=second, direction="ok", mutable=False),
    ]}]
    item = {"id": 1, "zh": "修好的第一句。"}
    if reply != "missing":
        item["original_target"] = first if reply == "fresh" else "陈旧第一句。"
    result = batch_rewrite_groups_tier2(groups, glossary={}, tier2_config=LLMConfig(),
        llm_client=lambda *a, **k: json.dumps([item]))
    assert result == ({1: "修好的第一句。"} if reply == "fresh" else {})


@pytest.mark.parametrize("exception", ["boundary", "floor"])
def test_cross_cue_exceptions_only_open_affected_neighbors(tmp_path, exception):
    texts = ["我们可以", "可以继续工作。", "第三句健康。"] if exception == "boundary" else ["对。", "第二句健康。", "第三句健康。"]
    sources = ["We can", "continue working.", "A healthy clause."] if exception == "boundary" else ["Yeah.", "A healthy clause.", "Another healthy clause."]
    adapter = InMemoryTTSAdapter({z: 1100 for z in texts})
    if exception == "floor":
        adapter.durations_ms[texts[0]] = 1600
    requests = []

    def rewrite(groups, **kwargs):
        requests.extend(groups)
        return {}

    hooks = SyncRewriteHooks(rewrite_groups=rewrite, rewrite_single=lambda **k: "", review_cues=passing_semantic_review)
    cues = [dict(id=i+1, sentence_id=1, start_ms=i*1500, end_ms=i*1500+(400 if i == 0 and exception == "floor" else 1200),
                 text_en=sources[i], zh_initial=z) for i, z in enumerate(texts)]
    synced, _ = sync_cues_and_assemble(cues, chunk_dir=tmp_path, chunk_duration_ms=4800, glossary={},
        rewrite_hooks=hooks, tts_adapter=adapter, rubberband_fn=_pure_python_rubberband,
        tier2_config=LLMConfig(model="synthetic-tier2"), max_rewrites=1,
        timing_rewrite_enabled=True)
    assert [c["mutable"] for c in requests[0]["cues"]] == [True, True, False]
    assert Counter(adapter.calls) == Counter(texts)
    if exception == "boundary":
        assert [c["needs_review"] for c in synced] == [True, True, False]


def test_pre_tts_rescue_external_boundary_freezes_other_cue():
    payloads = []

    def transport(prompt, **kwargs):
        payloads.append(json.loads(prompt[prompt.index("[\n"):]))
        return "[]"

    group = [dict(id=i+1, sentence_id=1, start_ms=i*1500, end_ms=i*1500+1200) for i in range(2)]
    repair_tier1_group_terminology(group, block_out={1: ("This is pretty much the same.", "看起来差不多。"),
        2: ("You can continue.", "继续工作。")}, budgets={1: (3, 8), 2: (3, 8)}, glossary_data={},
        term_issues=["adjacent_duplicate:0->1:restart"], style="自然", use_duration_budget=True,
        llm_config=LLMConfig(), tracker=None, tier="tier2", llm_client=transport,
        prev_neighbor=("This is pretty", "看起来差不多。"))
    assert [c["mutable"] for c in payloads[0]] == [True, False]
