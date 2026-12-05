"""Issue 25 acceptance using synthetic cues and injected model transport only."""

import json
from pathlib import Path

import pytest

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.config import StageLLMParams, load_app_config, resolve_app_llm_configs
from yt2bili_proto.glossary.audit import audit_group_terminology
from yt2bili_proto.glossary.recall import recall_global_term_candidates
from yt2bili_proto.glossary.schema import is_glossary_frozen_for_range
from yt2bili_proto.publish import build_publish_expression_table
from yt2bili_proto.translation.tier1 import build_global_pass0_glossary
from yt2bili_proto.translation.coherence import TranslationCoherenceError, validate_translation_cues
from yt2bili_proto.glossary.packs import resolve_glossary_pack, seed_glossary_from_packs
from yt2bili_proto.glossary.promote import _serialize_glossary_pack_toml
from yt2bili_proto.profiles import ToneCardConfig


CFG = LLMConfig(base_url="https://example.invalid/v1", model="offline-tier1")


def chunks(*texts):
    return [({"chunk_id": f"chunk_{i:03d}", "chunk_index": i, "source_start_ms": i * 1000,
              "source_end_ms": (i + 1) * 1000}, [{"id": i + 1, "text_en": text}])
            for i, text in enumerate(texts)]


def candidates(*terms):
    return [{"term": term, "freq": 3, "signals": [], "examples": [f"Use {term}."]} for term in terms]


class Transport:
    def __init__(self, mutate=None, action="keep"):
        self.calls = []
        self.mutate = mutate
        self.action = action

    def complete(self, prompt, **kwargs):
        requested = json.loads(prompt.split("全片候选词：\n", 1)[1])
        self.calls.append((requested, kwargs, prompt))
        decisions = [{"candidate_id": c.get("candidate_id"), "source": c["term"],
                      "action": self.action, "target": c["term"], "aliases": [],
                      "note": "", "status": "confirmed"} for c in requested]
        if self.mutate:
            decisions = self.mutate(decisions)
        return json.dumps({"decisions": decisions})


def build(tmp_path, terms=("AlphaTool", "BetaSpec"), transport=None, **kwargs):
    return build_global_pass0_glossary(
        chunks("Use AlphaTool and BetaSpec.", "More AlphaTool."), meta={"title": "Synthetic"},
        glossary_path=tmp_path / "glossary.json", llm_config=CFG,
        recall_fn=lambda *a, **k: candidates(*terms), llm_client=transport or Transport(), **kwargs)


def test_all_selected_batches_are_completed(tmp_path):
    transport = Transport()
    gd = build(tmp_path, terms=tuple(f"Tool{i}" for i in range(7)), transport=transport, batch_size=2)
    assert len(transport.calls) == 4
    assert len(gd["glossary"]) == 7
    assert gd["frozen"]


def test_hit_centered_definition_and_cross_chapter_evidence():
    source = [("intro", [{"id": i, "text_en": "AlphaTool runs."} for i in range(4)]),
              ("definition", [{"id": 10, "sentence_id": 99, "text_en": "We define"},
                              {"id": 11, "sentence_id": 99,
                               "text_en": "AlphaTool as " + "filler " * 35 + "a compiler."}]),
              ("later", [{"id": 12, "text_en": "filler " * 40 + "AlphaTool reviews changes."}])]
    candidate = next(c for c in recall_global_term_candidates(source) if c["term"] == "AlphaTool")
    assert "define AlphaTool" in candidate["examples"][0]
    assert "AlphaTool reviews" in candidate["examples"][1]


@pytest.mark.parametrize("mutate", [
    lambda ds: ds + [{**ds[0], "candidate_id": "unrequested", "source": "Intruder"}],
    lambda ds: [{**ds[0], "aliases": [ds[1]["source"]]}],
    lambda ds: ds + [{**ds[0], "target": "WrongTool"}],
    lambda ds: [{**ds[0], "source": ds[1]["source"]}, ds[1]],
    lambda ds: [{k: v for k, v in d.items() if k != "candidate_id"} for d in ds],
])
def test_invalid_decisions_never_replace_old_file(tmp_path, mutate):
    path = tmp_path / "glossary.json"
    path.write_text('{"glossary":{"Manual":"人工词"}}', encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(RuntimeError):
        build(tmp_path, transport=Transport(mutate), force=True)
    assert path.read_bytes() == before


def test_asr_change_invalidates_cache(tmp_path):
    first = build(tmp_path)
    transport = Transport()
    changed = build_global_pass0_glossary(
        chunks("Changed AlphaTool.", "More BetaSpec."), meta={"title": "Synthetic"},
        glossary_path=tmp_path / "glossary.json", llm_config=CFG,
        recall_fn=lambda *a, **k: candidates("GammaEngine"), llm_client=transport)
    assert transport.calls
    assert changed["build_identity"] != first["build_identity"]
    assert "AlphaTool" not in changed["glossary"]


@pytest.mark.parametrize("target", ["打开术语表.md", "打开 glossary", "打开 src/foo"])
def test_source_literal_identity_cannot_be_dropped(target):
    result = audit_group_terminology(["Open glossary.md and src/foo.py."], [target], {})
    assert not result["ok"]
    assert any("source_identity" in issue for issue in result["hard_issues"])


def test_protected_names_have_independent_recall_and_mask_short_aliases(tmp_path):
    source = chunks("agree " * 60 + "Open glossary.md. The skill is called Grill with Docs.",
                    "Use the skill called Grill with Docks.")
    recalled = recall_global_term_candidates(source, max_candidates=1)
    assert {"glossary.md", "Grill with Docs", "Grill with Docks"} <= {c["term"] for c in recalled}
    gd = {"glossary": {"Grill with Docs": "Grill with Docs", "grilling": "深度盘问"},
          "term_entries": {"grilling": {"source": "grilling", "target": "深度盘问", "aliases": ["grill"],
                                          "policy": "translate", "status": "confirmed"}}}
    assert audit_group_terminology(["Use Grill with Docs."], ["使用 Grill with Docs。"], gd)["ok"]
    short_only = {"glossary": {"grilling": "深度盘问"}, "term_entries": {"grilling": gd["term_entries"]["grilling"]}}
    assert audit_group_terminology(["The skill is called Grill with Docs."], ["该技能叫 Grill with Docs。"], short_only)["ok"]


def test_pack_activation_and_product_names_vs_plain_code(tmp_path):
    transport = Transport(action="ignore")
    gd = build_global_pass0_glossary(
        chunks("Claude Code and clawed code run in VS Code. Write some code.", "Review comments and code comments."),
        meta={"title": "Demo"}, glossary_path=tmp_path / "glossary.json", llm_config=CFG,
        glossary_packs=("base", "ai_coding"), hermetic=True, llm_client=transport)
    assert {"Claude Code", "VS Code", "review comments", "code comments"} <= set(gd["glossary"])
    assert "CUDA" not in gd["glossary"]
    assert "SceneTree" not in gd["glossary"]
    assert gd["glossary"]["code"] == "代码"
    assert audit_group_terminology(["Claude Code, clawed code, VS Code. Write some code."],
                                   ["Claude Code、Claude Code、VS Code。写些代码。"], gd)["ok"]
    assert audit_group_terminology(["Use clawed code."], ["使用 clawed code。"], gd)["ok"]
    assert not audit_group_terminology(["Write some code."], ["写些 code。"], gd)["ok"]


def test_alias_ownership_is_checked_before_freeze(tmp_path):
    def mutual(ds):
        return [{**d, "aliases": [ds[1 - i]["source"]]} for i, d in enumerate(ds)]
    with pytest.raises(RuntimeError, match="alias|ambiguous"):
        build(tmp_path, terms=("Ralph", "Ralph loop"), transport=Transport(mutual))
    assert not (tmp_path / "glossary.json").exists()
    gd = build(tmp_path, terms=("Ralph", "Ralph loop"))
    assert build_publish_expression_table(gd)["ambiguous_aliases"] == {}


def test_force_rebuild_preserves_manual_and_pack_locked(tmp_path):
    gd = {"glossary": {"Manual": "人工", "Locked": "Locked", "Override": "人工确认", "OldAuto": "旧词"},
          "term_entries": {"Manual": {"target": "人工", "origin": "manual"},
                           "Locked": {"target": "Locked", "pack_locked": True},
                           "Override": {"target": "人工确认", "origin": "llm", "manual_override": True},
                           "OldAuto": {"target": "旧词", "origin": "llm", "first_chunk": "pass0"}}}
    (tmp_path / "glossary.json").write_text(json.dumps(gd), encoding="utf-8")
    rebuilt = build(tmp_path, force=True)
    assert rebuilt["glossary"]["Manual"] == "人工"
    assert rebuilt["glossary"]["Locked"] == "Locked"
    assert rebuilt["glossary"]["Override"] == "人工确认"
    assert "OldAuto" not in rebuilt["glossary"]


def test_legacy_frozen_glossary_is_readable_but_not_verified():
    assert not is_glossary_frozen_for_range({"frozen": True, "scope": "global_pass0"})


@pytest.mark.parametrize("tier2_enabled,tier2_model,expected", [(True, "strong", "strong"),
                                                               (False, "strong", "weak"),
                                                               (True, "", "weak")])
def test_model_routing_and_stage_overrides(tmp_path, tier2_enabled, tier2_model, expected):
    config = tmp_path / "offline.toml"
    config.write_text('[llm.tier1]\nbase_url="https://example.invalid/v1"\nmodel="weak"\n'
                      f'[llm.tier2]\nenabled={str(tier2_enabled).lower()}\nmodel="{tier2_model}"\n'
                      '[llm.stages.glossary_pass0_global]\nmax_tokens=1200\n', encoding="utf-8")
    tier1, tier2, _ = resolve_app_llm_configs(load_app_config(config))
    transport = Transport()
    build_global_pass0_glossary(chunks("AlphaTool."), meta={}, llm_config=tier1, tier2_config=tier2,
                               llm_client=transport)
    assert transport.calls[0][1]["llm_config"].model == expected
    assert transport.calls[0][1]["tier"] == ("tier2" if expected == "strong" else "tier1")
    assert transport.calls[0][1]["max_tokens"] == 1200


def test_output_budget_batches_every_candidate_and_preserves_failure(tmp_path):
    cfg = LLMConfig(base_url="https://example.invalid/v1", model="small-budget",
                    stage_overrides={"glossary_pass0_global": StageLLMParams(max_tokens=360)})
    transport = Transport()
    gd = build_global_pass0_glossary(chunks("Synthetic."), meta={}, llm_config=cfg,
                                   recall_fn=lambda *a, **k: candidates(*(f"Term{i}" for i in range(7))),
                                   llm_client=transport)
    assert len(transport.calls) == 4
    assert len(gd["glossary"]) == 7
    old = tmp_path / "glossary.json"
    old.write_text('{"glossary":{"Manual":"人工"}}', encoding="utf-8")
    original = old.read_bytes()

    def fail_third(ds):
        if ds[0]["source"] == "Tool4":
            raise RuntimeError("truncated batch")
        return ds

    with pytest.raises(RuntimeError, match="batch 3/4"):
        build(tmp_path, terms=tuple(f"Tool{i}" for i in range(7)), transport=Transport(fail_third),
              batch_size=2, force=True)
    assert old.read_bytes() == original


def test_shared_evidence_has_references_and_complete_hits(tmp_path):
    transport = Transport()
    build_global_pass0_glossary(chunks("filler " * 35 + "AlphaTool and BetaSpec compile."),
                               meta={}, llm_config=CFG, llm_client=transport)
    payload, _, prompt = transport.calls[0]
    assert all(c["evidence_ids"] for c in payload)
    assert all("examples" not in c for c in payload)
    shared = json.loads(prompt.split("共享证据：\n", 1)[1].split("\n\n全片候选词：", 1)[0])
    assert "AlphaTool" in shared[0]["text"]
    assert "BetaSpec" in shared[0]["text"]
    named = [c for c in payload if c["term"] in ("AlphaTool", "BetaSpec")]
    assert len(named) == 2
    assert named[0]["evidence_ids"] == named[1]["evidence_ids"]
    assert len({e["evidence_id"] for e in shared}) == len(shared)


def test_multi_sense_comment_never_binds_global_single_word(tmp_path):
    source = chunks("comment comment comment in code comments.",
                    "comment comment comment in review comments.")
    candidate = next(c for c in recall_global_term_candidates(source) if c["term"].lower() == "comment")
    assert candidate["multiple_senses"]
    with pytest.raises(RuntimeError, match="multi-sense"):
        build_global_pass0_glossary(source, meta={}, llm_config=CFG,
                                   recall_fn=lambda *a, **k: [candidate], llm_client=Transport(action="translate"))


def test_input_identity_tracks_boundaries_tone_model_and_pack_changes(tmp_path):
    first = build(tmp_path)
    transport = Transport()
    cached = build(tmp_path, transport=transport)
    assert not transport.calls
    assert first["build_identity"] == cached["build_identity"]
    tone_changed = build(tmp_path, tone=ToneCardConfig(persona="brief"))
    assert tone_changed["build_identity"] != first["build_identity"]
    model_changed = build_global_pass0_glossary(chunks("Use AlphaTool and BetaSpec.", "More AlphaTool."),
                                              meta={"title": "Synthetic"}, llm_config=LLMConfig(model="another"),
                                              llm_client=Transport())
    assert model_changed["build_identity"] != first["build_identity"]
    boundary = chunks("Use AlphaTool and BetaSpec.", "More AlphaTool.")
    boundary[0][0]["source_end_ms"] += 1
    changed = build_global_pass0_glossary(boundary, meta={"title": "Synthetic"}, llm_config=CFG,
                                         llm_client=Transport())
    assert changed["build_identity"] != first["build_identity"]
    pack = tmp_path / "custom.toml"
    pack.write_text('name="custom"\n[keep_named]\nAlphaTool={aliases=["alpha tool"]}\n', encoding="utf-8")
    kwargs = dict(glossary_packs=(str(pack),), hermetic=True, llm_config=CFG,
                  llm_client=Transport(action="ignore"))
    packed1 = build_global_pass0_glossary(chunks("AlphaTool."), meta={}, **kwargs)
    pack.write_text('name="custom"\n[keep_named]\nAlphaTool={aliases=["alpha tool two"]}\n', encoding="utf-8")
    packed2 = build_global_pass0_glossary(chunks("AlphaTool."), meta={}, **kwargs)
    assert packed1["build_identity"] != packed2["build_identity"]


def test_source_identity_validation_uses_original_asr_and_accepts_adjacent_chinese():
    cues = [{"id": 1, "text_en": "Open glossary.md.", "en_clean": "Open glossary.", "zh_initial": "打开术语表.md。"}]
    with pytest.raises(TranslationCoherenceError):
        validate_translation_cues(cues, {})
    assert audit_group_terminology(["Open glossary.md."], ["打开glossary.md。"], {})["ok"]


def test_paths_symbols_and_commands_do_not_compete_with_prose():
    recalled = recall_global_term_candidates(chunks("agree " * 80 + "src/foo.py foo_bar FooBar. Run `uv run pytest`. The variable `foo-bar` is set."),
                                             max_candidates=1)
    assert {"src/foo.py", "foo_bar", "FooBar", "uv run pytest", "foo-bar"} <= {c["term"] for c in recalled}
    assert audit_group_terminology(["Open src/foo.py."], ["打开src/foo.py。"], {})["ok"]
    assert not audit_group_terminology(["Run `uv run pytest`."], ["运行测试。"], {})["ok"]


def test_keep_aliases_survive_pack_serialization_and_fallback(tmp_path, monkeypatch):
    pack = resolve_glossary_pack("ai_coding", project_root=tmp_path, user_config_dir=tmp_path)
    output = tmp_path / "serialized.toml"
    output.write_text(_serialize_glossary_pack_toml(pack), encoding="utf-8")
    reloaded = resolve_glossary_pack(str(output))
    assert next(e for e in reloaded.entries if e.source == "Claude Code").aliases == ("clawed code",)
    monkeypatch.setattr("yt2bili_proto.glossary.packs._BUILTIN_GLOSSARIES_DIR", tmp_path / "absent")
    fallback = resolve_glossary_pack("ai_coding", project_root=tmp_path, user_config_dir=tmp_path)
    assert {"Claude Code", "VS Code", "code", "code comments", "review comments"} <= {e.source for e in fallback.entries}


def test_unrelated_title_does_not_activate_domain_pack(tmp_path):
    gd = seed_glossary_from_packs({}, ("base", "ai_coding"), project_root=tmp_path,
                                  user_config_dir=tmp_path, hermetic=True, source_text="Birds in a quiet forest")
    assert gd["glossary"] == {}
    built = build_global_pass0_glossary(chunks("Birds in a quiet forest."),
                                       meta={"title": "Birds", "source": "CUDA/source.mp4"},
                                       glossary_packs=("base", "ai_coding"), hermetic=True,
                                       llm_config=CFG, llm_client=Transport(action="ignore"))
    assert built["glossary"] == {}


def test_title_proper_name_seeds_do_not_compete_with_prose(tmp_path):
    transport = Transport()
    gd = build_global_pass0_glossary(chunks("Use Grill with Docs. " + "agree " * 50),
                                    meta={"title": "Grill with Docs"}, llm_config=CFG,
                                    max_candidates=1, llm_client=transport)
    assert "Grill with Docs" in gd["glossary"]
    assert transport.calls[0][0][0]["signals"][0] == "title_seed"
