"""Issue 25 acceptance using synthetic cues and injected model transport only."""

import copy
import json
from pathlib import Path

import pytest

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.glossary.audit import audit_group_terminology
from yt2bili_proto.glossary.recall import recall_global_term_candidates
from yt2bili_proto.glossary.schema import is_glossary_frozen_for_range
from yt2bili_proto.publish import build_publish_expression_table
from yt2bili_proto.translation.tier1 import build_global_pass0_glossary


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


def test_pack_activation_and_product_names_vs_plain_code(tmp_path):
    transport = Transport(action="ignore")
    gd = build_global_pass0_glossary(
        chunks("Claude Code and clawed code run in VS Code. Write some code.", "Review comments and code comments."),
        meta={"title": "Demo"}, glossary_path=tmp_path / "glossary.json", llm_config=CFG,
        glossary_packs=("base", "ai_coding"), hermetic=True, llm_client=transport)
    assert {"Claude Code", "VS Code", "review comments", "code comments"} <= set(gd["glossary"])
    assert "CUDA" not in gd["glossary"]
    assert "SceneTree" not in gd["glossary"]
    gd["glossary"]["code"] = "代码"
    assert audit_group_terminology(["Claude Code, clawed code, VS Code. Write some code."],
                                   ["Claude Code、Claude Code、VS Code。写些代码。"], gd)["ok"]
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
    gd = {"glossary": {"Manual": "人工", "Locked": "Locked", "OldAuto": "旧词"},
          "term_entries": {"Manual": {"target": "人工", "origin": "manual"},
                           "Locked": {"target": "Locked", "pack_locked": True},
                           "OldAuto": {"target": "旧词", "origin": "llm", "first_chunk": "pass0"}}}
    (tmp_path / "glossary.json").write_text(json.dumps(gd), encoding="utf-8")
    rebuilt = build(tmp_path, force=True)
    assert rebuilt["glossary"]["Manual"] == "人工"
    assert rebuilt["glossary"]["Locked"] == "Locked"
    assert "OldAuto" not in rebuilt["glossary"]


def test_legacy_frozen_glossary_is_readable_but_not_verified():
    assert not is_glossary_frozen_for_range({"frozen": True, "scope": "global_pass0"})
