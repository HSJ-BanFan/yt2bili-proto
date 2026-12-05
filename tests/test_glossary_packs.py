"""Acceptance tests for Composable Glossary Packs, promotion, and unified Chinese prompts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.glossary import (
    GlossaryPackError,
    apply_glossary_promotion,
    base_keep_acronyms,
    base_keep_terms,
    compose_glossary_packs,
    compute_glossary_fingerprint,
    ensure_glossary_schema,
    list_available_glossary_packs,
    load_glossary_pack,
    plan_glossary_promotion,
    resolve_glossary_pack,
    seed_glossary_from_packs,
)
from yt2bili_proto.llm import LLMCallTracker, LLMTransport
from yt2bili_proto.profiles import ToneCardConfig, load_style_profile
from yt2bili_proto.translation import (
    batch_rewrite_cues_tier2,
    batch_rewrite_groups_tier2,
    build_global_pass0_glossary,
    enrich_chunk_glossary_before_translate,
    extract_or_load_glossary,
    merge_living_glossary,
    reflect_polish_cues,
    repair_tier1_group_terminology,
    rewrite_cue_for_timing,
    translate_cues_in_blocks,
)

ROOT = Path(__file__).resolve().parents[1]
CFG = LLMConfig(base_url="https://example.invalid/v1/chat/completions", model="offline-fixture")
FORBIDDEN_EXAMPLE_MARKERS = ("diagram", "glossary.md", "grilling session", "This is pretty um")


class RecordingTransport:
    """Explicit LLMTransport test double recording all stages, system prompts, and user prompts."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    def complete(self, prompt: str, **kwargs: Any) -> str:
        stage = kwargs.get("stage", "translate")
        record = {
            "stage": stage,
            "prompt": prompt,
            "system_prompt": kwargs.get("system_prompt"),
            "tier": kwargs.get("tier"),
            "cue_count": kwargs.get("cue_count"),
        }
        self.calls.append(record)
        return self._handler(stage, prompt, kwargs)


def test_builtin_packs_load_and_have_zero_private_leftovers() -> None:
    names = list_available_glossary_packs(project_root=ROOT / "__nonexistent__", user_config_dir=ROOT / "__user__")
    assert names == ["ai_coding", "base", "gamedev_godot", "gaming_acg"]

    packs = {name: resolve_glossary_pack(name, project_root=ROOT / "__nonexistent__", user_config_dir=ROOT / "__user__") for name in names}
    assert {"AI", "API", "CLI", "LLM"}.issubset(base_keep_acronyms())
    assert not {"UI", "UX", "URL", "OS", "DB", "FPS", "QA"} & base_keep_acronyms()
    assert {"youtube", "bilibili", "github", "python", "typescript"}.issubset(base_keep_terms())

    godot_sources = {ent.source: ent for ent in packs["gamedev_godot"].entries}
    assert godot_sources["SceneTree"].policy == "keep_with_note"
    assert godot_sources["GDScript"].policy == "keep_with_note"
    assert godot_sources["TileMapLayer"].policy == "keep_with_note"
    assert godot_sources["shader"].target == "着色器"
    assert godot_sources["sprite"].target == "精灵图"
    assert godot_sources["hitbox"].target == "受击框"

    gitignore_text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "glossaries/local.toml" in gitignore_text

    # Verify zero private test leftovers (matt / pocock) across glossary packs, profiles, and glossary/llm/translation modules.
    pattern = re.compile(r"\b(?:matt|pocock)\b", re.IGNORECASE)
    offending: list[str] = []
    scan_targets = [
        ROOT / "glossaries",
        ROOT / "profiles",
        ROOT / "src" / "yt2bili_proto" / "glossary",
        ROOT / "src" / "yt2bili_proto" / "llm",
        ROOT / "src" / "yt2bili_proto" / "translation",
        ROOT / "src" / "yt2bili_proto" / "profiles.py",
        ROOT / "src" / "yt2bili_proto" / "translator.py",
        ROOT / "src" / "yt2bili_proto" / "tone_prompts.py",
    ]
    for target in scan_targets:
        files = [target] if target.is_file() else list(target.rglob("*"))
        for path in files:
            if path.is_file() and path.suffix in {".py", ".toml", ".tpl"}:
                content = path.read_text(encoding="utf-8")
                if pattern.search(content):
                    offending.append(str(path.relative_to(ROOT)))
    assert offending == []


def test_invalid_pack_files_fail_fast(tmp_path: Path) -> None:
    bad_cases = [
        'version = "1.0"\n',
        'name = "dup"\nkeep = ["Shader"]\n[translate]\nshader = "着色器"\n',
        'name = "bad"\nunknown_key = 1\n',
        'name = "bad"\n[keep_with_note]\nSceneTree = {}\n',
        'name = "bad"\n[translate]\nshader = { target = "着色器", strictness = "invalid" }\n',
    ]
    for idx, text in enumerate(bad_cases):
        p = tmp_path / f"bad_{idx}.toml"
        p.write_text(text, encoding="utf-8")
        with pytest.raises(GlossaryPackError):
            load_glossary_pack(p)


def test_five_layer_precedence_and_hermetic_local_skip(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    gdir = proj / "glossaries"
    gdir.mkdir(parents=True)

    # Layer 4: Profile domain pack overrides base ("FPS" keep -> translate "帧率_profile")
    (gdir / "domain_pack.toml").write_text(
        'name = "domain_pack"\nversion = "1.0"\n'
        '[translate]\n"FPS" = "帧率_profile"\n"hitbox" = "受击框_profile"\n"raycast" = "射线_profile"\n"shader" = "着色器_profile"\n',
        encoding="utf-8",
    )
    # Layer 3: Extra CLI pack overrides Profile domain pack
    (gdir / "cli_pack.toml").write_text(
        'name = "cli_pack"\nversion = "1.0"\n'
        '[translate]\n"hitbox" = "受击框_cli"\n"raycast" = "射线_cli"\n"shader" = "着色器_cli"\n',
        encoding="utf-8",
    )
    # Layer 2: local.toml overrides CLI pack and Profile pack (skipped when hermetic=True)
    (gdir / "local.toml").write_text(
        'name = "local"\nversion = "1.0"\n'
        '[translate]\n"raycast" = "射线_local"\n"shader" = "着色器_local"\n',
        encoding="utf-8",
    )

    # Initial Job glossary containing:
    # - Layer 1: confirmed manual entry ("shader" -> "手动着色器")
    # - Layer 6: earlier LLM entry ("FPS" -> "每秒帧数_llm") which MUST be overridden by packs
    initial_job = {
        "glossary": {"shader": "手动着色器", "FPS": "每秒帧数_llm"},
        "term_entries": {
            "shader": {
                "source": "shader",
                "target": "手动着色器",
                "policy": "translate",
                "status": "confirmed",
                "origin": "manual",
            },
            "FPS": {
                "source": "FPS",
                "target": "每秒帧数_llm",
                "policy": "translate",
                "status": "confirmed",
                "first_chunk": "pass0",
                "origin": "llm",
            },
        },
    }

    non_hermetic = seed_glossary_from_packs(
        json.loads(json.dumps(initial_job)),
        packs=("base", "domain_pack"),
        extra_packs=("cli_pack",),
        project_root=proj,
        user_config_dir=tmp_path / "user",
        hermetic=False,
    )
    assert non_hermetic["glossary"]["AI"] == "AI"  # base.toml
    assert non_hermetic["glossary"]["FPS"] == "帧率_profile"  # domain_pack > base & llm
    assert non_hermetic["glossary"]["hitbox"] == "受击框_cli"  # cli_pack > domain_pack
    assert non_hermetic["glossary"]["raycast"] == "射线_local"  # local.toml > cli_pack
    assert non_hermetic["glossary"]["shader"] == "手动着色器"  # manual > local.toml
    assert non_hermetic["glossary_packs"] == ["base", "domain_pack", "cli_pack", "local"]

    hermetic_gd = seed_glossary_from_packs(
        json.loads(json.dumps(initial_job)),
        packs=("base", "domain_pack"),
        extra_packs=("cli_pack",),
        project_root=proj,
        user_config_dir=tmp_path / "user",
        hermetic=True,
    )
    assert hermetic_gd["glossary"]["raycast"] == "射线_cli"  # local.toml skipped!
    assert hermetic_gd["glossary"]["shader"] == "手动着色器"
    assert "local" not in hermetic_gd["glossary_packs"]

    _, composed_hermetic = compose_glossary_packs(
        ("base", "domain_pack"),
        extra_packs=("cli_pack",),
        project_root=proj,
        user_config_dir=tmp_path / "user",
        hermetic=True,
    )
    assert "local" not in composed_hermetic


def test_pack_locked_entries_are_never_overwritten_by_llm(tmp_path: Path) -> None:
    gd = seed_glossary_from_packs(
        {},
        packs=("base", "gamedev_godot"),
        project_root=tmp_path / "empty_proj",
        user_config_dir=tmp_path / "empty_user",
        hermetic=True,
    )
    assert gd["term_entries"]["shader"]["pack_locked"] is True
    assert gd["glossary"]["shader"] == "着色器"

    # 1. Living glossary merge during chunk translation cannot overwrite pack-locked "shader",
    #    records a conflict, and still accepts genuinely new terms.
    added = merge_living_glossary(
        tmp_path / "glossary.json",
        gd,
        {"shader": "光影器", "coyote time": "土狼时间"},
        chunk_id="chunk_000",
    )
    assert gd["glossary"]["shader"] == "着色器"
    assert gd["glossary"]["coyote time"] == "土狼时间"
    assert any("coyote time" in item for item in added)
    assert any(c["source"] == "shader" and c["conflicting_target"] == "光影器" for c in gd["term_conflicts"])

    # 2. Chunk pre-block LLM classification cannot overwrite pack-locked "hitbox".
    decisions_payload = {
        "decisions": [
            {
                "source": "hitbox",
                "action": "translate",
                "strictness": "hard",
                "target": "碰撞盒",
                "note": "",
                "aliases": [],
                "status": "confirmed",
            },
            {
                "source": "screen shake",
                "action": "translate",
                "strictness": "hard",
                "target": "屏幕震动",
                "note": "",
                "aliases": [],
                "status": "confirmed",
            },
        ]
    }
    transport = RecordingTransport(lambda _s, _p, _kw: json.dumps(decisions_payload, ensure_ascii=False))
    enrich_chunk_glossary_before_translate(
        [{"id": 1, "text_en": "Add screen shake when the hitbox connects."}],
        meta={"title": "Godot Devlog"},
        chunk={"chunk_id": "chunk_001", "title": "Combat"},
        glossary_data=gd,
        glossary_path=tmp_path / "glossary.json",
        llm_config=CFG,
        llm_client=transport,
        recall_fn=lambda *_a, **_kw: [
            {"term": "hitbox", "freq": 4, "signals": ["phrase"], "examples": ["hitbox connects"]},
            {"term": "screen shake", "freq": 3, "signals": ["phrase"], "examples": ["Add screen shake"]},
        ],
    )
    assert gd["glossary"]["hitbox"] == "受击框"
    assert gd["glossary"]["screen shake"] == "屏幕震动"


def test_glossary_promotion_dry_run_conflicts_and_atomic_apply(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    gdir = proj / "glossaries"
    gdir.mkdir(parents=True)
    target_pack = gdir / "indie_dev.toml"
    target_pack.write_text(
        'name = "indie_dev"\nversion = "1.0"\ndescription = "Indie pack"\n'
        'keep = ["Godot"]\n'
        '[translate]\n"hitbox" = { target = "受击框", strictness = "hard" }\n',
        encoding="utf-8",
    )
    original_bytes = target_pack.read_bytes()

    job_glossary = ensure_glossary_schema(
        {
            "glossary": {
                "AI": "AI",  # already in base.toml -> unchanged
                "Godot": "Godot",  # already in indie_dev.toml -> unchanged
                "hitbox": "判定框",  # conflicts with indie_dev.toml ("受击框")
                "coyote time": "土狼时间",  # confirmed new translate entry
                "AnimGraph": "AnimGraph",  # confirmed new keep_with_note entry
                "tentative term": "暂定词",  # proposed -> skipped_unconfirmed
            },
            "term_entries": {
                "AnimGraph": {
                    "source": "AnimGraph",
                    "target": "AnimGraph",
                    "policy": "keep_with_note",
                    "strictness": "hard",
                    "note": "动画状态图节点",
                    "aliases": ["anim graph"],
                    "status": "confirmed",
                },
                "coyote time": {
                    "source": "coyote time",
                    "target": "土狼时间",
                    "policy": "translate",
                    "strictness": "hard",
                    "zh_aliases": ["郊狼时间"],
                    "status": "confirmed",
                },
                "tentative term": {
                    "source": "tentative term",
                    "target": "暂定词",
                    "policy": "translate",
                    "status": "proposed",
                },
            },
        }
    )

    plan = plan_glossary_promotion(job_glossary, "indie_dev", project_root=proj)
    assert target_pack.read_bytes() == original_bytes  # dry-run never writes!
    assert {item.source for item in plan.additions} == {"AnimGraph", "coyote time"}
    assert set(plan.unchanged) == {"AI", "Godot"}
    assert plan.skipped_unconfirmed == ("tentative term",)
    assert len(plan.conflicts) == 1
    assert plan.conflicts[0].source == "hitbox"
    assert plan.conflicts[0].reason == "target_mismatch"
    diff_txt = plan.format_diff()
    assert "coyote time" in diff_txt and "hitbox" in diff_txt
    assert plan.to_dict()["summary"] == {
        "added_count": 2,
        "conflict_count": 1,
        "unchanged_count": 2,
        "skipped_unconfirmed_count": 1,
    }

    # Missing --terms raises GlossaryPackError
    with pytest.raises(GlossaryPackError, match="not found"):
        plan_glossary_promotion(job_glossary, "indie_dev", terms=["nonexistent"], project_root=proj)

    # Refuses to apply when conflicts exist unless allow_conflicts=True
    with pytest.raises(GlossaryPackError, match="conflict"):
        apply_glossary_promotion(plan, allow_conflicts=False)
    assert target_pack.read_bytes() == original_bytes

    # Filtered promotion without conflicting term writes atomically & round-trips cleanly
    clean_plan = plan_glossary_promotion(
        job_glossary,
        "indie_dev",
        terms=["anim graph", "coyote time"],  # matches AnimGraph via alias!
        project_root=proj,
    )
    assert not clean_plan.has_conflicts
    written_path = apply_glossary_promotion(clean_plan)
    assert written_path == target_pack
    assert list(gdir.glob("*.tmp")) == []

    reloaded = load_glossary_pack(target_pack)
    by_src = {e.source: e for e in reloaded.entries}
    assert by_src["hitbox"].target == "受击框"
    assert by_src["AnimGraph"].note == "动画状态图节点"
    assert by_src["AnimGraph"].aliases == ("anim graph",)
    assert by_src["coyote time"].target == "土狼时间"
    assert by_src["coyote time"].zh_aliases == ("郊狼时间",)

    # Promoting with allow_conflicts=True updates conflicting entry cleanly
    conflict_plan = plan_glossary_promotion(job_glossary, "indie_dev", terms=["hitbox"], project_root=proj)
    apply_glossary_promotion(conflict_plan, allow_conflicts=True)
    assert {e.source: e.target for e in load_glossary_pack(target_pack).entries}["hitbox"] == "判定框"


def test_multipack_promotion_skips_untouched_sibling_pack_entries_unless_explicitly_named(
    tmp_path: Path,
) -> None:
    proj = tmp_path / "proj"
    (proj / "glossaries").mkdir(parents=True)

    # Seed a gaming_commentary Job (base + gamedev_godot + gaming_acg), then add 2 Job-specific terms
    job_gd = seed_glossary_from_packs(
        {},
        packs=("base", "gamedev_godot", "gaming_acg"),
        project_root=proj,
        user_config_dir=tmp_path / "user",
        hermetic=True,
    )
    job_gd["glossary"]["coyote time"] = "土狼时间"
    job_gd["term_entries"]["coyote time"] = {
        "source": "coyote time",
        "target": "土狼时间",
        "policy": "translate",
        "strictness": "hard",
        "status": "confirmed",
        "first_chunk": "pass0",
        "origin": "llm",
    }
    job_gd["glossary"]["hitstop"] = "顿帧"
    job_gd["term_entries"]["hitstop"] = {
        "source": "hitstop",
        "target": "顿帧",
        "policy": "translate",
        "strictness": "soft",
        "status": "confirmed",
        "origin": "manual",
    }
    ensure_glossary_schema(job_gd)

    # 1. Promoting to "local" with terms=None ONLY promotes the 2 Job-discovered/manual terms,
    #    never dumping the 39+ gamedev_godot / gaming_acg / base pack entries!
    local_plan = plan_glossary_promotion(job_gd, "local", project_root=proj)
    assert {item.source for item in local_plan.additions} == {"coyote time", "hitstop"}
    assert not local_plan.conflicts

    # 2. Promoting to a copy of gaming_acg with terms=None also excludes gamedev_godot entries!
    acg_copy = proj / "glossaries" / "gaming_acg.toml"
    acg_copy.write_bytes((ROOT / "glossaries" / "gaming_acg.toml").read_bytes())
    acg_plan = plan_glossary_promotion(job_gd, "gaming_acg", project_root=proj)
    assert {item.source for item in acg_plan.additions} == {"coyote time", "hitstop"}
    assert "TileMapLayer" not in {item.source for item in acg_plan.additions}
    assert "roguelike" in acg_plan.unchanged
    assert not acg_plan.conflicts

    # 3. Explicitly requesting a pack-seeded term via --terms=["TileMapLayer"] still honors it!
    explicit_plan = plan_glossary_promotion(
        job_gd,
        "local",
        terms=["TileMapLayer", "hitstop"],
        project_root=proj,
    )
    assert {item.source for item in explicit_plan.additions} == {"TileMapLayer", "hitstop"}


def test_frozen_pass0_glossary_persists_newly_seeded_packs_to_disk(tmp_path: Path) -> None:
    gpath = tmp_path / "glossary.json"
    chunk = {"chunk_id": "chunk_000", "chunk_index": 0, "title": "Intro"}
    initial = ensure_glossary_schema(
        {
            "schema_version": 2,
            "revision": 1,
            "scope": "global_pass0",
            "frozen": True,
            "frozen_range": {"from_chunk": 0, "to_chunk": 0, "chunk_ids": ["chunk_000"]},
            "glossary": {"coyote time": "土狼时间"},
            "term_entries": {
                "coyote time": {
                    "source": "coyote time",
                    "target": "土狼时间",
                    "policy": "translate",
                    "status": "confirmed",
                    "origin": "llm",
                }
            },
        }
    )
    gpath.write_text(json.dumps(initial, ensure_ascii=False), encoding="utf-8")

    # Calling build_global_pass0_glossary on an already-frozen file with newly supplied glossary_packs
    # must merge the packs AND persist the updated glossary.json to disk without invoking the LLM.
    transport = RecordingTransport(lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("LLM must not be called")))
    loaded = build_global_pass0_glossary(
        [(chunk, [{"id": 1, "text_en": "Configure TileMapLayer."}])],
        meta={"title": "Demo"},
        glossary_path=gpath,
        glossary_packs=("base", "gamedev_godot"),
        project_root=tmp_path / "empty_proj",
        user_config_dir=tmp_path / "empty_user",
        hermetic=True,
        llm_config=CFG,
        llm_client=transport,
    )
    assert transport.calls == []
    persisted = json.loads(gpath.read_text(encoding="utf-8"))
    assert persisted["glossary"]["TileMapLayer"] == "TileMapLayer"
    assert "shader" not in persisted["glossary"]
    assert "coyote time" not in persisted["glossary"]
    assert persisted["build_identity"]
    assert persisted["revision"] == 2
    assert persisted["glossary_packs"] == ["base", "gamedev_godot"]
    assert compute_glossary_fingerprint(persisted) == compute_glossary_fingerprint(loaded)

    # Second call with identical packs is idempotent (does not bump revision again)
    loaded_again = build_global_pass0_glossary(
        [(chunk, [{"id": 1, "text_en": "Configure TileMapLayer."}])],
        meta={"title": "Demo"},
        glossary_path=gpath,
        glossary_packs=("base", "gamedev_godot"),
        project_root=tmp_path / "empty_proj",
        user_config_dir=tmp_path / "empty_user",
        hermetic=True,
        llm_config=CFG,
        llm_client=transport,
    )
    assert loaded_again["revision"] == 2
    assert json.loads(gpath.read_text(encoding="utf-8"))["revision"] == 2


@pytest.mark.parametrize(
    "tone",
    [None, load_style_profile(ROOT / "profiles" / "gaming_commentary.toml").tone],
)
def test_all_ten_llm_stages_send_chinese_system_prompt_and_pure_data_user_prompt(
    tmp_path: Path,
    tone: ToneCardConfig | None,
) -> None:
    def responder(stage: str, _prompt: str, _kwargs: dict[str, Any]) -> str:
        if stage == "glossary_pass0_global":
            return json.dumps(
                {
                    "domain": "Godot 独立游戏开发",
                    "style": "自然利落解说",
                    "decisions": [
                        {
                            "source": "TileMapLayer",
                            "candidate_id": json.loads(_prompt.split("全片候选词：\n", 1)[1])[0]["candidate_id"],
                            "action": "keep_with_note",
                            "strictness": "hard",
                            "target": "TileMapLayer",
                            "note": "Godot 4 瓦片图层节点",
                            "aliases": [],
                            "status": "confirmed",
                        }
                    ],
                },
                ensure_ascii=False,
            )
        if stage == "glossary_pre_block_classify":
            return json.dumps(
                {
                    "decisions": [
                        {
                            "source": "screen shake",
                            "action": "translate",
                            "strictness": "hard",
                            "target": "屏幕震动",
                            "note": "",
                            "aliases": [],
                            "status": "confirmed",
                        }
                    ]
                },
                ensure_ascii=False,
            )
        if stage == "glossary":
            return json.dumps(
                {
                    "domain": "游戏开发",
                    "style": "自然口语",
                    "glossary": {"TileMapLayer": "TileMapLayer", "shader": "着色器"},
                    "term_notes": {"TileMapLayer": "Godot 4 瓦片图层节点"},
                },
                ensure_ascii=False,
            )
        if stage == "translate_budgeted":
            # Omit cue 2 intentionally when block has 5 cues (>=90% fallback threshold? Wait: 4/5 = 0.8 < 0.9 -> 9/10 = 0.9!)
            return json.dumps(
                {
                    "summary": "演示了瓦片图层配置。",
                    "new_terms": {},
                    "cues": [{"id": i, "en": f"Step {i} works.", "zh": f"第{i}步运行正常。"} for i in range(1, 10)],
                },
                ensure_ascii=False,
            )
        if stage == "translate_fallback_single":
            return json.dumps({"zh": "第10步也搞定了。"}, ensure_ascii=False)
        if stage in ("tier1_term_repair", "reflect_polish", "batch_surgical_rewrite", "batch_group_rewrite"):
            return json.dumps([{"id": 1, "zh": "我们给 TileMapLayer 加上了屏幕震动。"}], ensure_ascii=False)
        if stage in ("homura_shorten", "homura_expand"):
            return json.dumps({"zh": "加上屏幕震动。"}, ensure_ascii=False)
        raise AssertionError(f"Unexpected stage: {stage}")

    transport = RecordingTransport(responder)
    assert isinstance(transport, LLMTransport)
    tracker = LLMCallTracker()
    meta = {"title": "Building a 2D Action Game in Godot 4", "uploader": "IndieDev"}
    chunk = {"chunk_id": "chunk_000", "title": "TileMap Setup"}

    # 1. glossary_pass0_global
    pass0_gd = build_global_pass0_glossary(
        [(chunk, [{"id": 1, "text_en": "Configure TileMapLayer in Godot."}])],
        meta=meta,
        glossary_path=tmp_path / "pass0_glossary.json",
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
        recall_fn=lambda *_a, **_kw: [
            {"term": "TileMapLayer", "freq": 4, "doc_freq": 1, "signals": ["camel"], "examples": ["Configure TileMapLayer"]}
        ],
    )
    assert pass0_gd["glossary"]["TileMapLayer"] == "TileMapLayer"

    # 2. glossary_pre_block_classify (unfreeze so pre-block classify runs and adds screen shake)
    pass0_gd["frozen"] = False
    enrich_chunk_glossary_before_translate(
        [{"id": 1, "text_en": "Add screen shake here."}],
        meta=meta,
        chunk=chunk,
        glossary_data=pass0_gd,
        glossary_path=tmp_path / "pass0_glossary.json",
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
        recall_fn=lambda *_a, **_kw: [
            {"term": "screen shake", "freq": 3, "signals": ["phrase"], "examples": ["Add screen shake"]}
        ],
    )

    # 3. glossary (extract_or_load_glossary)
    extract_or_load_glossary(
        meta,
        [{"id": 1, "text_en": "TileMapLayer uses a custom shader."}],
        tmp_path / "init_glossary.json",
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )

    # 4 & 5. translate_budgeted + translate_fallback_single (10 cues -> 9 returned -> 1 single fallback)
    ten_cues = [
        {"id": i, "sentence_id": i, "text_en": f"Step {i} works.", "start_ms": (i - 1) * 1500, "end_ms": i * 1500}
        for i in range(1, 11)
    ]
    translated = translate_cues_in_blocks(
        ten_cues,
        meta=meta,
        chunk=chunk,
        glossary_data=pass0_gd,
        out_path=tmp_path / "translated.json",
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )
    assert translated[-1]["zh_initial"] == "第10步也搞定了。"

    # 6. tier1_term_repair
    repair_group = [{"id": 1, "sentence_id": 1, "text_en": "We added screen shake to TileMapLayer."}]
    block_out = {1: ("We added screen shake to TileMapLayer.", "我们给瓦片层加了震动。")}
    rep = repair_tier1_group_terminology(
        repair_group,
        block_out=block_out,
        budgets={1: (8, 22)},
        glossary_data=pass0_gd,
        term_issues=["term_missing:TileMapLayer->TileMapLayer"],
        style="自然口语",
        use_duration_budget=True,
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )
    assert rep["accepted"] is True

    # 7. reflect_polish
    reflect_polish_cues(
        [
            {
                "id": 1,
                "sentence_id": 1,
                "text_en": "We added screen shake to TileMapLayer.",
                "en_clean": "We added screen shake to TileMapLayer.",
                "zh_draft": "我们向 TileMapLayer 进行了屏幕震动的添加。",
                "zh_initial": "我们向 TileMapLayer 进行了屏幕震动的添加。",
                "start_ms": 0,
                "end_ms": 3000,
            }
        ],
        meta=meta,
        chunk=chunk,
        glossary_data=pass0_gd,
        out_path=tmp_path / "polished.json",
        llm_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )

    # 8. batch_surgical_rewrite
    batch_rewrite_cues_tier2(
        [
            {
                "id": 1,
                "en_clean": "We added screen shake to TileMapLayer.",
                "zh_current": "我们给 TileMapLayer 加上了一整套非常明显的屏幕震动反馈。",
                "target_syl": 14,
                "direction": "shorten",
                "measured_ms": 3200,
                "allowed_ms": 2200,
            }
        ],
        glossary=pass0_gd["glossary"],
        tier2_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )

    # 9. batch_group_rewrite
    batch_rewrite_groups_tier2(
        [
            {
                "sentence_id": 1,
                "cues": [
                    {
                        "id": 1,
                        "en_clean": "We added screen shake to TileMapLayer.",
                        "zh_current": "我们给 TileMapLayer 加上了一整套非常明显的屏幕震动反馈。",
                        "target_syl": 14,
                        "direction": "shorten",
                    }
                ],
            }
        ],
        glossary=pass0_gd,
        tier2_config=CFG,
        tracker=tracker,
        tone=tone,
        llm_client=transport,
    )

    # 10. homura_shorten & homura_expand
    for direction in ("shorten", "expand"):
        rewritten = rewrite_cue_for_timing(
            text_en="Add screen shake.",
            zh_initial="加上屏幕震动效果。",
            target_syllables=6,
            direction=direction,
            glossary=pass0_gd["glossary"],
            fallback_config=CFG,
            tracker=tracker,
            tone=tone,
            llm_client=transport,
            glossary_data=pass0_gd,
        )
        assert rewritten == "加上屏幕震动。"

    seen_stages = {c["stage"] for c in transport.calls}
    assert seen_stages == {
        "glossary_pass0_global",
        "glossary_pre_block_classify",
        "glossary",
        "translate_budgeted",
        "translate_fallback_single",
        "tier1_term_repair",
        "reflect_polish",
        "batch_surgical_rewrite",
        "batch_group_rewrite",
        "homura_shorten",
        "homura_expand",
    }

    for call in transport.calls:
        sys_p = call["system_prompt"]
        usr_p = call["prompt"]
        assert isinstance(sys_p, str) and len(sys_p) > 100
        assert "STAGE JSON SCHEMA:\n" in sys_p
        assert "STRUCTURAL INVARIANTS" in sys_p
        assert sys_p.count("<tone_card>") == 1 and sys_p.count("</tone_card>") == 1
        schema = json.loads(sys_p.split("STAGE JSON SCHEMA:\n", 1)[1].split("\n\n", 1)[0])
        assert isinstance(schema, dict)

        # User prompt must be pure dynamic data with zero legacy examples or duplicated system invariants
        assert "STAGE JSON SCHEMA" not in usr_p
        assert "STRUCTURAL INVARIANTS" not in usr_p
        for forbidden in FORBIDDEN_EXAMPLE_MARKERS:
            assert forbidden.lower() not in usr_p.lower()
