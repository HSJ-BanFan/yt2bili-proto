"""Tests for unified publishing contracts, pre-alignment, and tiered terminology gate."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from PIL import Image
from production_fixtures import attest_external_media, synthetic_media_probe
from yt2bili_proto.quality import gate as production_gate

from yt2bili_proto.config import AppConfig, resolve_runtime_config
from yt2bili_proto.pipeline import publish_flow as flow
from yt2bili_proto.publish import (
    align_publish_text,
    build_publish_expression_table,
    export_publish_package,
    resolve_expression_strictness,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def sample_glossary() -> dict:
    return {
        "schema_version": 2,
        "revision": 4,
        "glossary": {
            "SceneTree": "SceneTree",
            "GDScript": "GDScript",
            "state machine": "状态机",
            "smart zone": "智能区",
            "shader": "着色器",
            "sprite": "精灵图",
        },
        "term_entries": {
            "SceneTree": {
                "source": "SceneTree",
                "target": "SceneTree",
                "policy": "keep_with_note",
                "strictness": "hard",
                "status": "confirmed",
                "note": "Godot 管理所有活动节点的场景树",
                "aliases": ["scene tree"],
                "zh_aliases": ["场景树"],
            },
            "GDScript": {
                "source": "GDScript",
                "target": "GDScript",
                "policy": "keep",
                "status": "confirmed",
            },
            "state machine": {
                "source": "state machine",
                "target": "状态机",
                "policy": "translate",
                "status": "confirmed",
                "zh_aliases": ["有限状态机旧译"],
            },
            "smart zone": {
                "source": "smart zone",
                "target": "智能区",
                "policy": "translate",
                "status": "confirmed",
            },
            "shader": {
                "source": "shader",
                "target": "着色器",
                "policy": "translate",
                "strictness": "hard",
                "status": "confirmed",
                "aliases": ["shaders"],
            },
            "sprite": {
                "source": "sprite",
                "target": "精灵图",
                "policy": "translate",
                "status": "confirmed",
                "aliases": ["sprites"],
                "zh_aliases": ["精灵贴图"],
            },
            "unconfirmed term": {
                "source": "unconfirmed term",
                "target": "未确认词",
                "policy": "translate",
                "strictness": "hard",
                "status": "proposed",
            },
        },
        "term_conflicts": [
            {"source": "GDScript", "canonical_target": "GDScript", "conflicting_target": "GD脚本"},
        ],
    }


@pytest.fixture
def job_with_glossary(tmp_path: Path, sample_glossary: dict, monkeypatch) -> Path:
    job = tmp_path / "godot_tutorial_job"
    job.mkdir()
    _write_json(
        job / "meta.json",
        {
            "title": "Godot场景树与state machine实战：聪明区shader优化",
            "webpage_url": "https://www.youtube.com/watch?v=concept&mode=shader",
            "description": "讲解 SceneTree 与状态机架构",
        },
    )
    _write_json(
        job / "timeline_map.json",
        {
            "schema_version": 1,
            "stitched_video": "stitched_dub_sub.mp4",
            "subtitle_variant": "zh_single",
            "total_source_planned_ms": 180000,
            "total_stitched_video_ms": 180000,
            "total_stitched_audio_ms": 180000,
            "chunks": [{"chunk_id": "chunk_000", "stitched_start_ms": 0, "stitched_end_ms": 180000}],
            "chapters_mapped": [
                {
                    "title": "场景树与GD脚本基础",
                    "platform_from_sec": 0,
                    "platform_to_sec": 90,
                },
                {
                    "title": "聪明区state machine与shader渲染",
                    "platform_from_sec": 90,
                    "platform_to_sec": 180,
                },
            ],
        },
    )
    _write_json(
        job / "bili_catalog.json",
        {
            "schema_version": 1,
            "saved_at": 0,
            "catalog": {"human_type2": [{"id": 1011, "name": "Software"}]},
        },
    )
    (job / "stitched_dub_sub.mp4").write_bytes(b"synthetic video")
    frame_dir = job / "cover_frames"
    frame_dir.mkdir()
    Image.new("RGB", (1920, 1080), (24, 48, 96)).save(frame_dir / "cover_frame_01.jpg")
    _write_json(
        job / "cover_manifest.json",
        {
            "schema_version": 1,
            "candidates": [
                {
                    "candidate_id": 1,
                    "path": "cover_frames/cover_frame_01.jpg",
                    "timestamp_ms": 0,
                    "source": "uniform",
                }
            ],
        },
    )
    _write_json(job / "glossary.json", sample_glossary)
    attest_external_media(job, [job / "stitched_dub_sub.mp4"])
    monkeypatch.setattr(production_gate, "ffprobe_media", synthetic_media_probe)
    return job


def test_expression_table_strictness_defaults_and_overrides(sample_glossary: dict) -> None:
    assert resolve_expression_strictness("GDScript", "keep") == "hard"
    assert resolve_expression_strictness("SceneTree", "keep_with_note", "soft") == "hard"
    assert resolve_expression_strictness("state machine", "translate") == "hard"
    assert resolve_expression_strictness("state machine", "translate", "soft") == "soft"
    assert resolve_expression_strictness("sprite", "translate") == "soft"
    assert resolve_expression_strictness("shader", "translate", "hard") == "hard"

    table = build_publish_expression_table(sample_glossary)
    by_source = {entry["source"]: entry for entry in table["expressions"]}
    assert "unconfirmed term" not in by_source
    assert by_source["SceneTree"]["strictness"] == "hard"
    assert by_source["SceneTree"]["note"] == "Godot 管理所有活动节点的场景树"
    assert by_source["SceneTree"]["zh_aliases"] == ["场景树"]
    assert by_source["GDScript"]["strictness"] == "hard"
    assert by_source["GDScript"]["zh_aliases"] == ["GD脚本"]
    assert by_source["state machine"]["strictness"] == "hard"
    assert by_source["smart zone"]["strictness"] == "hard"
    assert by_source["shader"]["strictness"] == "hard"
    assert by_source["sprite"]["strictness"] == "soft"

    legacy_terms_table = build_publish_expression_table(
        {"terms": {"smart zone": "智能区", "sprite": "精灵图"}}
    )
    legacy_by_source = {entry["source"]: entry for entry in legacy_terms_table["expressions"]}
    assert legacy_by_source["smart zone"]["strictness"] == "hard"
    assert legacy_by_source["sprite"]["strictness"] == "soft"


def test_keep_terms_detect_forbidden_zh_aliases_and_preserve_word_boundaries(
    sample_glossary: dict,
) -> None:
    table = build_publish_expression_table(sample_glossary)
    aligned = align_publish_text("Godot场景树API与GD脚本以及sprites演示", table, normalize=True)
    assert aligned["text"] == "Godot SceneTree API与GDScript以及精灵图演示"

    drift_by_source = {
        issue["source"]: issue
        for issue in aligned["issues"]
        if issue["type"] == "expression_drift"
    }
    assert drift_by_source["SceneTree"]["strictness"] == "hard"
    assert drift_by_source["SceneTree"]["target"] == "SceneTree"
    assert drift_by_source["GDScript"]["strictness"] == "hard"
    assert drift_by_source["GDScript"]["target"] == "GDScript"
    assert drift_by_source["sprite"]["strictness"] == "soft"
    assert drift_by_source["sprite"]["target"] == "精灵图"

    second_pass = align_publish_text(aligned["text"], table, normalize=False)
    assert second_pass["issues"] == []


def test_align_publish_text_protects_urls_from_mutation_and_false_positives(
    sample_glossary: dict,
) -> None:
    table = build_publish_expression_table(sample_glossary)
    url = "https://www.youtube.com/watch?v=concept&topic=shader&tag=sprite"
    text = f"【转载声明】本视频转载自 {url}，深入解析聪明区。"
    aligned = align_publish_text(text, table, normalize=True)
    assert url in aligned["text"]
    assert "智能区" in aligned["text"]
    assert [i["source"] for i in aligned["issues"] if i["type"] == "expression_drift"] == ["smart zone"]
    assert not [i for i in aligned["issues"] if i["type"] == "generic_english"]


def test_publish_prepare_pre_aligns_contracts_and_upgrades_context_pack(
    job_with_glossary: Path,
) -> None:
    runtime = resolve_runtime_config(AppConfig())
    result = flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True)
    assert result["ok"] is True

    plan = _read_json(job_with_glossary / "publish_plan.json")
    chapters = _read_json(job_with_glossary / "chapters_plan.json")
    comment = _read_json(job_with_glossary / "comment_plan.json")
    spec = _read_json(job_with_glossary / "cover_spec.json")
    pack = _read_json(job_with_glossary / "agent_context_pack.json")

    assert "Godot SceneTree" in plan["title"]
    assert "状态机" in plan["title"] and "智能区" in plan["title"] and "着色器" in plan["title"]
    assert "https://www.youtube.com/watch?v=concept&mode=shader" in plan["desc"]
    assert spec["headline"].startswith("Godot SceneTree")
    assert chapters["full_chapters"][0]["content"] == "SceneTree与GDScript基础"
    assert chapters["full_chapters"][1]["content"] == "智能区状态机与着色器渲染"
    assert chapters["native_chapters"][0]["content"] == "SceneTree与GDScript基础"
    assert "00:00 SceneTree与GDScript基础" in comment["seek_directory"]
    assert "01:30 智能区状态机与着色器渲染" in comment["seek_directory"]

    highlights = pack["glossary_highlights"]
    assert isinstance(highlights, list) and len(highlights) == 6
    by_term = {item["term"]: item for item in highlights}
    assert by_term["SceneTree"] == {
        "term": "SceneTree",
        "target": "SceneTree",
        "translation": "SceneTree",
        "policy": "keep_with_note",
        "strictness": "hard",
        "note": "Godot 管理所有活动节点的场景树",
    }
    assert by_term["sprite"]["strictness"] == "soft"
    assert highlights[0]["strictness"] == "hard"
    assert highlights[-1]["strictness"] == "soft"
    assert (job_with_glossary / "agent_context_pack.json").stat().st_size < flow.MAX_CONTEXT_BYTES

    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is True, validation["violations"]
    assert validation["checks"]["terminology_consistency"] is True


def test_context_pack_stays_within_byte_budget_on_huge_structured_glossary(
    job_with_glossary: Path,
) -> None:
    huge_entries = {
        f"Technical Concept {i}": {
            "source": f"Technical Concept {i}",
            "target": f"技术概念{i}",
            "policy": "keep_with_note" if i % 2 == 0 else "translate",
            "strictness": "hard",
            "status": "confirmed",
            "note": "这是一段用于测试字节预算上限的术语注释说明文本" * 3,
        }
        for i in range(400)
    }
    _write_json(job_with_glossary / "glossary.json", {"schema_version": 2, "term_entries": huge_entries})
    runtime = resolve_runtime_config(AppConfig())
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True, force=True)
    pack_path = job_with_glossary / "agent_context_pack.json"
    assert pack_path.stat().st_size <= flow.MAX_CONTEXT_BYTES
    pack = _read_json(pack_path)
    assert pack["estimated_tokens"] <= flow.MAX_CONTEXT_BYTES
    assert all({"term", "target", "policy", "strictness"} <= set(item) for item in pack["glossary_highlights"])


def test_publish_prepare_and_validate_fallback_to_publish_package_when_glossary_absent(
    job_with_glossary: Path,
) -> None:
    export_publish_package(job_with_glossary, [])
    (job_with_glossary / "glossary.json").unlink()
    runtime = resolve_runtime_config(AppConfig())
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True, force=True)

    plan = _read_json(job_with_glossary / "publish_plan.json")
    assert "SceneTree" in plan["title"] and "状态机" in plan["title"]

    plan["dynamic"] = "这里误用了聪明区"
    _write_json(job_with_glossary / "publish_plan.json", plan)
    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is False
    assert validation["checks"]["terminology_consistency"] is False
    assert any(
        v["code"] == "expression_drift" and v["field"] == "publish_plan.dynamic" and "智能区" in v["message"]
        for v in validation["violations"]
    )


@pytest.mark.parametrize(
    "mutator,expected_field,expected_target",
    [
        (lambda docs: docs["publish_plan.json"].update(title="【熟肉】用场景树搭建游戏架构"), "publish_plan.title", "SceneTree"),
        (
            lambda docs: docs["publish_plan.json"].update(
                desc=docs["publish_plan.json"]["desc"] + "\n附加说明：使用shader完成渲染。"
            ),
            "publish_plan.desc",
            "着色器",
        ),
        (lambda docs: docs["publish_plan.json"].update(dynamic="今天聊聊聪明区的上下文管理"), "publish_plan.dynamic", "智能区"),
        (lambda docs: docs["cover_spec.json"].update(headline="深入解析GD脚本设计"), "cover_spec.headline", "GDScript"),
        (lambda docs: docs["cover_spec.json"].update(subheadline="state machine全流程拆解"), "cover_spec.subheadline", "状态机"),
        (lambda docs: docs["cover_spec.json"].update(badge_text="聪明区"), "cover_spec.badge_text", "智能区"),
        (
            lambda docs: docs["chapters_plan.json"]["native_chapters"][0].update(content="场景树基础"),
            "chapters_plan.native_chapters[0].content",
            "SceneTree",
        ),
        (
            lambda docs: (
                docs["chapters_plan.json"]["full_chapters"][0].update(content="场景树与GDScript基础"),
                docs["comment_plan.json"].update(
                    seek_directory="时间目录\n00:00 场景树与GDScript基础\n01:30 智能区状态机与着色器渲染"
                ),
            ),
            "chapters_plan.full_chapters[0].content",
            "SceneTree",
        ),
        (
            lambda docs: docs["comment_plan.json"].update(
                seek_directory=docs["comment_plan.json"]["seek_directory"] + "\n补充说明：shader参数调优"
            ),
            "comment_plan.seek_directory",
            "着色器",
        ),
    ],
)
def test_publish_validate_blocks_hard_terminology_drift_across_all_contracts(
    job_with_glossary: Path,
    mutator,
    expected_field: str,
    expected_target: str,
) -> None:
    runtime = resolve_runtime_config(AppConfig())
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True)
    docs = {name: _read_json(job_with_glossary / name) for name in flow.PLAN_FILES}
    mutator(docs)
    for name, doc in docs.items():
        _write_json(job_with_glossary / name, doc)

    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is False
    assert validation["checks"]["terminology_consistency"] is False
    matching = [
        v
        for v in validation["violations"]
        if v["code"] == "expression_drift" and v["field"] == expected_field
    ]
    assert matching, validation["violations"]
    assert expected_field in matching[0]["message"]
    assert expected_target in matching[0]["message"]

    publish_result = flow.publish(job_with_glossary, runtime, exec=False)
    assert publish_result["ok"] is False
    assert publish_result["status"] == "blocked"


def test_publish_validate_blocks_ambiguous_aliases(job_with_glossary: Path) -> None:
    runtime = resolve_runtime_config(AppConfig())
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True)
    ambiguous_glossary = {
        "schema_version": 2,
        "term_entries": {
            "alpha zone": {
                "source": "alpha zone",
                "target": "甲区",
                "policy": "translate",
                "status": "confirmed",
                "zh_aliases": ["旧分区"],
            },
            "beta zone": {
                "source": "beta zone",
                "target": "乙区",
                "policy": "translate",
                "status": "confirmed",
                "zh_aliases": ["旧分区"],
            },
        },
    }
    _write_json(job_with_glossary / "glossary.json", ambiguous_glossary)
    plan = _read_json(job_with_glossary / "publish_plan.json")
    plan["dynamic"] = "对比旧分区的表现"
    _write_json(job_with_glossary / "publish_plan.json", plan)

    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is False
    assert validation["checks"]["terminology_consistency"] is False
    assert any(
        v["code"] == "ambiguous_expression"
        and v["field"] == "publish_plan.dynamic"
        and "甲区" in v["message"]
        and "乙区" in v["message"]
        for v in validation["violations"]
    )


def test_publish_validate_warns_without_blocking_on_soft_drift_and_generic_english(
    job_with_glossary: Path,
) -> None:
    runtime = resolve_runtime_config(AppConfig())
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True)

    plan = _read_json(job_with_glossary / "publish_plan.json")
    plan["dynamic"] = "这里保留单字词 sprite，顺便提到一个完整的 concept。"
    _write_json(job_with_glossary / "publish_plan.json", plan)

    spec = _read_json(job_with_glossary / "cover_spec.json")
    spec["subheadline"] = "使用精灵贴图渲染角色"
    _write_json(job_with_glossary / "cover_spec.json", spec)

    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is True, validation["violations"]
    assert validation["violations"] == []
    assert validation["checks"]["terminology_consistency"] is True

    warning_codes = {(w["code"], w["field"]) for w in validation["warnings"]}
    assert ("expression_drift", "publish_plan.dynamic") in warning_codes
    assert ("generic_english", "publish_plan.dynamic") in warning_codes
    assert ("expression_drift", "cover_spec.subheadline") in warning_codes

    dry_run = flow.publish(job_with_glossary, runtime, exec=False)
    assert dry_run["ok"] is True
    assert dry_run["status"] == "dry_run"
    assert any(w["code"] == "expression_drift" for w in dry_run["warnings"])


def test_publish_validate_skips_gracefully_when_job_has_no_confirmed_glossary(
    job_with_glossary: Path,
) -> None:
    runtime = resolve_runtime_config(AppConfig())
    (job_with_glossary / "glossary.json").unlink()
    flow.publish_prepare(job_with_glossary, runtime, skip_keyframes=True)

    plan = _read_json(job_with_glossary / "publish_plan.json")
    plan["dynamic"] = "Synthetic fixture without glossary mentioning concept and sprite"
    _write_json(job_with_glossary / "publish_plan.json", plan)

    validation = flow.publish_validate(job_with_glossary, runtime)
    assert validation["ok"] is True, validation["violations"]
    assert validation["checks"]["terminology_consistency"] is True
    assert not [
        w for w in validation["warnings"] if w["code"] in {"expression_drift", "generic_english"}
    ]

    _write_json(
        job_with_glossary / "glossary.json",
        {
            "schema_version": 2,
            "term_entries": {
                "smart zone": {
                    "source": "smart zone",
                    "target": "智能区",
                    "policy": "translate",
                    "status": "proposed",
                }
            },
        },
    )
    validation_proposed = flow.publish_validate(job_with_glossary, runtime)
    assert validation_proposed["ok"] is True
    assert validation_proposed["checks"]["terminology_consistency"] is True
