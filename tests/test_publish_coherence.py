"""Offline regressions for adjacent intent, generic concepts and publish expressions."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, dubber, media, translator
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.publish import (
    align_publish_text, build_publish_expression_table,
    canonicalize_publish_metadata, export_publish_package,
)
from yt2bili_proto.utils import read_json, write_json

RESTART_EN = ["This is pretty um", "This is pretty similar to what I was imagining here."]
DUP_ZH = "这跟我之前脑子里想的差不多"
CFG = LLMConfig(base_url="https://example.invalid/v1/chat/completions", model="offline-fixture")


def cue(cid: int, en: str, zh: str, **extra) -> dict:
    return dict(id=cid, sentence_id=1, text_en=en, en_clean=en, zh_initial=zh,
                start_ms=(cid - 1) * 1200, end_ms=(cid - 1) * 1200 + 1000, **extra)


class TestAdjacentIntent(unittest.TestCase):
    def test_review_exact_false_start_duplicate_rejected(self):
        ok, issues = translator.check_group_coherence(RESTART_EN, [DUP_ZH, DUP_ZH])
        self.assertFalse(ok)
        self.assertIn("adjacent_duplicate:0->1:restart", issues)

    def test_punctuation_normalized_duplicate(self):
        self.assertFalse(translator.check_adjacent_cue_coherence(RESTART_EN, [DUP_ZH + "，", " " + DUP_ZH + "。"]) [0])

    def test_near_duplicate_restart(self):
        ok, issues = translator.check_adjacent_cue_coherence(RESTART_EN, [DUP_ZH, DUP_ZH + "了"])
        self.assertFalse(ok)
        self.assertTrue(issues[0].startswith("adjacent_duplicate"))

    def test_complete_source_repetition_and_short_replies_are_valid(self):
        for en, zh in [(["I agree with that."] * 2, ["这个观点我完全赞同"] * 2),
                       (["Yes.", "Yes, indeed."], ["是的", "是的"])]:
            self.assertTrue(translator.check_adjacent_cue_coherence(en, zh)[0])

    def test_near_duplicates_with_changed_numbers_or_negation_are_not_deduplicated(self):
        en = ["This is the um", "This is the final result."]
        for zh in [["这跟我之前想的差不多有10个", "这跟我之前想的差不多有11个"],
                   [DUP_ZH, "这跟我之前脑子里想的不差不多"]]:
            self.assertTrue(translator.check_adjacent_cue_coherence(en, zh)[0])

    def test_non_restart_high_overlap_is_valid(self):
        self.assertTrue(translator.check_adjacent_cue_coherence(
            ["I like this result.", "I also like this result."], [DUP_ZH, DUP_ZH + "了"])[0])

    def test_review_compressed_modifier_and_boundary_rejected(self):
        ok, issues = translator.check_group_coherence(
            ["Swap to a brand new", "A new sub agent with a clean context."],
            ["换上全新的", "净上下文子 AI 助手"])
        self.assertFalse(ok)
        self.assertIn("dangling_modifier:0->1", issues)
        self.assertIn("compressed_modifier:1:clean_context", issues)

    def test_dangling_modifier_before_independent_clause(self):
        self.assertFalse(translator.check_adjacent_cue_coherence(
            ["This is new", "Then we start."], ["换上全新的", "然后我们开始"])[0])

    def test_natural_chinese_boundaries_not_rejected(self):
        cases = [
            (["This is what I wrote.", "The code passed tests."], ["这是我写的", "代码已经测过了"]),
            (["This is mine.", "Then we start."], ["这是我的", "然后我们开始"]),
            (["We want a new", "sub agent with clean context."], ["换一个全新的", "上下文干净的子助手"]),
            (["A new sub agent with a clean context.", "It stays smart."], ["换一个上下文干净的新子助手", "让它保持在智能区"]),
        ]
        for en, zh in cases:
            with self.subTest(zh=zh):
                self.assertTrue(translator.check_group_coherence(en, zh)[0])

    def test_cross_group_postprocessing_rejects_without_changing_cues(self):
        cues = [cue(1, RESTART_EN[0], DUP_ZH), cue(2, RESTART_EN[1], DUP_ZH)]
        cues[1]["sentence_id"] = 2
        before = deepcopy(cues)
        with self.assertRaises(translator.TranslationCoherenceError):
            translator.validate_translation_cues(cues)
        self.assertEqual(cues, before)

    def test_previous_chunk_restart_is_checked(self):
        with self.assertRaises(translator.TranslationCoherenceError) as caught:
            translator.validate_translation_cues([cue(1, RESTART_EN[1], DUP_ZH)],
                                                previous_cue=cue(10, RESTART_EN[0], DUP_ZH))
        self.assertIn("previous_chunk:adjacent_duplicate:0->1:restart", caught.exception.issues)


class TestGenericConcepts(unittest.TestCase):
    def test_review_generic_english_without_glossary(self):
        self.assertEqual(translator.check_untranslated_generic_concepts("有了完整的 concept，还搞定了配套的 data model"),
                         ["generic_english:data model", "generic_english:concept"])
        self.assertFalse(translator.check_group_terminology(["concept and data model"], ["有了 concept 和 data model"], {})[0])

    def test_translated_concepts_are_valid(self):
        self.assertEqual(translator.check_untranslated_generic_concepts("有了完整构想和配套数据模型"), [])

    def test_identifiers_commands_and_paths_are_allowed(self):
        text = "运行 /concept /data-model，修改 conceptStore data_model data-model concept.md src/concept.py C:/src/concept，调用 concept()"
        self.assertEqual(translator.check_untranslated_generic_concepts(text), [])

    def test_code_literals_are_allowed_but_adjacent_prose_is_linted(self):
        self.assertEqual(translator.check_untranslated_generic_concepts('字段 `concept` 和 "data model" 的 concept'),
                         ["generic_english:concept"])

    def test_longest_keep_phrase_and_legacy_flat_english_are_allowed(self):
        for data in [{"concept": "concept", "data model": "data model"},
                     {"term_entries": {"data model object": {"target": "data model object", "policy": "keep", "status": "confirmed"}}}]:
            text = "concept 和 data model" if "concept" in data else "这是 data model object"
            self.assertEqual(translator.check_untranslated_generic_concepts(text, data), [])

    def test_proposed_keep_does_not_disable_generic_lint(self):
        data = {"term_entries": {"concept": {"target": "concept", "policy": "keep", "status": "proposed"}}}
        self.assertEqual(translator.check_untranslated_generic_concepts("完整的 concept", data), ["generic_english:concept"])

    def test_new_glossary_generic_defaults_but_loaded_english_unchanged(self):
        self.assertEqual(translator.filter_atomic_glossary({"concept": "concept", "data model": "data model"}),
                         {"concept": "概念", "data model": "数据模型"})
        loaded = translator.ensure_glossary_schema({"glossary": {"concept": "concept"}})
        self.assertEqual(loaded["glossary"]["concept"], "concept")
        self.assertEqual(loaded["term_entries"]["concept"]["policy"], "keep")

    def test_semantic_and_group_rewrite_gates_detect_generic_english(self):
        self.assertFalse(translator.check_semantic_integrity("We have a concept.", "我们有了完整构想", "我们有了 concept")[0])
        self.assertFalse(translator.check_group_coherence(["We have a concept."], ["我们有了 concept"])[0])

    def test_translate_glossary_does_not_require_chinese_inside_code_literals(self):
        data = {"concept": "概念", "data model": "数据模型"}
        self.assertTrue(translator.check_group_coherence(
            ["Call concept() and open /concept then inspect `data model`."],
            ["调用 concept() 并打开 /concept，再检查 `data model`"], glossary_data=data)[0])

    def test_identifier_entry_and_explicit_keep_with_note_exempt_generic_english(self):
        for entry in [dict(target="concept", policy="keep_with_note", note="项目对象"),
                      dict(target="concept", policy="keep", kind="identifier")]:
            self.assertEqual(translator.check_untranslated_generic_concepts("这是 concept", {"term_entries": {"concept": entry}}), [])


class TestMockedTranslation(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def translate(self, cues, response, data=None):
        with patch.object(translator, "_call_llm_api", return_value=json.dumps(response, ensure_ascii=False)) as llm:
            result = translator.translate_cues_in_blocks(cues, meta={}, chunk={}, glossary_data=data or {},
                                                         out_path=self.root / "translated.json", llm_config=CFG)
        return result, llm

    def test_translation_rejects_review_duplicate_before_cache_write(self):
        cues = [cue(1, RESTART_EN[0], ""), cue(2, RESTART_EN[1], "")]
        response = {"cues": [{"id": i, "zh": DUP_ZH} for i in (1, 2)]}
        with self.assertRaises(translator.TranslationCoherenceError):
            self.translate(cues, response)
        self.assertFalse((self.root / "translated.json").exists())

    def test_translation_rejects_compressed_modifier(self):
        cues = [cue(1, "Swap to a brand new", ""), cue(2, "A new sub agent with a clean context.", "")]
        with self.assertRaises(translator.TranslationCoherenceError):
            self.translate(cues, {"cues": [{"id": 1, "zh": "换上全新的"}, {"id": 2, "zh": "净上下文子 AI 助手"}]})

    def test_translation_preserves_locked_and_manual_text_and_timing(self):
        for flag in ("locked", "manual_override"):
            with self.subTest(flag=flag):
                cues = [cue(1, "My project identifier.", "我的 concept", **{flag: True})]
                before = deepcopy(cues)
                result, llm = self.translate(cues, {"cues": [{"id": 1, "zh": "这是概念"}]})
                self.assertEqual(result[0]["zh_initial"], "我的 concept")
                self.assertEqual(cues, before)
                self.assertEqual(result[0]["start_ms"], before[0]["start_ms"])
                self.assertEqual(result[0]["end_ms"], before[0]["end_ms"])
                self.assertIn("false start", llm.call_args.kwargs["system_prompt"])
                self.assertNotIn("false start", llm.call_args.args[0])

    def test_reflection_rejects_new_adjacent_duplicate(self):
        cues = [cue(1, RESTART_EN[0], "看着还挺"), cue(2, RESTART_EN[1], DUP_ZH)]
        with patch.object(translator, "_call_llm_api", return_value=json.dumps([{"id": i, "zh": DUP_ZH} for i in (1, 2)])):
            with self.assertRaises(translator.TranslationCoherenceError):
                translator.reflect_polish_cues(cues, meta={}, chunk={}, glossary_data={}, out_path=self.root / "p.json", llm_config=CFG)

    def test_extraction_and_enrichment_translate_new_generic_terms(self):
        response = json.dumps({"glossary": {"concept": "concept", "data model": "data model"}})
        with patch.object(translator, "_call_llm_api", return_value=response):
            result = translator.extract_or_load_glossary({}, [], self.root / "glossary.json", llm_config=CFG)
        self.assertEqual(result["glossary"]["data model"], "数据模型")
        decisions = {"decisions": [{"source": "data model", "action": "keep_with_note", "target": "data model", "note": "模型"}]}
        with patch.object(translator, "recall_chunk_term_candidates", return_value=[dict(term="data model", freq=3, signals=[], examples=[])]), \
             patch.object(translator, "_call_llm_api", return_value=json.dumps(decisions)):
            added = translator.enrich_chunk_glossary_before_translate([], meta={}, chunk={}, glossary_data={}, llm_config=CFG)
        self.assertEqual(added[0]["policy"], "translate")
        self.assertEqual(added[0]["target"], "数据模型")
        self.assertEqual(added[0]["note"], "")


class TestGroupCandidateGate(unittest.TestCase):
    def rewrite(self, zhs, *, original=None, flags=None, en=None):
        en = en or RESTART_EN
        group = {"sentence_id": 1, "cues": [dict(id=i + 1, en_clean=e, zh_current=(original or zhs)[i],
                                                   target_syl=12, direction="coherence", **(flags or {})) for i, e in enumerate(en)]}
        before = deepcopy(group)
        with patch.object(translator, "_call_llm_api", return_value=json.dumps([{"id": i + 1, "zh": z} for i, z in enumerate(zhs)])):
            result = translator.batch_rewrite_groups_tier2([group], glossary={}, tier2_config=CFG)
        self.assertEqual(group, before)
        return result

    def test_tier2_rejects_review_duplicate(self):
        self.assertEqual(self.rewrite([DUP_ZH, DUP_ZH]), {})

    def test_tier2_rejects_broken_modifier(self):
        self.assertEqual(self.rewrite(["换上全新的", "净上下文子 AI 助手"], en=["Swap to a brand new", "A new sub agent with a clean context."]), {})

    def test_tier2_preserves_protected_cues_verbatim(self):
        for flag in ("locked", "manual_override"):
            self.assertEqual(self.rewrite(["不要改写这句话"], original=["请原样保留这句话"], flags={flag: True}, en=["Keep this sentence."]),
                             {1: "请原样保留这句话"})

    def test_missing_unknown_and_duplicate_ids_reject_whole_group(self):
        group = {"sentence_id": 1, "cues": [dict(id=i, en_clean="Hello.", zh_current="你好", target_syl=4) for i in (1, 2)]}
        for response in [[{"id": 1, "zh": "你好"}], [{"id": 1, "zh": "你好"}, {"id": 99, "zh": "大家好"}],
                         [{"id": 1, "zh": "你好"}, {"id": 1, "zh": "你好"}, {"id": 2, "zh": "大家好"}]]:
            with patch.object(translator, "_call_llm_api", return_value=json.dumps(response)):
                self.assertEqual(translator.batch_rewrite_groups_tier2([group], glossary={}, tier2_config=CFG), {})

    def test_natural_joint_candidate_is_accepted(self):
        self.assertEqual(self.rewrite(["换一个新子助手", "让它的上下文保持干净"], en=["A new sub agent", "with a clean context."]),
                         {1: "换一个新子助手", 2: "让它的上下文保持干净"})

    def test_group_prompt_contains_review_guidance(self):
        group = {"sentence_id": 1, "cues": [dict(id=1, en_clean="Hello.", zh_current="你好", target_syl=2)]}
        with patch.object(translator, "_call_llm_api", return_value='[{"id":1,"zh":"你好"}]') as llm:
            translator.batch_rewrite_groups_tier2([group], glossary={}, tier2_config=CFG)
        self.assertIn("false start", llm.call_args.kwargs["system_prompt"])
        self.assertIn("data model", llm.call_args.kwargs["system_prompt"])
        self.assertIn("净上下文", llm.call_args.kwargs["system_prompt"])
        self.assertIn("待精修整句组：\n", llm.call_args.args[0])
        self.assertNotIn("false start", llm.call_args.args[0])

    def test_adjacent_candidates_across_batches_are_rejected(self):
        groups = [{"sentence_id": i + 1, "cues": [dict(id=i + 1, en_clean=en, zh_current="原来的完整句子", target_syl=12)]}
                  for i, en in enumerate(RESTART_EN)]
        with patch.object(translator, "_call_llm_api", side_effect=[json.dumps([dict(id=i, zh=DUP_ZH)]) for i in (1, 2)]):
            self.assertEqual(translator.batch_rewrite_groups_tier2(groups, glossary={}, tier2_config=CFG, max_cues_per_batch=1), {})

    def test_nonadjacent_flagged_groups_do_not_become_neighbors(self):
        groups = [{"sentence_id": cid, "cues": [dict(id=cid, en_clean=en, zh_current="原来的完整句子", target_syl=12)]}
                  for cid, en in zip((1, 3), RESTART_EN)]
        with patch.object(translator, "_call_llm_api", return_value=json.dumps([dict(id=i, zh=DUP_ZH) for i in (1, 3)])):
            self.assertEqual(translator.batch_rewrite_groups_tier2(groups, glossary={}, tier2_config=CFG), {1: DUP_ZH, 3: DUP_ZH})


class TestDubbingAudit(unittest.TestCase):
    def test_cross_group_duplicates_are_audited_and_manual_cues_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "speech.wav"
            with wave.open(str(wav), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(48000)
                out.writeframes(b"\0\0" * 48000)
            adapter = unittest.mock.Mock(provider_name="offline")
            adapter.synthesize_batch.side_effect = lambda texts, *a, **kw: {t: dubber.TTSResult(wav, 1000, 0) for t in texts}
            cues = [cue(1, RESTART_EN[0], DUP_ZH, manual_override=True), cue(2, RESTART_EN[1], DUP_ZH)]
            cues[1]["sentence_id"] = 2
            before = deepcopy(cues)
            with patch.object(dubber, "get_tts_adapter", return_value=adapter):
                result, _ = dubber.sync_cues_and_assemble(cues, chunk_dir=root, chunk_duration_ms=2400, glossary={}, max_rewrites=0)
            self.assertEqual(cues, before)
            self.assertTrue(result[0]["manual_override"])
            self.assertEqual(result[0]["final_zh"], DUP_ZH)
            self.assertFalse(result[1]["group_coherence_ok"])
            self.assertTrue(result[1]["needs_review"])


class TestPublishExpressions(unittest.TestCase):
    def setUp(self):
        self.data = {"revision": 3, "glossary": {"smart zone": "智能区", "dumb zone": "变笨区", "data model": "数据模型"}}
        self.table = build_publish_expression_table(self.data)

    def test_table_is_deterministic_and_does_not_mutate_legacy_data(self):
        before = deepcopy(self.data)
        reverse = deepcopy(self.data)
        reverse["glossary"] = dict(reversed(list(reverse["glossary"].items())))
        self.assertEqual(self.table, build_publish_expression_table(reverse))
        self.assertEqual(self.data, before)
        self.assertEqual(self.table["glossary_revision"], 3)

    def test_review_zone_variants_align_across_package(self):
        metadata = {"description": "聪明区/傻瓜区", "chapters": [{"title": "聪明区控温", "start_ms": 2420000}]}
        before = deepcopy(metadata)
        aligned = canonicalize_publish_metadata(metadata, self.table)
        self.assertEqual(aligned["metadata"]["description"], "智能区/变笨区")
        self.assertEqual(aligned["metadata"]["chapters"][0]["title"], "智能区控温")
        self.assertEqual(len(aligned["issues"]), 3)
        self.assertEqual(metadata, before)
        self.assertEqual(canonicalize_publish_metadata(aligned["metadata"], self.table)["issues"], [])
        self.assertEqual(align_publish_text("智能区和变笨区", self.table)["issues"], [])

    def test_either_job_naming_choice_is_authoritative(self):
        data = {"glossary": {"smart zone": "聪明区", "dumb zone": "傻瓜区"}}
        self.assertEqual(align_publish_text("智能区和变笨区", build_publish_expression_table(data))["text"], "聪明区和傻瓜区")

    def test_explicit_aliases_and_conflicts_project_to_table(self):
        data = {"term_entries": {"smart zone": {"target": "智能区", "policy": "translate", "zh_aliases": ["聪慧区"]}},
                "term_conflicts": [{"source": "smart zone", "conflicting_target": "智慧区"}]}
        before = deepcopy(data)
        self.assertEqual(align_publish_text("聪慧区和智慧区", build_publish_expression_table(data))["text"], "智能区和智能区")
        self.assertEqual(data, before)

    def test_ambiguous_alias_is_reported_and_not_replaced(self):
        data = {"term_entries": {"one": {"target": "甲区", "policy": "translate", "zh_aliases": ["旧区"]},
                                 "two": {"target": "乙区", "policy": "translate", "zh_aliases": ["旧区"]}}}
        result = align_publish_text("旧区", build_publish_expression_table(data))
        self.assertEqual(result["text"], "旧区")
        self.assertEqual(result["issues"][0]["type"], "ambiguous_expression")

    def test_literal_and_keep_terms_are_not_canonicalized(self):
        result = align_publish_text("`data model` /data-model dataModel data_model data-model src/concept.py 数据模型", self.table)
        self.assertEqual(result["issues"], [])
        table = build_publish_expression_table({"glossary": {"concept": "concept"}})
        self.assertEqual(align_publish_text("完整 concept", table)["issues"], [])

    def test_validation_reports_subtitle_drift_without_changing_text(self):
        result = align_publish_text("聪明区和傻瓜区", self.table, normalize=False)
        self.assertEqual(result["text"], "聪明区和傻瓜区")
        self.assertEqual(len(result["issues"]), 2)

    def test_spoken_text_gate_uses_publish_expression_aliases(self):
        ok, issues = translator.check_group_terminology(["The smart zone and dumb zone"],
                                                       ["智能区和变笨区，也叫聪明区和傻瓜区"], self.data)
        self.assertFalse(ok)
        self.assertTrue(any(i.startswith("term_drift:smart zone") for i in issues))
        with self.assertRaises(translator.TranslationCoherenceError):
            translator.validate_translation_cues([cue(1, "smart zone", "聪明区控温")], self.data)

    def test_metadata_export_excludes_internal_source_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "meta.json", {"title": "smart zone", "source": "private-source", "api_key": "synthetic-fixture"})
            result = export_publish_package(root, [])
            self.assertEqual(result["metadata"], {"title": "smart zone"})

    def test_longest_term_wins_without_replacement_cascade(self):
        table = build_publish_expression_table({"glossary": {"model": "模型", "data model": "数据模型"}})
        result = align_publish_text("data model", table)
        self.assertEqual(result["text"], "数据模型")
        self.assertEqual(sum(i["type"] == "expression_drift" for i in result["issues"]), 1)

    def test_stitch_exports_canonical_metadata_and_audits_actual_synced_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / "glossary.json", self.data)
            write_json(root / "publish_metadata.json", {"description": "聪明区/傻瓜区", "chapters": [{"title": "聪明区控温"}]})
            write_json(root / "chunks.json", [
                {"chunk_id": "chunk_000", "source_start_ms": 0, "source_end_ms": 1000},
                {"chunk_id": "chunk_001", "source_start_ms": 1000, "source_end_ms": 2000}])
            chunk = root / "chunks" / "chunk_000"
            chunk.mkdir(parents=True)
            (chunk / "output_dub_sub.mp4").touch()
            write_json(chunk / "synced_cues.json", [{"id": 1, "final_zh": "聪明区和傻瓜区"}])
            write_json(chunk / "cues_editable.json", [{"id": 1, "zh": "智能区和变笨区"}])
            with patch.object(media, "run_cmd"), patch.object(media, "ffprobe_media", return_value={}):
                media.stitch_chunks(root)
            package = read_json(root / "publish_package.json")
            self.assertEqual(package["metadata"]["description"], "智能区/变笨区")
            self.assertEqual(package["checked_cues"], 1)
            self.assertEqual(len(package["subtitle_dubbing_issues"]), 2)
            self.assertFalse(package["consistent"])
            self.assertTrue(package["validation_complete"])
            self.assertEqual(package["stitched_chunks"], ["chunk_000"])
            report = read_json(root / "stitch_report.json")
            self.assertEqual(report["missing_chunks"], ["chunk_001"])
            args = argparse.Namespace(jobs_dir=str(root.parent), job=root.name, clean=False, bilingual=False)
            with patch.object(cli, "stitch_chunks", return_value=root / "out.mp4"):
                result = cli.cmd_stitch(args)
            self.assertEqual(result["publish_package"], str(root / "publish_package.json"))
            self.assertFalse(result["publish_consistent"])

    def test_legacy_missing_metadata_and_cues_reports_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = export_publish_package(Path(tmp), ["chunk_000"])
            self.assertFalse(result["validation_complete"])
            self.assertEqual(result["unavailable_cue_chunks"], ["chunk_000"])


if __name__ == "__main__":
    unittest.main()
