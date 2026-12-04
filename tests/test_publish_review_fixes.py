"""Regression coverage for the independent review of the publish/coherence fixes."""

from __future__ import annotations

from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import media, publish, translator
from yt2bili_proto.config import LLMConfig
from yt2bili_proto.utils import read_json, write_json

CFG = LLMConfig(base_url="https://example.invalid/v1/chat/completions", model="offline-fixture")
PARAPHRASE_EN = ["I completely agree.", "I agree completely."]
RESTART_EN = ["This is pretty um", "This is pretty similar to what I was imagining here."]
DUP_ZH = "这个观点我完全赞同"
BROKEN_ZH = "净上下文子 AI 助手"


def make_cue(cid: int, en: str, zh: str, **extra) -> dict:
    return dict(id=cid, sentence_id=cid, text_en=en, en_clean=en, zh_initial=zh,
                start_ms=(cid - 1) * 1200, end_ms=cid * 1200, **extra)


class TestFatalAdjacentScope(unittest.TestCase):
    def test_complete_paraphrased_repetition_is_not_an_error(self):
        self.assertTrue(translator.check_adjacent_cue_coherence(PARAPHRASE_EN, [DUP_ZH] * 2)[0])
        translator.validate_translation_cues([make_cue(i + 1, en, DUP_ZH) for i, en in enumerate(PARAPHRASE_EN)])

    def test_complete_paraphrases_survive_translation_and_reflection(self):
        with tempfile.TemporaryDirectory() as tmp:
            cues = [make_cue(i + 1, en, DUP_ZH) for i, en in enumerate(PARAPHRASE_EN)]
            response = [{"id": i + 1, "zh": DUP_ZH} for i in range(2)]
            with patch.object(translator, "_call_llm_api", return_value=json.dumps(response)):
                translated = translator.translate_cues_in_blocks(
                    cues, meta={}, chunk={}, glossary_data={}, out_path=Path(tmp) / "t.json", llm_config=CFG)
                polished = translator.reflect_polish_cues(
                    translated, meta={}, chunk={}, glossary_data={}, out_path=Path(tmp) / "p.json", llm_config=CFG)
            self.assertEqual([c["zh_initial"] for c in polished], [DUP_ZH] * 2)

    def test_hesitation_and_punctuationless_restart_remain_fatal(self):
        for first in (RESTART_EN[0], "This is pretty"):
            with self.subTest(first=first):
                self.assertFalse(translator.check_adjacent_cue_coherence([first, RESTART_EN[1]], [DUP_ZH] * 2)[0])
                with self.assertRaises(translator.TranslationCoherenceError):
                    translator.validate_translation_cues([make_cue(1, first, DUP_ZH), make_cue(2, RESTART_EN[1], DUP_ZH)])

    def test_previous_single_cue_defect_does_not_poison_clean_next_chunk(self):
        current = [make_cue(1, "Then we start.", "接下来我们开始")]
        previous = make_cue(9, "A new sub agent with a clean context.", BROKEN_ZH)
        before = deepcopy(previous)
        translator.validate_translation_cues(current, previous_cue=previous)
        self.assertEqual(previous, before)

    def test_current_single_cue_defect_is_still_fatal_with_previous_context(self):
        with self.assertRaises(translator.TranslationCoherenceError):
            translator.validate_translation_cues([make_cue(1, "A new sub agent.", BROKEN_ZH)],
                                                previous_cue=make_cue(9, "Then we start.", "接下来我们开始"))

    def test_protected_current_cue_and_immutable_history_do_not_abort(self):
        for flag in ("locked", "manual_override"):
            current = [make_cue(1, RESTART_EN[1], DUP_ZH, **{flag: True})]
            translator.validate_translation_cues(current, previous_cue=make_cue(9, RESTART_EN[0], DUP_ZH))

    def test_single_protected_defect_is_preserved_without_abort(self):
        for flag in ("locked", "manual_override"):
            for broken_position in (0, 1):
                with self.subTest(flag=flag, position=broken_position):
                    cues = [make_cue(1, "A new sub agent.", "换一个新子助手"),
                            make_cue(2, "Then we start.", "接下来我们开始")]
                    cues[broken_position][flag] = True
                    cues[broken_position]["zh_initial"] = BROKEN_ZH
                    before = deepcopy(cues)
                    translator.validate_translation_cues(cues)
                    self.assertEqual(cues, before)

    def test_two_protected_restart_cues_do_not_abort(self):
        for flags in (("locked", "locked"), ("manual_override", "manual_override"), ("locked", "manual_override")):
            with self.subTest(flags=flags):
                cues = [make_cue(i + 1, en, DUP_ZH, **{flags[i]: True}) for i, en in enumerate(RESTART_EN)]
                before = deepcopy(cues)
                translator.validate_translation_cues(cues)
                self.assertEqual(cues, before)

    def test_mixed_protected_automatic_restart_pair_remains_fatal(self):
        for locked_position in (0, 1):
            cues = [make_cue(i + 1, en, DUP_ZH) for i, en in enumerate(RESTART_EN)]
            cues[locked_position]["locked"] = True
            with self.assertRaises(translator.TranslationCoherenceError):
                translator.validate_translation_cues(cues)

    def test_translation_and_reflection_keep_protected_defects_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp:
            for flag in ("locked", "manual_override"):
                for zhs, en in (([BROKEN_ZH], ["A new sub agent."]), ([DUP_ZH] * 2, RESTART_EN)):
                    with self.subTest(flag=flag, zhs=zhs):
                        cues = [make_cue(i + 1, e, zhs[i], **{flag: True}) for i, e in enumerate(en)]
                        before = deepcopy(cues)
                        response = [{"id": i + 1, "zh": "这是自动生成的另一种说法"} for i in range(len(cues))]
                        with patch.object(translator, "_call_llm_api", return_value=json.dumps(response)):
                            translated = translator.translate_cues_in_blocks(
                                cues, meta={}, chunk={}, glossary_data={}, out_path=Path(tmp) / "t.json", llm_config=CFG)
                            polished = translator.reflect_polish_cues(
                                translated, meta={}, chunk={}, glossary_data={}, out_path=Path(tmp) / "p.json", llm_config=CFG)
                        self.assertEqual([c["zh_initial"] for c in polished], zhs)
                        self.assertEqual(cues, before)


class PublishArtifactTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.chunk = self.root / "chunks" / "chunk_000"
        self.chunk.mkdir(parents=True)
        self.valid_glossary = {"glossary": {"smart zone": "智能区"}}
        self.valid_metadata = {"title": "聪明区", "chapters": [{"title": "聪明区控温"}]}
        self.valid_cues = [{"id": 1, "final_zh": "保持在智能区"}]
        self.seed()

    def seed(self):
        write_json(self.root / "glossary.json", self.valid_glossary)
        write_json(self.root / "publish_metadata.json", self.valid_metadata)
        write_json(self.root / "meta.json", {"title": "聪明区后备标题"})
        write_json(self.chunk / "synced_cues.json", self.valid_cues)
        write_json(self.chunk / "sync_report.json", {"config": {"bgm_mode": "none"}, "cues": self.valid_cues})

    def export(self):
        return publish.export_publish_package(self.root, ["chunk_000"])

    def assert_corrupt(self, result, artifact):
        self.assertFalse(result["validation_complete"])
        self.assertFalse(result["consistent"])
        self.assertTrue(any(error["artifact"] == artifact for error in result["artifact_errors"]))
        self.assertEqual(read_json(self.root / "publish_package.json"), result)


class TestOptionalArtifactErrors(PublishArtifactTestCase):
    def test_top_level_parse_and_shape_errors_are_reported_per_artifact(self):
        artifacts = ("glossary.json", "publish_metadata.json", "meta.json", "chunks/chunk_000/synced_cues.json", "chunks/chunk_000/sync_report.json")
        for artifact in artifacts:
            malformed = ('{"truncated":', "null", '"unexpected"')
            if not artifact.endswith("synced_cues.json"):
                malformed += ("[]",)
            for raw in malformed:
                with self.subTest(artifact=artifact, raw=raw):
                    self.seed()
                    if artifact == "meta.json":
                        (self.root / "publish_metadata.json").unlink()
                    (self.root / artifact).write_text(raw, encoding="utf-8")
                    self.assert_corrupt(self.export(), artifact)

    def test_invalid_cue_and_chapter_items_or_container_shapes_are_errors(self):
        for artifact, payloads in [
            ("publish_metadata.json", [{"chapters": [None]}, {"chapters": ["bad"]}, {"chapters": {}}, {"chapters": "bad"}]),
            ("chunks/chunk_000/synced_cues.json", [[None], ["bad"], {"cues": {}}, {"cues": "bad"}, {"cues": None}]),
            ("chunks/chunk_000/sync_report.json", [{"cues": [None]}, {"cues": ["bad"]}, {"cues": {}}, {"config": "bad"}]),
        ]:
            for payload in payloads:
                with self.subTest(artifact=artifact, payload=payload):
                    self.seed()
                    write_json(self.root / artifact, payload)
                    self.assert_corrupt(self.export(), artifact)

    def test_corrupt_publish_metadata_falls_back_without_hiding_error(self):
        (self.root / "publish_metadata.json").write_text("{", encoding="utf-8")
        result = self.export()
        self.assert_corrupt(result, "publish_metadata.json")
        self.assertEqual(result["metadata_source"], "meta.json")
        self.assertEqual(result["metadata"]["title"], "智能区后备标题")

    def test_corrupt_synced_cues_fall_back_without_hiding_error(self):
        (self.chunk / "synced_cues.json").write_text("{", encoding="utf-8")
        result = self.export()
        self.assert_corrupt(result, "chunks/chunk_000/synced_cues.json")
        self.assertEqual(result["checked_cues"], 1)

    def test_nested_glossary_shapes_are_errors(self):
        for payload in ({"glossary": []}, {"term_entries": []}, {"term_entries": {"smart zone": None}},
                        {"term_entries": {"smart zone": {"target": "智能区", "aliases": "bad"}}},
                        {"term_conflicts": ["bad"]}, {"revision": "bad"}):
            with self.subTest(payload=payload):
                write_json(self.root / "glossary.json", payload)
                self.assert_corrupt(self.export(), "glossary.json")

    def test_read_error_is_recorded_without_leaking_exception_contents(self):
        original = publish.read_json

        def read(path):
            if path.name == "glossary.json":
                raise PermissionError("sensitive fixture detail")
            return original(path)

        with patch.object(publish, "read_json", side_effect=read):
            result = self.export()
        self.assert_corrupt(result, "glossary.json")
        self.assertNotIn("sensitive fixture detail", json.dumps(result))

    def test_multiple_corrupt_artifacts_are_independently_reported(self):
        for path in (self.root / "glossary.json", self.root / "publish_metadata.json", self.chunk / "synced_cues.json", self.chunk / "sync_report.json"):
            path.write_text("{", encoding="utf-8")
        result = self.export()
        self.assertEqual({e["artifact"] for e in result["artifact_errors"]},
                         {"glossary.json", "publish_metadata.json", "chunks/chunk_000/synced_cues.json", "chunks/chunk_000/sync_report.json"})
        self.assertFalse(result["consistent"])


class TestStitchOptionalFailure(PublishArtifactTestCase):
    def stitch(self):
        write_json(self.root / "chunks.json", [{"chunk_id": "chunk_000"}])
        (self.chunk / "output_dub_sub.mp4").write_bytes(b"video fixture")
        write_json(self.root / "stitch_report.json", {"stale": True})

        def render(command, **kwargs):
            Path(command[-1]).write_bytes(b"stitched video fixture")

        with patch.object(media, "run_cmd", side_effect=render), patch.object(media, "ffprobe_media", return_value={}):
            output = media.stitch_chunks(self.root)
        self.assertEqual(output.read_bytes(), b"stitched video fixture")
        report = read_json(self.root / "stitch_report.json")
        self.assertNotIn("stale", report)
        return report

    def test_corrupt_optional_artifacts_do_not_break_stitch_or_report(self):
        for artifact in ("glossary.json", "publish_metadata.json", "meta.json", "chunks/chunk_000/synced_cues.json", "chunks/chunk_000/sync_report.json"):
            with self.subTest(artifact=artifact):
                self.seed()
                if artifact == "meta.json":
                    (self.root / "publish_metadata.json").unlink()
                (self.root / artifact).write_text("{", encoding="utf-8")
                report = self.stitch()
                self.assertFalse(report["publish_consistent"])
                self.assertFalse(report["publish_validation_complete"])
                self.assert_corrupt(read_json(Path(report["publish_package"])), artifact)
                if artifact.endswith("sync_report.json"):
                    self.assertTrue(report["bgm_artifact_errors"])

    def test_wrong_shape_sync_reports_do_not_abort_before_render(self):
        for payload in (None, [], "bad", {"config": None}, {"config": "bad"}, {"cues": [None]}):
            with self.subTest(payload=payload):
                write_json(self.chunk / "sync_report.json", payload)
                report = self.stitch()
                self.assertTrue(report["bgm_artifact_errors"])
                self.assertFalse(report["publish_consistent"])
                self.assertFalse(report["publish_validation_complete"])

    def test_export_failure_never_references_stale_package(self):
        stale = {"stale": True, "consistent": True}
        for failure in (OSError("fixture error"), RuntimeError("fixture error")):
            with self.subTest(failure=type(failure).__name__):
                write_json(self.root / "publish_package.json", stale)
                with patch.object(media, "export_publish_package", side_effect=failure):
                    report = self.stitch()
                self.assertIsNone(report["publish_package"])
                self.assertFalse(report["publish_consistent"])
                self.assertFalse(report["publish_validation_complete"])
                self.assertIsNotNone(report["publish_export_error"])
                self.assertEqual(read_json(self.root / "publish_package.json"), stale)

    def test_unexpected_export_return_shape_cannot_leave_positive_flags(self):
        for payload in (None, {"consistent": True}):
            with self.subTest(payload=payload):
                with patch.object(media, "export_publish_package", return_value=payload):
                    report = self.stitch()
                self.assertIsNone(report["publish_package"])
                self.assertFalse(report["publish_consistent"])
                self.assertFalse(report["publish_validation_complete"])
                self.assertIsNotNone(report["publish_export_error"])

    def test_package_write_error_preserves_video_and_fresh_stitch_report(self):
        original = publish.write_json

        def write(path, payload):
            if path.name == "publish_package.json":
                raise PermissionError("fixture error")
            return original(path, payload)

        with patch.object(publish, "write_json", side_effect=write):
            report = self.stitch()
        self.assertIsNone(report["publish_package"])
        self.assertFalse(report["publish_consistent"])
        self.assertFalse(report["publish_validation_complete"])

    def test_malformed_subtitle_variant_fields_do_not_crash_or_certify_bilingual(self):
        from yt2bili_proto.subtitle_variants import chunk_output_for_variant, subtitle_variant_from_report

        (self.chunk / "output_dub_sub.mp4").write_bytes(b"video fixture")
        for payload in (
            {"subtitle_variant": "bogus", "bilingual": True},
            {"subtitle_variant": ["bad"], "bilingual": True},
            {"subtitle_variants": [{}], "bilingual": False},
        ):
            with self.subTest(payload=payload):
                write_json(self.chunk / "sync_report.json", payload)
                self.assertEqual(chunk_output_for_variant(self.chunk, "zh_single"), self.chunk / "output_dub_sub.mp4")
                self.assertIsNone(chunk_output_for_variant(self.chunk, "bilingual"))
        with self.assertRaises(ValueError):
            subtitle_variant_from_report({"subtitle_variant": ["bad"]})
        with self.assertRaises(ValueError):
            chunk_output_for_variant(self.chunk, "zh_single", report={"subtitle_variant": "bogus"})

    def test_protected_cues_skip_tier1_terminology_auto_repair(self):
        cues = [
            {
                "id": 0,
                "sentence_id": 0,
                "start_ms": 0,
                "end_ms": 2000,
                "text_en": "Keep the concept intact.",
                "zh_initial": "保留 concept 原文。",
                "locked": True,
            },
        ]
        response = '{"cues":[{"id":0,"en_clean":"Keep the concept intact.","zh":"保留 concept 原文。"}]}'
        with patch.object(translator, "_call_llm_api", return_value=response) as mocked_llm, \
             patch.object(translator, "_repair_tier1_group_terminology") as mocked_repair:
            out = translator.translate_cues_in_blocks(
                cues,
                meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo"},
                glossary_data={"glossary": {"concept": "概念"}, "term_entries": {}},
                out_path=self.root / "translated.json",
                llm_config=translator.LLMConfig(base_url="https://api.example.com/v1", api_key="k", model="m"),
            )
        mocked_repair.assert_not_called()
        self.assertEqual(mocked_llm.call_count, 1)
        self.assertEqual(out[0]["zh_initial"], "保留 concept 原文。")
        self.assertNotIn("tier1_term_repaired", out[0])


if __name__ == "__main__":
    unittest.main()
