"""Unit tests for yt2bili-proto v0.5.1 full-video readiness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from yt2bili_proto import cli, media, render, translator


class TestAdaptiveBoundaryExpansion(unittest.TestCase):
    def test_stage2_widened_probe_upgrades_needs_review_to_safe_sentence_end(self) -> None:
        # Model real b09: no sentence end within ±3.8s of hint_ms=1689476,
        # while a clean sentence end ("React.") + silence valley exists at +5.5s (1694976ms).
        chunks = [
            {
                "chunk_index": 9,
                "chunk_id": "chunk_009",
                "title": "Part 1",
                "source_start_ms": 1_535_620,
                "source_end_ms": 1_689_476,
                "duration_ms": 153_856,
            },
            {
                "chunk_index": 10,
                "chunk_id": "chunk_010",
                "title": "Part 2",
                "source_start_ms": 1_689_476,
                "source_end_ms": 1_843_442,
                "duration_ms": 153_966,
            },
        ]

        def _fake_probe(wav_path: Path, **kwargs):
            name = wav_path.stem
            # Stage-1 window (~9s): 1684976..1693976 (continuous clause, no period)
            if "1684976_1693976" in name:
                words = [
                    {"word": "calling", "start_ms": 400, "end_ms": 800},
                    {"word": "them", "start_ms": 820, "end_ms": 1100},
                    {"word": "raw", "start_ms": 1120, "end_ms": 1500},
                    {"word": "components", "start_ms": 1520, "end_ms": 2200},
                    {"word": "means", "start_ms": 2250, "end_ms": 2650},
                    {"word": "they", "start_ms": 2680, "end_ms": 2950},
                    {"word": "actually", "start_ms": 2980, "end_ms": 3500},
                    {"word": "bump", "start_ms": 3520, "end_ms": 4100},
                    {"word": "against", "start_ms": 4120, "end_ms": 4800},
                    {"word": "React", "start_ms": 4820, "end_ms": 5600},
                    {"word": "concepts", "start_ms": 5620, "end_ms": 6500},
                ]
                return {
                    "engine": "parakeet",
                    "duration_ms": 9000,
                    "words": words,
                    "protected_cuts": [1, 4, 6, 8],
                    "rms_db_10ms": [-18.0] * 900,
                }
            # Stage-2 window (~18s): 1680476..1698476, sentence end at rel 14450ms -> abs 1694926ms (+5.45s)
            words = [
                {"word": "bump", "start_ms": 8200, "end_ms": 8700},
                {"word": "against", "start_ms": 8720, "end_ms": 9200},
                {"word": "concepts", "start_ms": 12000, "end_ms": 13600},
                {"word": "in", "start_ms": 13620, "end_ms": 13900},
                {"word": "React.", "start_ms": 13920, "end_ms": 14450},
                {"word": "So", "start_ms": 14650, "end_ms": 14950},
                {"word": "next", "start_ms": 14980, "end_ms": 15400},
            ]
            rms = [-18.0] * 1800
            for idx in range(1446, 1464):
                rms[idx] = -58.0
            return {
                "engine": "parakeet",
                "duration_ms": 18000,
                "words": words,
                "protected_cuts": [],
                "rms_db_10ms": rms,
            }

        def _fake_run_cmd(cmd, **kwargs):
            # Last arg is probe_wav output path
            out_wav = Path(cmd[-1])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(b"RIFF" + b"\x00" * 2000)
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            full_audio = job_dir / "full_audio.m4a"
            full_audio.write_bytes(b"audio" * 500)

            with (
                mock.patch("yt2bili_proto.media.run_cmd", side_effect=_fake_run_cmd),
                mock.patch("yt2bili_proto.asr.probe_boundary_window", side_effect=_fake_probe),
            ):
                updated, report = media.refine_chunk_boundaries_with_asr(
                    chunks,
                    full_audio_path=full_audio,
                    job_dir=job_dir,
                    min_chunk_ms=20_000,
                )

            self.assertEqual(len(report), 1)
            entry = report[0]
            self.assertEqual(entry["status"], "safe_sentence_end")
            self.assertEqual(entry["search_stage"], 2)
            self.assertEqual(entry["search_radius_ms"], 8000)
            self.assertGreater(entry["delta_ms"], 3800)
            self.assertLessEqual(entry["delta_ms"], 8000)
            # Gapless zero-overlap invariant
            self.assertEqual(updated[0]["source_end_ms"], updated[1]["source_start_ms"])
            self.assertEqual(updated[0]["source_end_ms"], entry["selected_ms"])
            self.assertGreaterEqual(updated[0]["duration_ms"], 20_000)
            self.assertGreaterEqual(updated[1]["duration_ms"], 20_000)

    def test_stage2_respects_min_chunk_ms_bounds(self) -> None:
        # Right chunk is only 24s long; with min_chunk_ms=20_000, shift right is clamped at +4_000ms.
        chunks = [
            {
                "chunk_index": 0,
                "chunk_id": "chunk_000",
                "title": "Left",
                "source_start_ms": 0,
                "source_end_ms": 60_000,
                "duration_ms": 60_000,
            },
            {
                "chunk_index": 1,
                "chunk_id": "chunk_001",
                "title": "Short Right",
                "source_start_ms": 60_000,
                "source_end_ms": 84_000,
                "duration_ms": 24_000,
            },
        ]

        def _fake_probe(wav_path: Path, **kwargs):
            name = wav_path.stem
            if "55500_64500" in name:
                return {
                    "engine": "parakeet",
                    "duration_ms": 9000,
                    "words": [
                        {"word": "still", "start_ms": 2000, "end_ms": 2400},
                        {"word": "talking", "start_ms": 2420, "end_ms": 3000},
                        {"word": "here", "start_ms": 3020, "end_ms": 3500},
                    ],
                    "protected_cuts": [1],
                    "rms_db_10ms": [-18.0] * 900,
                }
            # Stage-2 has a sentence end at +3950ms (within hi_ms=64000) and another at +6500ms (out of bounds!)
            rms = [-18.0] * 1800
            for idx in range(1293, 1300):
                rms[idx] = -56.0
            for idx in range(1552, 1560):
                rms[idx] = -60.0
            return {
                "engine": "parakeet",
                "duration_ms": 18000,
                "words": [
                    {"word": "mid", "start_ms": 11000, "end_ms": 11400},
                    {"word": "clause", "start_ms": 11420, "end_ms": 12000},
                    {"word": "done.", "start_ms": 12050, "end_ms": 12920},  # abs = 51000+12920 = 63920 <= 64000
                    {"word": "Next", "start_ms": 13000, "end_ms": 13500},
                    {"word": "later.", "start_ms": 15000, "end_ms": 15500},  # abs = 66500 > hi_ms 64000
                    {"word": "Tail", "start_ms": 15600, "end_ms": 16000},
                ],
                "protected_cuts": [],
                "rms_db_10ms": rms,
            }

        def _fake_run_cmd(cmd, **kwargs):
            out_wav = Path(cmd[-1])
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(b"RIFF" + b"\x00" * 2000)
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with tempfile.TemporaryDirectory() as td:
            job_dir = Path(td)
            full_audio = job_dir / "full_audio.m4a"
            full_audio.write_bytes(b"audio" * 500)
            with (
                mock.patch("yt2bili_proto.media.run_cmd", side_effect=_fake_run_cmd),
                mock.patch("yt2bili_proto.asr.probe_boundary_window", side_effect=_fake_probe),
            ):
                updated, report = media.refine_chunk_boundaries_with_asr(
                    chunks,
                    full_audio_path=full_audio,
                    job_dir=job_dir,
                    min_chunk_ms=20_000,
                )

            self.assertEqual(report[0]["status"], "safe_sentence_end")
            self.assertLessEqual(updated[0]["source_end_ms"], 64_000)
            self.assertGreaterEqual(updated[1]["duration_ms"], 20_000)
            self.assertEqual(updated[0]["source_end_ms"], updated[1]["source_start_ms"])


class TestGlobalPass0AndProjection(unittest.TestCase):
    def test_global_recall_ranks_cross_chunk_terms_collapses_variants_and_freezes(self) -> None:
        chunks_cues = [
            (
                {"chunk_index": 0, "chunk_id": "chunk_000"},
                [
                    {"id": 1, "text_en": "Every diagram has a diagram snapshot stored in glossary.md."},
                    {"id": 2, "text_en": "Random banana word once here."},
                ],
            ),
            (
                {"chunk_index": 1, "chunk_id": "chunk_001"},
                [
                    {"id": 1, "text_en": "We compare diagrams and diagram snapshots across prototypes."},
                ],
            ),
            (
                {"chunk_index": 2, "chunk_id": "chunk_002"},
                [
                    {"id": 1, "text_en": "Let's prototype another diagram inside glossary.md."},
                ],
            ),
        ]

        cands = translator.recall_global_term_candidates(chunks_cues, max_candidates=24)
        keys = [c["key"] for c in cands]
        self.assertIn("diagram snapshot", keys)
        self.assertIn("glossary.md", keys)
        self.assertIn("diagram", keys)
        self.assertIn("prototype", keys)
        self.assertNotIn("banana", keys)
        # "diagram snapshots" and "diagram snapshot" collapse into one canonical key
        self.assertEqual(keys.count("diagram snapshot"), 1)

        with tempfile.TemporaryDirectory() as td:
            gpath = Path(td) / "glossary.json"
            llm_reply = json.dumps(
                {
                    "domain": "软件工程",
                    "style": "自然技术分享",
                    "decisions": [
                        {
                            "source": "diagram",
                            "action": "keep_with_note",
                            "target": "diagram",
                            "note": "可视化设计图对象",
                            "status": "confirmed",
                        },
                        {
                            "source": "prototype",
                            "action": "translate",
                            "target": "原型",
                            "strictness": "soft",
                            "status": "confirmed",
                        },
                    ],
                },
                ensure_ascii=False,
            )
            with mock.patch("yt2bili_proto.translator._call_llm_api", return_value=llm_reply) as mock_llm:
                gd = translator.build_global_pass0_glossary(
                    chunks_cues,
                    meta={"video_id": "vid1", "title": "Test", "chapters": []},
                    glossary_path=gpath,
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="test-m"),
                )
                self.assertEqual(mock_llm.call_count, 1)
                self.assertEqual(gd["scope"], "global_pass0")
                self.assertTrue(gd["frozen"])
                self.assertEqual(gd["frozen_range"]["from_chunk"], 0)
                self.assertEqual(gd["frozen_range"]["to_chunk"], 2)
                self.assertTrue(translator.is_glossary_frozen_for_range(gd, [c[0] for c in chunks_cues]))

                # Subsequent per-chunk enrichment & living glossary merge MUST be no-ops while frozen
                added = translator.enrich_chunk_glossary_before_translate(
                    [{"id": 1, "text_en": "New term foo bar baz."}],
                    meta={"title": "Test"},
                    chunk={"chunk_id": "chunk_001", "title": "C1"},
                    glossary_data=gd,
                    glossary_path=gpath,
                )
                self.assertEqual(added, [])
                self.assertEqual(mock_llm.call_count, 1)

                merged = translator.merge_living_glossary(gpath, gd, {"newcomer": "新人"}, chunk_id="chunk_001")
                self.assertEqual(merged, [])
                self.assertNotIn("newcomer", gd["glossary"])

                # Re-running build_global_pass0_glossary without force reuses frozen glossary.json with 0 LLM calls
                gd_reused = translator.build_global_pass0_glossary(
                    chunks_cues,
                    meta={"video_id": "vid1", "title": "Test", "chapters": []},
                    glossary_path=gpath,
                )
                self.assertEqual(mock_llm.call_count, 1)
                self.assertTrue(gd_reused["frozen"])

    def test_scoped_term_projection_filters_60_term_glossary_to_only_matched(self) -> None:
        glossary = {f"term{i:02d}": f"术语{i:02d}" for i in range(58)}
        glossary["diagram"] = "diagram"
        glossary["thumbnail"] = "封面图"
        term_entries = {
            k: {
                "source": k,
                "target": v,
                "policy": "keep_with_note" if k == "diagram" else "translate",
                "note": "可视化设计图" if k == "diagram" else "",
                "status": "confirmed",
            }
            for k, v in glossary.items()
        }
        gd = translator.ensure_glossary_schema({"glossary": glossary, "term_entries": term_entries})

        formatted = translator.format_glossary_for_text(
            "Let's update this diagram for the thumbnail.",
            gd,
        )
        self.assertIn("diagram -> diagram", formatted)
        self.assertIn("thumbnail -> 封面图", formatted)
        for i in range(58):
            self.assertNotIn(f"term{i:02d}", formatted)

        # Verify translate_cues_in_blocks and reflect_polish_cues also project only matched terms into prompts
        cues = [{"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2200, "base_window_ms": 2200, "text_en": "Update the diagram for this thumbnail."}]
        seen_prompts: list[str] = []

        def _capture_llm(prompt: str, **kwargs):
            seen_prompts.append(prompt)
            if kwargs.get("stage") == "translate_budgeted":
                return json.dumps({"summary": "总结", "cues": [{"id": 1, "en": "Update the diagram for this thumbnail.", "zh": "更新封面图里的 diagram。"}]}, ensure_ascii=False)
            return json.dumps([{"id": 1, "zh": "更新一下封面图里的 diagram。"}], ensure_ascii=False)

        with tempfile.TemporaryDirectory() as td:
            gd["frozen"] = True
            gd["scope"] = "global_pass0"
            cfg = translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="test-m")
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_capture_llm):
                tc = translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "T"},
                    chunk={"chunk_id": "chunk_000", "title": "C0"},
                    glossary_data=gd,
                    out_path=Path(td) / "t.json",
                    llm_config=cfg,
                )
                translator.reflect_polish_cues(
                    tc,
                    meta={"title": "T"},
                    chunk={"chunk_id": "chunk_000", "title": "C0"},
                    glossary_data=gd,
                    out_path=Path(td) / "p.json",
                    llm_config=cfg,
                )
                # Mutating glossary invalidates translation cache key cleanly
                gd["glossary"]["diagram"] = "diagram"
                gd["term_entries"]["thumbnail"]["target"] = "缩略图"
                gd["glossary"]["thumbnail"] = "缩略图"
                gd["revision"] = gd.get("revision", 1) + 1
                translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "T"},
                    chunk={"chunk_id": "chunk_000", "title": "C0"},
                    glossary_data=gd,
                    out_path=Path(td) / "t.json",
                    llm_config=cfg,
                )

        self.assertEqual(len(seen_prompts), 3)
        for p in seen_prompts:
            self.assertIn("diagram", p)
            for i in range(58):
                self.assertNotIn(f"term{i:02d}", p)
        self.assertIn("thumbnail -> 缩略图", seen_prompts[2])


class TestTieredStrictnessAndTier1Repair(unittest.TestCase):
    def test_tiered_strictness_defaults_stem_matching_and_soft_warnings(self) -> None:
        gd = translator.ensure_glossary_schema(
            {
                "glossary": {
                    "diagram": "diagram",
                    "PR": "PR",
                    "grilling session": "深度盘问",
                    "prototype": "原型",
                },
                "term_entries": {
                    "diagram": {"source": "diagram", "target": "diagram", "policy": "keep_with_note", "note": "设计图"},
                    "PR": {"source": "PR", "target": "PR", "policy": "keep"},
                    "grilling session": {"source": "grilling session", "target": "深度盘问", "policy": "translate"},
                    "prototype": {"source": "prototype", "target": "原型", "policy": "translate"},
                },
            }
        )
        self.assertEqual(gd["term_entries"]["diagram"]["strictness"], "hard")
        self.assertEqual(gd["term_entries"]["PR"]["strictness"], "hard")
        self.assertEqual(gd["term_entries"]["grilling session"]["strictness"], "hard")
        self.assertEqual(gd["term_entries"]["prototype"]["strictness"], "soft")

        # Core stem "原型" passes both noun and verb usages
        ok_n, _ = translator.check_group_terminology(["We made three prototypes."], ["我们先做了三个原型。"], gd)
        ok_v, _ = translator.check_group_terminology(["Let's prototype it fast."], ["咱们先快速搭个原型试试。"], gd)
        self.assertTrue(ok_n)
        self.assertTrue(ok_v)

        # Multi-word translate phrase ("grilling session") hard-blocks when drifted
        ok_mw, iss_mw = translator.check_group_terminology(["Start the grilling session."], ["开始详细讨论。"], gd)
        self.assertFalse(ok_mw)
        self.assertIn("term_missing:grilling session->深度盘问", iss_mw)

        # Single-word soft translate miss records soft warning WITHOUT blocking timing coherence/integrity
        soft_warns: list[str] = []
        ok_soft, hard_iss = translator.check_group_terminology(
            ["Let's prototype a diagram PR."],
            ["我们快速试做一下这个 diagram PR。"],
            gd,
            soft_warnings_out=soft_warns,
        )
        self.assertTrue(ok_soft)
        self.assertEqual(hard_iss, [])
        self.assertEqual(soft_warns, ["term_soft_missing:prototype->原型"])

        ok_coh, _ = translator.check_group_coherence(
            ["Let's prototype a diagram PR."],
            ["我们快速试做一下这个 diagram PR。"],
            glossary_data=gd,
        )
        self.assertTrue(ok_coh)

        ok_sem, _ = translator.check_semantic_integrity(
            "Let's prototype a diagram PR.",
            "我们来做这个 diagram PR 原型。",
            "快做这个 diagram PR。",
            glossary_data=gd,
        )
        self.assertTrue(ok_sem)

    def test_tier1_post_block_auto_repair_fixes_only_violating_group(self) -> None:
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "glossary": {
                    "diagram": "diagram",
                    "glossary": "术语表",
                    "thumbnail": "封面图",
                },
                "term_entries": {
                    "diagram": {
                        "source": "diagram",
                        "target": "diagram",
                        "policy": "keep_with_note",
                        "strictness": "hard",
                        "note": "可视化设计图对象",
                        "status": "confirmed",
                    },
                    "glossary": {
                        "source": "glossary",
                        "target": "术语表",
                        "policy": "translate",
                        "strictness": "hard",
                        "status": "confirmed",
                    },
                    "thumbnail": {
                        "source": "thumbnail",
                        "target": "封面图",
                        "policy": "translate",
                        "strictness": "soft",
                        "status": "confirmed",
                    },
                },
            }
        )
        cues = [
            {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2500, "base_window_ms": 2500, "text_en": "Look at the thumbnail first."},
            {"id": 2, "sentence_id": 2, "start_ms": 2600, "end_ms": 5200, "base_window_ms": 2600, "text_en": "This diagram lives in the glossary."},
        ]

        prompts_seen: list[tuple[str, str]] = []

        def _fake_llm(prompt: str, **kwargs):
            stage = kwargs.get("stage", "")
            prompts_seen.append((stage, prompt))
            if stage == "translate_budgeted":
                # Group 1 clean; Group 2 drifts both diagram->图表 and glossary->glossary
                return json.dumps(
                    {
                        "summary": "先看封面图再看术语表里的设计图。",
                        "cues": [
                            {"id": 1, "en": "Look at the thumbnail first.", "zh": "咱们先看看封面图。"},
                            {"id": 2, "en": "This diagram lives in the glossary.", "zh": "这个图表就保存在 glossary 里。"},
                        ],
                    },
                    ensure_ascii=False,
                )
            if stage == "tier1_term_repair":
                return json.dumps(
                    [
                        {"id": 2, "zh": "这个 diagram 就保存在术语表里。"},
                    ],
                    ensure_ascii=False,
                )
            raise AssertionError(f"Unexpected LLM stage: {stage}")

        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "translated_cues.json"
            tracker = translator.LLMCallTracker()
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm):
                out_cues = translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "Test"},
                    chunk={"chunk_index": 9, "chunk_id": "chunk_009", "title": "C9"},
                    glossary_data=gd,
                    out_path=out_path,
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="test-m"),
                    tracker=tracker,
                )

            self.assertEqual([s for s, _ in prompts_seen], ["translate_budgeted", "tier1_term_repair"])
            repair_prompt = prompts_seen[1][1]
            # Clean group (id=1 / thumbnail) must NOT be sent to targeted repair
            self.assertNotIn("Look at the thumbnail first.", repair_prompt)
            self.assertIn("This diagram lives in the glossary.", repair_prompt)

            self.assertEqual(out_cues[0]["zh_initial"], "咱们先看看封面图。")
            self.assertEqual(out_cues[1]["zh_initial"], "这个 diagram 就保存在术语表里。")
            self.assertTrue(out_cues[1].get("tier1_term_repaired"))

            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["tier1_term_repairs"]), 1)
            self.assertTrue(saved["tier1_term_repairs"][0]["accepted"])
            self.assertEqual(saved["tier1_term_repairs"][0]["cue_ids"], [2])

    def test_sync_report_and_review_html_surface_v051_fields(self) -> None:
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "style": "自然流畅",
                "glossary": {"diagram": "diagram", "prototype": "原型"},
                "term_entries": {
                    "diagram": {"source": "diagram", "target": "diagram", "policy": "keep_with_note", "note": "设计图"},
                    "prototype": {"source": "prototype", "target": "原型", "policy": "translate", "strictness": "soft"},
                },
            }
        )
        synced_cues = [
            {
                "id": 1,
                "sentence_id": 1,
                "start_ms": 0,
                "end_ms": 2000,
                "actual_start_ms": 0,
                "actual_end_ms": 1900,
                "base_window_ms": 2000,
                "allowed_window_ms": 2000,
                "final_tts_ms": 1900,
                "applied_tempo": 1.0,
                "en_clean": "Let's prototype the diagram.",
                "zh_draft": "我们先做这个图表。",
                "zh_initial": "我们先做这个 diagram。",
                "final_zh": "我们先做这个 diagram。",
                "sync_status": "natural",
                "tier1_term_repaired": True,
            }
        ]
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            src_mp4 = cdir / "source.mp4"
            clean_mp4 = cdir / "output_dub_clean.mp4"
            sub_mp4 = cdir / "output_dub_sub.mp4"
            for p in (src_mp4, clean_mp4, sub_mp4):
                p.write_bytes(b"mp4")
            fake_info = {
                "duration_ms": 2000,
                "video_duration_ms": 2000,
                "audio_duration_ms": 2000,
                "width": 1920,
                "height": 1080,
                "fps": 60.0,
            }
            repairs = [{"sentence_id": 1, "cue_ids": [1], "issues": ["term_missing:diagram->diagram"], "accepted": True}]
            with mock.patch("yt2bili_proto.render.ffprobe_media", return_value=fake_info):
                report, review_path = render.verify_and_build_review_html(
                    meta={"title": "Video"},
                    chunk={"chunk_index": 9, "chunk_id": "chunk_009", "title": "C9", "source_start_ms": 0, "source_end_ms": 2000},
                    glossary_data=gd,
                    synced_cues=synced_cues,
                    source_video=src_mp4,
                    clean_mp4=clean_mp4,
                    sub_mp4=sub_mp4,
                    chunk_dir=cdir,
                    bgm_mode="none",
                    voice="zh-CN-YunxiNeural",
                    asr_model="parakeet",
                    tier1_term_repairs=repairs,
                )

            self.assertEqual(report["glossary_scope"], "global_pass0")
            self.assertTrue(report["glossary_frozen"])
            self.assertEqual(len(report["tier1_term_repairs"]), 1)
            self.assertEqual(len(report["term_soft_warnings"]), 1)
            self.assertEqual(report["term_soft_warnings"][0]["source"], "prototype")
            self.assertEqual(report["sync_metrics"]["glossary_scope"], "global_pass0")
            self.assertEqual(report["sync_metrics"]["tier1_term_repairs"], 1)
            self.assertEqual(report["sync_metrics"]["term_soft_warnings"], 1)

            html_txt = review_path.read_text(encoding="utf-8")
            self.assertIn("global_pass0", html_txt)
            self.assertIn("Tier-1 术语自动修复记录", html_txt)
            self.assertIn("软性术语提示", html_txt)


class TestRunAllPass0Orchestration(unittest.TestCase):
    def test_run_all_runs_two_phase_pass0_unless_opted_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jobs_dir = Path(td)
            job_dir = jobs_dir / "demo_job"
            job_dir.mkdir(parents=True)
            (job_dir / "meta.json").write_text(
                json.dumps({"video_id": "v1", "title": "Demo", "chapters": [], "source_type": "local", "source": "x.mp4"}),
                encoding="utf-8",
            )
            chunks = [
                {"chunk_index": 0, "chunk_id": "chunk_000", "title": "C0", "source_start_ms": 0, "source_end_ms": 20000},
                {"chunk_index": 1, "chunk_id": "chunk_001", "title": "C1", "source_start_ms": 20000, "source_end_ms": 40000},
            ]
            (job_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

            events: list[tuple[str, str]] = []

            def _fake_prep(jdir, ch, **kwargs):
                events.append(("prep", ch["chunk_id"]))
                return {
                    "chunk_dir": jdir / "chunks" / ch["chunk_id"],
                    "source_video": jdir / "chunks" / ch["chunk_id"] / "source.mp4",
                    "src_info": {"duration_ms": 20000, "width": 1920, "height": 1080},
                    "wav_16k": jdir / "chunks" / ch["chunk_id"] / "audio_16k.wav",
                    "scenes": [],
                    "asr_data": {"provider": "parakeet", "words": []},
                    "cues": [{"id": 1, "text_en": f"Using diagram and snapshot in {ch['chunk_id']}."}],
                    "bgm_profile": {"recommended_mode": "none"},
                    "used_full_source": True,
                    "prep_elapsed_s": 0.01,
                }

            def _fake_pass0(chunks_cues, **kwargs):
                events.append(("pass0", f"{len(chunks_cues)}"))
                gd = translator.ensure_glossary_schema(
                    {
                        "scope": "global_pass0",
                        "frozen": True,
                        "frozen_range": {"from_chunk": 0, "to_chunk": 1, "chunk_ids": ["chunk_000", "chunk_001"]},
                        "glossary": {"diagram": "diagram"},
                    }
                )
                if kwargs.get("glossary_path") is not None:
                    kwargs["glossary_path"].write_text(json.dumps(gd), encoding="utf-8")
                return gd

            def _fake_exec(jdir, ch, **kwargs):
                events.append(("exec", ch["chunk_id"]))
                self.assertFalse(kwargs.get("force_glossary"))
                return {"ok": True, "chunk_id": ch["chunk_id"], "sync_metrics": {"needs_review_cues": 0}}

            ns = cli.argparse.Namespace(
                jobs_dir=str(jobs_dir),
                job="demo_job",
                from_chunk=0,
                to_chunk=1,
                no_full_source=True,
                force_rerun=True,
                no_prefetch=True,
                no_global_glossary_pass=False,
                asr_engine="auto",
                asr_model="small",
                asr_device="auto",
                voice="tech",
                tts_provider="edge",
                tts_rate="+0%",
                tts_concurrency=1,
                bgm_mode="none",
                bilingual=False,
                both_subs=False,
                sub_box=False,
                no_term_notes=False,
                video_encoder="auto",
                max_height=1080,
                no_scene_detect=True,
                force_glossary=True,
                llm_base_url="http://127.0.0.1:9999/v1",
                llm_model="m1",
                llm_api_key_env=None,
                tier2_base_url=None,
                tier2_model=None,
                tier2_api_key_env=None,
                two_pass_reflect=False,
            )

            with (
                mock.patch("yt2bili_proto.cli._prepare_chunk_stage", side_effect=_fake_prep),
                mock.patch("yt2bili_proto.cli.build_global_pass0_glossary", side_effect=_fake_pass0),
                mock.patch("yt2bili_proto.cli._execute_chunk_stage", side_effect=_fake_exec),
            ):
                out = cli.cmd_run_all(ns)

            self.assertEqual(
                events,
                [
                    ("prep", "chunk_000"),
                    ("prep", "chunk_001"),
                    ("pass0", "2"),
                    ("exec", "chunk_000"),
                    ("exec", "chunk_001"),
                ],
            )
            self.assertEqual(out["glossary_pass0"]["scope"], "global_pass0")
            self.assertTrue(out["glossary_pass0"]["frozen"])

            # Opt-out via --no-global-glossary-pass skips Pass-0 completely
            events.clear()
            ns.no_global_glossary_pass = True
            with (
                mock.patch("yt2bili_proto.cli._prepare_chunk_stage", side_effect=_fake_prep),
                mock.patch("yt2bili_proto.cli.build_global_pass0_glossary", side_effect=_fake_pass0) as p0_mock,
                mock.patch("yt2bili_proto.cli._execute_chunk_stage") as exec_mock,
            ):
                exec_mock.return_value = {"ok": True, "chunk_id": "x", "sync_metrics": {}}
                out2 = cli.cmd_run_all(ns)
            self.assertEqual(p0_mock.call_count, 0)
            self.assertNotIn("glossary_pass0", out2)


if __name__ == "__main__":
    unittest.main()
