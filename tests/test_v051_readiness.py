"""Unit tests for yt2bili-proto v0.5.1 full-video readiness."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from semantic_fixtures import passing_semantic_review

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

            def _fake_llm_full_coverage(prompt: str, **kwargs):
                marker = "全片候选词：\n"
                raw_cands = json.loads(prompt.split(marker, 1)[1])
                decs = []
                for c in raw_cands:
                    term = c["term"]
                    low = term.lower()
                    if low == "diagram":
                        decs.append(
                            {
                                "source": term,
                                "action": "keep_with_note",
                                "target": "diagram",
                                "note": "可视化设计图对象",
                                "status": "confirmed",
                            }
                        )
                    elif low == "prototype":
                        decs.append(
                            {
                                "source": term,
                                "action": "translate",
                                "target": "原型",
                                "strictness": "soft",
                                "status": "confirmed",
                            }
                        )
                    else:
                        decs.append(
                            {
                                "source": term,
                                "action": "ignore",
                                "target": "",
                                "status": "confirmed",
                            }
                        )
                return json.dumps(
                    {"domain": "软件工程", "style": "自然技术分享", "decisions": [
                        {**dec, "candidate_id": candidate["candidate_id"]} for dec, candidate in zip(decs, raw_cands)]},
                    ensure_ascii=False,
                )

            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm_full_coverage) as mock_llm:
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
                self.assertTrue(translator.is_glossary_frozen_for_range(gd, [c[0] for c in chunks_cues],
                                                                      build_identity=gd["build_identity"]))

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
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="test-m"),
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
            self.assertTrue(bool(report.get("glossary_fingerprint")))
            self.assertEqual(report["term_hard_violations"], [])
            self.assertEqual(report["sync_metrics"]["term_hard_violations"], 0)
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

    def test_sync_report_and_review_html_surface_hard_term_violations(self) -> None:
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "style": "自然流畅",
                "glossary": {"diagram": "diagram"},
                "term_entries": {
                    "diagram": {
                        "source": "diagram",
                        "target": "diagram",
                        "policy": "keep_with_note",
                        "strictness": "hard",
                        "note": "架构图",
                    },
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
                "en_clean": "Look at this diagram carefully.",
                "zh_draft": "仔细看这张架构图。",
                "zh_initial": "仔细看这张图表。",
                "final_zh": "仔细看这张图表。",
                "sync_status": "natural",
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
                )

            self.assertEqual(len(report["term_hard_violations"]), 1)
            self.assertEqual(report["sync_metrics"]["term_hard_violations"], 1)
            self.assertIn("diagram", report["term_hard_violations"][0]["reason"])
            html_txt = review_path.read_text(encoding="utf-8")
            self.assertIn("硬性术语违规", html_txt)
            self.assertIn(report["glossary_fingerprint"], html_txt)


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


class TestVisualCutSubframePrecision(unittest.TestCase):
    def test_detect_window_visual_cuts_refines_coarse_10fps_cut_to_native_frame0(self) -> None:
        import numpy as np

        w, h = 160, 90
        coarse_frames = np.concatenate(
            [
                np.full((5, h, w), 12, dtype=np.uint8),
                np.full((5, h, w), 210, dtype=np.uint8),
            ],
            axis=0,
        ).tobytes()
        # Simulate 60fps native micro-window around coarse_ms=1685076:
        # frames 0..3 old scene (Excalidraw), frame 4..5 new scene (GLOSSARY.md) at pts_time=1685.1167s
        fine_frames = np.concatenate(
            [
                np.full((4, h, w), 12, dtype=np.uint8),
                np.full((2, h, w), 210, dtype=np.uint8),
            ],
            axis=0,
        ).tobytes()
        pts_lines = "\n".join(
            f"[Parsed_showinfo_0 @ 000] n:  {idx} pts:{100 + idx} pts_time:{t:.4f}"
            for idx, t in enumerate([1685.0500, 1685.0667, 1685.0833, 1685.1000, 1685.1167, 1685.1333])
        ).encode("utf-8")

        def _fake_subproc_run(cmd, **kwargs):
            vf_idx = cmd.index("-vf") + 1
            vf = cmd[vf_idx]
            if "fps=" in vf:
                return mock.MagicMock(returncode=0, stdout=coarse_frames, stderr=b"")
            self.assertIn("-copyts", cmd)
            self.assertIn("showinfo", vf)
            return mock.MagicMock(returncode=0, stdout=fine_frames, stderr=pts_lines)

        with tempfile.TemporaryDirectory() as td:
            vpath = Path(td) / "full_source.mp4"
            vpath.write_bytes(b"mp4")
            with mock.patch("yt2bili_proto.media.subprocess.run", side_effect=_fake_subproc_run):
                cuts = media._detect_window_visual_cuts_ms(
                    vpath,
                    window_start_ms=1_684_576,
                    window_dur_ms=1000,
                    fps=10.0,
                )

        # Coarse cut would have been 1684576 + 5*100 = 1685076; native ceil(1685.1167*1000) = 1685117
        self.assertEqual(cuts, [1_685_117])


class TestPass0BatchFailureProtection(unittest.TestCase):
    def test_pass0_raises_and_preserves_existing_glossary_on_batch_failure(self) -> None:
        chunks_cues = [
            (
                {"chunk_index": 0, "chunk_id": "chunk_000", "title": "Intro"},
                [{"id": 1, "text_en": "AlphaTool uses BetaSpec, GammaEngine, and DeltaGraph in production."}],
            ),
            (
                {"chunk_index": 1, "chunk_id": "chunk_001", "title": "Core"},
                [{"id": 2, "text_en": "AlphaTool compiles BetaSpec, GammaEngine, and DeltaGraph."}],
            ),
        ]
        initial_gd = translator.ensure_glossary_schema(
            {
                "scope": "chunk_local",
                "frozen": False,
                "style": "Keep initial",
                "glossary": {"InitialTerm": "初始术语"},
            }
        )
        cfg = translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="m1")

        bad_payloads = (
            "not valid json at all",
            json.dumps({"decisions": "wrong_type"}),
            json.dumps({"decisions": []}),
            json.dumps([{}]),
            json.dumps({"decisions": [{"source": "", "action": "keep", "target": "X"}]}),
            json.dumps({"decisions": [{"source": "GammaEngine", "action": "bogus_action", "target": "GammaEngine"}]}),
            json.dumps({"decisions": [{"source": "GammaEngine", "action": "keep", "target": "GammaEngine"}]}),  # partial/missing batch candidates
            ConnectionError("timeout"),
        )
        for bad_response in bad_payloads:
            with tempfile.TemporaryDirectory() as td:
                gpath = Path(td) / "glossary.json"
                gpath.write_text(json.dumps(initial_gd, ensure_ascii=False, indent=2), encoding="utf-8")
                initial_raw = gpath.read_text(encoding="utf-8")

                call_n = 0

                def _fake_llm(prompt: str, *args, **kwargs):
                    nonlocal call_n
                    call_n += 1
                    if call_n == 1:
                        raw_cands = json.loads(prompt.split("全片候选词：\n", 1)[1])
                        return json.dumps(
                            {
                                "domain": "Software",
                                "style": "自然口语",
                                "decisions": [
                                    {
                                        "candidate_id": c["candidate_id"],
                                        "source": c["term"],
                                        "action": "keep" if idx == 0 else "ignore",
                                        "strictness": "hard",
                                        "target": c["term"] if idx == 0 else "",
                                    }
                                    for idx, c in enumerate(raw_cands)
                                ],
                            }
                        )
                    if isinstance(bad_response, Exception):
                        raise bad_response
                    return bad_response

                with (
                    mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm),
                    self.assertRaises(RuntimeError) as ctx,
                ):
                    translator.build_global_pass0_glossary(
                        chunks_cues,
                        meta={"title": "Demo", "uploader": "Matt", "chapters": [], "description": ""},
                        glossary_path=gpath,
                        force=True,
                        llm_config=cfg,
                        batch_size=2,
                        max_candidates=4,
                        from_chunk=0,
                        to_chunk=1,
                    )

                self.assertIn("batch 2/", str(ctx.exception))
                self.assertEqual(gpath.read_text(encoding="utf-8"), initial_raw)
                saved = json.loads(gpath.read_text(encoding="utf-8"))
                self.assertFalse(saved.get("frozen", False))

    def test_pass0_explicit_ignore_covering_batch_succeeds_and_freezes(self) -> None:
        chunks_cues = [
            (
                {"chunk_index": 0, "chunk_id": "chunk_000", "title": "Intro"},
                [{"id": 1, "text_en": "AlphaTool uses BetaSpec across chunk zero."}],
            ),
            (
                {"chunk_index": 1, "chunk_id": "chunk_001", "title": "Core"},
                [{"id": 2, "text_en": "AlphaTool uses BetaSpec across chunk one."}],
            ),
        ]
        cfg = translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="m1")

        def _fake_llm_all_ignore(prompt: str, *args, **kwargs):
            raw_cands = json.loads(prompt.split("全片候选词：\n", 1)[1])
            return json.dumps(
                {
                    "domain": "Software",
                    "style": "自然口语",
                    "decisions": [{"candidate_id": c["candidate_id"], "source": c["term"], "action": "ignore"} for c in raw_cands],
                }
            )

        with tempfile.TemporaryDirectory() as td:
            gpath = Path(td) / "glossary.json"
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm_all_ignore):
                gd = translator.build_global_pass0_glossary(
                    chunks_cues,
                    meta={"title": "Demo", "uploader": "Matt", "chapters": [], "description": ""},
                    glossary_path=gpath,
                    force=True,
                    llm_config=cfg,
                    batch_size=24,
                    max_candidates=10,
                    from_chunk=0,
                    to_chunk=1,
                )
            self.assertTrue(gd["frozen"])
            self.assertEqual(gd["glossary"], {})


class TestSkipFlagsAndGlossaryFingerprint(unittest.TestCase):
    def test_is_chunk_completed_requires_matching_glossary_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "chunk_009"
            cdir.mkdir(parents=True)
            (cdir / "output_dub_sub.mp4").write_bytes(b"\x00" * 60_000)
            chunk = {"chunk_index": 9, "chunk_id": "chunk_009", "source_start_ms": 1000, "source_end_ms": 9000}
            report_base = {
                "chunk": chunk,
                "config": {"bilingual": True},
                "glossary_fingerprint": "fp_old",
                "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0},
            }
            (cdir / "sync_report.json").write_text(json.dumps(report_base), encoding="utf-8")

            self.assertTrue(
                cli._is_chunk_completed(
                    cdir,
                    bilingual=True,
                    both_subs=False,
                    expected_chunk=chunk,
                    expected_glossary_fingerprint="fp_old",
                )
            )
            self.assertFalse(
                cli._is_chunk_completed(
                    cdir,
                    bilingual=True,
                    both_subs=False,
                    expected_chunk=chunk,
                    expected_glossary_fingerprint="fp_new",
                )
            )
            # Legacy report without glossary_fingerprint must be treated as stale when Pass-0 fingerprint exists
            report_legacy = {k: v for k, v in report_base.items() if k != "glossary_fingerprint"}
            (cdir / "sync_report.json").write_text(json.dumps(report_legacy), encoding="utf-8")
            self.assertFalse(
                cli._is_chunk_completed(
                    cdir,
                    bilingual=True,
                    both_subs=False,
                    expected_chunk=chunk,
                    expected_glossary_fingerprint="fp_old",
                )
            )

    def test_cmd_run_all_refreshes_skip_flags_after_pass0_and_cleans_stale_annotated_terms(self) -> None:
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
                {"chunk_index": 2, "chunk_id": "chunk_002", "title": "C2", "source_start_ms": 40000, "source_end_ms": 60000},
                {"chunk_index": 5, "chunk_id": "chunk_005", "title": "C5", "source_start_ms": 100000, "source_end_ms": 120000},
            ]
            (job_dir / "chunks.json").write_text(json.dumps(chunks), encoding="utf-8")

            old_gd = translator.ensure_glossary_schema(
                {
                    "scope": "global_pass0",
                    "frozen": True,
                    "frozen_range": {"from_chunk": 2, "to_chunk": 5, "chunk_ids": ["chunk_002", "chunk_005"]},
                    "glossary": {"OldTerm": "旧术语"},
                }
            )
            old_fp = translator.compute_glossary_fingerprint(old_gd)
            (job_dir / "glossary.json").write_text(json.dumps(old_gd), encoding="utf-8")

            # chunk_002 already looks complete under old_fp, while chunk_001 is incomplete
            c2_dir = job_dir / "chunks" / "chunk_002"
            c2_dir.mkdir(parents=True)
            (c2_dir / "output_dub_sub.mp4").write_bytes(b"\x00" * 60_000)
            (c2_dir / "sync_report.json").write_text(
                json.dumps(
                    {
                        "chunk": chunks[2],
                        "config": {"bilingual": True},
                        "glossary_fingerprint": old_fp,
                        "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0, "needs_review_cues": 0},
                    }
                ),
                encoding="utf-8",
            )

            # annotated_terms has valid upstream (<start=1) and downstream (>end=2) entries plus stale entries in 1..2
            (job_dir / "annotated_terms.json").write_text(
                json.dumps({"KeepEarly": 0, "StaleMid": 1, "OldTerm": 2, "KeepDownstream": 5}),
                encoding="utf-8",
            )

            executed_cids: list[str] = []

            def _fake_prep(jdir, ch, **kwargs):
                return {
                    "chunk_dir": jdir / "chunks" / ch["chunk_id"],
                    "source_video": jdir / "chunks" / ch["chunk_id"] / "source.mp4",
                    "src_info": {"duration_ms": 20000, "width": 1920, "height": 1080},
                    "wav_16k": jdir / "chunks" / ch["chunk_id"] / "audio_16k.wav",
                    "scenes": [],
                    "asr_data": {"provider": "parakeet", "words": []},
                    "cues": [{"id": 1, "text_en": f"Using NewTerm in {ch['chunk_id']}."}],
                    "bgm_profile": {"recommended_mode": "none"},
                    "used_full_source": True,
                    "prep_elapsed_s": 0.01,
                }

            def _fake_pass0(chunks_cues, **kwargs):
                new_gd = translator.ensure_glossary_schema(
                    {
                        "scope": "global_pass0",
                        "frozen": True,
                        "frozen_range": {"from_chunk": 1, "to_chunk": 2, "chunk_ids": ["chunk_001", "chunk_002"]},
                        "glossary": {"NewTerm": "新术语"},
                    }
                )
                kwargs["glossary_path"].write_text(json.dumps(new_gd), encoding="utf-8")
                return new_gd

            def _fake_exec(jdir, ch, **kwargs):
                executed_cids.append(ch["chunk_id"])
                return {"ok": True, "chunk_id": ch["chunk_id"], "sync_metrics": {"needs_review_cues": 0}}

            ns = cli.argparse.Namespace(
                jobs_dir=str(jobs_dir),
                job="demo_job",
                from_chunk=1,
                to_chunk=2,
                no_full_source=True,
                force_rerun=False,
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
                bilingual=True,
                both_subs=False,
                sub_box=False,
                no_term_notes=False,
                video_encoder="auto",
                max_height=1080,
                no_scene_detect=True,
                force_glossary=False,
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

            self.assertEqual(executed_cids, ["chunk_001", "chunk_002"])
            self.assertEqual(out["executed"], 2)
            self.assertEqual(out["skipped"], 0)
            cleaned_am = json.loads((job_dir / "annotated_terms.json").read_text(encoding="utf-8"))
            self.assertEqual(cleaned_am, {"KeepEarly": 0, "KeepDownstream": 5})


class TestCue10OverflowAndCue18Underflow(unittest.TestCase):
    def test_pure_kept_english_short_cue_passes_coherence_and_semantic_integrity(self) -> None:
        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "glossary": {
                    "diagram": "diagram",
                    "component": "component",
                    "diagram component": "diagram component",
                },
                "term_entries": {
                    "diagram": {"source": "diagram", "target": "diagram", "policy": "keep_with_note", "strictness": "hard", "note": "设计图"},
                    "component": {"source": "component", "target": "component", "policy": "keep_with_note", "strictness": "hard", "note": "组件"},
                    "diagram component": {"source": "diagram component", "target": "diagram component", "policy": "keep_with_note", "strictness": "hard", "note": "设计图组件"},
                },
            }
        )
        ok_coh, iss_coh = translator.check_group_coherence(
            ["So a diagram component."],
            ["diagram component。"],
            min_syl_per_cue=[3],
            ref_zh_list=["也就是改成 diagram component。"],
            glossary_data=gd,
        )
        self.assertTrue(ok_coh, iss_coh)

        ok_sem, iss_sem = translator.check_semantic_integrity(
            "So a diagram component.",
            "也就是改成 diagram component。",
            "diagram component。",
            target_syllables=5,
            direction="shorten",
            glossary_data=gd,
        )
        self.assertTrue(ok_sem, iss_sem)

        # Untranslated normal English sentences still fail deterministically
        ok_bad, iss_bad = translator.check_group_coherence(
            ["So a diagram component."],
            ["So a diagram component."],
            min_syl_per_cue=[3],
            ref_zh_list=["也就是改成 diagram component。"],
            glossary_data=gd,
        )
        self.assertFalse(ok_bad)
        self.assertIn("empty_sibling:0", iss_bad)

    def test_expand_semantic_guard_honors_window_target_and_dubber_converges_cue10_and_cue18(self) -> None:
        import wave
        import numpy as np
        from yt2bili_proto import dubber

        gd = translator.ensure_glossary_schema(
            {
                "scope": "global_pass0",
                "frozen": True,
                "glossary": {
                    "diagram": "diagram",
                    "component": "component",
                    "diagram component": "diagram component",
                },
                "term_entries": {
                    "diagram": {"source": "diagram", "target": "diagram", "policy": "keep_with_note", "strictness": "hard", "note": "设计图"},
                    "component": {"source": "component", "target": "component", "policy": "keep_with_note", "strictness": "hard", "note": "组件"},
                    "diagram component": {"source": "diagram component", "target": "diagram component", "policy": "keep_with_note", "strictness": "hard", "note": "设计图组件"},
                },
            }
        )
        ok_exp, iss_exp = translator.check_semantic_integrity(
            "I still want Uh the way.",
            "我还是希望它……",
            "我还是希望保持原来的工作方式。",
            target_syllables=14,
            direction="expand",
            glossary_data=gd,
        )
        self.assertTrue(ok_exp, iss_exp)

        durations_ms = {
            "也就是改成 diagram component。": 2259,
            "叫 diagram component。": 1710,
            "diagram component。": 1438,
            "我还是希望它……": 842,
            "我还是希望保持原来的工作方式。": 2517,
        }

        def _write_silence_wav(path: Path, dur_ms: int) -> None:
            n_samples = max(1, int(round(dubber.SAMPLE_RATE * dur_ms / 1000.0)))
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(dubber.SAMPLE_RATE)
                wf.writeframes(np.zeros(n_samples, dtype=np.int16).tobytes())

        class _FakeAdapter:
            provider_name = "fake-edge"

            def resolve_voice(self, voice: str) -> str:
                return voice

            def synthesize(self, text: str, cache_dir: Path) -> dubber.TTSResult:
                dur = durations_ms.get(text, max(400, len(text) * 160))
                p = cache_dir / f"{abs(hash(text))}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                _write_silence_wav(p, dur)
                return dubber.TTSResult(
                    wav_path=p,
                    duration_ms=dur,
                    leading_trim_ms=0,
                    word_boundaries=[{"text": text, "start_ms": 0, "end_ms": dur, "duration_ms": dur}],
                )

            def synthesize_batch(self, texts: list[str], cache_dir: Path, max_concurrency: int = 3) -> dict[str, dubber.TTSResult]:
                return {t: self.synthesize(t, cache_dir) for t in texts}

        captured_targets: dict[int, list[int]] = {}

        def _fake_tier2_groups(flagged_groups, **kwargs):
            out = {}
            for g in flagged_groups:
                for c in g["cues"]:
                    cid = int(c["id"])
                    captured_targets.setdefault(cid, []).append(int(c["target_syl"]))
                    if cid == 10:
                        out[cid] = "diagram component。"
                    elif cid == 18:
                        self.assertGreaterEqual(int(c["target_syl"]), 13)
                        out[cid] = "我还是希望保持原来的工作方式。"
            return out

        def _fake_rb(in_w: Path, out_w: Path, tempo: float):
            with wave.open(str(in_w), "rb") as wf:
                in_ms = int(round(wf.getnframes() * 1000.0 / wf.getframerate()))
            out_ms = max(1, int(round(in_ms / tempo)))
            _write_silence_wav(out_w, out_ms)
            return out_w, out_ms

        cues = [
            {
                "id": 10,
                "sentence_id": 8,
                "start_ms": 0,
                "end_ms": 1360,
                "base_window_ms": 1360,
                "allowed_window_ms": 1360,
                "text_en": "So a diagram component.",
                "en_clean": "So a diagram component.",
                "zh_draft": "也就是改成 diagram component。",
                "zh_initial": "也就是改成 diagram component。",
            },
            {
                "id": 18,
                "sentence_id": 16,
                "start_ms": 1400,
                "end_ms": 4173,
                "base_window_ms": 2773,
                "allowed_window_ms": 3223,
                "text_en": "I still want Uh the way.",
                "en_clean": "I still want Uh the way.",
                "zh_draft": "我还是希望它……",
                "zh_initial": "我还是希望它……",
            },
        ]

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            with (
                mock.patch("yt2bili_proto.dubber.get_tts_adapter", return_value=_FakeAdapter()),
                mock.patch("yt2bili_proto.dubber.batch_rewrite_groups_tier2", side_effect=_fake_tier2_groups),
                mock.patch("yt2bili_proto.dubber.apply_rubberband_tempo", side_effect=_fake_rb),
            ):
                synced, _ = dubber.sync_cues_and_assemble(
                    cues,
                    chunk_dir=cdir,
                    chunk_duration_ms=4500,
                    glossary=gd["glossary"],
                    glossary_data=gd,
                    tier2_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="t2"),
                    rewrite_hooks=dubber.SyncRewriteHooks(review_cues=passing_semantic_review),
                    timing_rewrite_enabled=True,
                )

        c10, c18 = synced[0], synced[1]
        self.assertEqual(c10["final_zh"], "diagram component。")
        self.assertFalse(c10["timing_overflow"])
        self.assertFalse(c10["needs_review"])
        self.assertEqual(c10["overlap_ms"], 0)
        self.assertLessEqual(c10["applied_tempo"], 1.08)

        self.assertEqual(c18["final_zh"], "我还是希望它……")
        self.assertTrue(c18["timing_underflow"])
        self.assertTrue(c18["needs_review"])
        self.assertLess(c18["fill_ratio"], 0.82)
        self.assertNotIn(18, captured_targets)


class TestTier1IdAlignmentGuard(unittest.TestCase):
    def test_clean_en_text_preserves_valid_asr_cleanup_and_rejects_drift(self) -> None:
        self.assertEqual(
            translator._clean_en_text("Q34, I agree.", "Q thirty-four, I agree."),
            "Q34, I agree.",
        )
        self.assertEqual(
            translator._clean_en_text("and ADR 060.", "and ADR O six oh."),
            "and ADR 060.",
        )
        self.assertEqual(
            translator._clean_en_text(
                "Nine seems fine to me, I'm just gonna say Yep, looks good.",
                "Each ticket says what it's blocked by, and I'm not gonna review this too much.",
            ),
            "Each ticket says what it's blocked by, and I'm not gonna review this too much.",
        )

    def _make_gd(self) -> dict:
        return translator.ensure_glossary_schema(
            {"scope": "global_pass0", "frozen": True, "style": "自然技术口语", "glossary": {}}
        )

    def test_plus1_shift_triggers_split_and_prevents_neighbor_drift(self) -> None:
        cues = [
            {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2000, "text_en": "That's going to be very handy later for debugging."},
            {"id": 2, "sentence_id": 2, "start_ms": 2000, "end_ms": 4500, "text_en": "Each ticket says what it's blocked by right now."},
            {"id": 3, "sentence_id": 3, "start_ms": 4500, "end_ms": 7000, "text_en": "Nine seems fine to me, looks completely reasonable."},
            {"id": 4, "sentence_id": 4, "start_ms": 7000, "end_ms": 9500, "text_en": "Now the plan is to compact the grilling session."},
            {"id": 5, "sentence_id": 5, "start_ms": 9500, "end_ms": 12000, "text_en": "Then we run implement spec automatically overnight."},
            {"id": 6, "sentence_id": 6, "start_ms": 12000, "end_ms": 14500, "text_en": "We already wrote a prototype UI for it earlier."},
        ]
        zh_exact = {
            1: "这东西回头调试的时候会非常顺手。",
            2: "每张工单都标明了它当前被什么阻塞着。",
            3: "九个工单我觉得挺好，看起来完全合理。",
            4: "接下来的计划是把这场盘问会话压缩一下。",
            5: "然后连夜自动运行这个规范落地技能。",
            6: "其实我们之前早就搭好了一个原型界面。",
        }
        calls: list[int] = []

        def _fake_llm(prompt: str, **kwargs) -> str:
            if "输入：\n" in prompt:
                items = json.loads(prompt.split("输入：\n", 1)[1])
                calls.append(len(items))
                if len(items) == 6:
                    # Simulate chunk_015 +1 shift: cue 1 ok, cues 2..5 carry text of cues 3..6 (5/6 = 83% > 70%!)
                    shifted = [{"id": 1, "en": cues[0]["text_en"], "zh": zh_exact[1]}]
                    for idx in (2, 3, 4, 5):
                        shifted.append({"id": idx, "en": cues[idx]["text_en"], "zh": zh_exact[idx + 1]})
                    return json.dumps({"summary": "g", "cues": shifted}, ensure_ascii=False)
                return json.dumps(
                    {
                        "summary": "g",
                        "cues": [{"id": it["id"], "en": it["en"], "zh": zh_exact[int(it["id"])]} for it in items],
                    },
                    ensure_ascii=False,
                )
            cid = next(c["id"] for c in cues if c["text_en"] in prompt)
            return zh_exact[cid]

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm):
                out = translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "Demo"},
                    chunk={"chunk_id": "chunk_015", "title": "C15"},
                    glossary_data=self._make_gd(),
                    out_path=Path(td) / "translated_cues.json",
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="m1"),
                    block_size=24,
                )

        self.assertGreater(len(calls), 1)
        for c in out:
            cid = int(c["id"])
            self.assertEqual(c["en_clean"], cues[cid - 1]["text_en"])
            self.assertEqual(c["zh_draft"], zh_exact[cid])

    def test_merged_and_duplicated_cue_triggers_split(self) -> None:
        cues = [
            {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2000, "text_en": "I still don't think compacting is perfect yet."},
            {"id": 2, "sentence_id": 2, "start_ms": 2000, "end_ms": 4000, "text_en": "thing like auto-compact is still a little bit dodgy,"},
            {"id": 3, "sentence_id": 3, "start_ms": 4000, "end_ms": 6000, "text_en": "because the timing sometimes just absolutely womps you."},
            {"id": 4, "sentence_id": 4, "start_ms": 6000, "end_ms": 8500, "text_en": "Something important will be taken out of context."},
        ]
        zh_exact = {
            1: "但我依然觉得现在的压缩功能还称不上完美。",
            2: "像自动压缩这种机制目前用起来还是有点悬，",
            3: "因为它的触发时机有时候简直能把人坑惨。",
            4: "一些重要上下文可能会在压缩时被误删掉。",
        }
        calls: list[int] = []

        def _fake_llm(prompt: str, **kwargs) -> str:
            if "输入：\n" in prompt:
                items = json.loads(prompt.split("输入：\n", 1)[1])
                calls.append(len(items))
                if len(items) == 4:
                    # Simulate chunk_016 merge+duplicate: id 2 swallows id 3; id 3 & 4 duplicate id 4
                    bad = [
                        {"id": 1, "en": cues[0]["text_en"], "zh": zh_exact[1]},
                        {
                            "id": 2,
                            "en": "thing like auto-compact is still a little bit dodgy, because the timing sometimes just absolutely womps you.",
                            "zh": "像自动压缩有时还是有点悬，因为触发时机真的会把人坑惨。",
                        },
                        {"id": 3, "en": cues[3]["text_en"], "zh": zh_exact[4]},
                        {"id": 4, "en": cues[3]["text_en"], "zh": zh_exact[4]},
                    ]
                    return json.dumps({"summary": "g", "cues": bad}, ensure_ascii=False)
                return json.dumps(
                    {
                        "summary": "g",
                        "cues": [{"id": it["id"], "en": it["en"], "zh": zh_exact[int(it["id"])]} for it in items],
                    },
                    ensure_ascii=False,
                )
            cid = next(c["id"] for c in cues if c["text_en"] in prompt)
            return zh_exact[cid]

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm):
                out = translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "Demo"},
                    chunk={"chunk_id": "chunk_016", "title": "C16"},
                    glossary_data=self._make_gd(),
                    out_path=Path(td) / "translated_cues.json",
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="m1"),
                    block_size=24,
                )

        self.assertGreater(len(calls), 1)
        for c in out:
            cid = int(c["id"])
            self.assertEqual(c["en_clean"], cues[cid - 1]["text_en"])
            self.assertEqual(c["zh_draft"], zh_exact[cid])

    def test_plus7_shift_and_partial_drop_never_passes_07_threshold(self) -> None:
        cues = [
            {"id": 1, "sentence_id": 1, "start_ms": 0, "end_ms": 2000, "text_en": "Alright, we have our comment audit finished here."},
            {"id": 2, "sentence_id": 2, "start_ms": 2000, "end_ms": 4000, "text_en": "It scanned around two thousand lines of comments."},
            {"id": 3, "sentence_id": 3, "start_ms": 4000, "end_ms": 6000, "text_en": "Seven comments are already stale across files."},
            {"id": 4, "sentence_id": 4, "start_ms": 6000, "end_ms": 8000, "text_en": "Because I wrote this comment, I took a shortcut."},
            {"id": 5, "sentence_id": 5, "start_ms": 8000, "end_ms": 10000, "text_en": "Whereas if comments were banned you design cleanly."},
            {"id": 6, "sentence_id": 6, "start_ms": 10000, "end_ms": 13000, "text_en": "Tell me which workarounds should become ADR docs."},
            {"id": 7, "sentence_id": 7, "start_ms": 13000, "end_ms": 16000, "text_en": "Use something without comments and delete unneeded ones."},
            {"id": 8, "sentence_id": 8, "start_ms": 16000, "end_ms": 18000, "text_en": "Let us inspect the report output closely."},
            {"id": 9, "sentence_id": 9, "start_ms": 18000, "end_ms": 20000, "text_en": "Surprisingly this tool totally agrees with me."},
            {"id": 10, "sentence_id": 10, "start_ms": 20000, "end_ms": 21000, "text_en": "Haha."},
        ]
        zh_exact = {
            1: "好了，我们已经把代码注释审计跑完了。",
            2: "它一共扫描了大约两千行的代码注释。",
            3: "其中已经有七条注释明确过期失效了。",
            4: "因为写了这条注释，我就图省事绕了路。",
            5: "要是不准写注释，你反而会好好改设计。",
            6: "告诉我哪些权宜方案应当沉淀成ADR文档。",
            7: "挑出无需注释的写法并直接删掉废话。",
            8: "我们凑近看看它最终给出了什么结论。",
            9: "有意思的是这个工具完全赞同我的想法。",
            10: "哈哈。",
        }
        calls: list[int] = []

        def _fake_llm(prompt: str, **kwargs) -> str:
            if "输入：\n" in prompt:
                items = json.loads(prompt.split("输入：\n", 1)[1])
                calls.append(len(items))
                if len(items) == 10:
                    # Simulate 8/10 (>=0.70 old threshold!) with +2/+3/+7 shifts onto id 6..8
                    bad = [{"id": i, "en": cues[i - 1]["text_en"], "zh": zh_exact[i]} for i in range(1, 6)]
                    bad.append({"id": 6, "en": cues[7]["text_en"], "zh": zh_exact[8]})
                    bad.append({"id": 7, "en": cues[9]["text_en"], "zh": zh_exact[10]})  # "Haha." on cue 7!
                    bad.append({"id": 8, "en": cues[8]["text_en"], "zh": zh_exact[9]})
                    return json.dumps({"summary": "g", "cues": bad}, ensure_ascii=False)
                return json.dumps(
                    {
                        "summary": "g",
                        "cues": [{"id": it["id"], "en": it["en"], "zh": zh_exact[int(it["id"])]} for it in items],
                    },
                    ensure_ascii=False,
                )
            cid = next(c["id"] for c in cues if c["text_en"] in prompt)
            return zh_exact[cid]

        with tempfile.TemporaryDirectory() as td:
            with mock.patch("yt2bili_proto.translator._call_llm_api", side_effect=_fake_llm):
                out = translator.translate_cues_in_blocks(
                    cues,
                    meta={"title": "Demo"},
                    chunk={"chunk_id": "chunk_022", "title": "C22"},
                    glossary_data=self._make_gd(),
                    out_path=Path(td) / "translated_cues.json",
                    llm_config=translator.LLMConfig(base_url="http://127.0.0.1:9999/v1", api_key="", model="m1"),
                    block_size=24,
                )

        self.assertGreater(len(calls), 1)
        for c in out:
            cid = int(c["id"])
            self.assertEqual(c["en_clean"], cues[cid - 1]["text_en"])
            self.assertEqual(c["zh_draft"], zh_exact[cid])


if __name__ == "__main__":
    unittest.main()
