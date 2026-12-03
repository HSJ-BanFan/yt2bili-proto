"""Unit tests for yt2bili-proto v0.5.0 P0: boundary governance, terminology governance, and visual-only ASS NOTE layer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from yt2bili_proto.asr import select_best_boundary_cut
from yt2bili_proto.cli import _is_chunk_completed
from yt2bili_proto.media import compute_chunk_media_fingerprint
from yt2bili_proto.render import build_term_annotations, generate_subtitles
from yt2bili_proto.translator import (
    check_group_coherence,
    check_group_terminology,
    check_semantic_integrity,
    ensure_glossary_schema,
    match_terms_in_text,
    merge_living_glossary,
    recall_chunk_term_candidates,
)


class TestBoundaryGovernance(unittest.TestCase):
    def test_avoids_mid_phrase_cut_and_snaps_to_sentence_end_and_visual_cut(self) -> None:
        # Reproduce the real 623s chapter boundary: "...fairly | on rails." followed by "So Q2, ..."
        win_start = 620_000
        words = [
            {"word": "keeps", "start_ms": 2200, "end_ms": 2500},
            {"word": "it", "start_ms": 2520, "end_ms": 2650},
            {"word": "fairly", "start_ms": 2680, "end_ms": 2980},
            {"word": "on", "start_ms": 3020, "end_ms": 3180},
            {"word": "rails.", "start_ms": 3200, "end_ms": 3580},
            {"word": "So", "start_ms": 3740, "end_ms": 3920},
            {"word": "Q2,", "start_ms": 3940, "end_ms": 4280},
            {"word": "it's", "start_ms": 4300, "end_ms": 4480},
            {"word": "reframing", "start_ms": 4500, "end_ms": 4950},
            {"word": "it.", "start_ms": 4960, "end_ms": 5180},
        ]
        # 10ms RMS envelope: loud speech (-18dB), deep trough (-56dB) at 3640..3700ms
        rms = [-18.0] * 600
        for idx in range(360, 373):
            rms[idx] = -56.0

        res = select_best_boundary_cut(
            words,
            rms_db_10ms=rms,
            window_start_ms=win_start,
            hint_ms=623_000,
            lo_ms=600_000,
            hi_ms=650_000,
            visual_cuts_ms=[623_660],
        )
        self.assertEqual(res["status"], "safe_sentence_end")
        self.assertEqual(res["selected_ms"], 623_660)
        self.assertTrue(res["visual_cut_aligned"])
        self.assertIn("rails.", res["left_words"])
        self.assertTrue(res["right_words"].startswith("So Q2,"))

    def test_zero_asr_gap_quantization_snaps_to_true_silence_and_visual_cut(self) -> None:
        # Reproduce Parakeet 80ms frame quantization: rails. ends at 3620ms, So starts at 3620ms (gap=0ms),
        # while the true acoustic silence valley (-62 dB) and visual hard cut sit 80ms later at 3700ms.
        win_start = 620_000
        words = [
            {"word": "fairly", "start_ms": 2980, "end_ms": 3300},
            {"word": "on", "start_ms": 3300, "end_ms": 3460},
            {"word": "rails.", "start_ms": 3460, "end_ms": 3620},
            {"word": "So", "start_ms": 3620, "end_ms": 3940},
            {"word": "Q2,", "start_ms": 3940, "end_ms": 4260},
        ]
        rms = [-22.0] * 500
        for idx in range(367, 374):  # 623,670..623,730ms silence valley
            rms[idx] = -62.0

        res = select_best_boundary_cut(
            words,
            rms_db_10ms=rms,
            window_start_ms=win_start,
            hint_ms=623_000,
            lo_ms=600_000,
            hi_ms=650_000,
            visual_cuts_ms=[623_700],
        )
        self.assertEqual(res["status"], "safe_sentence_end")
        self.assertEqual(res["selected_ms"], 623_700)
        self.assertTrue(res["visual_cut_aligned"])
        self.assertLessEqual(res["gap_min_rms_db"], -50.0)

    def test_visual_cut_during_loud_speech_cannot_override_safe_acoustic_boundary(self) -> None:
        # Even if a visual cut falls 100ms after the word seam (within the ±140ms quantization window),
        # loud speech (-16 dBFS) at the visual cut MUST prevent snapping into the spoken word.
        win_start = 620_000
        words = [
            {"word": "on", "start_ms": 3300, "end_ms": 3460},
            {"word": "rails.", "start_ms": 3460, "end_ms": 3620},
            {"word": "So", "start_ms": 3620, "end_ms": 3940},
            {"word": "Q2,", "start_ms": 3940, "end_ms": 4260},
        ]
        # True silence valley sits at 3610..3640ms (-52 dB), while 3720ms is loud speech (-16 dB)
        rms = [-16.0] * 500
        for idx in range(361, 365):
            rms[idx] = -52.0

        res = select_best_boundary_cut(
            words,
            rms_db_10ms=rms,
            window_start_ms=win_start,
            hint_ms=623_000,
            lo_ms=600_000,
            hi_ms=650_000,
            visual_cuts_ms=[623_720],
        )
        self.assertEqual(res["status"], "safe_sentence_end")
        # Must stay inside the safe silence valley (~623,615..623,645ms), NEVER jump to 623,720ms
        self.assertNotEqual(res["selected_ms"], 623_720)
        self.assertLessEqual(res["selected_ms"], 623_650)

    def test_small_boundary_shift_invalidates_fingerprint_and_completion_check(self) -> None:
        meta = {"source_type": "url", "source": "https://youtu.be/test", "video_id": "test"}
        ch_old = {"chunk_id": "chunk_005", "source_start_ms": 623_000, "source_end_ms": 919_000, "duration_ms": 296_000}
        ch_new = {"chunk_id": "chunk_005", "source_start_ms": 623_660, "source_end_ms": 919_000, "duration_ms": 295_340}
        # Even a 660ms shift (under the legacy 1000ms threshold) MUST change the fingerprint
        fp_old = compute_chunk_media_fingerprint(meta, ch_old)
        fp_new = compute_chunk_media_fingerprint(meta, ch_new)
        self.assertNotEqual(fp_old["fingerprint"], fp_new["fingerprint"])

        # Same duration but shifted start_ms MUST also change fingerprint
        ch_shift = {"chunk_id": "chunk_005", "source_start_ms": 623_660, "source_end_ms": 919_660, "duration_ms": 296_000}
        fp_shift = compute_chunk_media_fingerprint(meta, ch_shift)
        self.assertNotEqual(fp_old["fingerprint"], fp_shift["fingerprint"])

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td)
            (cdir / "output_dub_sub.mp4").write_bytes(b"0" * 60_000)
            (cdir / "sync_report.json").write_text(
                json.dumps(
                    {
                        "chunk": ch_old,
                        "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0},
                        "config": {"bilingual": False},
                    }
                ),
                encoding="utf-8",
            )
            self.assertTrue(_is_chunk_completed(cdir, bilingual=False, both_subs=False, expected_chunk=ch_old))
            self.assertFalse(_is_chunk_completed(cdir, bilingual=False, both_subs=False, expected_chunk=ch_new))


class TestTerminologyGovernance(unittest.TestCase):
    def setUp(self) -> None:
        self.glossary_data = ensure_glossary_schema(
            {
                "domain": "软件工程",
                "style": "自然口语",
                "glossary": {
                    "diagram": "diagram",
                    "diagram snapshot": "diagram snapshot",
                    "thumbnail": "封面图",
                },
                "term_entries": {
                    "diagram": {
                        "source": "diagram",
                        "target": "diagram",
                        "policy": "keep_with_note",
                        "note": "本项目中的可视化设计图对象",
                        "aliases": [],
                        "status": "confirmed",
                    },
                    "diagram snapshot": {
                        "source": "diagram snapshot",
                        "target": "diagram snapshot",
                        "policy": "keep_with_note",
                        "note": "图表的不可变历史快照",
                        "aliases": [],
                        "status": "confirmed",
                    },
                    "thumbnail": {
                        "source": "thumbnail",
                        "target": "封面图",
                        "policy": "translate",
                        "note": "",
                        "aliases": [],
                        "status": "confirmed",
                    },
                },
            }
        )

    def test_longest_phrase_first_and_word_boundary_matching(self) -> None:
        # "diagram snapshots" should match ONLY "diagram snapshot", not double-match "diagram"
        m1 = match_terms_in_text("We store immutable diagram snapshots here.", self.glossary_data)
        self.assertEqual([x["source"] for x in m1], ["diagram snapshot"])

        # Plural + boundary check: "diagrams" matches "diagram"; "diagrammatic" does NOT
        m2 = match_terms_in_text("All diagrams stay synced, nothing diagrammatic.", self.glossary_data)
        self.assertEqual([x["source"] for x in m2], ["diagram"])

        # Both distinct occurrences in one sentence
        m3 = match_terms_in_text("A diagram has multiple diagram snapshots for thumbnails.", self.glossary_data)
        self.assertEqual([x["source"] for x in m3], ["diagram", "diagram snapshot", "thumbnail"])

    def test_deterministic_terminology_gate_blocks_drift_and_inline_gloss(self) -> None:
        en = ["This keeps each diagram synced with the thumbnail."]

        ok_good, iss_good = check_group_terminology(
            en, ["这样每个 diagram 都能和封面图保持同步。"], self.glossary_data
        )
        self.assertTrue(ok_good, iss_good)

        # Tier-2 drifts "diagram" -> "图表": MUST be blocked
        ok_drift, iss_drift = check_group_coherence(
            en, ["这样每个图表都能和封面图保持同步。"], glossary_data=self.glossary_data
        )
        self.assertFalse(ok_drift)
        self.assertIn("term_missing:diagram->diagram", iss_drift)

        # Inline parenthetical gloss inside spoken TTS: MUST be blocked
        ok_inline, iss_inline = check_semantic_integrity(
            en[0],
            "这样每个 diagram 都能和封面图保持同步。",
            "这样每个 diagram（设计图）都能和封面图保持同步。",
            glossary_data=self.glossary_data,
        )
        self.assertFalse(ok_inline)
        self.assertIn("term_inline_gloss:diagram", iss_inline)

    def test_conflict_recording_preserves_canonical_and_logs_conflict(self) -> None:
        gd = ensure_glossary_schema({"glossary": {"diagram": "diagram"}})
        added = merge_living_glossary(
            None,
            gd,
            {"diagram": "图表", "glossary.md": "glossary.md"},
            chunk_id="chunk_005",
        )
        self.assertEqual(gd["glossary"]["diagram"], "diagram")
        self.assertEqual(added, ["glossary.md"])
        self.assertEqual(len(gd["term_conflicts"]), 1)
        self.assertEqual(gd["term_conflicts"][0]["conflicting_target"], "图表")

    def test_local_candidate_recall_finds_domain_terms_and_code_tokens(self) -> None:
        cues = [
            {"id": 1, "text_en": "Let's introduce a new term diagram for this project."},
            {"id": 2, "text_en": "Every diagram can save a diagram snapshot into glossary.md."},
            {"id": 3, "text_en": "That diagram snapshot lets us restore the diagram."},
            {"id": 4, "text_en": "Avoid the term thumbnail and avoid thumbnails diagram when naming."},
            {"id": 5, "text_en": "We also avoid thumbnails diagram in the spec and check the term thumbnail."},
        ]
        cands = recall_chunk_term_candidates(cues, {"glossary": {}})
        keys = {c["key"] for c in cands}
        self.assertIn("diagram", keys)
        self.assertIn("diagram snapshot", keys)
        self.assertIn("glossary.md", keys)
        # Trailing sentence periods must never produce duplicate keys like "diagram."
        self.assertFalse(any(k.endswith(".") for k in keys))
        # Meta-prefix bigrams ("term thumbnail") must be filtered, and interior plurals canonicalized
        self.assertNotIn("term thumbnail", keys)
        self.assertNotIn("thumbnails diagram", keys)
        self.assertIn("thumbnail diagram", keys)

        # If "thumbnail diagram" is already in glossary, "thumbnails diagram" must NOT be re-recalled
        cands2 = recall_chunk_term_candidates(cues, {"glossary": {"thumbnail diagram": "thumbnail diagram"}})
        keys2 = {c["key"] for c in cands2}
        self.assertNotIn("thumbnail diagram", keys2)
        self.assertNotIn("thumbnails diagram", keys2)


class TestVisualOnlyAssNotes(unittest.TestCase):
    def test_visual_only_ass_notes_dedup_stacking_and_clean_srt(self) -> None:
        glossary_data = ensure_glossary_schema(
            {
                "glossary": {
                    "diagram": "diagram",
                    "diagram snapshot": "diagram snapshot",
                    "thumbnail": "封面图",
                },
                "term_entries": {
                    "diagram": {
                        "source": "diagram",
                        "target": "diagram",
                        "policy": "keep_with_note",
                        "note": "本项目中的可视化设计图对象",
                        "status": "confirmed",
                    },
                    "diagram snapshot": {
                        "source": "diagram snapshot",
                        "target": "diagram snapshot",
                        "policy": "keep_with_note",
                        "note": "图表的不可变历史快照",
                        "status": "confirmed",
                    },
                    "thumbnail": {
                        "source": "thumbnail",
                        "target": "封面图",
                        "policy": "translate",
                        "note": "",
                        "status": "confirmed",
                    },
                },
            }
        )
        cues = [
            {
                "id": 1,
                "start_ms": 1000,
                "end_ms": 3200,
                "actual_start_ms": 1000,
                "actual_end_ms": 3100,
                "en_clean": "A diagram can save a diagram snapshot for thumbnails.",
                "final_zh": "一个 diagram 可以为封面图保存 diagram snapshot。",
            },
            {
                "id": 2,
                "start_ms": 4000,
                "end_ms": 6200,
                "actual_start_ms": 4000,
                "actual_end_ms": 6100,
                "en_clean": "The diagram updates immediately.",
                "final_zh": "这个 diagram 会立刻更新。",
            },
        ]

        # First run: both keep_with_note terms debut in cue 1 -> 2 non-overlapping vertical slots (0 and 1), no duplicate in cue 2
        anns = build_term_annotations(cues, glossary_data, chunk_duration_ms=10_000)
        self.assertEqual(len(anns), 2)
        self.assertEqual([a["term"] for a in anns], ["diagram", "diagram snapshot"])
        self.assertEqual({a["slot"] for a in anns}, {0, 1})
        self.assertGreaterEqual(anns[0]["end_ms"] - anns[0]["start_ms"], 3400)

        # Cross-chunk dedup: if "diagram" already annotated in chunk_004, only "diagram snapshot" appears
        anns2 = build_term_annotations(cues, glossary_data, already_annotated={"diagram"}, chunk_duration_ms=10_000)
        self.assertEqual([a["term"] for a in anns2], ["diagram snapshot"])

        # Generate subtitles: ASS has Style: NOTE + Layer 2 NOTE events; SRT has ZERO "注 " lines
        with tempfile.TemporaryDirectory() as td:
            srt_path, ass_path, _ = generate_subtitles(
                cues,
                chunk_dir=Path(td),
                bilingual=True,
                glossary_data=glossary_data,
                enable_term_notes=True,
                chunk_duration_ms=10_000,
            )
            srt_txt = srt_path.read_text(encoding="utf-8")
            ass_txt = ass_path.read_text(encoding="utf-8")
            self.assertNotIn("注 ", srt_txt)
            self.assertNotIn("本项目中的可视化设计图对象", srt_txt)
            self.assertIn("Style: NOTE,", ass_txt)
            self.assertIn("Dialogue: 2,", ass_txt)
            self.assertIn("注 diagram", ass_txt)
            self.assertIn("注 diagram snapshot", ass_txt)


if __name__ == "__main__":
    unittest.main()
