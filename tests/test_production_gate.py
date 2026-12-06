"""Offline release-gate regressions using byte-bound synthetic production evidence."""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from yt2bili_proto.quality.gate import seal_chunk, seal_stitch, validate_production


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fake_probe(path: Path) -> dict:
    duration = 4000 if path.name.startswith("stitched") else 2000
    return {"has_audio": True, "has_video": True, "duration_ms": duration,
            "audio_duration_ms": duration, "video_duration_ms": duration, "fps": 25.0,
            "audio_start_pts": 0, "audio_time_base": "1/48000", "audio_duration_ts": duration * 48,
            "video_start_pts": 0, "video_time_base": "1/12800", "video_duration_ts": int(duration * 12.8)}


class ProductionGateTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.job = Path(self.temporary.name) / "job"
        self.job.mkdir()
        self.chunks = [{"chunk_id": f"chunk_{i:03d}", "source_start_ms": (i - 1) * 2000,
                        "source_end_ms": i * 2000, "title": "test"} for i in (1, 2)]
        write_json(self.job / "meta.json", {"title": "Synthetic source", "duration_ms": 4000})
        write_json(self.job / "chunks.json", self.chunks)
        write_json(self.job / "glossary.json", {"glossary": {}, "term_entries": {}})
        for chunk in self.chunks:
            directory = self.job / "chunks" / chunk["chunk_id"]
            directory.mkdir(parents=True)
            outcome = {"group_id": "1", "cue_ids": [1], "status": "pass", "draft_hash": "synthetic-draft", "reason": "reviewed"}
            cues = [{"id": 1, "sentence_id": 1, "text_en": "This is a useful result.", "en_clean": "This is a useful result.",
                     "zh_initial": "这是一个有用的结果。", "final_zh": "这是一个有用的结果。", "start_ms": 0, "end_ms": 2000,
                     "actual_start_ms": 100, "actual_end_ms": 1900, "needs_review": False,
                     "timing_overflow": False, "timing_underflow": False, "overlap_ms": 0,
                     "truncated_tail_ms": 0, "group_coherence_ok": True, "semantic_review": outcome}]
            for name in ("polished_cues.json", "cues.json", "cues_editable.json", "synced_cues.json"):
                write_json(directory / name, cues)
            write_json(directory / "source_meta.json", chunk)
            write_json(directory / "asr_words.json", {"words": []})
            write_json(directory / "semantic_review.json", {"policy": "evidence-bound-groups-v1", "reviews": [
                {"phase": "before_tts", "groups": [outcome], "judgment_basis": "model_review_with_validated_response_binding"}]})
            write_json(directory / "sync_report.json", {"chunk": chunk, "subtitle_variant": "zh_single",
                "subtitle_variants": ["zh_single"], "cues": cues, "sync_metrics": {"cue_count": 1,
                "overflow_cues": 0, "overlap_cues": 0, "truncated_tail_cues": 0, "needs_review_cues": 0},
                "human_edit_warnings": [], "term_hard_violations": []})
            for name in ("dub_master.wav", "mix_final.wav", "output_dub_sub.mp4", "source.mp4"):
                (directory / name).write_bytes((name + chunk["chunk_id"]).encode())
        self.output = self.job / "stitched_dub_sub.mp4"
        self.output.write_bytes(b"synthetic final media")
        (self.job / "stitched_mix.wav").write_bytes(b"synthetic final PCM")
        write_json(self.job / "stitch_report.json", {"output": str(self.output), "subtitle_variant": "zh_single",
            "audio_stitch_mode": "pcm_zero_drift", "stitched_chunks": [c["chunk_id"] for c in self.chunks], "missing_chunks": []})
        write_json(self.job / "timeline_map.json", {"schema_version": 1, "stitched_video": str(self.output),
            "subtitle_variant": "zh_single", "total_source_planned_ms": 4000,
            "total_stitched_video_ms": 4000, "total_stitched_audio_ms": 4000,
            "chunks": [dict(c, stitched_start_ms=c["source_start_ms"], stitched_end_ms=c["source_end_ms"]) for c in self.chunks]})

    @property
    def directory(self) -> Path:
        return self.job / "chunks" / "chunk_001"

    def seal(self):
        for chunk in self.chunks:
            seal_chunk(self.job, self.job / "chunks" / chunk["chunk_id"], variants=("zh_single",))
        seal_stitch(self.job, self.output)

    def test_regenerated_media_cannot_omit_a_planned_source_cue(self):
        path = self.directory / "polished_cues.json"
        draft = read_json(path)
        draft.append(dict(draft[0], id=2, sentence_id=2, start_ms=1900, end_ms=2000))
        write_json(path, draft)
        self.seal()
        self.assert_blocked("source_cue_coverage")

    def test_mixed_bgm_modes_require_explicit_review_warning(self):
        for chunk, mode in zip(self.chunks, ("none", "duck-original")):
            path = self.job / "chunks" / chunk["chunk_id"] / "sync_report.json"
            report = read_json(path)
            report["config"] = {"bgm_mode": mode}
            write_json(path, report)
        self.seal()
        result = self.validate()
        self.assertTrue(result["ok"])
        self.assertIn("bgm_inconsistent", {w["code"] for w in result["warnings"]})

    def validate(self, **kwargs):
        return validate_production(self.job, ffprobe_fn=kwargs.pop("ffprobe_fn", fake_probe), **kwargs)

    def assert_blocked(self, code, **kwargs):
        result = self.validate(**kwargs)
        self.assertFalse(result["ok"], result)
        self.assertEqual(result["status"], "blocked")
        self.assertIn(code, [v["code"] for v in result["violations"]], result)
        return result

    def modify_cue(self, **updates):
        path = self.directory / "synced_cues.json"
        cues = read_json(path)
        cues[0].update(updates)
        write_json(path, cues)

    def test_sealed_production_passes_without_mutation(self):
        self.seal()
        before = {p.relative_to(self.job).as_posix(): p.read_bytes() for p in self.job.rglob("*") if p.is_file()}
        result = self.validate(video_paths=[self.output])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["command"], "quality-validate")
        self.assertEqual(set(result), {"ok", "command", "status", "violations", "warnings", "checks", "next_action"})
        self.assertEqual(set(result["checks"]["chunks"]), {"chunk_001", "chunk_002"})
        self.assertEqual(before, {p.relative_to(self.job).as_posix(): p.read_bytes() for p in self.job.rglob("*") if p.is_file()})

    def test_missing_stitch_binding_blocks_success_report(self):
        self.assert_blocked("missing_stitch_binding")

    def test_missing_own_chunk_binding_blocks_even_with_stitch_seal(self):
        self.seal()
        (self.directory / "production_binding.json").unlink()
        seal_stitch(self.job, self.output)
        self.assert_blocked("missing_chunk_binding")

    def test_required_artifact_absence_blocks_even_when_sealed(self):
        for location, name in [(self.job, "meta.json"), (self.job, "chunks.json"), (self.job, "glossary.json"),
                               (self.directory, "polished_cues.json"), (self.directory, "synced_cues.json"),
                               (self.directory, "semantic_review.json"), (self.directory, "sync_report.json"),
                               (self.directory, "dub_master.wav"), (self.directory, "mix_final.wav"),
                               (self.job, "stitched_mix.wav")]:
            with self.subTest(name=name):
                self.seal()
                path = location / name
                original = path.read_bytes()
                path.unlink()
                # Bind missing state where possible; requiredness is independent.
                if name not in ("chunks.json", "sync_report.json"):
                    self.seal()
                self.assertFalse(self.validate()["ok"])
                path.write_bytes(original)

    def test_final_media_bytes_stale(self):
        self.seal()
        self.output.write_bytes(b"changed final video")
        self.assert_blocked("stale_stitch_binding")

    def test_stale_chunk_media_and_source_inputs(self):
        for name in ("output_dub_sub.mp4", "source.mp4", "polished_cues.json", "cues_editable.json", "asr_words.json", "source_meta.json"):
            with self.subTest(name=name):
                self.seal()
                path = self.directory / name
                original = path.read_bytes()
                path.write_bytes(original + b" ")
                # Stitch is refreshed, but it cannot bless stale upstream evidence.
                seal_stitch(self.job, self.output)
                self.assert_blocked("stale_chunk_binding")
                path.write_bytes(original)

    def test_optional_file_appearance_and_disappearance_invalidates_binding(self):
        for location, name in [(self.directory, "agent_repair.json"), (self.directory, "scenes.json"),
                               (self.job, "agent_repair.json")]:
            with self.subTest(name=name):
                path = location / name
                self.seal()
                write_json(path, {"repair": "new"})
                seal_stitch(self.job, self.output)
                self.assert_blocked("stale_chunk_binding")
                self.seal()
                path.unlink()
                seal_stitch(self.job, self.output)
                self.assert_blocked("stale_chunk_binding")

    def test_repair_mutation_invalidates_binding(self):
        write_json(self.directory / "agent_repair.json", {"schema_version": 1, "reviewer": "test"})
        self.seal()
        write_json(self.directory / "agent_repair.json", {"schema_version": 1, "reviewer": "changed"})
        seal_stitch(self.job, self.output)
        self.assert_blocked("stale_chunk_binding")

    def test_raw_metrics_block_despite_false_needs_review(self):
        cases = [("timing_overflow", True, "timing_overflow"), ("truncated_tail_ms", 1, "truncated_tail"),
                 ("overlap_ms", 1, "cue_overlap"), ("group_coherence_ok", False, "cue_coherence"),
                 ("actual_start_ms", -1, "invalid_cue_interval"), ("actual_end_ms", 2001, "invalid_cue_interval"),
                 ("actual_end_ms", 100, "invalid_cue_interval"), ("actual_end_ms", float("nan"), "invalid_metric")]
        original = (self.directory / "synced_cues.json").read_bytes()
        for key, value, code in cases:
            with self.subTest(key=key):
                self.modify_cue(**{key: value, "needs_review": False})
                self.seal()
                self.assert_blocked(code)
                (self.directory / "synced_cues.json").write_bytes(original)

    def test_underflow_and_needs_review_alone_are_advisory(self):
        self.modify_cue(timing_underflow=True, needs_review=True, sync_status="needs_review")
        self.seal()
        result = self.validate()
        self.assertTrue(result["ok"], result)
        self.assertIn("timing_underflow", [w["code"] for w in result["warnings"]])

    def test_semantic_skipped_uncertain_and_failed_block(self):
        for status in ("skipped", "source_uncertain", "request_failure", "failed"):
            with self.subTest(status=status):
                cue = read_json(self.directory / "synced_cues.json")[0]
                self.modify_cue(semantic_review=dict(cue["semantic_review"], status=status), needs_review=False)
                self.seal()
                self.assert_blocked("semantic_status")

    def test_missing_and_malformed_inline_semantic_evidence_blocks(self):
        original = (self.directory / "synced_cues.json").read_bytes()
        for outcome in (None, [], "pass", {"status": "pass"}, {"status": "pass", "cue_ids": [1]}):
            with self.subTest(outcome=outcome):
                self.modify_cue(semantic_review=outcome)
                self.seal()
                self.assertFalse(self.validate()["ok"])
                (self.directory / "synced_cues.json").write_bytes(original)

    def test_replaying_null_required_artifact_snapshot_does_not_certify_production(self):
        self.seal()
        path = self.directory / "dub_master.wav"
        path.unlink()
        seal_chunk(self.job, self.directory, variants=("zh_single",))
        seal_stitch(self.job, self.output)
        seal = read_json(self.directory / "production_binding.json")
        self.assertIsNone(seal["artifacts"]["chunks/chunk_001/dub_master.wav"])
        self.assert_blocked("missing_production_artifact")

    def test_semantic_missing_or_wrong_report_coverage_blocks(self):
        original = (self.directory / "semantic_review.json").read_bytes()
        for groups in ([], [{"cue_ids": [999], "status": "pass"}], [{"cue_ids": [1], "status": "skipped"}]):
            with self.subTest(groups=groups):
                write_json(self.directory / "semantic_review.json", {"groups": groups, "ok": True})
                self.seal()
                self.assert_blocked("semantic_coverage")
        (self.directory / "semantic_review.json").write_bytes(original)
        self.modify_cue(semantic_review={"status": "pass", "cue_ids": [999]})
        self.seal()
        self.assert_blocked("semantic_coverage")

    def test_inline_and_persisted_outcomes_cannot_both_omit_draft_bindings(self):
        outcome = {"cue_ids": [1], "status": "pass"}
        self.modify_cue(semantic_review=outcome)
        write_json(self.directory / "semantic_review.json", {"groups": [outcome]})
        self.seal()
        self.assert_blocked("semantic_coverage")

    def test_semantic_boolean_ids_cannot_impersonate_integer_ids(self):
        original_cues = (self.directory / "synced_cues.json").read_bytes()
        original_review = (self.directory / "semantic_review.json").read_bytes()
        for inline in (True, False):
            with self.subTest(inline=inline):
                if inline:
                    cue = read_json(self.directory / "synced_cues.json")[0]
                    self.modify_cue(semantic_review=dict(cue["semantic_review"], cue_ids=[True]))
                else:
                    review = read_json(self.directory / "semantic_review.json")
                    review["reviews"][0]["groups"][0]["cue_ids"] = [True]
                    write_json(self.directory / "semantic_review.json", review)
                self.seal()
                self.assert_blocked("semantic_coverage")
                (self.directory / "synced_cues.json").write_bytes(original_cues)
                (self.directory / "semantic_review.json").write_bytes(original_review)

    def test_sibling_cues_cannot_reference_different_accepted_attempts(self):
        cue = read_json(self.directory / "synced_cues.json")[0]
        first = dict(cue["semantic_review"], cue_ids=[1, 2], group_id="1:2", draft_hash="first")
        second = dict(first, draft_hash="second")
        cues = [dict(cue, semantic_review=first, start_ms=0, end_ms=950, actual_start_ms=100, actual_end_ms=900),
                dict(cue, id=2, semantic_review=second, start_ms=1000, end_ms=2000, actual_start_ms=1100, actual_end_ms=1900)]
        write_json(self.directory / "synced_cues.json", cues)
        write_json(self.directory / "polished_cues.json", cues)
        write_json(self.directory / "semantic_review.json", {"reviews": [{"groups": [first]}, {"groups": [second]}]})
        self.seal()
        self.assert_blocked("semantic_coverage")

    def test_corrected_semantics_and_unselected_skipped_attempts_can_pass(self):
        cue = read_json(self.directory / "synced_cues.json")[0]
        outcome = dict(cue["semantic_review"], status="corrected", draft_hash="verified-correction")
        self.modify_cue(semantic_review=outcome)
        write_json(self.directory / "semantic_review.json", {"reviews": [
            {"groups": [outcome]}, {"groups": [{"cue_ids": [1], "status": "skipped", "draft_hash": "unselected"}]}]})
        self.seal()
        self.assertTrue(self.validate()["ok"])

    def test_locked_manual_text_cannot_bypass_deterministic_coherence(self):
        self.modify_cue(text_en="There are 12 results.", final_zh="这些都是结果。", manual_override=True, locked=True)
        self.seal()
        self.assert_blocked("cue_coherence")

    def test_recomputed_hard_glossary_issues_block(self):
        write_json(self.job / "glossary.json", {"glossary": {"useful": "有帮助"}, "term_entries": {
            "useful": {"source": "useful", "target": "有帮助", "policy": "translate", "strictness": "hard"}}})
        self.seal()
        self.assert_blocked("hard_terminology")

    def test_report_human_edit_and_hard_term_issues_block(self):
        original = (self.directory / "sync_report.json").read_bytes()
        for key, code in [("human_edit_warnings", "human_edit_warnings"), ("term_hard_violations", "hard_terminology")]:
            report = json.loads(original)
            report[key] = [{"cue_id": 1}]
            write_json(self.directory / "sync_report.json", report)
            self.seal()
            self.assert_blocked(code)
        (self.directory / "sync_report.json").write_bytes(original)

    def test_wrong_upload_path_and_duplicate_selection_block(self):
        self.seal()
        for selected in ([self.directory / "source.mp4"], [self.directory / "output_dub_sub.mp4"], [self.output, self.output], []):
            with self.subTest(selected=selected):
                self.assert_blocked("wrong_video_path", video_paths=selected)

    def test_partial_stitch_blocks_even_when_resealed(self):
        report = read_json(self.job / "stitch_report.json")
        report.update(stitched_chunks=["chunk_001"], missing_chunks=["chunk_002"])
        write_json(self.job / "stitch_report.json", report)
        self.seal()
        self.assert_blocked("partial_coverage")

    def test_missing_chunk_media_blocks_even_when_resealed(self):
        (self.directory / "output_dub_sub.mp4").unlink()
        self.seal()
        self.assert_blocked("missing_media")

    def test_timeline_source_range_mismatch_and_partial_coverage_block(self):
        original = (self.job / "timeline_map.json").read_bytes()
        timeline = json.loads(original)
        timeline["chunks"][1]["source_start_ms"] = 2001
        write_json(self.job / "timeline_map.json", timeline)
        self.seal()
        self.assert_blocked("plan_coverage_mismatch")
        timeline = json.loads(original)
        timeline["chunks"].pop()
        write_json(self.job / "timeline_map.json", timeline)
        self.seal()
        self.assert_blocked("partial_coverage")

    def test_timeline_cannot_redistribute_chunk_time_while_preserving_total(self):
        timeline = read_json(self.job / "timeline_map.json")
        timeline["chunks"][0]["stitched_end_ms"] = 1000
        timeline["chunks"][1]["stitched_start_ms"] = 1000
        write_json(self.job / "timeline_map.json", timeline)
        self.seal()
        self.assert_blocked("plan_coverage_mismatch")

    def test_binding_and_timeline_schema_versions_require_literal_integer_one(self):
        for path in (self.job / "stitch_binding.json", self.directory / "production_binding.json", self.job / "timeline_map.json"):
            with self.subTest(path=path):
                self.seal()
                original = path.read_bytes()
                data = read_json(path)
                data["schema_version"] = True
                write_json(path, data)
                if path.name != "stitch_binding.json":
                    seal_stitch(self.job, self.output)
                self.assert_blocked("invalid_schema")
                path.write_bytes(original)

    def test_stream_copy_is_not_an_implicit_external_exemption(self):
        report = read_json(self.job / "stitch_report.json")
        report["audio_stitch_mode"] = "stream_copy"
        write_json(self.job / "stitch_report.json", report)
        self.seal()
        self.assert_blocked("non_pcm_stitch")

    def test_plan_change_invalidates_upstream_and_stitch_seals(self):
        self.seal()
        write_json(self.job / "meta.json", {"title": "changed"})
        self.assert_blocked("stale_stitch_binding")
        seal_stitch(self.job, self.output)
        self.assert_blocked("stale_chunk_binding")

    def test_probe_failures_do_not_leak_private_exception_text(self):
        self.seal()
        def broken(_):
            raise RuntimeError("private token=secret at C:/private/jobs")
        result = self.assert_blocked("probe_failed", ffprobe_fn=broken)
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("C:/private", json.dumps(result))

    def test_actual_probe_overrides_green_cached_reports(self):
        self.seal()
        def desynced(path):
            return dict(fake_probe(path), audio_duration_ms=fake_probe(path)["video_duration_ms"] + 81)
        self.assert_blocked("av_desync", ffprobe_fn=desynced)
        def origins(path):
            return dict(fake_probe(path), audio_start_pts=4800)
        self.assert_blocked("av_desync", ffprobe_fn=origins)
        def drift(path):
            info = fake_probe(path)
            return dict(info, video_duration_ms=info["video_duration_ms"] + 81,
                        audio_duration_ms=info["audio_duration_ms"] + 81, duration_ms=info["duration_ms"] + 81)
        self.assert_blocked("source_output_drift", ffprobe_fn=drift)

    def test_nonfinite_missing_and_nonpositive_probe_fields_block(self):
        self.seal()
        for updates, code in [({"has_audio": False}, "missing_media_stream"),
                              ({"audio_duration_ms": None}, "invalid_metric"),
                              ({"video_duration_ms": 0}, "invalid_media_duration"),
                              ({"fps": float("inf")}, "invalid_metric"),
                              ({"audio_start_pts": "NaN"}, "invalid_media_clock"),
                              ({"video_time_base": "0/1"}, "invalid_media_clock")]:
            with self.subTest(updates=updates):
                self.assert_blocked(code, ffprobe_fn=lambda p: dict(fake_probe(p), **updates))

    def test_start_time_probe_clocks_and_one_frame_tolerance_supported(self):
        self.seal()
        def slow_fps(path):
            info = {k: v for k, v in fake_probe(path).items() if "_pts" not in k and "_time_base" not in k and "_duration_ts" not in k}
            return dict(info, fps=10.0, audio_start_time="0.020", video_start_time="0.0",
                        duration_ms=info["duration_ms"] + 90, video_duration_ms=info["video_duration_ms"] + 90,
                        audio_duration_ms=info["audio_duration_ms"] + 90)
        self.assertTrue(self.validate(ffprobe_fn=slow_fps)["ok"])

    def external_fixture(self):
        shutil.rmtree(self.job / "chunks")
        media = self.job / "reviewed.mp4"
        media.write_bytes(b"externally reviewed bytes")
        review = {"schema_version": 1, "reviewer": "offline-test-agent", "videos": [{"path": media.name,
            "sha256": hashlib.sha256(media.read_bytes()).hexdigest(), "audio_video_checked": True,
            "content_checked": True, "reason": "Non-narrated external production reviewed directly."}]}
        write_json(self.job / "external_media_review.json", review)
        return media, review

    def test_explicit_external_attestation_passes_with_actual_probe_and_limitation(self):
        media, _ = self.external_fixture()
        result = self.validate(video_paths=[media])
        self.assertTrue(result["ok"], result)
        self.assertEqual(result["checks"]["evidence_mode"], "external_attestation")
        self.assertIn("external_judgment_limitation", [w["code"] for w in result["warnings"]])

    def test_external_stale_hash_and_wrong_upload_path_block(self):
        media, _ = self.external_fixture()
        self.assert_blocked("wrong_video_path", video_paths=[self.output])
        media.write_bytes(b"changed media")
        self.assert_blocked("stale_external_review")

    def test_external_review_cannot_disguise_localization_in_either_layout(self):
        media, review = self.external_fixture()
        for layout in (self.job / "chunks" / "segment_one", self.job / "chunk_001"):
            for name in ("polished_cues.json", "synced_cues.json", "source_meta.json", "source.mp4", "agent_repair.json"):
                with self.subTest(layout=layout, name=name):
                    write_json(layout / name, {})
                    self.assert_blocked("external_localization_bypass")
                    (layout / name).unlink()
        write_json(self.job / "agent_repair.json", {})
        self.assert_blocked("external_localization_bypass")

    def test_external_requires_literal_checks_reviewer_reason_and_full_sha256(self):
        media, review = self.external_fixture()
        cases = [("reviewer", ""), ("schema_version", 2), ("schema_version", True),
                 ("audio_video_checked", 1), ("content_checked", False), ("reason", ""), ("sha256", "abc")]
        for key, value in cases:
            with self.subTest(key=key, value=value):
                bad = copy.deepcopy(review)
                target = bad if key in ("reviewer", "schema_version") else bad["videos"][0]
                target[key] = value
                write_json(self.job / "external_media_review.json", bad)
                self.assertFalse(self.validate(video_paths=[media])["ok"])

    def test_external_confined_path_and_actual_av_probe_required(self):
        media, review = self.external_fixture()
        self.assert_blocked("missing_media_stream", ffprobe_fn=lambda p: dict(fake_probe(p), has_video=False))
        review["videos"][0]["path"] = str(media)
        write_json(self.job / "external_media_review.json", review)
        self.assert_blocked("invalid_external_review")
        review["videos"][0]["path"] = "../outside.mp4"
        write_json(self.job / "external_media_review.json", review)
        self.assert_blocked("invalid_external_review")

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg/ffprobe unavailable")
    def test_real_ffmpeg_external_video_with_default_probe(self):
        media, review = self.external_fixture()
        proc = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "color=c=black:s=160x90:r=25:d=0.4", "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.4",
            "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(media)], capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, "Synthetic ffmpeg fixture generation failed")
        review["videos"][0]["sha256"] = hashlib.sha256(media.read_bytes()).hexdigest()
        write_json(self.job / "external_media_review.json", review)
        result = validate_production(self.job, video_paths=[media])
        self.assertTrue(result["ok"], result)


if __name__ == "__main__":
    unittest.main()
