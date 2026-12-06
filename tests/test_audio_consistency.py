"""Synthetic audio and CLI regression coverage for consistent job-wide mixing."""

from __future__ import annotations

import argparse
import io
import subprocess
import tempfile
import threading
import unittest
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import numpy as np

from yt2bili_proto import cli, media
from yt2bili_proto.media import detect_bgm_profile, probe_bgm_floor, resolve_job_bgm_mode, stitch_chunks
from yt2bili_proto.utils import read_json, write_json


class AudioTestCase(unittest.TestCase):
    def setUp(self) -> None:
        scratch = Path(__file__).resolve().parents[1] / ".scratch"
        scratch.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def tone(self, duration_ms: int, db: float) -> np.ndarray:
        t = np.arange(duration_ms * 16) / 16000
        return np.sin(2 * np.pi * 440 * t) * (10 ** (db / 20)) * np.sqrt(2)

    def wav(self, samples: np.ndarray, name: str = "source.wav") -> Path:
        path = self.root / name
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes((samples * 32767).astype(np.int16).tobytes())
        return path

    def profile(self, mode: str, duration_ms: int = 5000) -> dict:
        return {
            "recommended_mode": mode,
            "non_speech_ms": duration_ms,
            "bg_median_db": -34 if mode == "duck-original" else -58,
            "bg_p90_db": -30 if mode == "duck-original" else -50,
            "bg_steady_ratio": 1.0 if mode == "duck-original" else 0.0,
        }

    def cache_profile(self, index: int, profile: dict, job_dir: Path | None = None) -> None:
        write_json((job_dir or self.root) / "chunks" / f"chunk_{index:03d}" / "bgm_profile.json", profile)


class TestBackgroundDetection(AudioTestCase):
    def test_room_noise_with_cough_or_untranscribed_word_is_not_bgm(self) -> None:
        samples = self.tone(8000, -58)
        samples[:32000] = self.tone(2000, -18)
        samples[64000:68800] = self.tone(300, -12)
        profile = detect_bgm_profile(self.wav(samples), [(0, 2000)])
        self.assertGreater(profile["bg_rms_db"], -38)
        self.assertEqual(profile["recommended_mode"], "none")
        self.assertLessEqual(profile["bg_median_db"], -44)
        self.assertLess(profile["bg_steady_ratio"], 0.1)

    def test_continuous_bed_is_detected_on_both_sides_of_old_1500ms_cliff(self) -> None:
        for gap_ms in (1495, 1505):
            with self.subTest(gap_ms=gap_ms):
                samples = self.tone(2150 + gap_ms, -34)
                samples[:32000] = self.tone(2000, -18)
                profile = detect_bgm_profile(self.wav(samples), [(0, 2000)])
                self.assertEqual(profile["non_speech_ms"], gap_ms)
                self.assertEqual(profile["recommended_mode"], "duck-original")

    def test_quiet_room_stays_none_near_old_duration_cliff_even_with_click(self) -> None:
        for gap_ms in (1495, 1505):
            with self.subTest(gap_ms=gap_ms):
                samples = self.tone(2150 + gap_ms, -58)
                samples[:32000] = self.tone(2000, -18)
                samples[40000:40800] = self.tone(50, -8)
                profile = detect_bgm_profile(self.wav(samples), [(0, 2000)])
                self.assertEqual(profile["recommended_mode"], "none")

    def test_continuous_music_and_outdoor_ambience(self) -> None:
        for db in (-28, -40):
            with self.subTest(db=db):
                samples = self.tone(6000, db)
                samples[:32000] = self.tone(2000, -18)
                profile = detect_bgm_profile(self.wav(samples), [(0, 2000)])
                self.assertEqual(profile["recommended_mode"], "duck-original")
                self.assertGreaterEqual(profile["bg_steady_ratio"], 0.6)

    def test_variable_music_and_noise_beds(self) -> None:
        music = np.concatenate([self.tone(50, db) for db in (-40, -32, -37, -35) * 30])
        rng = np.random.default_rng(123)
        ambience = rng.normal(0, 10 ** (-36 / 20), 16000 * 6)
        for samples in (music, ambience):
            profile = detect_bgm_profile(self.wav(samples), [])
            self.assertEqual(profile["recommended_mode"], "duck-original")

    def test_low_duty_cycle_peaks_are_rejected_even_with_elevated_median(self) -> None:
        samples = np.concatenate([self.tone(50, -30 if i < 11 else -58) for i in range(20)])
        profile = detect_bgm_profile(self.wav(samples), [])
        self.assertGreater(profile["bg_median_db"], -44)
        self.assertLess(profile["bg_steady_ratio"], 0.6)
        self.assertEqual(profile["recommended_mode"], "none")

    def test_empty_tiny_and_fully_transcribed_audio_keep_all_return_keys(self) -> None:
        keys = {
            "speech_rms_db", "bg_rms_db", "bg_to_speech_db", "non_speech_ms",
            "has_significant_bgm", "recommended_mode", "reason",
            "bg_median_db", "bg_p90_db", "bg_steady_ratio",
        }
        for duration, spans in ((0, []), (30, []), (2000, [(0, 2000)])):
            with self.subTest(duration=duration):
                profile = detect_bgm_profile(self.wav(self.tone(duration, -25)), spans)
                self.assertTrue(keys <= profile.keys())
                self.assertEqual(profile["recommended_mode"], "none")

    def test_short_gaps_are_never_combined_into_artificial_windows(self) -> None:
        spans = [(start, start + 100) for start in range(0, 2941, 420)] + [(2940, 3000)]
        profile = detect_bgm_profile(self.wav(self.tone(3000, -25)), spans)
        self.assertGreater(profile["non_speech_ms"], 50)
        self.assertEqual(profile["recommended_mode"], "none")
        self.assertIn("contiguous", profile["reason"])

    def test_speech_margin_excludes_breath_and_reverb(self) -> None:
        samples = self.tone(6000, -58)
        samples[:34400] = self.tone(2150, -18)
        profile = detect_bgm_profile(self.wav(samples), [(0, 2000)])
        self.assertEqual(profile["non_speech_ms"], 3850)
        self.assertLess(profile["bg_p90_db"], -44)
        self.assertEqual(profile["recommended_mode"], "none")


class TestJobResolver(AudioTestCase):
    def test_non_speech_weighted_quorum_does_not_count_each_chunk_equally(self) -> None:
        for index in range(6):
            self.cache_profile(index, self.profile("duck-original", 300))
        self.cache_profile(6, self.profile("none", 15000))
        self.assertEqual(resolve_job_bgm_mode(self.root), "none")
        decision = read_json(self.root / "bgm_decision.json")
        self.assertAlmostEqual(decision["bgm_quorum"], 1800 / 16800, places=4)
        self.assertTrue(decision["locked"])
        self.assertFalse((self.root / "bgm_decision.json.tmp").exists())

    def test_continuous_majority_locks_duck_original(self) -> None:
        self.cache_profile(0, self.profile("duck-original", 6000))
        self.cache_profile(1, self.profile("duck-original", 7000))
        self.cache_profile(2, self.profile("none", 4000))
        self.assertEqual(resolve_job_bgm_mode(self.root), "duck-original")

    def test_continuity_diagnostics_reject_stale_transient_recommendations(self) -> None:
        transient = self.profile("duck-original")
        transient.update(bg_median_db=-56, bg_p90_db=-12, bg_steady_ratio=0.05)
        self.cache_profile(0, transient)
        self.assertEqual(resolve_job_bgm_mode(self.root), "none")

    def test_legacy_profiles_without_new_metrics_are_supported(self) -> None:
        self.cache_profile(0, {"recommended_mode": "duck-original", "non_speech_ms": 10000})
        self.cache_profile(1, {"recommended_mode": "none", "non_speech_ms": 3000})
        self.assertEqual(resolve_job_bgm_mode(self.root), "duck-original")

    def test_persisted_decision_survives_new_profiles_resume_and_source_change(self) -> None:
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("none")), "none")
        before = (self.root / "bgm_decision.json").read_bytes()
        self.cache_profile(0, self.profile("duck-original", 90000))
        with patch.object(media, "probe_bgm_floor", side_effect=AssertionError("must use lock")):
            mode = resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original"),
                                        full_source_path=self.wav(self.tone(4000, -30)))
        self.assertEqual(mode, "none")
        self.assertEqual(before, (self.root / "bgm_decision.json").read_bytes())

    def test_explicit_modes_override_lock_without_rewriting_it(self) -> None:
        resolve_job_bgm_mode(self.root, bgm_profile=self.profile("none"))
        before = (self.root / "bgm_decision.json").read_bytes()
        for mode in ("none", "duck-original", "separate-cpu"):
            with self.subTest(mode=mode):
                self.assertEqual(resolve_job_bgm_mode(self.root, bgm_mode=mode), mode)
                self.assertEqual(before, (self.root / "bgm_decision.json").read_bytes())

    def test_explicit_and_per_chunk_modes_do_not_create_decision(self) -> None:
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_mode="separate-cpu"), "separate-cpu")
        self.assertEqual(resolve_job_bgm_mode(self.root, audio_consistency="per-chunk",
                                             bgm_profile=self.profile("duck-original")), "duck-original")
        self.assertEqual(resolve_job_bgm_mode(self.root, audio_consistency="per-chunk"), "none")
        self.assertFalse((self.root / "bgm_decision.json").exists())

    def test_per_chunk_bypasses_existing_global_lock(self) -> None:
        resolve_job_bgm_mode(self.root, bgm_profile=self.profile("none"))
        self.assertEqual(resolve_job_bgm_mode(self.root, audio_consistency="per-chunk",
                                             bgm_profile=self.profile("duck-original")), "duck-original")

    def test_no_evidence_does_not_lock_before_first_prepared_chunk(self) -> None:
        self.assertEqual(resolve_job_bgm_mode(self.root), "none")
        self.assertFalse((self.root / "bgm_decision.json").exists())
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original")), "duck-original")

    def test_full_video_music_overrides_first_quiet_chunk_and_locks(self) -> None:
        source = self.wav(self.tone(16000, -34))
        mode = resolve_job_bgm_mode(self.root, bgm_profile=self.profile("none"), full_source_path=source)
        self.assertEqual(mode, "duck-original")
        self.assertTrue(read_json(self.root / "bgm_decision.json")["full_source_probe"]["has_significant_bgm"])

    def test_full_video_quiet_floor_overrides_first_noisy_chunk(self) -> None:
        samples = self.tone(16000, -58)
        samples[:16000 * 5] = self.tone(5000, -18)
        samples[16000 * 9:16000 * 9 + 4800] = self.tone(300, -12)
        source = self.wav(samples)
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original"),
                                             full_source_path=source), "none")

    def test_probe_without_chunk_profiles_and_cached_wav_discovery(self) -> None:
        self.wav(self.tone(4000, -34), "full_source.wav")
        self.assertEqual(resolve_job_bgm_mode(self.root), "duck-original")
        decision = read_json(self.root / "bgm_decision.json")
        self.assertEqual(decision["profile_count"], 0)
        self.assertTrue(decision["locked"])

    def test_cached_compressed_full_audio_is_probed_without_video(self) -> None:
        source = self.root / "full_audio.m4a"
        source.write_bytes(b"0" * 11000)
        probe_result = {**self.profile("duck-original"), "has_significant_bgm": True, "sampled_ms": 8000}
        with patch.object(media, "probe_bgm_floor", return_value=probe_result) as probe:
            self.assertEqual(resolve_job_bgm_mode(self.root), "duck-original")
        probe.assert_called_once_with(source)

    def test_empty_full_source_does_not_lock_before_real_preparation(self) -> None:
        self.wav(self.tone(0, -30), "full_source.wav")
        self.assertEqual(resolve_job_bgm_mode(self.root), "none")
        self.assertFalse((self.root / "bgm_decision.json").exists())
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original")), "duck-original")

    def test_failed_probe_falls_back_to_profiles_and_records_failure(self) -> None:
        source = self.root / "broken.mp4"
        source.write_bytes(b"broken")
        with patch.object(media, "probe_bgm_floor", side_effect=ValueError("invalid media")):
            with self.assertLogs(media.__name__, level="WARNING"):
                self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original"),
                                                     full_source_path=source), "duck-original")
        self.assertEqual(read_json(self.root / "bgm_decision.json")["probe_error"], "invalid media")

    def test_invalid_policy_and_invalid_lock_fail_clearly(self) -> None:
        with self.assertRaises(ValueError):
            resolve_job_bgm_mode(self.root, audio_consistency="typo")
        write_json(self.root / "bgm_decision.json", {"locked": True, "effective_bgm_mode": "auto"})
        with self.assertRaisesRegex(ValueError, "Invalid locked BGM decision"):
            resolve_job_bgm_mode(self.root)

    def test_concurrent_first_writers_return_the_same_persisted_mode(self) -> None:
        barrier = threading.Barrier(2)
        persist = media._persist_bgm_decision

        def simultaneous_persist(path, decision):
            barrier.wait(timeout=3)
            return persist(path, decision)

        with patch.object(media, "_persist_bgm_decision", side_effect=simultaneous_persist):
            with ThreadPoolExecutor(max_workers=2) as executor:
                futures = [executor.submit(resolve_job_bgm_mode, self.root, bgm_profile=self.profile(mode))
                           for mode in ("none", "duck-original")]
                modes = [future.result(timeout=5) for future in futures]
        locked = read_json(self.root / "bgm_decision.json")["effective_bgm_mode"]
        self.assertEqual(modes, [locked, locked])
        self.assertFalse((self.root / "bgm_decision.lock").exists())

    def test_failed_atomic_write_releases_writer_lock(self) -> None:
        with patch.object(media, "write_json", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original"))
        self.assertFalse((self.root / "bgm_decision.lock").exists())
        self.assertEqual(resolve_job_bgm_mode(self.root, bgm_profile=self.profile("duck-original")), "duck-original")


class TestFullSourceProbe(AudioTestCase):
    def test_dense_narration_does_not_mistake_soft_speech_for_room_floor(self) -> None:
        # Most frames contain speech; only the lower decile includes true room gaps.
        levels = [-70] * 5 + [-50] * 5 + [-42] * 10 + [-32] * 15 + [-18] * 65
        samples = np.concatenate([self.tone(50, db) for db in levels])
        profile = probe_bgm_floor(self.wav(samples))
        self.assertEqual(profile["recommended_mode"], "none")
        self.assertLessEqual(profile["bg_median_db"], -44)

    def test_lower_mode_ignores_speech_but_retains_continuous_music(self) -> None:
        for floor, expected in ((-58, "none"), (-35, "duck-original")):
            with self.subTest(floor=floor):
                samples = self.tone(8000, floor)
                samples[:64000] = self.tone(4000, -18)
                profile = probe_bgm_floor(self.wav(samples))
                self.assertEqual(profile["recommended_mode"], expected)
                self.assertAlmostEqual(profile["bg_median_db"], floor, delta=0.4)

    def test_video_decode_is_bounded_and_evenly_distributed_without_ml(self) -> None:
        pcm = (self.tone(8000, -34) * 32767).astype(np.int16).tobytes()
        result = subprocess.CompletedProcess([], 0, stdout=pcm, stderr=b"")
        with patch.object(media, "ffprobe_media", return_value={"duration_ms": 900000}):
            with patch.object(media.subprocess, "run", return_value=result) as decode:
                profile = probe_bgm_floor(self.root / "video.mp4")
        self.assertEqual(decode.call_count, 12)
        self.assertEqual(profile["sampled_ms"], 96000)
        self.assertEqual(profile["recommended_mode"], "duck-original")
        starts = []
        for call in decode.call_args_list:
            argv = call.args[0]
            self.assertEqual(argv[argv.index("-t") + 1], "8.000")
            starts.append(float(argv[argv.index("-ss") + 1]))
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1], 892)
        self.assertTrue(all(a < b for a, b in zip(starts, starts[1:])))


class TestCLIConsistency(AudioTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.job_dir = self.root / "job"
        self.chunks = [
            {"chunk_id": f"chunk_{index:03d}", "chunk_index": index, "title": f"Part {index}",
             "source_start_ms": index * 4000, "source_end_ms": (index + 1) * 4000, "duration_ms": 4000}
            for index in range(3)
        ]
        self.meta = {"title": "Example", "source_type": "url", "source": "https://example.test/video"}
        write_json(self.job_dir / "meta.json", self.meta)
        write_json(self.job_dir / "chunks.json", self.chunks)

    def args(self, *flags: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli._add_render_flags(parser)
        args = parser.parse_args(list(flags))
        args.jobs_dir, args.job, args.chunk, args.range = str(self.root), "job", 0, None
        args.from_chunk, args.to_chunk = 0, None
        args.force_rerun, args.no_prefetch, args.no_full_source = False, True, False
        # These cases isolate the audio policy; Pass-0 has dedicated integration coverage.
        args.no_global_glossary_pass = True
        return args

    def run_all(self, profiles: list[dict], source: Path, args: argparse.Namespace | None = None,
                skipped: list[bool] | None = None, completed_check=None) -> tuple[dict, list[str]]:
        modes = []

        def prepare(job_dir, chunk, **kwargs):
            profile = profiles[chunk["chunk_index"]]
            self.cache_profile(chunk["chunk_index"], profile, job_dir)
            return {"chunk_dir": job_dir / "chunks" / chunk["chunk_id"], "bgm_profile": profile,
                    "prep_elapsed_s": 0.0}

        def execute(job_dir, chunk, **kwargs):
            modes.append(kwargs["effective_bgm_mode_override"])
            return {"ok": True, "chunk_id": chunk["chunk_id"],
                    "effective_bgm_mode": kwargs["effective_bgm_mode_override"]}

        with ExitStack() as stack:
            stack.enter_context(patch.object(cli, "_resolve_cli_llm_configs", return_value=(None, None, None)))
            def staged_source(meta, directory, **kwargs):
                target = directory / "full_source.mp4"
                target.write_bytes(source.read_bytes())
                return target
            stack.enter_context(patch.object(cli, "download_full_source", side_effect=staged_source))
            stack.enter_context(patch.object(cli, "ffprobe_media", return_value={
                "duration_ms": 12000, "has_video": True, "has_audio": True}))
            stack.enter_context(patch.object(cli, "_is_chunk_completed", side_effect=completed_check or skipped or [False] * 3))
            stack.enter_context(patch.object(cli, "_prepare_chunk_stage", side_effect=prepare))
            stack.enter_context(patch.object(cli, "_execute_chunk_stage", side_effect=execute))
            stack.enter_context(redirect_stderr(io.StringIO()))
            result = cli.cmd_run_all(args or self.args())
        return result, modes

    def test_run_all_first_quiet_chunk_agrees_with_full_video_music(self) -> None:
        source = self.wav(self.tone(12000, -34))
        result, modes = self.run_all([self.profile(mode) for mode in ("none", "duck-original", "none")], source)
        self.assertEqual(modes, ["duck-original"] * 3)
        self.assertEqual([entry["effective_bgm_mode"] for entry in result["results"]], modes)

    def test_run_all_alternating_noisy_profiles_use_one_quiet_video_mode(self) -> None:
        samples = self.tone(12000, -58)
        samples[:32000] = self.tone(2000, -18)
        result, modes = self.run_all([self.profile(mode) for mode in ("duck-original", "none", "duck-original")],
                                    self.wav(samples))
        self.assertEqual(modes, ["none"] * 3)
        self.assertEqual(result["executed"], 3)

    def test_run_all_per_chunk_opt_out_keeps_local_modes(self) -> None:
        expected = ["none", "duck-original", "none"]
        _, modes = self.run_all([self.profile(mode) for mode in expected], self.wav(self.tone(12000, -34)),
                                self.args("--audio-consistency", "per-chunk"))
        self.assertEqual(modes, expected)
        self.assertFalse((self.job_dir / "bgm_decision.json").exists())

    def test_run_all_explicit_override_is_uniform_and_does_not_lock(self) -> None:
        _, modes = self.run_all([self.profile("none")] * 3, self.wav(self.tone(12000, -34)),
                                self.args("--bgm-mode", "separate-cpu"))
        self.assertEqual(modes, ["separate-cpu"] * 3)
        self.assertFalse((self.job_dir / "bgm_decision.json").exists())

    def test_resumed_run_all_retains_existing_lock_for_later_chunks(self) -> None:
        resolve_job_bgm_mode(self.job_dir, bgm_profile=self.profile("none"))
        result, modes = self.run_all([self.profile("duck-original")] * 3, self.wav(self.tone(12000, -34)),
                                    skipped=[True, False, False])
        self.assertEqual(modes, ["none", "none"])
        self.assertEqual(result["skipped"], 1)

    def test_run_all_prefetch_cannot_change_locked_mode(self) -> None:
        args = self.args()
        args.no_prefetch = False
        _, modes = self.run_all([self.profile(mode) for mode in ("none", "duck-original", "none")],
                                self.wav(self.tone(12000, -34)), args)
        self.assertEqual(modes, ["duck-original"] * 3)

    def test_legacy_resume_reruns_completed_chunks_that_disagree_with_new_lock(self) -> None:
        from yt2bili_proto.translation.semantic import SEMANTIC_REVIEW_POLICY
        original_completion_check = cli._is_chunk_completed
        for index, mode in enumerate(("none", "duck-original", "none")):
            chunk_dir = self.job_dir / "chunks" / self.chunks[index]["chunk_id"]
            chunk_dir.mkdir(parents=True)
            (chunk_dir / "output_dub_sub.mp4").write_bytes(b"0" * 60000)
            write_json(chunk_dir / "semantic_review.json", {"policy": SEMANTIC_REVIEW_POLICY, "reviews": []})
            write_json(chunk_dir / "synced_cues.json", [])
            write_json(chunk_dir / "polished_cues.json", [])
            (chunk_dir / "dub_master.wav").write_bytes(b"synthetic")
            (chunk_dir / "mix_final.wav").write_bytes(b"synthetic")
            write_json(chunk_dir / "sync_report.json", {
                "chunk": self.chunks[index], "config": {"bgm_mode": mode},
                "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0},
            })
            self.cache_profile(index, self.profile("none"), self.job_dir)
        source = self.wav(self.tone(12000, -58), "job/full_source.wav")
        result, modes = self.run_all([self.profile("none")] * 3, source,
                                    completed_check=original_completion_check)
        self.assertEqual(modes, ["none"])
        self.assertEqual((result["executed"], result["skipped"]), (1, 2))
        self.assertEqual(result["results"][1]["chunk_id"], "chunk_001")

    def test_existing_lock_invalidates_completed_chunks_with_wrong_mode(self) -> None:
        chunk_dir = self.job_dir / "chunks" / "chunk_000"
        chunk_dir.mkdir(parents=True)
        (chunk_dir / "output_dub_sub.mp4").write_bytes(b"0" * 60000)
        write_json(chunk_dir / "sync_report.json", {
            "chunk": self.chunks[0], "config": {"bgm_mode": "duck-original"},
            "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0},
        })
        self.assertTrue(cli._is_chunk_completed(chunk_dir, bilingual=False, both_subs=False))
        self.assertFalse(cli._is_chunk_completed(chunk_dir, bilingual=False, both_subs=False, expected_bgm_mode="none"))

    def test_run_chunk_and_re_render_share_the_persisted_global_decision(self) -> None:
        resolve_job_bgm_mode(self.job_dir, bgm_profile=self.profile("duck-original"))
        args = self.args()
        args.chunk = 2
        chunk_dir = self.job_dir / "chunks" / "chunk_002"
        chunk_dir.mkdir(parents=True)
        (chunk_dir / "source.mp4").touch()
        write_json(chunk_dir / "polished_cues.json", [])
        write_json(chunk_dir / "bgm_profile.json", self.profile("none"))
        with ExitStack() as stack:
            stack.enter_context(patch.object(cli, "_resolve_cli_llm_configs", return_value=(None, None, None)))
            stack.enter_context(patch.object(cli, "_prepare_chunk_stage", return_value={
                "chunk_dir": chunk_dir, "bgm_profile": self.profile("none"), "prep_elapsed_s": 0.0,
            }))
            execute = stack.enter_context(patch.object(cli, "_execute_chunk_stage", return_value={}))
            stack.enter_context(patch.object(cli, "ffprobe_media", return_value={"duration_ms": 4000}))
            dub = stack.enter_context(patch.object(cli, "_dub_mix_and_render", return_value={}))
            stack.enter_context(redirect_stderr(io.StringIO()))
            cli.cmd_run_chunk(args)
            cli.cmd_re_render(args)
        self.assertEqual(execute.call_args.kwargs["effective_bgm_mode_override"], "duck-original")
        self.assertEqual(dub.call_args.kwargs["effective_bgm_mode_override"], "duck-original")
        self.assertEqual(dub.call_args.kwargs["audio_consistency"], "global")

    def test_direct_dub_calls_with_safe_defaults_mix_using_global_lock(self) -> None:
        info = dict(duration_ms=4000, video_duration_ms=4000, audio_duration_ms=4000,
                    width=640, height=360, fps=30)
        with ExitStack() as stack:
            stack.enter_context(patch.object(cli, "resolve_video_encoder", return_value={"name": "example", "codec": "h264"}))
            stack.enter_context(patch.object(cli, "sync_cues_and_assemble", return_value=([], self.root / "dub.wav")))
            mix = stack.enter_context(patch.object(cli, "mix_audio", return_value=self.root / "mix.wav"))
            stack.enter_context(patch.object(cli, "generate_subtitles", return_value=(self.root / "sub.srt", self.root / "sub.ass", [])))
            stack.enter_context(patch.object(cli, "render_chunk_outputs", return_value=(self.root / "clean.mp4", self.root / "sub.mp4")))
            stack.enter_context(patch("yt2bili_proto.render.ffprobe_media", return_value=info))
            stack.enter_context(redirect_stderr(io.StringIO()))
            for index, mode in enumerate(("none", "duck-original")):
                chunk_dir = self.job_dir / "chunks" / self.chunks[index]["chunk_id"]
                chunk_dir.mkdir(parents=True)
                result = cli._dub_mix_and_render(
                    job_dir=self.job_dir, chunk_dir=chunk_dir, meta=self.meta, chunk=self.chunks[index],
                    source_video=chunk_dir / "source.mp4", src_info=info, polished_cues=[], glossary_data={},
                    bgm_profile=self.profile(mode), bgm_mode="auto", voice="tech", tts_provider="example",
                    tts_rate="+0%", bilingual=False, both_subs=False, sub_box=False, asr_model="example", use_editable=False,
                )
                self.assertEqual(result["effective_bgm_mode"], "none")
            result = cli._dub_mix_and_render(
                job_dir=self.job_dir, chunk_dir=chunk_dir, meta=self.meta, chunk=self.chunks[1],
                source_video=chunk_dir / "source.mp4", src_info=info, polished_cues=[], glossary_data={},
                bgm_profile=self.profile("duck-original"), bgm_mode="auto", voice="tech", tts_provider="example",
                tts_rate="+0%", bilingual=False, both_subs=False, sub_box=False, asr_model="example", use_editable=False,
                audio_consistency="per-chunk", effective_bgm_mode_override="none",
            )
            self.assertEqual(result["effective_bgm_mode"], "duck-original")
        self.assertEqual([call.kwargs["bgm_mode"] for call in mix.call_args_list], ["none", "none", "duck-original"])

    def test_render_flags_default_to_global_and_accept_per_chunk(self) -> None:
        self.assertEqual(self.args().audio_consistency, "global")
        self.assertEqual(self.args("--audio-consistency", "per-chunk").audio_consistency, "per-chunk")


class TestStitchConsistency(AudioTestCase):
    def stitch(self, modes: list[str | None], *, missing: bool = False, pcm: bool = False) -> dict:
        chunks = [{"chunk_id": f"chunk_{index:03d}", "source_start_ms": index * 1000,
                   "source_end_ms": (index + 1) * 1000} for index in range(len(modes) + int(missing))]
        write_json(self.root / "chunks.json", chunks)
        for index, mode in enumerate(modes):
            chunk_dir = self.root / "chunks" / chunks[index]["chunk_id"]
            chunk_dir.mkdir(parents=True)
            (chunk_dir / "output_dub_sub.mp4").touch()
            if mode is not None:
                write_json(chunk_dir / "sync_report.json", {"config": {"bgm_mode": mode}})
            if pcm:
                (chunk_dir / "mix_final.wav").write_bytes(b"0" * 100)
        from fractions import Fraction
        with patch.object(media, "run_cmd"), patch.object(media, "_concat_pcm_wavs_48k"), patch.object(media, "_video_concat_boundaries", return_value=([Fraction(i) for i in range(len(modes) + 1)], Fraction(1, 30000))):
            if pcm:
                for chunk in chunks[:len(modes)]:
                    wav = self.root / "chunks" / chunk["chunk_id"] / "mix_final.wav"
                    with wave.open(str(wav), "wb") as stream:
                        stream.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                        stream.writeframes(bytes(48000 * 2))
            timing = {"video_time_base": "1/30000", "video_start_pts": 0, "video_duration_ts": 30000,
                      "video_frame_rate": "30/1", "audio_time_base": "1/48000", "audio_start_pts": 0}
            with patch.object(media, "ffprobe_media", return_value={"video_duration_ms": 4000, "audio_duration_ms": 4000, **timing}):
                stitch_chunks(self.root)
        return read_json(self.root / "stitch_report.json")

    def test_mixed_modes_write_warning_and_log_it(self) -> None:
        with self.assertLogs(media.__name__, level="WARNING") as logs:
            report = self.stitch(["none", "duck-original", "none"])
        self.assertFalse(report["bgm_mode_consistent"])
        self.assertEqual(report["bgm_modes_seen"], ["duck-original", "none"])
        self.assertIn("chunk boundaries", report["bgm_consistency_warning"])
        self.assertIn("Mixed BGM modes", logs.output[0])

    def test_uniform_modes_are_consistent_in_pcm_stitch_path(self) -> None:
        report = self.stitch(["duck-original", "duck-original"], pcm=True)
        self.assertTrue(report["bgm_mode_consistent"])
        self.assertEqual(report["bgm_modes_seen"], ["duck-original"])
        self.assertIsNone(report["bgm_consistency_warning"])
        self.assertEqual(report["audio_stitch_mode"], "pcm_zero_drift")

    def test_missing_chunk_reports_remain_compatible(self) -> None:
        report = self.stitch([None, "none"], missing=True)
        self.assertTrue(report["bgm_mode_consistent"])
        self.assertEqual(report["bgm_modes_seen"], ["none"])
        self.assertEqual(report["missing_chunks"], ["chunk_002"])

    def test_cmd_stitch_surfaces_all_consistency_fields(self) -> None:
        with self.assertLogs(media.__name__, level="WARNING"):
            report = self.stitch(["none", "duck-original"])
        args = argparse.Namespace(jobs_dir=str(self.root.parent), job=self.root.name, clean=False, bilingual=False)
        with patch.object(cli, "stitch_chunks", return_value=self.root / "stitched_dub_sub.mp4"):
            result = cli.cmd_stitch(args)
        for key in ("bgm_modes_seen", "bgm_mode_consistent", "bgm_consistency_warning"):
            self.assertEqual(result[key], report[key])


if __name__ == "__main__":
    unittest.main()
