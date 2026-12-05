"""Offline acceptance tests for Issue #6 configuration and artifact contracts."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, media, render, translator
from yt2bili_proto.config import (
    ConfigError, LLMConfig, load_app_config, resolve_app_llm_configs,
    resolve_audio_mix_config, stage_call_kwargs,
)
from yt2bili_proto.subtitle_variants import CHUNK_FILENAMES, STITCH_FILENAMES, chunk_output_for_variant
from yt2bili_proto.utils import read_json, sha256_obj, write_json


class ConvergenceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        scratch = Path(__file__).resolve().parents[1] / ".scratch"
        scratch.mkdir(exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)
        env = patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("YT2BILI_")}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def toml(self, text: str, name: str = "yt2bili.toml") -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path

    def args(self, *flags: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli._add_render_flags(parser)
        args = parser.parse_args(flags)
        args.jobs_dir, args.job, args.chunk, args.range = str(self.root.parent), self.root.name, 0, None
        args.from_chunk, args.to_chunk = 0, None
        args.no_full_source, args.no_prefetch, args.force_rerun = True, True, False
        return args


class TestConfigLayers(ConvergenceTestCase):
    def test_local_deep_overlay_preserves_sibling_tables_and_nested_keys(self) -> None:
        self.toml('''[llm.tier1]
model="shared"
timeout=45
extra_body={ metadata={ shared="yes", replaced="old" }, flags=[1,2] }
[llm.tier2]
model="second"
[llm.stages.translate_block]
max_tokens=1234
temperature=0.4
[audio]
preset="balanced"
orig_weight=0.31
bgm_mode="none"
''')
        self.toml('''[llm.tier1]
model="local"
extra_body={ metadata={ replaced="new" }, flags=[3] }
[llm.stages.translate_block]
temperature=0
[audio]
dub_weight=1.25
''', "yt2bili.local.toml")
        app = load_app_config()
        self.assertEqual((app.tier1.model, app.tier1.timeout, app.tier2.model), ("local", 45, "second"))
        self.assertEqual(app.tier1.extra_body, {"metadata": {"shared": "yes", "replaced": "new"}, "flags": [3]})
        tier1, _, _ = resolve_app_llm_configs(app)
        self.assertEqual(stage_call_kwargs(tier1, "translate_block"), dict(max_tokens=1234, temperature=0, retries=3, timeout=45))
        audio = resolve_audio_mix_config(app_config=app)
        self.assertEqual((audio.orig_weight, audio.dub_weight, audio.duck_ratio, audio.bgm_mode), (0.31, 1.25, 8, "none"))

    def test_local_only_discovery_and_blank_environment_path(self) -> None:
        self.toml('[llm.tier1]\nmodel="local-only"', "yt2bili.local.toml")
        os.environ["YT2BILI_CONFIG"] = "  "
        self.assertEqual(load_app_config().tier1.model, "local-only")

    def test_explicit_and_environment_paths_ignore_even_invalid_local_overlay(self) -> None:
        explicit = self.toml('[llm.tier1]\nmodel="explicit"')
        environment = self.toml('[llm.tier1]\nmodel="environment"', "environment.toml")
        self.toml('invalid TOML [', "yt2bili.local.toml")
        os.environ["YT2BILI_CONFIG"] = str(environment)
        self.assertEqual(load_app_config().tier1.model, "environment")
        self.assertEqual(load_app_config(explicit).tier1.model, "explicit")
        with self.assertRaises(FileNotFoundError):
            load_app_config("absent.toml")

    def test_local_preset_resets_lower_gains_but_preserves_bgm_routing(self) -> None:
        self.toml('[audio]\npreset="balanced"\norig_weight=0.7\nduck_ratio=3\nbgm_mode="none"')
        self.toml('[audio]\npreset="subtle"\ndub_weight=1.4', "yt2bili.local.toml")
        app = load_app_config()
        cfg = resolve_audio_mix_config(app_config=app)
        self.assertEqual((cfg.orig_weight, cfg.duck_ratio, cfg.dub_weight, cfg.bgm_mode), (0.08, 14, 1.4, "none"))
        with patch.dict(os.environ, {"YT2BILI_AUDIO_PRESET": "clean", "YT2BILI_AUDIO_DUB_WEIGHT": "1.1"}):
            cfg = resolve_audio_mix_config(app_config=app)
            self.assertEqual((cfg.orig_weight, cfg.bgm_weight, cfg.dub_weight), (0, 0, 1.1))
            cfg = resolve_audio_mix_config(app_config=app, preset="balanced", orig_weight=0.4)
            self.assertEqual((cfg.orig_weight, cfg.dub_weight, cfg.duck_ratio, cfg.bgm_mode), (0.4, 1, 8, "none"))

    def test_invalid_lower_layer_cannot_be_hidden_by_local_replacement(self) -> None:
        for invalid in ('[llm.tier1]\ntimeout=-1', '[llm.tier1]\napi_key="synthetic"', '[audio]\norig_weight=-1'):
            with self.subTest(invalid=invalid):
                self.toml(invalid)
                self.toml('[llm.tier1]\ntimeout=30\n[audio]\norig_weight=0.1', "yt2bili.local.toml")
                with self.assertRaises(ConfigError) as caught:
                    load_app_config()
                self.assertIn("yt2bili.toml", str(caught.exception))
                self.assertNotIn("synthetic", str(caught.exception))

    def test_invalid_local_table_has_file_context(self) -> None:
        self.toml('[llm.tier1]\nmodel="base"')
        for invalid in ('[llm.tier1]\nunknown=true', '[llm.stages.tier1_term_repair]\nretries=false', 'audio=1'):
            self.toml(invalid, "yt2bili.local.toml")
            with self.subTest(invalid=invalid), self.assertRaises(ConfigError) as caught:
                load_app_config()
            self.assertIn("yt2bili.local.toml", str(caught.exception))


class ChatResponse:
    def __init__(self, content: str, finish_reason: str = "stop") -> None:
        self.content, self.finish_reason = content, finish_reason

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        return json.dumps({"choices": [{"finish_reason": self.finish_reason, "message": {"content": self.content}}]}).encode()


class TestConvergedLLMStages(ConvergenceTestCase):
    def configs(self):
        self.toml('''[llm.tier1]
base_url="https://api.openai.com/v1"
model="gpt-4.1"
thinking_level="low"
[llm.tier2]
model="second"
[llm.stages.glossary_pass0_global]
max_tokens=1300
temperature=0
retries=1
thinking_level="high"
[llm.stages.tier1_term_repair]
max_tokens=700
max_tokens_per_cue=100
temperature=0.2
retries=2
thinking_level="medium"
''')
        return resolve_app_llm_configs(load_app_config())

    def pass0(self, cfg):
        candidates = [{"term": "snapshot", "freq": 2, "signals": [], "examples": ["A snapshot."]}]
        with patch.object(translator, "recall_global_term_candidates", return_value=candidates):
            return translator.build_global_pass0_glossary(
                [({"chunk_id": "chunk_000", "chunk_index": 0}, [{"id": 1, "text_en": "A snapshot."}])],
                meta={"title": "Demo"}, llm_config=cfg,
            )

    def repair(self, cfg):
        return translator._repair_tier1_group_terminology(
            [{"id": 1, "sentence_id": 1, "text_en": "A snapshot."}],
            block_out={1: ("A snapshot.", "一张图片")}, budgets={1: (3, 6)}, glossary_data={"glossary": {}},
            term_issues=["snapshot missing"], style="demo", use_duration_budget=False,
            llm_config=cfg, tracker=None,
        )

    def test_new_stages_reach_wire_with_toml_budget_and_thinking(self) -> None:
        tier1, tier2, fallback = self.configs()
        self.assertEqual(set(tier1.stage_overrides), {"glossary_pass0_global", "tier1_term_repair"})
        self.assertEqual(set(tier2.stage_overrides), {"glossary_pass0_global"})
        self.assertEqual(fallback.stage_overrides, {})
        responses = [
            ChatResponse(json.dumps({"decisions": [{"candidate_id": sha256_obj(["candidate", "snapshot"]),
                                                    "source": "snapshot", "action": "ignore"}]})),
            ChatResponse('[{"id":1,"zh":"一份快照"}]'),
        ]
        with patch.object(translator.urllib.request, "urlopen", side_effect=responses) as call:
            self.pass0(tier1)
            self.repair(tier1)
        payloads = [json.loads(c.args[0].data) for c in call.call_args_list]
        self.assertEqual([(p["max_tokens"], p["temperature"], p["reasoning_effort"]) for p in payloads],
                         [(1300, 0, "high"), (700, 0.2, "medium")])

    def test_new_stages_fail_fast_on_rejected_requests_and_config(self) -> None:
        cfg, _, _ = self.configs()
        for operation in (self.pass0, self.repair):
            for error in (ConfigError("invalid settings"), translator.LLMRequestRejectedError("HTTP 400")):
                with self.subTest(operation=operation.__name__, error=type(error).__name__):
                    with patch.object(translator, "_call_llm_api", side_effect=error) as call:
                        with self.assertRaises(type(error)):
                            operation(cfg)
                    self.assertEqual(call.call_count, 1)

    def test_tier2_default_headroom_keeps_length_split_recovery(self) -> None:
        cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-4.1")
        items = [{"id": i, "en_clean": f"Item {i}.", "zh_current": "原文", "target_syl": 4,
                  "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1500} for i in (1, 2)]
        with patch.object(translator.urllib.request, "urlopen", side_effect=[
            ChatResponse('[{"id":1,', "length"), ChatResponse('[{"id":1,"zh":"第一条"}]'),
            ChatResponse('[{"id":2,"zh":"第二条"}]'),
        ]) as call:
            result = translator.batch_rewrite_cues_tier2(flagged_items=items, glossary={}, tier2_config=cfg)
        self.assertEqual(result, {1: "第一条", 2: "第二条"})
        self.assertEqual([json.loads(c.args[0].data)["max_tokens"] for c in call.call_args_list], [8192] * 3)


class TestStoryProgress(ConvergenceTestCase):
    def test_earlier_rerun_updates_snapshot_without_regressing_top_level(self) -> None:
        path = self.root / "story_state.json"
        for index in (24, 22, 23, 24, 21):
            translator._update_story_state(
                path, meta={"title": "Demo"}, chunk={"chunk_index": index, "chunk_id": f"chunk_{index:03d}"},
                chunk_summary=f"Summary {index}", out_cues=[{"text_en": f"Cue {index}", "zh_initial": f"中文 {index}"}],
                video_premise="Frozen premise" if index == 24 else "Replacement premise",
            )
            report = read_json(path)
            self.assertEqual((report["last_chunk_index"], report["last_chunk_id"], report["recent_summary"]),
                             (24, "chunk_024", "Summary 24"))
            self.assertEqual(report["summary"], report["chunk_snapshots"]["24"]["summary"])
            self.assertEqual(report["tail_cues"], report["chunk_snapshots"]["24"]["tail_cues"])
            self.assertEqual(report["premise"], "Frozen premise")
        self.assertEqual(report["chunk_snapshots"]["22"]["summary"], "Summary 22")
        self.assertEqual(translator.load_story_context(path, 23)[1], "Summary 22")
        self.assertEqual(translator.load_story_context(path, 25)[1], "Summary 24")


class TestSubtitleArtifacts(ConvergenceTestCase):
    def chunk_report(self, variant: str, *, both: bool = False, legacy: bool = False) -> dict:
        report = {"config": {"bilingual": variant == "bilingual", "bgm_mode": "none", "has_bilingual_mp4": both},
                  "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0}, "glossary_fingerprint": "frozen"}
        if not legacy:
            report["subtitle_variant"] = variant
            report["subtitle_variants"] = ["zh_single", "bilingual"] if both else [variant]
        write_json(self.root / "sync_report.json", report)
        return report

    def test_resume_checks_variant_audio_lock_and_glossary_together(self) -> None:
        for filename in CHUNK_FILENAMES.values():
            (self.root / filename).write_bytes(b"0" * 60000)
        for variant in CHUNK_FILENAMES:
            self.chunk_report(variant)
            flags = dict(bilingual=variant == "bilingual", both_subs=False, no_sub=variant == "none")
            self.assertTrue(cli._is_chunk_completed(self.root, **flags, expected_bgm_mode="none", expected_glossary_fingerprint="frozen"))
            self.assertFalse(cli._is_chunk_completed(self.root, **flags, expected_bgm_mode="duck-original"))
            self.assertFalse(cli._is_chunk_completed(self.root, **flags, expected_glossary_fingerprint="old"))
        self.chunk_report("bilingual")
        self.assertFalse(cli._is_chunk_completed(self.root, bilingual=False, both_subs=False))
        self.assertFalse(cli._is_chunk_completed(self.root, bilingual=False, both_subs=True))
        self.chunk_report("zh_single", both=True)
        self.assertTrue(cli._is_chunk_completed(self.root, bilingual=False, both_subs=True))

    def test_legacy_bilingual_sub_file_is_read_only_as_bilingual(self) -> None:
        legacy_file = self.root / "output_dub_sub.mp4"
        legacy_file.write_bytes(b"0" * 60000)
        self.chunk_report("bilingual", legacy=True)
        self.assertEqual(chunk_output_for_variant(self.root, "bilingual"), legacy_file)
        self.assertTrue(cli._is_chunk_completed(self.root, bilingual=True, both_subs=False))
        self.assertFalse(cli._is_chunk_completed(self.root, bilingual=False, both_subs=False))
        self.chunk_report("bilingual")
        self.assertIsNone(chunk_output_for_variant(self.root, "bilingual"))

    def render_variant(self, *, bilingual=False, both_subs=False, no_sub=False):
        info = {"duration_ms": 1500, "video_duration_ms": 1500, "audio_duration_ms": 1500,
                "width": 640, "height": 360, "fps": 30}
        def fake_render(**kwargs):
            clean = self.root / "output_dub_clean.mp4"
            output = self.root / kwargs.get("sub_filename", "output_dub_sub.mp4") if kwargs["ass_path"] is not None else clean
            clean.write_bytes(b"0" * 60000)
            output.write_bytes(b"0" * 60000)
            return clean, output
        with ExitStack() as stack:
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(patch.object(cli, "resolve_video_encoder", return_value={"name": "x264", "codec": "h264"}))
            stack.enter_context(patch.object(cli, "sync_cues_and_assemble", return_value=([], self.root / "dub.wav")))
            stack.enter_context(patch.object(cli, "mix_audio", return_value=self.root / "mix.wav"))
            subtitles = stack.enter_context(patch.object(cli, "generate_subtitles", return_value=(self.root / "sub.srt", self.root / "sub.ass", [])))
            rendered = stack.enter_context(patch.object(cli, "render_chunk_outputs", side_effect=fake_render))
            stack.enter_context(patch.object(render, "ffprobe_media", return_value=info))
            result = cli._dub_mix_and_render(
                job_dir=self.root, chunk_dir=self.root, meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo", "source_start_ms": 0, "source_end_ms": 1500},
                source_video=self.root / "source.mp4", src_info=info, polished_cues=[], glossary_data={},
                bgm_profile=None, bgm_mode="none", voice="tech", tts_provider="synthetic", tts_rate="+0%",
                bilingual=bilingual, both_subs=both_subs, no_sub=no_sub, sub_box=False, asr_model="synthetic", use_editable=False,
            )
        return result, subtitles, rendered, read_json(self.root / "sync_report.json")

    def test_render_filenames_and_explicit_reports_for_all_variants(self) -> None:
        for kwargs, variant in (({}, "zh_single"), ({"bilingual": True}, "bilingual"),
                                ({"both_subs": True}, "zh_single"), ({"both_subs": True, "bilingual": True}, "zh_single"),
                                ({"no_sub": True}, "none")):
            with self.subTest(kwargs=kwargs):
                result, subtitles, rendered, report = self.render_variant(**kwargs)
                self.assertEqual(Path(result["outputs"]["sub_mp4"]).name, CHUNK_FILENAMES[variant])
                self.assertEqual(report["subtitle_variant"], variant)
                self.assertEqual(report["config"]["subtitle_variant"], variant)
                if kwargs.get("both_subs"):
                    self.assertEqual([c.kwargs["sub_filename"] for c in rendered.call_args_list],
                                     [CHUNK_FILENAMES["zh_single"], CHUNK_FILENAMES["bilingual"]])
                    self.assertEqual(report["subtitle_variants"], ["zh_single", "bilingual"])
                elif kwargs.get("no_sub"):
                    subtitles.assert_not_called()
                    self.assertIsNone(rendered.call_args.kwargs["ass_path"])
                    self.assertIsNone(result["outputs"]["srt"])

    def test_clean_only_render_skips_ass_and_video_encoding(self) -> None:
        with patch.object(render, "run_cmd") as command, patch.object(render, "resolve_video_encoder") as encoder:
            clean, output = render.render_chunk_outputs(source_video=self.root / "source.mp4", mix_wav=self.root / "mix.wav",
                                                        ass_path=None, chunk_dir=self.root)
        self.assertEqual(clean, output)
        self.assertEqual(clean.name, "output_dub_clean.mp4")
        self.assertEqual(command.call_count, 1)
        self.assertNotIn("-vf", command.call_args.args[0])
        encoder.assert_not_called()

    def test_stitch_variants_and_legacy_bilingual_readback(self) -> None:
        chunk_dir = self.root / "chunks" / "chunk_000"
        chunk_dir.mkdir(parents=True)
        write_json(self.root / "chunks.json", [{"chunk_id": "chunk_000"}])
        for variant in CHUNK_FILENAMES:
            (chunk_dir / CHUNK_FILENAMES[variant]).write_bytes(b"0" * 60000)
        for hardsub, bilingual, variant in ((True, False, "zh_single"), (True, True, "bilingual"), (False, False, "none"), (False, True, "none")):
            with self.subTest(variant=variant), patch.object(media, "run_cmd"), patch.object(media, "ffprobe_media", return_value={}):
                out = media.stitch_chunks(self.root, hardsub=hardsub, bilingual=bilingual)
            self.assertEqual(out.name, STITCH_FILENAMES[variant])
            self.assertEqual(read_json(self.root / "stitch_report.json")["subtitle_variant"], variant)
        (chunk_dir / CHUNK_FILENAMES["bilingual"]).unlink()
        write_json(chunk_dir / "sync_report.json", {"bilingual": True})
        with patch.object(media, "run_cmd"), patch.object(media, "ffprobe_media", return_value={}):
            media.stitch_chunks(self.root, bilingual=True)
        self.assertIn("output_dub_sub.mp4", (self.root / "concat_bilingual.txt").read_text())
        self.assertEqual(read_json(self.root / "stitch_report.json")["subtitle_variant"], "bilingual")

    def test_no_sub_cli_reaches_run_chunk_and_re_render(self) -> None:
        args = self.args("--no-sub")
        chunk = {"chunk_id": "chunk_000", "title": "Demo"}
        write_json(self.root / "chunks.json", [chunk])
        write_json(self.root / "meta.json", {"title": "Demo"})
        chunk_dir = self.root / "chunks" / "chunk_000"
        chunk_dir.mkdir(parents=True)
        (chunk_dir / "source.mp4").touch()
        write_json(chunk_dir / "translated_cues.json", {"cues": []})
        with patch.object(cli, "_run_single_chunk", return_value={}) as run:
            cli.cmd_run_chunk(args)
        self.assertTrue(run.call_args.kwargs["no_sub"])
        with patch.object(cli, "ffprobe_media", return_value={"duration_ms": 1500}), patch.object(cli, "_dub_mix_and_render", return_value={}) as run:
            cli.cmd_re_render(args)
        self.assertTrue(run.call_args.kwargs["no_sub"])


class TestPass0AndAudioLock(ConvergenceTestCase):
    def test_new_glossary_does_not_resume_chunk_that_disagrees_with_audio_lock(self) -> None:
        args = self.args("--no-sub")
        chunks = [{"chunk_id": f"chunk_{i:03d}", "chunk_index": i, "title": f"Part {i}",
                   "source_start_ms": i * 1500, "source_end_ms": (i + 1) * 1500} for i in (0, 1)]
        write_json(self.root / "chunks.json", chunks)
        write_json(self.root / "meta.json", {"title": "Demo"})
        write_json(self.root / "bgm_decision.json", {"schema_version": 1, "mode": "none", "effective_bgm_mode": "none"})
        glossary = translator.ensure_glossary_schema({"scope": "global_pass0", "frozen": True, "glossary": {"snapshot": "快照"},
                    "frozen_range": {"from_chunk": 0, "to_chunk": 1, "chunk_ids": [c["chunk_id"] for c in chunks]}})
        fp = translator.compute_glossary_fingerprint(glossary)
        for ch in chunks:
            chunk_dir = self.root / "chunks" / ch["chunk_id"]
            chunk_dir.mkdir(parents=True)
            (chunk_dir / "output_dub_clean.mp4").write_bytes(b"0" * 60000)
            write_json(chunk_dir / "sync_report.json", {"chunk": ch, "subtitle_variant": "none", "glossary_fingerprint": fp,
                       "config": {"bgm_mode": "duck-original"}, "sync_metrics": {"overflow_cues": 0, "truncated_tail_cues": 0}})
        def prepare(job_dir, ch, **kwargs):
            return {"cues": [], "prep_elapsed_s": 0, "bgm_profile": {"recommended_mode": "duck-original"}}
        with patch.object(cli, "resolve_job_bgm_mode", return_value="none"), \
             patch.object(cli, "_prepare_chunk_stage", side_effect=prepare), \
             patch.object(cli, "build_global_pass0_glossary", return_value=glossary) as pass0, \
             patch.object(cli, "_execute_chunk_stage", return_value={"ok": True}) as execute, redirect_stderr(io.StringIO()):
            result = cli.cmd_run_all(args)
        self.assertEqual(pass0.call_count, 1)
        self.assertEqual(execute.call_count, 2)
        self.assertEqual([c.kwargs["effective_bgm_mode_override"] for c in execute.call_args_list], ["none", "none"])
        self.assertTrue(all(c.kwargs["no_sub"] for c in execute.call_args_list))
        self.assertTrue(result["glossary_pass0"]["ran"])
