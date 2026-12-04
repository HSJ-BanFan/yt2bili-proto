"""Audio configuration boundaries, CLI propagation, and real synthetic FFmpeg mixes."""

from __future__ import annotations

import argparse
import array
import io
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, render
from yt2bili_proto.config import (
    AppConfig, AudioMixConfig, ConfigError, load_app_config, resolve_audio_mix_config,
    sanitize_audio_config_for_report,
)
from yt2bili_proto.utils import run_cmd, write_json


class AudioTestCase(unittest.TestCase):
    def setUp(self) -> None:
        scratch = Path(__file__).resolve().parents[1] / ".scratch"
        scratch.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous_cwd)
        # Preserve PATH for real FFmpeg tests, excluding ambient pipeline settings.
        env = patch.dict(os.environ, {k: v for k, v in os.environ.items() if not k.startswith("YT2BILI_")}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def config(self, text: str, name: str = "audio.toml") -> AppConfig:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return load_app_config(path)

    def args(self, *flags: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli._add_dub_render_flags(parser)
        cli._add_llm_flags(parser)
        return parser.parse_args(flags)


class TestAudioSchema(AudioTestCase):
    def test_no_file_and_llm_only_preserve_app_defaults(self) -> None:
        self.assertEqual(load_app_config(), AppConfig())
        self.assertEqual(self.config("[llm]"), AppConfig())
        self.assertEqual(resolve_audio_mix_config(app_config=load_app_config()), AudioMixConfig())

    def test_audio_table_and_zero_values(self) -> None:
        app = self.config('[audio]\npreset="balanced"\norig_weight=0\nbgm_weight=0\norig_vocal_cut_db=0')
        cfg = resolve_audio_mix_config(app_config=app)
        self.assertEqual((cfg.orig_weight, cfg.bgm_weight, cfg.orig_vocal_cut_db), (0, 0, 0))
        self.assertEqual((cfg.duck_ratio, cfg.duck_release_ms), (8.0, 450.0))

    def test_invalid_types_nonfinite_and_unknown_fields(self) -> None:
        bodies = [
            'orig_weigth=0.1', 'dub_weight=true', 'orig_weight=false', 'bgm_weight="0.5"',
            'duck_threshold="0.012"', 'duck_ratio=true', 'duck_attack_ms=[]',
            'duck_release_ms={value=750}', 'duck_knee=true', 'orig_vocal_cut_db=false',
            'target_lufs=true', 'orig_weight=nan', 'duck_release_ms=inf', 'target_lufs=-inf',
            'preset=true', 'preset="unknown"', 'bgm_mode=0', 'bgm_mode="wrong"',
            '[nested]\nvalue=1',
        ]
        for body in bodies:
            with self.subTest(body=body), self.assertRaises(ConfigError):
                self.config("[audio]\n" + body)
        with self.assertRaises(ConfigError):
            self.config("audio=1")

    def test_audio_bounds(self) -> None:
        bounds = {
            "dub_weight": (0.0, 2.0), "orig_weight": (0.0, 2.0), "bgm_weight": (0.0, 2.0),
            "duck_threshold": (0.001, 1.0), "duck_ratio": (1.0, 20.0),
            "duck_attack_ms": (0.1, 2000.0), "duck_release_ms": (10.0, 9000.0),
            "duck_knee": (1.0, 8.0), "orig_vocal_cut_db": (-18.0, 0.0), "target_lufs": (-24.0, -9.0),
        }
        for name, (low, high) in bounds.items():
            for value in (low - 0.001, high + 0.001):
                with self.subTest(name=name, value=value), self.assertRaises(ConfigError):
                    self.config(f"[audio]\n{name}={value}")
            for value in (low if name != "dub_weight" else 0.001, high):
                with self.subTest(name=name, value=value):
                    self.assertEqual(getattr(self.config(f"[audio]\n{name}={value}").audio, name), value)
        with self.assertRaises(ConfigError):
            self.config("[audio]\ndub_weight=0")

    def test_other_and_llm_tables_stay_strict(self) -> None:
        for body in (
            '[other]\nvalue=1', '[llm.tier1]\nmodle="x"', '[llm.tier2]\ntimeout=true',
            '[llm.stages.glossary]\nmax_tokens=0', '[llm.fallback]\napi_key="plaintext"',
        ):
            with self.subTest(body=body), self.assertRaises(ConfigError):
                self.config('[audio]\npreset="subtle"\n' + body)

    def test_config_is_frozen_and_direct_values_are_validated(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            AudioMixConfig().orig_weight = 0.4
        for value in (True, float("nan"), float("inf"), "0.2", None):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                AudioMixConfig(orig_weight=value)

    def test_example_config_loads_with_audio_and_llm(self) -> None:
        app = load_app_config(Path(__file__).resolve().parents[1] / "yt2bili.example.toml")
        self.assertEqual(app.audio, AudioMixConfig())
        self.assertTrue(app.tier1.model)


class TestAudioResolution(AudioTestCase):
    def test_named_presets_and_aliases(self) -> None:
        expected = {
            "wilderness": (0.14, 0.65, 12.0, 750.0, -5.0),
            "balanced": (0.22, 0.75, 8.0, 450.0, -2.5),
            "subtle": (0.08, 0.5, 14.0, 900.0, -7.0),
            "clean": (0.0, 0.0, 12.0, 750.0, 0.0),
            "custom": (0.14, 0.65, 12.0, 750.0, -5.0),
        }
        for name, values in expected.items():
            with self.subTest(name=name):
                cfg = resolve_audio_mix_config(preset=name)
                self.assertEqual((cfg.orig_weight, cfg.bgm_weight, cfg.duck_ratio,
                                  cfg.duck_release_ms, cfg.orig_vocal_cut_db), values)
                self.assertEqual((cfg.preset, cfg.dub_weight, cfg.target_lufs), (name, 1.0, -16.0))
        self.assertEqual(resolve_audio_mix_config(preset="discovery"), AudioMixConfig())
        self.assertEqual(resolve_audio_mix_config(preset="dub-only"), resolve_audio_mix_config(preset="clean"))

    def test_file_preset_only_fills_omitted_fields(self) -> None:
        cfg = resolve_audio_mix_config(app_config=self.config('[audio]\npreset="subtle"\norig_weight=0.3'))
        self.assertEqual((cfg.orig_weight, cfg.bgm_weight, cfg.duck_release_ms), (0.3, 0.5, 900.0))

    def test_environment_supports_every_field(self) -> None:
        values = dict(preset="balanced", dub_weight=1.3, orig_weight=0.3, bgm_weight=0.7,
                      duck_threshold=0.03, duck_ratio=7.0, duck_attack_ms=25.0,
                      duck_release_ms=1000.0, duck_knee=6.0, orig_vocal_cut_db=-3.0,
                      target_lufs=-18.0, bgm_mode="duck-original")
        os.environ.update({f"YT2BILI_AUDIO_{name.upper()}": str(value) for name, value in values.items()})
        self.assertEqual(sanitize_audio_config_for_report(resolve_audio_mix_config()), values)

    def test_environment_rejects_bad_values(self) -> None:
        for name, value in (
            ("PRESET", "wrong"), ("BGM_MODE", "wrong"), ("ORIG_WEIGHT", "true"),
            ("DUB_WEIGHT", "0"), ("BGM_WEIGHT", "nan"), ("DUCK_RATIO", "21"),
            ("DUCK_RELEASE_MS", "inf"), ("TARGET_LUFS", "-8"),
        ):
            with self.subTest(name=name, value=value), patch.dict(os.environ, {f"YT2BILI_AUDIO_{name}": value}):
                with self.assertRaises(ConfigError):
                    resolve_audio_mix_config()

    def test_cli_over_env_over_file_over_defaults(self) -> None:
        app = self.config('[audio]\npreset="balanced"\norig_weight=0.3\nduck_release_ms=650')
        os.environ.update(YT2BILI_AUDIO_ORIG_WEIGHT="0.2", YT2BILI_AUDIO_DUCK_RATIO="15")
        cfg = resolve_audio_mix_config(app_config=app, orig_weight=0.1)
        self.assertEqual((cfg.orig_weight, cfg.duck_ratio, cfg.duck_release_ms, cfg.bgm_weight), (0.1, 15, 650, 0.75))

    def test_env_preset_resets_lower_file_values_and_cli_numeric_survives(self) -> None:
        app = self.config('[audio]\npreset="balanced"\norig_weight=0.4\nduck_release_ms=500')
        os.environ.update(YT2BILI_AUDIO_PRESET="subtle", YT2BILI_AUDIO_BGM_WEIGHT="0.6")
        cfg = resolve_audio_mix_config(app_config=app, duck_release_ms=1200)
        self.assertEqual((cfg.preset, cfg.orig_weight, cfg.bgm_weight, cfg.duck_release_ms), ("subtle", 0.08, 0.6, 1200))

    def test_cli_preset_resets_lower_env_values_and_same_layer_numeric_survives(self) -> None:
        self.config('[audio]\npreset="balanced"\norig_weight=0.4', "yt2bili.toml")
        os.environ.update(YT2BILI_AUDIO_PRESET="subtle", YT2BILI_AUDIO_ORIG_WEIGHT="0.3")
        cfg = cli._resolve_cli_audio_config(self.args("--audio-preset", "wilderness", "--bgm-weight", "0.8"))
        self.assertEqual((cfg.preset, cfg.orig_weight, cfg.bgm_weight), ("wilderness", 0.14, 0.8))

    def test_cli_flags_support_every_numeric_field_and_alias(self) -> None:
        flags = ["--audio-preset", "discovery"]
        values = dict(orig_weight=0.1, dub_weight=1.1, bgm_weight=0.6, duck_threshold=0.02,
                      duck_ratio=10, duck_attack_ms=10, duck_release_ms=800, duck_knee=3,
                      orig_vocal_cut_db=-4, target_lufs=-18)
        for name, value in values.items():
            flags.extend(["--" + name.replace("_", "-"), str(value)])
        cfg = cli._resolve_cli_audio_config(self.args(*flags))
        for name, value in values.items():
            self.assertEqual(getattr(cfg, name), value)

    def test_bgm_mode_default_and_explicit_auto(self) -> None:
        self.config('[audio]\nbgm_mode="duck-original"', "yt2bili.toml")
        args = self.args()
        self.assertEqual(args.bgm_mode, "auto")
        self.assertFalse(args._explicit_bgm_mode)
        self.assertEqual(cli._resolve_cli_audio_config(args).bgm_mode, "duck-original")
        os.environ["YT2BILI_AUDIO_BGM_MODE"] = "none"
        self.assertEqual(cli._resolve_cli_audio_config(args).bgm_mode, "none")
        explicit = self.args("--bgm-mode", "auto")
        self.assertTrue(explicit._explicit_bgm_mode)
        self.assertEqual(cli._resolve_cli_audio_config(explicit).bgm_mode, "auto")
        self.assertEqual(cli._resolve_cli_audio_config(self.args("--bgm-mode=separate-cpu")).bgm_mode, "separate-cpu")

    def test_style_selection_preserves_independent_bgm_routing(self) -> None:
        self.config('[audio]\nbgm_mode="duck-original"', "yt2bili.toml")
        self.assertEqual(cli._resolve_cli_audio_config(self.args("--audio-preset", "subtle")).bgm_mode, "duck-original")

    def test_audio_discovers_explicit_env_and_cwd_config(self) -> None:
        for name, value in (("yt2bili.toml", 0.1), ("env.toml", 0.2), ("explicit.toml", 0.3)):
            self.config(f"[audio]\norig_weight={value}", name)
        self.assertEqual(cli._resolve_cli_audio_config(self.args()).orig_weight, 0.1)
        os.environ["YT2BILI_CONFIG"] = str(self.root / "env.toml")
        self.assertEqual(cli._resolve_cli_audio_config(self.args()).orig_weight, 0.2)
        self.assertEqual(cli._resolve_cli_audio_config(self.args("--config", str(self.root / "explicit.toml"))).orig_weight, 0.3)
        with self.assertRaises(FileNotFoundError):
            cli._resolve_cli_audio_config(self.args("--config", "missing.toml"))

    def test_unknown_cli_overrides_and_blank_env(self) -> None:
        with self.assertRaises(ConfigError):
            resolve_audio_mix_config(orig_weigth=0.1)
        os.environ["YT2BILI_AUDIO_ORIG_WEIGHT"] = "  "
        self.assertEqual(resolve_audio_mix_config(), AudioMixConfig())

    def test_direct_app_config_and_report_serialization(self) -> None:
        supplied = replace(AudioMixConfig(), orig_weight=0.2, duck_release_ms=1100)
        self.assertEqual(resolve_audio_mix_config(app_config=AppConfig(audio=supplied)), supplied)
        data = sanitize_audio_config_for_report(supplied)
        self.assertEqual(json.loads(json.dumps(data, allow_nan=False)), data)
        self.assertEqual(set(data), set(AudioMixConfig.__dataclass_fields__))


class TestAudioFiltergraph(unittest.TestCase):
    def test_none_and_zero_original_are_dub_only(self) -> None:
        cfg = AudioMixConfig()
        self.assertEqual(render.build_audio_mix_filtergraph("none", cfg), "loudnorm=I=-16.0:TP=-1.5:LRA=11")
        for cfg in (replace(cfg, orig_weight=0), resolve_audio_mix_config(preset="clean")):
            graph = render.build_audio_mix_filtergraph("duck-original", cfg)
            self.assertNotIn("[0:a]", graph)
            self.assertNotIn("sidechaincompress", graph)
        graph = render.build_audio_mix_filtergraph("none", replace(cfg, dub_weight=1.2, target_lufs=-18))
        self.assertEqual(graph, "volume=1.2,loudnorm=I=-18:TP=-1.5:LRA=11")

    def test_duck_original_has_soft_ducking_eq_and_configured_gains(self) -> None:
        cfg = replace(AudioMixConfig(), orig_weight=0.12, dub_weight=1.25, duck_threshold=0.02,
                      duck_ratio=10, duck_attack_ms=9, duck_release_ms=1000, duck_knee=5, target_lufs=-18)
        graph = render.build_audio_mix_filtergraph("duck-original", cfg)
        for part in (
            "[0:a]aresample=48000,aformat=channel_layouts=stereo,equalizer=f=1800:t=q:w=1.2:g=-5.0,volume=0.12[orig]",
            "[1:a]volume=1.25,asplit=2[dub_main][dub_det]",
            "[orig][dub_det]sidechaincompress=threshold=0.02:ratio=10:attack=9:release=1000:knee=5",
            "[bg_ducked][dub_main]amix=inputs=2:duration=first:normalize=0,loudnorm=I=-18:TP=-1.5:LRA=11[out]",
        ):
            self.assertIn(part, graph)

    def test_vocal_eq_and_unity_dub_gain_can_be_disabled(self) -> None:
        graph = render.build_audio_mix_filtergraph("duck-original", replace(AudioMixConfig(), orig_vocal_cut_db=0))
        self.assertNotIn("equalizer", graph)
        self.assertIn("[1:a]asplit=2", graph)

    def test_separated_stem_uses_bgm_gain_and_shared_ducking(self) -> None:
        cfg = replace(AudioMixConfig(), bgm_weight=0.4, dub_weight=0.9, duck_ratio=7, duck_release_ms=800)
        graph = render.build_audio_mix_filtergraph("separate-cpu", cfg)
        self.assertIn("volume=0.4[bgm]", graph)
        self.assertIn("[bgm][dub_det]sidechaincompress", graph)
        self.assertIn("[1:a]volume=0.9,asplit=2", graph)
        self.assertIn("ratio=7:attack=12.0:release=800:knee=4.0", graph)
        self.assertNotIn("equalizer", graph)
        self.assertNotIn("[orig]", graph)

    def test_invalid_or_unresolved_modes_are_rejected(self) -> None:
        for mode in ("auto", "wrong"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                render.build_audio_mix_filtergraph(mode, AudioMixConfig())


class TestAudioCliPropagation(AudioTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.chunk = dict(chunk_id="chunk_000", title="Synthetic", source_start_ms=0, source_end_ms=6000)
        self.job = self.root / "synthetic"
        self.chunk_dir = self.job / "chunks" / "chunk_000"
        self.chunk_dir.mkdir(parents=True)
        write_json(self.job / "meta.json", {"title": "Synthetic"})
        write_json(self.job / "chunks.json", [self.chunk])
        self.config('[audio]\npreset="subtle"\nbgm_mode="duck-original"', "yt2bili.toml")

    def command_args(self) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli._add_render_flags(parser)
        args = parser.parse_args([])
        args.jobs_dir, args.job, args.chunk, args.range = str(self.root), "synthetic", 0, None
        return args

    def test_run_chunk_passes_resolved_audio_config(self) -> None:
        with patch.object(cli, "_run_single_chunk", return_value={}) as stage:
            cli.cmd_run_chunk(self.command_args())
        self.assertEqual(stage.call_args.kwargs["bgm_mode"], "duck-original")
        self.assertEqual(stage.call_args.kwargs["audio_config"].orig_weight, 0.08)

    def test_run_all_passes_resolved_audio_config(self) -> None:
        args = self.command_args()
        args.from_chunk, args.to_chunk, args.force_rerun = 0, None, True
        args.no_full_source, args.no_prefetch = True, True
        with patch.object(cli, "_prepare_chunk_stage", return_value={}), \
                patch.object(cli, "_execute_chunk_stage", return_value={}) as stage, redirect_stderr(io.StringIO()):
            cli.cmd_run_all(args)
        self.assertEqual(stage.call_args.kwargs["bgm_mode"], "duck-original")
        self.assertEqual(stage.call_args.kwargs["audio_config"].duck_release_ms, 900.0)

    def test_re_render_passes_resolved_audio_config(self) -> None:
        (self.chunk_dir / "source.mp4").touch()
        write_json(self.chunk_dir / "polished_cues.json", [])
        with patch.object(cli, "ffprobe_media", return_value={}), \
                patch.object(cli, "_dub_mix_and_render", return_value={}) as stage, redirect_stderr(io.StringIO()):
            cli.cmd_re_render(self.command_args())
        self.assertEqual(stage.call_args.kwargs["bgm_mode"], "duck-original")
        self.assertEqual(stage.call_args.kwargs["audio_config"].bgm_weight, 0.5)

    def test_single_chunk_passes_same_config_to_execution(self) -> None:
        cfg = resolve_audio_mix_config(preset="subtle")
        with patch.object(cli, "_prepare_chunk_stage", return_value={}), \
                patch.object(cli, "_execute_chunk_stage", return_value={}) as stage, redirect_stderr(io.StringIO()):
            cli._run_single_chunk(
                self.job, self.chunk, meta={}, asr_model="synthetic", asr_device="cpu", voice="tech",
                tts_provider="synthetic", tts_rate="+0%", bgm_mode="none", bilingual=False,
                both_subs=False, sub_box=False, max_height=360, detect_scene_cuts=False, audio_config=cfg,
            )
        self.assertIs(stage.call_args.kwargs["audio_config"], cfg)

    def test_run_all_combines_toml_bgm_mode_with_clean_preset_and_consistency(self) -> None:
        args = self.command_args()
        args.from_chunk, args.to_chunk, args.force_rerun = 0, None, True
        args.no_full_source, args.no_prefetch = True, True
        args.audio_preset = "clean"
        with patch.object(cli, "_prepare_chunk_stage", return_value={"bgm_profile": {"recommended_mode": "duck-original"}}), \
                patch.object(cli, "_execute_chunk_stage", return_value={}) as stage, redirect_stderr(io.StringIO()):
            cli.cmd_run_all(args)
        self.assertEqual(stage.call_args.kwargs["bgm_mode"], "duck-original")
        self.assertEqual(stage.call_args.kwargs["effective_bgm_mode_override"], "none")
        self.assertEqual(stage.call_args.kwargs["audio_config"].orig_weight, 0.0)
        self.assertFalse((self.job / "bgm_decision.json").exists())


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and ffprobe required")
class TestRealAudioMix(AudioTestCase):
    sample_rate = 48000
    duration_s = 6

    def setUp(self) -> None:
        super().setUp()
        self.original = self.root / "original.wav"
        self.dub = self.root / "dub.wav"
        self.write_tone(self.original, frequency=440, amplitude=0.35)
        self.write_tone(self.dub, frequency=2300, amplitude=0.3, bursts=((1, 2), (2.15, 3.15)))

    def write_tone(self, path: Path, *, frequency: float, amplitude: float,
                   bursts: tuple[tuple[float, float], ...] | None = None) -> None:
        samples = array.array("h")
        for i in range(self.sample_rate * self.duration_s):
            t = i / self.sample_rate
            active = bursts is None or any(start <= t < end for start, end in bursts)
            sample = round(32767 * amplitude * math.sin(2 * math.pi * frequency * t)) if active else 0
            samples.extend((sample, sample))
        if sys.byteorder != "little":
            samples.byteswap()
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(2)
            stream.setsampwidth(2)
            stream.setframerate(self.sample_rate)
            stream.writeframes(samples.tobytes())

    def mix(self, name: str, *, cfg: AudioMixConfig | None = None,
            mode: str = "duck-original", **kwargs: object) -> list[float]:
        path = render.mix_audio(source_video=self.original, dub_master_wav=self.dub,
                                out_wav=self.root / f"{name}.wav", bgm_mode=mode, audio_config=cfg, **kwargs)
        with wave.open(str(path), "rb") as stream:
            self.assertEqual((stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getcomptype()),
                             (48000, 2, 2, "NONE"))
            self.assertEqual(stream.getnframes(), self.sample_rate * self.duration_s)
            raw = array.array("h", stream.readframes(stream.getnframes()))
            if sys.byteorder != "little":
                raw.byteswap()
            return [value / 32768 for value in raw[::2]]

    def tone_amplitude(self, samples: list[float], frequency: float, start: float, end: float) -> float:
        segment = samples[round(start * self.sample_rate):round(end * self.sample_rate)]
        real = sum(value * math.cos(2 * math.pi * frequency * i / self.sample_rate) for i, value in enumerate(segment))
        imag = sum(value * math.sin(2 * math.pi * frequency * i / self.sample_rate) for i, value in enumerate(segment))
        return 2 * math.hypot(real, imag) / len(segment)

    def test_wilderness_ducks_original_during_dub_bursts(self) -> None:
        samples = self.mix("wilderness")
        before = self.tone_amplitude(samples, 440, 0.3, 0.6)
        active = self.tone_amplitude(samples, 440, 1.4, 1.7)
        self.assertGreater(before, 0.01)
        self.assertLess(active, before * 0.3)
        self.assertGreater(self.tone_amplitude(samples, 2300, 1.4, 1.7), active * 5)

    def test_slow_release_bridges_short_phrase_gap(self) -> None:
        slow = self.mix("slow", cfg=replace(AudioMixConfig(), orig_vocal_cut_db=0))
        fast = self.mix("fast", cfg=replace(AudioMixConfig(), orig_vocal_cut_db=0, duck_release_ms=40))
        # Compare gap recovery to active background within each normalized output.
        slow_recovery = self.tone_amplitude(slow, 440, 2.08, 2.13) / self.tone_amplitude(slow, 440, 1.8, 1.85)
        fast_recovery = self.tone_amplitude(fast, 440, 2.08, 2.13) / self.tone_amplitude(fast, 440, 1.8, 1.85)
        self.assertLess(slow_recovery, fast_recovery * 0.5)

    def test_clean_zero_original_and_none_are_silent_between_bursts(self) -> None:
        for name, cfg, mode in (
            ("clean", resolve_audio_mix_config(preset="clean"), "duck-original"),
            ("zero", replace(AudioMixConfig(), orig_weight=0), "duck-original"),
            ("none", replace(AudioMixConfig(), dub_weight=1.2, target_lufs=-18), "none"),
        ):
            with self.subTest(name=name):
                samples = self.mix(name, cfg=cfg, mode=mode)
                self.assertLess(max(abs(value) for value in samples[4800:40000]), 1 / 32768)
                self.assertGreater(self.tone_amplitude(samples, 2300, 1.4, 1.7), 0.01)
                self.assertLess(self.tone_amplitude(samples, 440, 1.4, 1.7), 0.0001)

    def test_separate_cpu_uses_stem_and_zero_weight_removes_background(self) -> None:
        audible = self.mix("stem", mode="separate-cpu", stem_wav=self.original)
        self.assertGreater(self.tone_amplitude(audible, 440, 0.3, 0.6), 0.01)
        zero = self.mix("zero-stem", mode="separate-cpu", stem_wav=self.original,
                        cfg=replace(AudioMixConfig(), bgm_weight=0))
        self.assertEqual(max(abs(value) for value in zero[4800:40000]), 0)
        with self.assertRaisesRegex(RuntimeError, "pre-separated"):
            self.mix("missing", mode="separate-cpu")

    def test_auto_profile_and_dub_only_do_not_require_original_input(self) -> None:
        samples = self.mix("auto", mode="auto", bgm_profile={"recommended_mode": "duck-original"})
        self.assertGreater(self.tone_amplitude(samples, 440, 0.3, 0.6), 0.01)
        missing = self.root / "missing-source.mp4"
        out = render.mix_audio(source_video=missing, dub_master_wav=self.dub, out_wav=self.root / "dub-only.wav",
                               bgm_mode="duck-original", audio_config=resolve_audio_mix_config(preset="clean"))
        self.assertTrue(out.exists())

    def test_dub_mix_render_writes_real_report_and_html_metadata(self) -> None:
        source = self.root / "source.mp4"
        run_cmd(["ffmpeg", "-y", "-hide_banner", "-f", "lavfi", "-i", "color=c=black:s=320x180:r=25:d=6",
                 "-i", str(self.original), "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(source)])
        cfg = resolve_audio_mix_config(preset="subtle", bgm_mode="duck-original", duck_release_ms=1100)
        cues = [dict(id=1, start_ms=1000, end_ms=2000, en_clean="Synthetic narration.",
                     zh_draft="测试配音", final_zh="测试配音", allowed_ms=1000, tts_ms=1000,
                     final_tts_ms=1000, actual_start_ms=1000, actual_end_ms=2000, applied_tempo=1.0)]
        with patch.object(cli, "sync_cues_and_assemble", return_value=(cues, self.dub)), redirect_stderr(io.StringIO()):
            result = cli._dub_mix_and_render(
                job_dir=self.root, chunk_dir=self.root, meta={"title": "Synthetic"},
                chunk=dict(chunk_id="chunk_000", title="Synthetic", source_start_ms=0, source_end_ms=6000),
                source_video=source, src_info=render.ffprobe_media(source), polished_cues=cues, glossary_data={},
                bgm_profile={"recommended_mode": "none"}, bgm_mode=cfg.bgm_mode, voice="tech", tts_provider="synthetic",
                tts_rate="+0%", bilingual=False, both_subs=True, sub_box=False, asr_model="synthetic",
                use_editable=False, video_encoder="x264", enable_term_notes=False, audio_config=cfg,
            )
        report = json.loads((self.root / "sync_report.json").read_text(encoding="utf-8"))
        metadata = sanitize_audio_config_for_report(cfg)
        self.assertEqual(report["config"]["audio_mix"], metadata)
        self.assertEqual(result["audio_mix"], metadata)
        self.assertEqual(result["effective_bgm_mode"], "duck-original")
        html = (self.root / "review.html").read_text(encoding="utf-8")
        self.assertIn("Audio mix: subtle", html)
        self.assertIn("release=1100ms", html)
        self.assertIn("vocal EQ=-7.0dB", html)
        self.assertTrue(Path(result["outputs"]["bilingual_mp4"]).exists())
        self.assertLessEqual(report["media"]["source_vs_output_delta_ms"], 100)


if __name__ == "__main__":
    unittest.main()
