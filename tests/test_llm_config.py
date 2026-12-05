"""Configuration boundaries and the LLM requests users' providers receive."""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import unittest
import urllib.error
import wave
from collections import deque
from contextlib import ExitStack, redirect_stderr
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, dubber, translator
from yt2bili_proto.config import (
    AppConfig, ConfigError, HOMURA_MODEL, INDEX_API_URL, INDEX_USER_AGENT,
    LLMConfig, StageLLMParams, TRANSLATE_MODEL, load_app_config,
    resolve_app_llm_configs, resolve_fallback_config, resolve_llm_config,
    resolve_stage_params, resolve_tier2_config, sanitize_llm_config_for_report,
    stage_call_kwargs,
)


class ConfigTestCase(unittest.TestCase):
    def setUp(self) -> None:
        # Keep synthetic files inside this worktree, never in the media job tree.
        scratch = Path(__file__).resolve().parents[1] / ".scratch"
        scratch.mkdir(exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=scratch)
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        previous_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous_cwd)
        env = patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def config(self, text: str, name: str = "settings.toml") -> AppConfig:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return load_app_config(path)

    def args(self, *flags: str) -> argparse.Namespace:
        parser = argparse.ArgumentParser()
        cli._add_llm_flags(parser)
        return parser.parse_args(flags)


class TestDiscoveryAndValidation(ConfigTestCase):
    def test_no_file_preserves_original_defaults_and_imports(self) -> None:
        self.assertEqual(load_app_config(), AppConfig())
        cfg = resolve_llm_config()
        self.assertEqual(cfg, LLMConfig())
        self.assertIs(translator.LLMConfig, LLMConfig)
        self.assertIs(translator.resolve_llm_config, resolve_llm_config)
        self.assertEqual((cfg.base_url, cfg.model, cfg.timeout, cfg.user_agent),
                         (INDEX_API_URL, TRANSLATE_MODEL, 60, INDEX_USER_AGENT))
        self.assertTrue(cfg.enable_thinking_false)
        self.assertTrue(cfg.supports_temperature)
        self.assertEqual(cfg.api_key, "")
        self.assertIsNone(resolve_tier2_config())
        self.assertIsNone(resolve_tier2_config(tier2_model="model"))
        self.assertEqual(resolve_fallback_config().model, HOMURA_MODEL)

    def test_discovery_precedence(self) -> None:
        for name, model in (("yt2bili.toml", "cwd"), ("environment.toml", "env"), ("explicit.toml", "cli")):
            self.config(f'[llm.tier1]\nmodel = "{model}"', name)
        self.assertEqual(load_app_config().tier1.model, "cwd")
        os.environ["YT2BILI_CONFIG"] = str(self.root / "environment.toml")
        self.assertEqual(load_app_config().tier1.model, "env")
        self.assertEqual(load_app_config(self.root / "explicit.toml").tier1.model, "cli")
        os.environ["YT2BILI_CONFIG"] = "  "
        self.assertEqual(load_app_config().tier1.model, "cwd")

    def test_missing_explicit_and_environment_paths_fail(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_app_config("missing.toml")
        os.environ["YT2BILI_CONFIG"] = "missing.toml"
        with self.assertRaises(FileNotFoundError):
            load_app_config()
        self.config('[llm.tier1]\nmodel = "chosen"')
        self.assertEqual(load_app_config(self.root / "settings.toml").tier1.model, "chosen")

    def test_invalid_toml_names_file_and_parse_error(self) -> None:
        with self.assertRaises(ConfigError) as result:
            self.config('[llm.tier1\nmodel = "invalid"')
        self.assertIn("settings.toml", str(result.exception))
        self.assertIn("Invalid TOML", str(result.exception))

    def test_invalid_utf8_is_config_error(self) -> None:
        path = self.root / "encoding.toml"
        path.write_bytes(b"\xff")
        with self.assertRaises(ConfigError):
            load_app_config(path)

    def test_unknown_sections_and_fields(self) -> None:
        for text in (
            "[other]", "[llm.unknown]", "[llm.stages.unknown]",
            '[llm.tier1]\ntypo = 1', '[llm.tier2]\ntypo = 1',
            '[llm.fallback]\ntypo = 1', '[llm.stages.glossary]\ntypo = 1',
            '[llm.stages.glossary]\nmax_cues_per_batch = 2',
            'llm = "not a table"', '[llm]\ntier1 = "not a table"',
            '[llm.tier1]\nenabled = false',
        ):
            with self.subTest(text=text), self.assertRaises(ConfigError):
                self.config(text)

    def test_plaintext_api_keys_are_rejected_with_migration_hint(self) -> None:
        for section in ("tier1", "tier2", "fallback", "stages.glossary", "unknown"):
            with self.subTest(section=section), self.assertRaises(ConfigError) as result:
                self.config(f'[llm.{section}]\napi_key = "EXAMPLE_VALUE"')
            self.assertIn("api_key_env", str(result.exception))
            self.assertNotIn("EXAMPLE_VALUE", str(result.exception))

    def test_extra_body_reserved_keys_case_insensitive_and_nested(self) -> None:
        for key in ("model", "messages", "api_key", "authorization", "stream", "max_tokens", "temperature"):
            for role in ("tier1", "tier2", "fallback"):
                with self.subTest(key=key, role=role), self.assertRaises(ConfigError):
                    self.config(f'[llm.{role}]\nextra_body = {{ {key.upper()} = "EXAMPLE_VALUE" }}')
            with self.subTest(nested=key), self.assertRaises(ConfigError):
                self.config(f'[llm.tier1]\nextra_body = {{ metadata = {{ {key} = true }} }}')

    def test_extra_body_requires_finite_json(self) -> None:
        for value in ('"string"', '[]', '{ seed = nan }', '{ seed = inf }', '{ date = 2026-01-01 }'):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                self.config(f'[llm.tier1]\nextra_body = {value}')
        app = self.config('[llm.tier1]\nextra_body = { seed = 42, metadata = { label = "example", flags = [true] } }')
        self.assertEqual(resolve_llm_config(app_config=app).extra_body["seed"], 42)

    def test_hyperparameter_bounds_and_types(self) -> None:
        invalid = {
            "timeout": ("0", "-1", "true", '"60"', "nan", "inf"),
            "temperature": ("-0.1", "2.1", "true", '"0.1"', "nan", "inf"),
            "max_tokens": ("0", "-1", "true", "1.5", '"120"'),
            "max_tokens_per_cue": ("0", "false", "1.5"),
            "max_tokens_cap": ("0", "true"),
            "max_tokens_offset": ("-1", "true", "1.5"),
            "retries": ("0", "-1", "true", "1.5"),
            "max_batch_size": ("0", "false"),
            "max_cues_per_batch": ("0", "true"),
            "enabled": ("1", '"false"'),
            "supports_temperature": ("0", '"true"'),
            "enable_thinking_false": ("1", '"false"'),
            "base_url": ("1", "false"),
            "model": ("1", "false"),
            "api_key_env": ("1", "false"),
            "user_agent": ("1", "false"),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ConfigError):
                    self.config(f"[llm.tier2]\n{name} = {value}")
        for name in ("max_tokens", "retries", "temperature"):
            with self.subTest(stage=name), self.assertRaises(ConfigError):
                self.config(f"[llm.stages.glossary]\n{name} = true")

    def test_inclusive_bounds_and_explicit_false_values(self) -> None:
        app = self.config('''[llm.tier1]
temperature = 0.0
supports_temperature = false
enable_thinking_false = false
timeout = 0.5
max_tokens_offset = 0
[llm.tier2]
model = "configured"
enabled = false
''')
        tier1, tier2, _ = resolve_app_llm_configs(app)
        self.assertEqual(tier1.temperature, 0.0)
        self.assertEqual(tier1.max_tokens_offset, 0)
        self.assertFalse(tier1.supports_temperature)
        self.assertFalse(tier1.enable_thinking_false)
        self.assertEqual(tier1.timeout, 0.5)
        self.assertIsNone(tier2)
        self.assertEqual(self.config('[llm.tier1]\ntemperature = 2').tier1.temperature, 2)

    def test_timing_stage_alias_and_duplicate_rejection(self) -> None:
        app = self.config('[llm.stages.homura_fallback]\nmax_tokens = 99')
        self.assertEqual(resolve_stage_params(resolve_fallback_config(app_config=app), "homura_expand").max_tokens, 99)
        with self.assertRaises(ConfigError):
            self.config('[llm.stages.homura_fallback]\n[llm.stages.timing_fallback]')

    def test_example_config_loads(self) -> None:
        example = Path(__file__).resolve().parents[1] / "yt2bili.example.toml"
        tier1, tier2, fallback = resolve_app_llm_configs(load_app_config(example))
        self.assertEqual(tier1.model, "your-tier1-model")
        self.assertEqual(tier2.base_url, tier1.base_url)
        self.assertEqual(fallback.model, HOMURA_MODEL)


class TestResolutionAndCLI(ConfigTestCase):
    def test_cli_environment_file_default_precedence(self) -> None:
        self.config('''[llm.tier1]
base_url = "https://api.example.com/file/v1"
model = "file"
api_key_env = "EXAMPLE_KEY"
timeout = 20
temperature = 0.3
[llm.stages.glossary]
temperature = 0.2
''', "yt2bili.toml")
        os.environ["EXAMPLE_KEY"] = "file-value"
        args = self.args()
        self.assertTrue(all(value is None for value in vars(args).values()))
        cfg, _, _ = cli._resolve_cli_llm_configs(args)
        self.assertEqual((cfg.model, cfg.api_key, cfg.timeout), ("file", "file-value", 20))
        self.assertEqual(stage_call_kwargs(cfg, "glossary")["temperature"], 0.2)
        os.environ.update(YT2BILI_LLM_MODEL="env", YT2BILI_LLM_API_KEY="env-value",
                          YT2BILI_LLM_TIMEOUT="30", YT2BILI_LLM_TEMPERATURE="0.0")
        cfg, _, _ = cli._resolve_cli_llm_configs(args)
        self.assertEqual((cfg.model, cfg.api_key, cfg.timeout), ("env", "env-value", 30))
        self.assertEqual(stage_call_kwargs(cfg, "glossary")["temperature"], 0.0)
        os.environ["CLI_KEY"] = "cli-value"
        cfg, _, _ = cli._resolve_cli_llm_configs(self.args(
            "--llm-model", "cli", "--llm-timeout", "40", "--llm-api-key-env", "CLI_KEY", "--llm-temperature", "0.7",
        ))
        self.assertEqual((cfg.model, cfg.api_key, cfg.timeout), ("cli", "cli-value", 40))
        self.assertEqual(stage_call_kwargs(cfg, "glossary")["temperature"], 0.7)

    def test_cli_tier2_max_tokens_overrides_toml_stage_without_affecting_tier1(self) -> None:
        self.config('''[llm.tier1]
base_url = "https://api.example.com/v1"
model = "tier1-model"
[llm.tier2]
model = "tier2-model"
[llm.stages.batch_group_rewrite]
max_tokens = 2048
max_tokens_per_cue = 280
[llm.stages.glossary]
max_tokens = 1400
''', "yt2bili.toml")
        tier1, tier2, _ = cli._resolve_cli_llm_configs(
            self.args("--tier2-max-tokens", "8192", "--tier2-max-cues-per-batch", "6")
        )
        self.assertIsNotNone(tier2)
        self.assertEqual(stage_call_kwargs(tier2, "batch_group_rewrite", cue_count=4)["max_tokens"], 8192)
        self.assertEqual(resolve_stage_params(tier2, "batch_group_rewrite").max_cues_per_batch, 6)
        self.assertEqual(stage_call_kwargs(tier1, "glossary")["max_tokens"], 1400)

    def test_endpoint_and_model_precedence_for_every_role(self) -> None:
        self.config('''[llm.tier1]
base_url = "https://api.example.com/file/v1"
model = "file-tier1"
[llm.tier2]
base_url = "https://api.example.com/file-tier2/v1"
model = "file-tier2"
[llm.fallback]
base_url = "https://api.example.com/file-fallback/v1"
model = "file-fallback"
''', "yt2bili.toml")
        for index, prefix, env_prefix in ((0, "llm", "LLM"), (1, "tier2", "TIER2"), (2, "fallback", "FALLBACK")):
            with self.subTest(role=prefix):
                os.environ[f"YT2BILI_{env_prefix}_MODEL"] = "env-model"
                os.environ[f"YT2BILI_{env_prefix}_BASE_URL"] = "https://api.example.com/env/v1"
                os.environ[f"YT2BILI_{env_prefix}_API_KEY"] = "env-value"
                cfg = cli._resolve_cli_llm_configs(self.args())[index]
                self.assertEqual(cfg.model, "env-model")
                self.assertEqual(cfg.base_url, "https://api.example.com/env/v1/chat/completions")
                self.assertEqual(cfg.api_key, "env-value")
                os.environ["CLI_KEY"] = "cli-value"
                cfg = cli._resolve_cli_llm_configs(self.args(
                    f"--{prefix}-model", "cli-model", f"--{prefix}-base-url", "https://api.example.com/cli/v1",
                    f"--{prefix}-api-key-env", "CLI_KEY",
                ))[index]
                self.assertEqual((cfg.model, cfg.api_key), ("cli-model", "cli-value"))
                self.assertEqual(cfg.base_url, "https://api.example.com/cli/v1/chat/completions")

    def test_empty_tier2_endpoint_and_key_inherit_tier1(self) -> None:
        app = self.config('''[llm.tier1]
base_url = "https://api.example.com/v1"
api_key_env = "EXAMPLE_KEY"
[llm.tier2]
base_url = ""
api_key_env = ""
model = "second"
''')
        os.environ["EXAMPLE_KEY"] = "example-value"
        first, second, _ = resolve_app_llm_configs(app)
        self.assertEqual((second.base_url, second.api_key), (first.base_url, first.api_key))
        self.assertEqual(resolve_tier2_config(app_config=app), second)
        os.environ["YT2BILI_TIER2_BASE_URL"] = "https://api.example.com/env/v1"
        second = resolve_app_llm_configs(app, {"tier2": {"base_url": ""}})[1]
        self.assertEqual(second.base_url, first.base_url)

    def test_tier2_enabled_false_and_higher_priority_overrides(self) -> None:
        self.config('[llm.tier2]\nmodel = "second"\nenabled = false', "yt2bili.toml")
        self.assertIsNone(cli._resolve_cli_llm_configs(self.args())[1])
        os.environ["YT2BILI_TIER2_ENABLED"] = "true"
        self.assertIsNotNone(cli._resolve_cli_llm_configs(self.args())[1])
        self.assertIsNone(cli._resolve_cli_llm_configs(self.args("--no-tier2-enabled"))[1])

    def test_capability_auto_detection_and_cli_false(self) -> None:
        os.environ.update(YT2BILI_LLM_MODEL="anycodex/gpt-6.1-sol",
                          YT2BILI_LLM_BASE_URL="https://api.example.com/v1")
        cfg = cli._resolve_cli_llm_configs(self.args())[0]
        self.assertFalse(cfg.supports_temperature)
        self.assertFalse(cfg.enable_thinking_false)
        os.environ["YT2BILI_LLM_SUPPORTS_TEMPERATURE"] = "true"
        cfg = cli._resolve_cli_llm_configs(self.args("--no-llm-supports-temperature", "--no-llm-enable-thinking-false"))[0]
        self.assertFalse(cfg.supports_temperature)
        self.assertFalse(cfg.enable_thinking_false)

    def test_invalid_environment_values_fail(self) -> None:
        for name, value in (("TIMEOUT", "0"), ("RETRIES", "false"), ("MAX_TOKENS", "1.5"),
                            ("TEMPERATURE", "nan"), ("ENABLED", "maybe"), ("TEMPERATURE", "word")):
            with self.subTest(name=name, value=value):
                with patch.dict(os.environ, {f"YT2BILI_TIER2_{name}": value, "YT2BILI_TIER2_MODEL": "second"}):
                    with self.assertRaises(ConfigError):
                        resolve_app_llm_configs(AppConfig())

    def test_legacy_direct_resolvers_keep_blank_and_inherited_behavior(self) -> None:
        os.environ.update(YT2BILI_LLM_MODEL="env", YT2BILI_LLM_API_KEY="env-value",
                          YT2BILI_LLM_BASE_URL="https://api.example.com/v1")
        cfg = resolve_llm_config("", "", "")
        self.assertEqual((cfg.model, cfg.api_key), ("env", "env-value"))
        second = resolve_tier2_config(tier2_model="second", fallback_base_url=cfg.base_url, fallback_api_key=cfg.api_key)
        self.assertEqual((second.base_url, second.api_key, second.timeout), (cfg.base_url, "env-value", 90))
        self.assertEqual(resolve_llm_config(timeout=12).timeout, 12)

    def test_unset_cli_key_variable_is_an_explicit_empty_key(self) -> None:
        os.environ["YT2BILI_LLM_API_KEY"] = "env-value"
        cfg = cli._resolve_cli_llm_configs(self.args("--llm-api-key-env", "UNSET_EXAMPLE_KEY"))[0]
        self.assertEqual(cfg.api_key, "")

    def test_all_llm_commands_accept_config_and_none_defaults(self) -> None:
        for command in ("run-chunk", "run-all", "re-render"):
            with self.subTest(command=command):
                with patch("sys.argv", ["yt2bili-proto", command, "--job", "example", "--config", "chosen.toml"]), \
                     patch.object(cli, "cmd_" + command.replace("-", "_"), return_value={"ok": True}) as handler, \
                     patch("builtins.print"):
                    cli.main()
                args = handler.call_args.args[0]
                self.assertEqual(args.config, "chosen.toml")
                self.assertIsNone(args.llm_model)
                self.assertIsNone(args.llm_temperature)
                self.assertIsNone(args.tier2_enabled)


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self) -> bytes:
        return json.dumps({"choices": [{"message": {"content": self.content}}]}).encode("utf-8")


class TestPipelineRequests(ConfigTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.responses: deque[str | Exception] = deque()
        self.requests: list[tuple[dict, dict, str, float]] = []

        def request(req, *, timeout):
            self.requests.append((json.loads(req.data), dict(req.header_items()), req.full_url, timeout))
            response = self.responses.popleft() if self.responses else "translated"
            if isinstance(response, Exception):
                raise response
            return FakeResponse(response)

        transport = patch("yt2bili_proto.translator.urllib.request.urlopen", side_effect=request)
        transport.start()
        self.addCleanup(transport.stop)
        sleeps = patch("yt2bili_proto.translator.time.sleep")
        sleeps.start()
        self.addCleanup(sleeps.stop)
        self.cues = [{"id": i, "text_en": "Hello there.", "start_ms": (i - 1) * 1500,
                      "end_ms": i * 1500, "sentence_id": i, "zh_initial": "大家好。", "zh_draft": "大家好。"}
                     for i in range(1, 4)]

    def stage_config(self, stage: str, extra: str = "") -> LLMConfig:
        app = self.config(f'''[llm.tier1]
base_url = "https://api.example.com/v1"
model = "example-model"
[llm.stages.{stage}]
max_tokens = 123
temperature = 0.0
retries = 1
{extra}
''')
        return resolve_llm_config(app_config=app)

    def assert_request(self, tokens: int, *, index: int = -1) -> None:
        payload = self.requests[index][0]
        self.assertEqual(payload["max_tokens"], tokens)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["model"], "example-model")

    def test_glossary_stage_request(self) -> None:
        cfg = self.stage_config("glossary")
        self.responses.append('{"glossary": {}}')
        translator.extract_or_load_glossary({}, self.cues, self.root / "glossary.json", llm_config=cfg)
        self.assert_request(123)

    def test_enrichment_stage_request(self) -> None:
        cfg = self.stage_config("enrich_glossary")
        cues = [dict(self.cues[0], text_en="Let's introduce a new term diagram for this project. Every diagram saves into glossary.md.")]
        self.responses.append('{"terms": []}')
        translator.enrich_chunk_glossary_before_translate(cues, meta={}, chunk={}, glossary_data={}, llm_config=cfg)
        self.assert_request(123)

    def test_translation_scaling_cap_and_batch_size(self) -> None:
        cfg = self.stage_config("translate_block", "max_tokens_per_cue = 100\nmax_tokens_offset = 5\nmax_tokens_cap = 190\nmax_batch_size = 2")
        self.responses.extend(['[{"id":1,"en":"Hello there.","zh":"大家好。"},{"id":2,"en":"Hello there.","zh":"大家好。"}]',
                               '[{"id":3,"en":"Hello there.","zh":"大家好。"}]'])
        result = translator.translate_cues_in_blocks(self.cues, meta={}, chunk={}, glossary_data={},
                                                     out_path=self.root / "translated.json", llm_config=cfg)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(self.requests), 2)
        self.assert_request(190, index=0)
        self.assert_request(123, index=1)

    def test_inference_changes_invalidate_translation_and_polish_caches(self) -> None:
        for stage in ("translate_block", "reflect_polish"):
            with self.subTest(stage=stage):
                cfg = self.stage_config(stage)
                path = self.root / f"{stage}.json"
                response = '[{"id":1,"en":"Hello there.","zh":"大家好。"}]'
                self.responses.extend([response, response])
                function = translator.translate_cues_in_blocks if stage == "translate_block" else translator.reflect_polish_cues
                kwargs = dict(meta={}, chunk={}, glossary_data={}, out_path=path)
                before = len(self.requests)
                function(self.cues[:1], llm_config=cfg, **kwargs)
                function(self.cues[:1], llm_config=cfg, **kwargs)
                self.assertEqual(len(self.requests), before + 1)
                changed = replace(cfg, stage_overrides={stage: StageLLMParams(max_tokens=700, temperature=0.0, retries=1)})
                function(self.cues[:1], llm_config=changed, **kwargs)
                self.assertEqual(len(self.requests), before + 2)
                self.assert_request(700)

    def test_single_translation_fallback_request(self) -> None:
        cfg = self.stage_config("translate_fallback_single")
        self.responses.extend(["invalid-json", '{"zh":"大家好。"}'])
        translator.translate_cues_in_blocks(self.cues[:1], meta={}, chunk={}, glossary_data={},
                                            out_path=self.root / "translated.json", llm_config=cfg)
        self.assertEqual(len(self.requests), 2)
        self.assert_request(123)

    def test_reflection_stage_and_batch_size(self) -> None:
        cfg = self.stage_config("reflect_polish", "max_batch_size = 1")
        self.responses.extend([f'[{{"id":{i},"zh":"大家好。"}}]' for i in range(1, 4)])
        result = translator.reflect_polish_cues(self.cues, meta={}, chunk={}, glossary_data={},
                                                out_path=self.root / "polished.json", llm_config=cfg)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(self.requests), 3)
        for index in range(3):
            self.assert_request(123, index=index)

    def test_surgical_stage_scaling_and_batch_limit(self) -> None:
        cfg = self.stage_config("batch_surgical_rewrite", "max_tokens_per_cue = 100\nmax_tokens_cap = 150\nmax_batch_size = 1")
        items = [dict(id=i, direction="shorten", target_syl=4, en_clean="Hello there.",
                      zh_current="大家好。", measured_ms=1600, allowed_ms=1500, base_ms=1500) for i in range(1, 4)]
        self.responses.extend([f'[{{"id":{i},"zh":"大家好。"}}]' for i in range(1, 4)])
        result = translator.batch_rewrite_cues_tier2(items, glossary={}, tier2_config=cfg)
        self.assertEqual(set(result), {1, 2, 3})
        self.assertEqual(len(self.requests), 3)
        for index in range(3):
            self.assert_request(123, index=index)

    def test_group_stage_scaling_cap_and_cue_limit(self) -> None:
        cfg = self.stage_config("batch_group_rewrite", "max_tokens_per_cue = 100\nmax_tokens_cap = 150\nmax_cues_per_batch = 1")
        groups = [dict(sentence_id=i, cues=[dict(id=i, en_clean="Hello there.", zh_current="大家好。",
                                               target_syl=4, direction="shorten", locked=False)]) for i in range(1, 4)]
        self.responses.extend([f'[{{"id":{i},"zh":"大家好。"}}]' for i in range(1, 4)])
        result = translator.batch_rewrite_groups_tier2(groups, glossary={}, tier2_config=cfg)
        self.assertEqual(set(result), {1, 2, 3})
        self.assertEqual(len(self.requests), 3)
        for index in range(3):
            self.assert_request(123, index=index)

    def test_timing_fallback_custom_and_original_request(self) -> None:
        cfg = self.stage_config("timing_fallback")
        cfg = replace(cfg, api_key="example-value", timeout=11)
        self.responses.extend(["大家好。", "大家好。"])
        kwargs = dict(text_en="Hello there.", zh_initial="大家好。", target_syllables=4, glossary={})
        translator.rewrite_cue_for_timing(**kwargs, fallback_config=cfg)
        self.assert_request(123)
        self.assertEqual(self.requests[-1][1]["Authorization"], "Bearer example-value")
        self.assertEqual(self.requests[-1][3], 11)
        os.environ.update(YT2BILI_LLM_MODEL="different", YT2BILI_FALLBACK_MODEL="different")
        translator.rewrite_cue_for_timing(**kwargs)
        payload, headers, endpoint, timeout = self.requests[-1]
        self.assertEqual((payload["model"], payload["max_tokens"], payload["temperature"]), (HOMURA_MODEL, 220, 0.15))
        self.assertEqual((endpoint, timeout), (INDEX_API_URL, 60))
        self.assertNotIn("Authorization", headers)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})

    def test_role_extra_body_and_capability_flags_on_transport(self) -> None:
        cfg = LLMConfig(model="anycodex/gpt-6.1-sol", temperature=0.0,
                        supports_temperature=True, enable_thinking_false=False,
                        extra_body={"seed": 42})
        translator._call_llm_api("hello", llm_config=cfg)
        payload = self.requests[-1][0]
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["seed"], 42)
        self.assertNotIn("chat_template_kwargs", payload)
        translator._call_llm_api("hello", llm_config=replace(cfg, supports_temperature=False))
        self.assertNotIn("temperature", self.requests[-1][0])

    def test_direct_extra_body_is_guarded_before_any_request(self) -> None:
        for key in ("MODEL", "messages", "api_key", "Authorization", "stream", "max_tokens", "temperature"):
            with self.subTest(key=key), self.assertRaises(ConfigError):
                translator._call_llm_api("hello", llm_config=LLMConfig(extra_body={key: "example"}))
        self.assertEqual(self.requests, [])

    def test_configured_stage_retry_count(self) -> None:
        cfg = self.stage_config("glossary")
        cfg = replace(cfg, stage_overrides={"glossary": StageLLMParams(max_tokens=123, temperature=0.0, retries=2)})
        self.responses.extend([urllib.error.URLError("example failure"), '{"glossary": {}}'])
        translator.extract_or_load_glossary({}, self.cues, self.root / "glossary.json", llm_config=cfg)
        self.assertEqual(len(self.requests), 2)
        self.assert_request(123)

    def test_error_redaction_and_tracker_metadata(self) -> None:
        cfg = LLMConfig(api_key="example-value", base_url="https://user:password@api.example.com/v1?credential=example-value")
        error = urllib.error.HTTPError(cfg.base_url, 401, "example", {},
                                       io.BytesIO(b"echo example-value\nAuthorization: Bearer example-value\npassword"))
        self.addCleanup(error.close)
        self.responses.append(error)
        tracker = translator.LLMCallTracker()
        with self.assertRaises(RuntimeError) as result:
            translator._call_llm_api("hello", llm_config=cfg, retries=1, tracker=tracker)
        with redirect_stderr(io.StringIO()) as log:
            cli._log(str(result.exception))
        for secret in ("example-value", "Authorization", "password", "credential="):
            self.assertNotIn(secret, log.getvalue())
            self.assertNotIn(secret, json.dumps(tracker.summary()))

    def test_dubber_uses_custom_fallback_and_records_provider(self) -> None:
        class SyntheticTTS(dubber.TTSAdapter):
            provider_name = "synthetic"

            def synthesize(self, text: str, cache_dir: Path) -> dubber.TTSResult:
                duration = 1500 if text == "大家好。" else 2500
                path = cache_dir / f"speech-{duration}.wav"
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(48000)
                    stream.writeframes(b"\x00\x00" * (48 * duration))
                return dubber.TTSResult(path, duration, 0)

        cfg = self.stage_config("timing_fallback")
        cue = dict(self.cues[0], zh_draft="大家好你好。", zh_initial="大家好你好。")
        self.responses.append("大家好。")
        with patch.object(dubber, "get_tts_adapter", return_value=SyntheticTTS()):
            result, master = dubber.sync_cues_and_assemble(
                [cue], chunk_dir=self.root, chunk_duration_ms=1500, glossary={},
                fallback_config=cfg, max_rewrites=1,
                timing_rewrite_enabled=True,
            )
        self.assert_request(123)
        self.assertEqual(result[0]["rewrite_provider"], "fallback:example-model")
        self.assertEqual(result[0]["final_zh"], "大家好。")
        self.assertTrue(master.exists())

    def test_tier2_role_budget_is_sent_to_provider(self) -> None:
        app = self.config('''[llm.tier2]
model = "example-model"
max_tokens = 100
max_tokens_per_cue = 100
max_tokens_cap = 150
temperature = 0.0
retries = 1
''')
        cfg = resolve_app_llm_configs(app)[1]
        items = [dict(id=i, direction="shorten", target_syl=4, en_clean="Hello there.",
                      zh_current="大家好。", measured_ms=1600, allowed_ms=1500, base_ms=1500) for i in (1, 2)]
        self.responses.append('[{"id":1,"zh":"大家好。"},{"id":2,"zh":"大家好。"}]')
        translator.batch_rewrite_cues_tier2(items, glossary={}, tier2_config=cfg)
        self.assert_request(150)


class TestStageDefaultsAndReporting(ConfigTestCase):
    def test_stage_defaults_preserve_translation_and_v051_tier2_headroom(self) -> None:
        cfg = LLMConfig()
        expected = {
            "glossary": (1400, 0.1, 3), "enrich_glossary": (1600, 0.1, 2),
            "translate_fallback_single": (256, 0.1, 3), "timing_fallback": (220, 0.15, 3),
            "reflect_polish": (1800, 0.15, 2), "batch_surgical_rewrite": (8192, 0.15, 2),
            "batch_group_rewrite": (8192, 0.15, 2),
        }
        for stage, values in expected.items():
            with self.subTest(stage=stage):
                actual = stage_call_kwargs(cfg, stage, 2)
                self.assertEqual((actual["max_tokens"], actual["temperature"], actual["retries"]), values)
        self.assertEqual(stage_call_kwargs(cfg, "translate_block", 24), dict(max_tokens=4440, temperature=0.15, retries=2, timeout=60))
        self.assertEqual(stage_call_kwargs(cfg, "translate_block", 100)["max_tokens"], 6144)
        self.assertEqual(stage_call_kwargs(cfg, "translate_block", 1)["retries"], 3)
        self.assertEqual(stage_call_kwargs(cfg, "reflect_polish", 1)["retries"], 3)
        self.assertEqual(stage_call_kwargs(cfg, "batch_group_rewrite", 12)["max_tokens"], 8192)
        self.assertEqual(stage_call_kwargs(cfg, "batch_group_rewrite", 20)["max_tokens"], 12000)
        self.assertEqual(stage_call_kwargs(cfg, "batch_group_rewrite", 100)["max_tokens"], 16384)
        self.assertEqual(resolve_stage_params(cfg, "translate_block").max_batch_size, 6)
        self.assertEqual(resolve_stage_params(replace(cfg, base_url="https://api.example.com/v1"), "translate_block").max_batch_size, 24)

    def test_role_then_stage_overrides_and_falsy_parameters(self) -> None:
        cfg = LLMConfig(max_tokens=500, max_tokens_per_cue=10, max_tokens_cap=700,
                        max_batch_size=3, max_cues_per_batch=4, temperature=0.9, retries=5,
                        stage_overrides={"translate_block": StageLLMParams(
                            max_tokens=100, max_tokens_offset=0, max_tokens_cap=150, temperature=0.0, retries=1,
                        )})
        self.assertEqual(stage_call_kwargs(cfg, "translate_block", 20), dict(max_tokens=150, temperature=0.0, retries=1, timeout=60))
        params = resolve_stage_params(cfg, "translate_block")
        self.assertEqual((params.max_batch_size, params.max_cues_per_batch, params.max_tokens_offset), (3, 4, 0))

    def test_sanitized_config_is_json_safe_and_drops_credentials_and_extras(self) -> None:
        cfg = LLMConfig(api_key="example-value", base_url="https://user:password@api.example.com/v1?key=example-value#example-value",
                        extra_body={"metadata": {"label": "private-example"}})
        result = sanitize_llm_config_for_report(cfg)
        rendered = json.dumps(result)
        self.assertEqual(result["base_url"], "https://api.example.com/v1")
        for secret in ("api_key", "Authorization", "example-value", "password", "private-example", "extra_body"):
            self.assertNotIn(secret, rendered)
        self.assertNotIn("example-value", repr(cfg))

    def test_cli_writes_sanitized_metadata_to_sync_report(self) -> None:
        cfg = LLMConfig(api_key="example-value", base_url="https://user:password@api.example.com/v1?key=example-value",
                        extra_body={"metadata": {"label": "private-example"}})
        info = dict(duration_ms=1500, video_duration_ms=1500, audio_duration_ms=1500,
                    width=640, height=360, fps=30)
        source = self.root / "source.mp4"
        clean = self.root / "clean.mp4"
        sub = self.root / "sub.mp4"
        with ExitStack() as stack:
            stack.enter_context(patch.object(cli, "resolve_video_encoder", return_value={"name": "example", "codec": "h264"}))
            sync = stack.enter_context(patch.object(cli, "sync_cues_and_assemble", return_value=([], self.root / "dub.wav")))
            stack.enter_context(patch.object(cli, "mix_audio", return_value=self.root / "mix.wav"))
            stack.enter_context(patch.object(cli, "generate_subtitles", return_value=(self.root / "sub.srt", self.root / "sub.ass", [])))
            stack.enter_context(patch.object(cli, "render_chunk_outputs", return_value=(clean, sub)))
            stack.enter_context(patch("yt2bili_proto.render.ffprobe_media", return_value=info))
            stack.enter_context(redirect_stderr(io.StringIO()))
            result = cli._dub_mix_and_render(
                job_dir=self.root, chunk_dir=self.root, meta={"title": "Example"},
                chunk={"chunk_id": "chunk_000", "title": "Example", "source_start_ms": 0, "source_end_ms": 1500},
                source_video=source, src_info=info, polished_cues=[], glossary_data={}, bgm_profile=None,
                bgm_mode="none", voice="tech", tts_provider="example", tts_rate="+0%",
                bilingual=False, both_subs=False, sub_box=False, asr_model="example", use_editable=False,
                llm_config=cfg, tier2_config=cfg, fallback_config=cfg,
            )
        self.assertIs(sync.call_args.kwargs["fallback_config"], cfg)
        report = (self.root / "sync_report.json").read_text(encoding="utf-8")
        self.assertEqual(result["llm_usage"]["config"]["fallback"]["base_url"], "https://api.example.com/v1")
        for secret in ("example-value", "Authorization", "api_key", "password", "private-example"):
            self.assertNotIn(secret, report)
