from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
import urllib.error
import wave
from collections import deque
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, dubber
from yt2bili_proto.config import (
    INDEX_API_URL,
    ConfigError,
    LLMConfig,
    StageLLMParams,
    detect_thinking_protocol,
    load_app_config,
    resolve_app_llm_configs,
    resolve_llm_config,
    resolve_thinking_payload,
    sanitize_llm_config_for_report,
)
from yt2bili_proto.llm import LLMTransport, UrllibLLMClient
from yt2bili_proto.translator import (
    LLMCallTracker,
    LLMOutputTruncatedError,
    LLMRequestRejectedError,
    _call_llm_api,
    _llm_cache_settings,
    batch_rewrite_cues_tier2,
    batch_rewrite_groups_tier2,
    enrich_chunk_glossary_before_translate,
    reflect_polish_cues,
    translate_cues_in_blocks,
)


class FakeChatResponse:
    def __init__(self, content: str, *, finish_reason: str | None = "stop", reasoning_content: str | None = None) -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.reasoning_content = reasoning_content

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self) -> bytes:
        msg: dict[str, object] = {"content": self.content}
        if self.reasoning_content is not None:
            msg["reasoning_content"] = self.reasoning_content
        choice: dict[str, object] = {"message": msg}
        if self.finish_reason is not None:
            choice["finish_reason"] = self.finish_reason
        return json.dumps({"choices": [choice]}).encode("utf-8")


class ThinkingTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        env = {k: v for k, v in os.environ.items() if not k.startswith("YT2BILI_")}
        patcher = patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def write_toml(self, content: str, name: str = "yt2bili.toml") -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def load(self, content: str):
        return load_app_config(self.write_toml(content))


class TestThinkingProtocolAndValidation(ThinkingTestCase):
    def test_conservative_host_detection_never_guesses_from_model_name(self) -> None:
        self.assertEqual(detect_thinking_protocol(INDEX_API_URL), "chat_template")
        self.assertEqual(detect_thinking_protocol("https://api.openai.com/v1/chat/completions"), "openai_effort")
        self.assertEqual(
            detect_thinking_protocol("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"),
            "openai_effort",
        )
        self.assertEqual(detect_thinking_protocol("https://openrouter.ai/api/v1/chat/completions"), "openrouter")
        self.assertEqual(detect_thinking_protocol("https://api.openrouter.ai/v1/chat/completions"), "openrouter")
        self.assertEqual(detect_thinking_protocol("https://api.deepseek.com/v1/chat/completions"), "deepseek_thinking")
        self.assertEqual(detect_thinking_protocol("https://gateway.example.com/v1/chat/completions"), "unknown")

        # Unknown gateway with reasoning model names stays unknown and leaves request untouched when auto.
        for model in ("o3", "gpt-6.1-sol", "deepseek-v4.1-flash", "gemini-3.5-flash"):
            cfg = resolve_llm_config(base_url="https://gateway.example.com/v1", model=model)
            report = sanitize_llm_config_for_report(cfg)
            self.assertEqual(report["resolved_thinking_protocol"], "unknown")
            self.assertEqual(resolve_thinking_payload(cfg, "translate_block"), {})

    def test_unknown_gateway_rejects_explicit_thinking_level_until_protocol_is_set(self) -> None:
        app = self.load('''
[llm.tier1]
base_url = "https://gateway.example.com/v1"
model = "deepseek-v4.1-flash"
thinking_level = "medium"
''')
        with self.assertRaisesRegex(ConfigError, "unknown"):
            resolve_app_llm_configs(app)

        app_explicit = self.load('''
[llm.tier1]
base_url = "https://gateway.example.com/v1"
model = "deepseek-v4.1-flash"
thinking_protocol = "openai_effort"
thinking_level = "medium"
''')
        tier1, _, _ = resolve_app_llm_configs(app_explicit)
        self.assertEqual(resolve_thinking_payload(tier1, "translate_block"), {"reasoning_effort": "medium"})

    def test_wire_mappings_for_all_supported_protocols(self) -> None:
        openai_off = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-5", thinking_level="off")
        self.assertEqual(resolve_thinking_payload(openai_off), {"reasoning_effort": "none"})
        openai_high = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="o4-mini", thinking_level="high")
        self.assertEqual(resolve_thinking_payload(openai_high), {"reasoning_effort": "high"})

        or_off = LLMConfig(base_url="https://openrouter.ai/api/v1/chat/completions", model="openai/gpt-5", thinking_level="off")
        self.assertEqual(resolve_thinking_payload(or_off), {"reasoning": {"enabled": False}})
        or_on = LLMConfig(base_url="https://openrouter.ai/api/v1/chat/completions", model="openai/o4-mini", thinking_level="on")
        self.assertEqual(resolve_thinking_payload(or_on), {"reasoning": {"enabled": True}})
        or_med = LLMConfig(base_url="https://openrouter.ai/api/v1/chat/completions", model="openai/o4-mini", thinking_level="medium")
        self.assertEqual(resolve_thinking_payload(or_med), {"reasoning": {"effort": "medium"}})

        idx_on = LLMConfig(base_url=INDEX_API_URL, thinking_level="on")
        self.assertEqual(resolve_thinking_payload(idx_on), {"chat_template_kwargs": {"enable_thinking": True}})
        idx_off = LLMConfig(base_url=INDEX_API_URL, thinking_level="off")
        self.assertEqual(resolve_thinking_payload(idx_off), {"chat_template_kwargs": {"enable_thinking": False}})

        ds_off = LLMConfig(base_url="https://api.deepseek.com/v1/chat/completions", model="deepseek-chat", thinking_level="off")
        self.assertEqual(resolve_thinking_payload(ds_off), {"thinking": {"type": "disabled"}})
        ds_on = LLMConfig(base_url="https://api.deepseek.com/v1/chat/completions", model="deepseek-chat", thinking_level="on")
        self.assertEqual(resolve_thinking_payload(ds_on), {"thinking": {"type": "enabled"}})

    def test_unsupported_explicit_levels_fail_fast_without_clamping(self) -> None:
        # Binary protocols reject effort levels.
        for url in (INDEX_API_URL, "https://api.deepseek.com/v1/chat/completions"):
            for level in ("minimal", "low", "medium", "high", "xhigh", "max"):
                cfg = LLMConfig(base_url=url, thinking_level=level)
                with self.assertRaisesRegex(ConfigError, "not supported"):
                    resolve_thinking_payload(cfg)

        # Effort-only protocol rejects ambiguous "on".
        cfg_openai_on = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", thinking_level="on")
        with self.assertRaisesRegex(ConfigError, "not supported"):
            resolve_thinking_payload(cfg_openai_on)

        # protocol="none" rejects any explicit non-auto level, never converts off into enabled.
        cfg_none_off = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", thinking_protocol="none", thinking_level="off")
        with self.assertRaisesRegex(ConfigError, "thinking_protocol='none'"):
            resolve_thinking_payload(cfg_none_off)

        # Invalid enum values in TOML / ENV / direct StageLLMParams are rejected.
        with self.assertRaises(ConfigError):
            self.load('[llm.tier1]\nthinking_level = "ultra"\n')
        with self.assertRaises(ConfigError):
            self.load('[llm.tier1]\nthinking_protocol = "anthropic"\n')
        with patch.dict(os.environ, {"YT2BILI_LLM_THINKING_LEVEL": "turbo"}):
            with self.assertRaises(ConfigError):
                resolve_llm_config()
        direct_bad_stage = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            model="gpt-5",
            stage_overrides={"translate_block": StageLLMParams(thinking_level="bogus")},
        )
        with self.assertRaises(ConfigError):
            resolve_thinking_payload(direct_bad_stage, "translate_block")

    def test_known_model_restrictions_rejected_while_unknown_models_stay_unverified(self) -> None:
        for url, model, level in (
            ("https://api.openai.com/v1/chat/completions", "o3-mini", "off"),
            ("https://openrouter.ai/api/v1/chat/completions", "openai/o4-mini", "off"),
            ("https://api.openai.com/v1/chat/completions", "gpt-5-pro", "medium"),
            ("https://api.deepseek.com/v1/chat/completions", "deepseek-reasoner", "off"),
            ("https://openrouter.ai/api/v1/chat/completions", "deepseek/deepseek-r1", "off"),
        ):
            with self.subTest(model=model, level=level):
                cfg = LLMConfig(base_url=url, model=model, thinking_level=level)
                with self.assertRaises(ConfigError):
                    resolve_thinking_payload(cfg)

        # Documented allowed combinations pass; unknown model on known protocol passes locally (provider-verified at runtime).
        self.assertEqual(
            resolve_thinking_payload(LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-5-pro", thinking_level="high")),
            {"reasoning_effort": "high"},
        )
        self.assertEqual(
            resolve_thinking_payload(LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="unlisted-future-model", thinking_level="medium")),
            {"reasoning_effort": "medium"},
        )

    def test_backwards_compatibility_with_index_default_and_extra_body(self) -> None:
        default_idx = resolve_llm_config()
        self.assertEqual(resolve_thinking_payload(default_idx), {"chat_template_kwargs": {"enable_thinking": False}})

        app_idx_disabled = self.load('[llm.tier1]\nenable_thinking_false = false\n')
        tier1, _, _ = resolve_app_llm_configs(app_idx_disabled)
        self.assertEqual(resolve_thinking_payload(tier1), {})

        # protocol="none" suppresses implicit Index default cleanly.
        app_idx_none = self.load('[llm.tier1]\nthinking_protocol = "none"\n')
        tier1_none, _, _ = resolve_app_llm_configs(app_idx_none)
        self.assertEqual(resolve_thinking_payload(tier1_none), {})

        # Manual extra_body still works when thinking_level is omitted/auto.
        app_extra = self.load('''
[llm.tier1]
base_url = "https://gateway.example.com/v1"
model = "custom-model"
[llm.tier1.extra_body]
reasoning_effort = "low"
''')
        tier1_extra, _, _ = resolve_app_llm_configs(app_extra)
        self.assertEqual(resolve_thinking_payload(tier1_extra), {})

    def test_conflicts_with_legacy_flag_and_extra_body(self) -> None:
        # Legacy enable_thinking_false combined with any explicit thinking_level (including stage "auto") fails fast.
        for toml_text in (
            '[llm.tier1]\nenable_thinking_false = true\nthinking_level = "on"\n',
            '[llm.tier1]\nenable_thinking_false = false\nthinking_level = "off"\n',
            '[llm.tier1]\nenable_thinking_false = true\nthinking_level = "auto"\n',
            '[llm.tier1]\nenable_thinking_false = true\n[llm.stages.translate_block]\nthinking_level = "auto"\n',
            '[llm.tier1]\nenable_thinking_false = true\nthinking_protocol = "none"\n',
        ):
            app = self.load(toml_text)
            with self.assertRaises(ConfigError):
                resolve_app_llm_configs(app)

        # extra_body thinking keys conflict with explicit thinking_level.
        for extra_toml in (
            'reasoning_effort = "low"',
            'Reasoning_Effort = "low"',
            'reasoning = { effort = "low" }',
            'thinking = { type = "enabled" }',
            'chat_template_kwargs = { enable_thinking = false }',
            'google = { thinking_config = { thinking_budget = 1024 } }',
        ):
            app = self.load(f'''
[llm.tier1]
base_url = "https://api.openai.com/v1"
model = "gpt-5"
thinking_level = "medium"
[llm.tier1.extra_body]
{extra_toml}
''')
            with self.assertRaisesRegex(ConfigError, "conflict"):
                resolve_app_llm_configs(app)

        # Legacy Index enable_thinking_false=true conflicts with extra_body.chat_template_kwargs.
        app_idx_conflict = self.load('''
[llm.tier1]
[llm.tier1.extra_body]
chat_template_kwargs = { custom = true }
''')
        with self.assertRaisesRegex(ConfigError, "chat_template_kwargs"):
            resolve_app_llm_configs(app_idx_conflict)

    def test_precedence_and_stage_isolation_across_roles(self) -> None:
        app = self.load('''
[llm.tier1]
base_url = "https://gateway.example.com/v1"
model = "fast-model"
thinking_protocol = "openai_effort"
thinking_level = "off"

[llm.tier2]
model = "reasoning-model"
thinking_level = "low"

[llm.stages.translate_block]
thinking_level = "minimal"

[llm.stages.batch_group_rewrite]
thinking_level = "high"
''')
        # Tier-2 inherits base_url AND thinking_protocol from Tier-1; stage_overrides are strictly filtered per role.
        tier1, tier2, fallback = resolve_app_llm_configs(app)
        self.assertIsNotNone(tier2)
        assert tier2 is not None
        self.assertEqual(set(tier1.stage_overrides), {"translate_block"})
        self.assertEqual(set(tier2.stage_overrides), {"batch_group_rewrite"})
        self.assertEqual(set(fallback.stage_overrides), set())
        self.assertEqual(set(sanitize_llm_config_for_report(tier1)["stages"]), {"translate_block"})
        self.assertEqual(set(sanitize_llm_config_for_report(tier2)["stages"]), {"batch_group_rewrite"})
        # Changing a Tier-2 stage does not pollute Tier-1's cache fingerprint.
        app_t2_changed = self.load('''
[llm.tier1]
base_url = "https://gateway.example.com/v1"
model = "fast-model"
thinking_protocol = "openai_effort"
thinking_level = "off"

[llm.tier2]
model = "reasoning-model"
thinking_level = "low"

[llm.stages.translate_block]
thinking_level = "minimal"

[llm.stages.batch_group_rewrite]
thinking_level = "low"
''')
        tier1_b, _, _ = resolve_app_llm_configs(app_t2_changed)
        self.assertEqual(_llm_cache_settings(tier1), _llm_cache_settings(tier1_b))
        self.assertEqual(resolve_thinking_payload(tier1, "glossary"), {"reasoning_effort": "none"})
        self.assertEqual(resolve_thinking_payload(tier1, "translate_budgeted"), {"reasoning_effort": "minimal"})
        self.assertEqual(resolve_thinking_payload(tier2, "batch_surgical_rewrite"), {"reasoning_effort": "low"})
        self.assertEqual(resolve_thinking_payload(tier2, "batch_group_rewrite"), {"reasoning_effort": "high"})
        self.assertEqual(resolve_thinking_payload(fallback, "timing_fallback"), {"chat_template_kwargs": {"enable_thinking": False}})

        # ENV overrides TOML role and TOML stage for tier2 without affecting tier1.
        with patch.dict(os.environ, {"YT2BILI_TIER2_THINKING_LEVEL": "medium"}):
            t1_env, t2_env, _ = resolve_app_llm_configs(app)
            assert t2_env is not None
            self.assertEqual(resolve_thinking_payload(t1_env, "translate_block"), {"reasoning_effort": "minimal"})
            self.assertEqual(resolve_thinking_payload(t2_env, "batch_group_rewrite"), {"reasoning_effort": "medium"})

            # CLI overrides ENV and TOML stage.
            t1_cli, t2_cli, _ = resolve_app_llm_configs(app, {"tier2": {"thinking_level": "auto"}})
            assert t2_cli is not None
            self.assertEqual(resolve_thinking_payload(t1_cli, "translate_block"), {"reasoning_effort": "minimal"})
            self.assertEqual(resolve_thinking_payload(t2_cli, "batch_group_rewrite"), {})

        # Tier-2 with its own distinct base_url does NOT inherit Tier-1's thinking_protocol.
        app_separate = self.load('''
[llm.tier1]
base_url = "https://gateway-a.example.com/v1"
model = "fast-model"
thinking_protocol = "openai_effort"

[llm.tier2]
base_url = "https://gateway-b.example.com/v1"
model = "reasoning-model"
thinking_level = "medium"
''')
        with self.assertRaisesRegex(ConfigError, "unknown"):
            resolve_app_llm_configs(app_separate)

    def test_cache_fingerprint_and_sanitized_report_and_cli_flags(self) -> None:
        cfg_low = LLMConfig(
            base_url="https://user:secret@api.openai.com/v1/chat/completions?k=secret",
            api_key="secret",
            model="o4-mini",
            thinking_level="low",
            extra_body={"metadata": "private-extra"},
        )
        cfg_med = LLMConfig(
            base_url="https://user:secret@api.openai.com/v1/chat/completions?k=secret",
            api_key="secret",
            model="o4-mini",
            thinking_level="medium",
            extra_body={"metadata": "private-extra"},
        )
        self.assertNotEqual(_llm_cache_settings(cfg_low), _llm_cache_settings(cfg_med))

        cfg_proto_auto = LLMConfig(base_url="https://gateway.example.com/v1/chat/completions", model="m")
        cfg_proto_none = LLMConfig(base_url="https://gateway.example.com/v1/chat/completions", model="m", thinking_protocol="none")
        self.assertNotEqual(_llm_cache_settings(cfg_proto_auto), _llm_cache_settings(cfg_proto_none))

        report = sanitize_llm_config_for_report(cfg_low)
        self.assertEqual(report["thinking_level"], "low")
        self.assertEqual(report["thinking_protocol"], "auto")
        self.assertEqual(report["resolved_thinking_protocol"], "openai_effort")
        dumped = json.dumps(report)
        for secret in ("secret", "private-extra", "extra_body"):
            self.assertNotIn(secret, dumped)

        for command in ("run-chunk", "run-all", "re-render"):
            with self.subTest(command=command):
                with patch("sys.argv", ["yt2bili-proto", command, "--job", "demo", "--tier2-thinking-level", "medium", "--tier2-thinking-protocol", "openai_effort"]), \
                     patch.object(cli, "cmd_" + command.replace("-", "_"), return_value={"ok": True}) as handler, \
                     patch("builtins.print"):
                    cli.main()
                args = handler.call_args.args[0]
                self.assertIsNone(args.llm_thinking_level)
                self.assertIsNone(args.llm_thinking_protocol)
                self.assertEqual(args.tier2_thinking_level, "medium")
                self.assertEqual(args.tier2_thinking_protocol, "openai_effort")


class TestThinkingTransportAndTruncation(ThinkingTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.responses: deque[FakeChatResponse | Exception] = deque()
        self.requests: list[dict] = []

        def fake_urlopen(req, *, timeout):
            _ = timeout
            self.requests.append(json.loads(req.data.decode("utf-8")))
            item = self.responses.popleft()
            if isinstance(item, Exception):
                raise item
            return item

        p_http = patch("yt2bili_proto.translator.urllib.request.urlopen", side_effect=fake_urlopen)
        p_http.start()
        self.addCleanup(p_http.stop)
        p_sleep = patch("yt2bili_proto.translator.time.sleep")
        p_sleep.start()
        self.addCleanup(p_sleep.stop)

    def test_finish_reason_length_raises_truncated_without_retrying_or_accepting_partial_json(self) -> None:
        cfg = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            api_key="top-secret-token",
            model="o4-mini",
            thinking_level="medium",
            retries=3,
        )
        tracker = LLMCallTracker()
        # Even if content looks like valid JSON, finish_reason="length" must be rejected as incomplete.
        self.responses.append(FakeChatResponse('[{"id":1,"zh":"截断内容"}]', finish_reason="length"))
        with self.assertRaises(LLMOutputTruncatedError) as ctx:
            _call_llm_api("test prompt", llm_config=cfg, max_tokens=512, retries=3, tracker=tracker, tier="tier2", stage="batch_group_rewrite")
        self.assertEqual(len(self.requests), 1)
        self.assertEqual(self.requests[0]["reasoning_effort"], "medium")
        self.assertNotIn("top-secret-token", str(ctx.exception))
        self.assertEqual(tracker.calls[-1]["ok"], False)

    def test_batch_group_rewrite_splits_and_recovers_on_truncation(self) -> None:
        cfg = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            model="o4-mini",
            thinking_level="medium",
            max_tokens=4096,
            retries=2,
        )
        # First combined 2-group call hits finish_reason="length"; split calls succeed cleanly.
        self.responses.extend([
            FakeChatResponse('[{"id": 1, "zh": "第一句截断', finish_reason="length", reasoning_content="long thoughts..."),
            FakeChatResponse('[{"id": 1, "zh": "第一句改写完成"}]', finish_reason="stop"),
            FakeChatResponse('[{"id": 2, "zh": "第二句改写完成"}]', finish_reason="stop"),
        ])
        groups = [
            {"sentence_id": 1, "cues": [{"id": 1, "text_en": "First sentence.", "zh_initial": "一", "target_syl": 8}]},
            {"sentence_id": 2, "cues": [{"id": 2, "text_en": "Second sentence.", "zh_initial": "二", "target_syl": 8}]},
        ]
        result = batch_rewrite_groups_tier2(
            flagged_groups=groups,
            glossary={},
            tier2_config=cfg,
            max_cues_per_batch=12,
        )
        self.assertEqual(result, {1: "第一句改写完成", 2: "第二句改写完成"})
        self.assertEqual(len(self.requests), 3)
        self.assertTrue(all(r["reasoning_effort"] == "medium" for r in self.requests))

    def test_single_group_leaf_truncation_raises_truncated_error(self) -> None:
        cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="o4-mini", thinking_level="low")
        self.responses.append(FakeChatResponse("", finish_reason="length", reasoning_content="spent all budget"))
        groups = [{"sentence_id": 1, "cues": [{"id": 1, "text_en": "Only one.", "zh_initial": "就一句", "target_syl": 6}]}]
        with self.assertRaises(LLMOutputTruncatedError):
            batch_rewrite_groups_tier2(flagged_groups=groups, glossary={}, tier2_config=cfg)
        self.assertEqual(len(self.requests), 1)

    def test_translate_cues_in_blocks_splits_on_truncation(self) -> None:
        cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-5", thinking_level="low")
        self.responses.extend([
            FakeChatResponse('{"cues":[{"id":1,"en":"Hello.","zh":"你好"', finish_reason="length"),
            FakeChatResponse('{"cues":[{"id":1,"en":"Hello.","zh":"你好。"}]}', finish_reason="stop"),
            FakeChatResponse('{"cues":[{"id":2,"en":"World.","zh":"世界。"}]}', finish_reason="stop"),
        ])
        cues = [
            {"id": 1, "text_en": "Hello.", "start_ms": 0, "end_ms": 1500, "sentence_id": 1},
            {"id": 2, "text_en": "World.", "start_ms": 1500, "end_ms": 3000, "sentence_id": 2},
        ]
        out = translate_cues_in_blocks(
            cues,
            meta={"title": "Demo"},
            chunk={"chunk_id": "chunk_000", "title": "Demo"},
            glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
            out_path=self.root / "translated.json",
            glossary_path=self.root / "glossary.json",
            llm_config=cfg,
        )
        self.assertEqual([c["zh_initial"] for c in out], ["你好。", "世界。"])
        self.assertEqual(len(self.requests), 3)

    def test_config_error_is_never_swallowed_by_batch_callers(self) -> None:
        bad_cfg = LLMConfig(base_url="https://gateway.example.com/v1/chat/completions", model="x", thinking_level="medium")
        cues = [
            {"id": 1, "text_en": "Hello.", "start_ms": 0, "end_ms": 1500, "sentence_id": 1, "zh_initial": "你好", "zh_draft": "你好"},
            {"id": 2, "text_en": "World.", "start_ms": 1500, "end_ms": 3000, "sentence_id": 2, "zh_initial": "世界", "zh_draft": "世界"},
        ]
        with self.assertRaises(ConfigError):
            translate_cues_in_blocks(
                cues,
                meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo"},
                glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
                out_path=self.root / "translated_bad.json",
                glossary_path=self.root / "glossary.json",
                llm_config=bad_cfg,
            )
        with self.assertRaises(ConfigError):
            reflect_polish_cues(
                cues,
                meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo"},
                glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
                out_path=self.root / "polished_bad.json",
                llm_config=bad_cfg,
            )
        with self.assertRaises(ConfigError):
            batch_rewrite_cues_tier2(
                flagged_items=[{
                    "id": 1, "en_clean": "Hello.", "zh_current": "你好",
                    "target_syl": 4, "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1500,
                }],
                glossary={},
                tier2_config=bad_cfg,
            )
        with self.assertRaises(ConfigError):
            batch_rewrite_groups_tier2(
                flagged_groups=[{"sentence_id": 1, "cues": [{"id": 1, "text_en": "Hello.", "zh_initial": "你好", "target_syl": 4}]}],
                glossary={},
                tier2_config=bad_cfg,
            )
        with self.assertRaises(ConfigError):
            enrich_chunk_glossary_before_translate(
                [{"id": 1, "text_en": "Use `skill.md` and `skill.md` with skill.md here."}],
                meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo"},
                glossary_data={"glossary": {}, "term_entries": {}},
                glossary_path=self.root / "glossary.json",
                llm_config=bad_cfg,
            )
        self.assertEqual(self.requests, [])

    def test_provider_400_and_422_rejection_fails_fast_without_stripping_or_retrying(self) -> None:
        for status in (400, 422):
            with self.subTest(status=status):
                self.requests.clear()
                self.responses.clear()
                cfg = LLMConfig(
                    base_url="https://api.openai.com/v1/chat/completions",
                    model="gpt-5",
                    thinking_level="medium",
                    retries=3,
                )
                err = urllib.error.HTTPError(
                    cfg.base_url,
                    status,
                    "Bad Request" if status == 400 else "Unprocessable Entity",
                    {},  # type: ignore[arg-type]
                    io.BytesIO(b'{"error":{"message":"unsupported reasoning_effort for this model"}}'),
                )
                self.responses.append(err)
                try:
                    with self.assertRaisesRegex(RuntimeError, f"HTTP {status}"):
                        _call_llm_api("hello", llm_config=cfg, retries=3, stage="batch_group_rewrite")
                finally:
                    err.close()
                # Exactly one request sent: never stripped reasoning_effort and never retried identically.
                self.assertEqual(len(self.requests), 1)
                self.assertEqual(self.requests[0]["reasoning_effort"], "medium")

    def test_provider_400_422_parameter_rejection_does_not_split_multi_item_batches(self) -> None:
        cfg = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            model="gpt-5",
            thinking_level="xhigh",
            max_tokens=4096,
            retries=3,
        )

        # 1. Multi-group batch_rewrite_groups_tier2 sends exactly 1 request and raises immediately.
        groups = [
            {
                "sentence_id": 1,
                "cues": [{"id": 1, "en_clean": "First.", "zh_current": "第一句", "target_syl": 4, "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1400}],
            },
            {
                "sentence_id": 2,
                "cues": [{"id": 2, "en_clean": "Second.", "zh_current": "第二句", "target_syl": 4, "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1400}],
            },
        ]
        err_group = urllib.error.HTTPError(
            cfg.base_url, 400, "Bad Request", {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error":{"message":"unsupported reasoning_effort value xhigh"}}'),
        )
        self.responses.append(err_group)
        try:
            with self.assertRaises(LLMRequestRejectedError):
                batch_rewrite_groups_tier2(flagged_groups=groups, glossary={}, tier2_config=cfg, max_cues_per_batch=12)
        finally:
            err_group.close()
        self.assertEqual(len(self.requests), 1)

        # 2. Multi-cue batch_rewrite_cues_tier2 sends exactly 1 request on HTTP 422.
        self.requests.clear()
        self.responses.clear()
        items = [
            {"id": 1, "en_clean": "One.", "zh_current": "第一条", "target_syl": 4, "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1400},
            {"id": 2, "en_clean": "Two.", "zh_current": "第二条", "target_syl": 4, "direction": "shorten", "measured_ms": 2000, "allowed_ms": 1400},
        ]
        err_surgical = urllib.error.HTTPError(
            cfg.base_url, 422, "Unprocessable Entity", {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error":{"message":"invalid reasoning_effort"}}'),
        )
        self.responses.append(err_surgical)
        try:
            with self.assertRaises(LLMRequestRejectedError):
                batch_rewrite_cues_tier2(flagged_items=items, glossary={}, tier2_config=cfg, max_batch_size=10)
        finally:
            err_surgical.close()
        self.assertEqual(len(self.requests), 1)

        # 3. Multi-cue translate_cues_in_blocks sends exactly 1 request and does not split or fall back.
        self.requests.clear()
        self.responses.clear()
        cues = [
            {"id": 1, "start_ms": 0, "end_ms": 1800, "duration_ms": 1800, "text_en": "Hello world.", "sentence_id": 1},
            {"id": 2, "start_ms": 1800, "end_ms": 3600, "duration_ms": 1800, "text_en": "Second sentence.", "sentence_id": 2},
        ]
        err_translate = urllib.error.HTTPError(
            cfg.base_url, 400, "Bad Request", {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error":{"message":"unsupported reasoning_effort"}}'),
        )
        self.responses.append(err_translate)
        try:
            with self.assertRaises(LLMRequestRejectedError):
                translate_cues_in_blocks(
                    cues,
                    meta={"title": "Demo"},
                    chunk={"chunk_id": "chunk_000", "title": "Demo"},
                    glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
                    out_path=self.root / "translated_400.json",
                    glossary_path=self.root / "glossary.json",
                    llm_config=cfg,
                )
        finally:
            err_translate.close()
        self.assertEqual(len(self.requests), 1)

        # 4. Context-length HTTP 400 still allows batch splitting to recover.
        self.requests.clear()
        self.responses.clear()
        err_ctx = urllib.error.HTTPError(
            cfg.base_url, 400, "Bad Request", {},  # type: ignore[arg-type]
            io.BytesIO(b'{"error":{"message":"This model maximum context length is exceeded"}}'),
        )
        self.responses.extend([
            err_ctx,
            FakeChatResponse('[{"id":1,"zh":"第一组恢复"}]', finish_reason="stop"),
            FakeChatResponse('[{"id":2,"zh":"第二组恢复"}]', finish_reason="stop"),
        ])
        try:
            recovered = batch_rewrite_groups_tier2(flagged_groups=groups, glossary={}, tier2_config=cfg, max_cues_per_batch=12)
        finally:
            err_ctx.close()
        self.assertEqual(recovered, {1: "第一组恢复", 2: "第二组恢复"})
        self.assertEqual(len(self.requests), 3)

    def test_surgical_rewrite_splits_and_recovers_on_truncation(self) -> None:
        cfg = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            model="o4-mini",
            thinking_level="medium",
            max_tokens=4096,
            retries=2,
        )
        self.responses.extend([
            FakeChatResponse('[{"id":1,"zh":"截断', finish_reason="length"),
            FakeChatResponse('[{"id":1,"zh":"第一条精修"}]', finish_reason="stop"),
            FakeChatResponse('[{"id":2,"zh":"第二条精修"}]', finish_reason="stop"),
        ])
        items = [
            {"id": 1, "en_clean": "One.", "zh_current": "第一条太长了", "target_syl": 5, "direction": "shorten", "measured_ms": 2200, "allowed_ms": 1500},
            {"id": 2, "en_clean": "Two.", "zh_current": "第二条太长了", "target_syl": 5, "direction": "shorten", "measured_ms": 2200, "allowed_ms": 1500},
        ]
        result = batch_rewrite_cues_tier2(flagged_items=items, glossary={}, tier2_config=cfg, max_batch_size=10)
        self.assertEqual(result, {1: "第一条精修", 2: "第二条精修"})
        self.assertEqual(len(self.requests), 3)

    def test_mixed_success_and_failed_leaf_records_failure_and_keeps_needs_review(self) -> None:
        class SyntheticTTS(dubber.TTSAdapter):
            provider_name = "synthetic"

            def synthesize(self, text: str, cache_dir: Path) -> dubber.TTSResult:
                duration = 1400 if text == "缩短成功。" else 2600
                path = cache_dir / f"speech-{abs(hash(text))}-{duration}.wav"
                with wave.open(str(path), "wb") as stream:
                    stream.setnchannels(1)
                    stream.setsampwidth(2)
                    stream.setframerate(48000)
                    stream.writeframes(b"\x00\x00" * (48 * duration))
                return dubber.TTSResult(path, duration, 0)

        cfg = LLMConfig(
            base_url="https://api.openai.com/v1/chat/completions",
            model="o4-mini",
            thinking_level="medium",
            retries=2,
        )
        # Combined 2-group batch truncates -> split: group 1 succeeds, group 2 truncates at leaf;
        # then dubber falls back to single-cue Homura for cue 2, which still leaves it too long.
        self.responses.extend([
            FakeChatResponse('[{"id":1,"zh":"截断', finish_reason="length"),
            FakeChatResponse('[{"id":1,"zh":"缩短成功。","original_target":"第一条太长了。"}]', finish_reason="stop"),
            FakeChatResponse("", finish_reason="length", reasoning_content="ran out of budget"),
            FakeChatResponse("第二条还是太长了。", finish_reason="stop"),
        ])
        cues = [
            {"id": 1, "text_en": "First.", "en_clean": "First.", "start_ms": 0, "end_ms": 1500, "sentence_id": 1, "zh_draft": "第一条太长了。", "zh_initial": "第一条太长了。"},
            {"id": 2, "text_en": "Second.", "en_clean": "Second.", "start_ms": 1500, "end_ms": 3000, "sentence_id": 2, "zh_draft": "第二条也太长了。", "zh_initial": "第二条也太长了。"},
        ]
        from semantic_fixtures import passing_semantic_review
        with patch.object(dubber, "get_tts_adapter", return_value=SyntheticTTS()):
            synced, master = dubber.sync_cues_and_assemble(
                cues,
                chunk_dir=self.root,
                chunk_duration_ms=3000,
                glossary={},
                tier2_config=cfg,
                max_rewrites=1,
                rewrite_hooks=dubber.SyncRewriteHooks(review_cues=passing_semantic_review),
            )
        self.assertTrue(master.exists())
        by_id = {c["id"]: c for c in synced}
        self.assertEqual(by_id[1]["final_zh"], "缩短成功。")
        self.assertFalse(by_id[1]["needs_review"])
        # Failed leaf must stay needs_review with explicit failure history rather than silently green.
        self.assertEqual(by_id[2]["final_zh"], "第二条也太长了。")
        self.assertTrue(by_id[2]["needs_review"])
        self.assertTrue(any(h["reason"] == "tier2_no_rewrite_returned" and not h["accepted"] for h in by_id[2]["rewrite_history"]))

    def test_reflect_polish_leaf_truncation_raises_without_writing_cache(self) -> None:
        cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-5", thinking_level="low")
        self.responses.append(FakeChatResponse('[{"id":1,"zh":"未完成', finish_reason="length"))
        out_path = self.root / "polished_cues.json"
        cues = [{"id": 1, "text_en": "Hello.", "en_clean": "Hello.", "start_ms": 0, "end_ms": 1500, "sentence_id": 1, "zh_draft": "你好。", "zh_initial": "你好。"}]
        with self.assertRaises(LLMOutputTruncatedError):
            reflect_polish_cues(
                cues,
                meta={"title": "Demo"},
                chunk={"chunk_id": "chunk_000", "title": "Demo"},
                glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
                out_path=out_path,
                llm_config=cfg,
            )
        self.assertFalse(out_path.exists())


class TestExplicitLLMTransportInjection(ThinkingTestCase):
    """Verify explicit LLMTransport protocol injection works without monkeypatching urllib or translator."""

    def test_urllib_client_satisfies_protocol_and_custom_transport_injects_cleanly(self) -> None:
        self.assertIsInstance(UrllibLLMClient(), LLMTransport)
        seen_stages: list[tuple[str, bool]] = []

        class MemoryTransport:
            def complete(self, prompt: str, **kwargs: object) -> str:
                stage = str(kwargs.get("stage", ""))
                sys_p = kwargs.get("system_prompt")
                seen_stages.append((stage, isinstance(sys_p, str) and "STAGE JSON SCHEMA:" in sys_p))
                if stage == "translate_budgeted":
                    return '{"new_terms": {}, "cues": [{"id": 1, "en": "Hello.", "zh": "你好。"}]}'
                return '[{"id": 1, "zh": "你好。"}]'

        transport = MemoryTransport()
        self.assertIsInstance(transport, LLMTransport)
        cfg = LLMConfig(base_url="https://api.openai.com/v1/chat/completions", model="gpt-5", thinking_level="low")
        cues = [{"id": 1, "text_en": "Hello.", "start_ms": 0, "end_ms": 1500, "sentence_id": 1}]
        translated = translate_cues_in_blocks(
            cues,
            meta={"title": "Demo"},
            chunk={"chunk_id": "chunk_000", "title": "Demo"},
            glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
            out_path=self.root / "injected_trans.json",
            llm_config=cfg,
            llm_client=transport,
        )
        polished = reflect_polish_cues(
            translated,
            meta={"title": "Demo"},
            chunk={"chunk_id": "chunk_000", "title": "Demo"},
            glossary_data={"glossary": {}, "term_entries": {}, "style": "demo"},
            out_path=self.root / "injected_polish.json",
            llm_config=cfg,
            llm_client=transport,
        )
        rewritten = batch_rewrite_groups_tier2(
            flagged_groups=[{"sentence_id": 1, "cues": [{"id": 1, "text_en": "Hello.", "zh_initial": "你好呀。", "target_syl": 3}]}],
            glossary={},
            tier2_config=cfg,
            llm_client=transport,
        )
        self.assertEqual(polished[0]["zh_initial"], "你好。")
        self.assertEqual(rewritten, {1: "你好。"})
        self.assertEqual(
            seen_stages,
            [("translate_budgeted", True), ("reflect_polish", True), ("batch_group_rewrite", True)],
        )


if __name__ == "__main__":
    unittest.main()
