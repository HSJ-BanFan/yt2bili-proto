"""Offline checks for bounded same-round requests and unchanged candidate gates."""

import json
import io
import os
import tempfile
import threading
import unittest
from copy import deepcopy
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from yt2bili_proto import cli, translator
from yt2bili_proto.translation.tier2 import batch_rewrite_groups_tier2 as direct_batch_rewrite_groups_tier2
from yt2bili_proto.config import (
    ConfigError, LLMConfig, LLMRequestRejectedError, StageLLMParams,
    load_app_config, resolve_app_llm_configs, resolve_stage_params,
)


def groups(*ids):
    return [
        {"sentence_id": cid, "cues": [{
            "id": cid, "en_clean": "An ordinary sentence.",
            "zh_current": "这是原来的完整句子", "target_syl": 10,
        }]}
        for cid in ids
    ]


def request_ids(prompt):
    payload = json.loads(prompt.split("待精修整句组：\n", 1)[1])
    return [c["id"] for group in payload for c in group["cues"]]


def response(ids):
    return json.dumps([{"id": cid, "zh": f"这是第{cid}个句子"} for cid in ids], ensure_ascii=False)


class Tier2ConcurrencyTests(unittest.TestCase):
    cfg = LLMConfig(base_url="http://synthetic.invalid/v1", model="synthetic")

    def rewrite(self, items, cfg=None, **kwargs):
        return translator.batch_rewrite_groups_tier2(
            items, glossary={}, tier2_config=cfg or self.cfg, **kwargs,
        )

    def test_default_overlaps_two_batches_and_merges_in_input_order(self):
        barrier = threading.Barrier(2)
        second_finished = threading.Event()
        lock = threading.Lock()
        active = peak = 0
        completed = []

        def fake_call(prompt, **kwargs):
            nonlocal active, peak
            ids = request_ids(prompt)
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                barrier.wait(timeout=2)
                if ids == [1]:
                    self.assertTrue(second_finished.wait(timeout=2))
                text = response(ids)
                kwargs["tracker"].record(
                    tier="tier2", stage="batch_group_rewrite", model="synthetic",
                    cue_count=len(ids), latency_s=ids[0], prompt_chars=len(prompt),
                    response_chars=len(text), ok=True,
                )
                with lock:
                    completed.append(ids[0])
                if ids == [3]:
                    second_finished.set()
                return text
            finally:
                with lock:
                    active -= 1

        items = groups(1, 3, 5, 7)
        before = deepcopy(items)
        tracker = translator.LLMCallTracker()
        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            result = self.rewrite(items, tracker=tracker, max_cues_per_batch=1)
        self.assertEqual(result, {cid: f"这是第{cid}个句子" for cid in (1, 3, 5, 7)})
        self.assertEqual(list(result), [1, 3, 5, 7])
        self.assertLess(completed.index(3), completed.index(1))
        self.assertEqual(peak, 2)
        self.assertEqual(items, before)
        self.assertEqual(tracker.summary()["total_calls"], 4)
        self.assertEqual([call["latency_s"] for call in tracker.calls], [1, 3, 5, 7])

    def test_one_worker_runs_on_caller_thread(self):
        cfg = LLMConfig(max_concurrency=1)
        threads = []

        def fake_call(prompt, **kwargs):
            threads.append(threading.get_ident())
            return response(request_ids(prompt))

        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            result = self.rewrite(groups(1, 3, 5), cfg, max_cues_per_batch=1)
        self.assertEqual(list(result), [1, 3, 5])
        self.assertEqual(threads, [threading.get_ident()] * 3)

    def test_parallel_and_serial_send_identical_inputs(self):
        captured = []

        def fake_call(prompt, **kwargs):
            captured.append((request_ids(prompt), prompt, {
                name: value for name, value in kwargs.items() if name not in ("tracker", "llm_config")
            }))
            return response(request_ids(prompt))

        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            serial = self.rewrite(groups(1, 3, 5), LLMConfig(max_concurrency=1), max_cues_per_batch=1)
            serial_inputs = sorted(captured)
            captured.clear()
            parallel = self.rewrite(groups(1, 3, 5), LLMConfig(max_concurrency=2), max_cues_per_batch=1)
        self.assertEqual(serial, parallel)
        self.assertEqual(serial_inputs, sorted(captured))

    def test_recursive_recovery_stays_within_worker_limit(self):
        barrier = threading.Barrier(2)
        lock = threading.Lock()
        active = peak = 0

        def fake_call(prompt, **kwargs):
            nonlocal active, peak
            ids = request_ids(prompt)
            with lock:
                active += 1
                peak = max(peak, active)
            try:
                if len(ids) == 2:
                    barrier.wait(timeout=2)
                    raise TimeoutError("split this batch")
                return response(ids)
            finally:
                with lock:
                    active -= 1

        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            result = self.rewrite(groups(1, 3, 5, 7), max_cues_per_batch=2)
        self.assertEqual(list(result), [1, 3, 5, 7])
        self.assertEqual(peak, 2)

    def test_failed_leaf_does_not_discard_successful_batch(self):
        def fake_call(prompt, **kwargs):
            ids = request_ids(prompt)
            if ids == [1]:
                raise TimeoutError("first leaf failed")
            return response(ids)

        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            self.assertEqual(self.rewrite(groups(1, 3), max_cues_per_batch=1), {3: "这是第3个句子"})

    def test_fatal_rejection_stops_queued_batches(self):
        requested = []

        def fake_call(prompt, **kwargs):
            ids = request_ids(prompt)
            requested.extend(ids)
            raise LLMRequestRejectedError("provider rejected parameters")

        with patch.object(translator, "_call_llm_api", side_effect=fake_call):
            with self.assertRaisesRegex(LLMRequestRejectedError, "rejected parameters"):
                self.rewrite(groups(1, 3, 5, 7), max_cues_per_batch=1)
        self.assertTrue(set(requested).issubset({1, 3}))

    def test_parallel_candidates_keep_cross_batch_and_locked_gates(self):
        items = groups(1, 2)
        for item, en in zip(items, ["This is pretty um", "This is pretty similar to what I was imagining here."]):
            item["cues"][0]["en_clean"] = en
        duplicate = "这跟我之前脑子里想的差不多"
        with patch.object(translator, "_call_llm_api", side_effect=lambda prompt, **kw: json.dumps(
            [{"id": cid, "zh": duplicate} for cid in request_ids(prompt)], ensure_ascii=False,
        )):
            self.assertEqual(self.rewrite(items, max_cues_per_batch=1), {})
        items = groups(1, 3)
        items[0]["cues"][0]["locked"] = True
        with patch.object(translator, "_call_llm_api", side_effect=lambda prompt, **kw: response(request_ids(prompt))):
            result = self.rewrite(items, max_cues_per_batch=1)
        self.assertEqual(result[1], "这是原来的完整句子")

    def test_direct_llm_transport_injection_runs_concurrently_without_monkeypatch(self):
        barrier = threading.Barrier(2)
        sys_prompts = []
        lock = threading.Lock()

        class ConcurrentTransport:
            def complete(self, prompt, **kwargs):
                ids = request_ids(prompt)
                barrier.wait(timeout=2)
                with lock:
                    sys_prompts.append(kwargs.get("system_prompt"))
                return response(ids)

        result = direct_batch_rewrite_groups_tier2(
            groups(1, 3),
            glossary={},
            tier2_config=LLMConfig(base_url="http://synthetic.invalid/v1", model="synthetic", max_concurrency=2),
            max_cues_per_batch=1,
            llm_client=ConcurrentTransport(),
        )
        self.assertEqual(result, {1: "这是第1个句子", 3: "这是第3个句子"})
        self.assertEqual(len(sys_prompts), 2)
        self.assertTrue(all(isinstance(sp, str) and "STAGE JSON SCHEMA:" in sp for sp in sys_prompts))


class Tier2ConcurrencyConfigTests(unittest.TestCase):
    def test_default_and_stage_override(self):
        self.assertEqual(resolve_stage_params(LLMConfig(), "batch_group_rewrite").max_concurrency, 2)
        cfg = LLMConfig(max_concurrency=3, stage_overrides={
            "batch_group_rewrite": StageLLMParams(max_concurrency=1),
        })
        self.assertEqual(resolve_stage_params(cfg, "batch_group_rewrite").max_concurrency, 1)

    def test_toml_environment_and_cli_precedence(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            path = Path(tmp) / "config.toml"
            path.write_text('[llm.tier2]\nmodel="synthetic"\nmax_concurrency=3\n'
                            '[llm.stages.batch_group_rewrite]\nmax_concurrency=1\n', encoding="utf-8")
            app = load_app_config(path)
            self.assertEqual(resolve_stage_params(resolve_app_llm_configs(app)[1], "batch_group_rewrite").max_concurrency, 1)
            with patch.dict(os.environ, {"YT2BILI_TIER2_MAX_CONCURRENCY": "2"}):
                cfg = resolve_app_llm_configs(app)[1]
                self.assertEqual(resolve_stage_params(cfg, "batch_group_rewrite").max_concurrency, 2)
                resolved = []

                def run_all(args):
                    resolved.append(cli._resolve_cli_llm_configs(args)[1])
                    return {"ok": True}

                with patch("sys.argv", ["yt2bili-proto", "run-all", "--job", "synthetic",
                                        "--config", str(path), "--tier2-max-concurrency", "1"]), \
                     patch.object(cli, "cmd_run_all", side_effect=run_all) as run, redirect_stdout(io.StringIO()):
                    cli.main()
                self.assertEqual(run.call_args.args[0].tier2_max_concurrency, 1)
                self.assertEqual(resolve_stage_params(resolved[0], "batch_group_rewrite").max_concurrency, 1)

    def test_concurrency_alone_preserves_inference_cache_keys(self):
        for cfg in (LLMConfig(), LLMConfig(temperature=0.1), LLMConfig(stage_overrides={
            "batch_group_rewrite": StageLLMParams(max_tokens=1200),
        })):
            baseline = translator._llm_cache_settings(cfg)
            self.assertEqual(translator._llm_cache_settings(replace(cfg, max_concurrency=1)), baseline)
            self.assertEqual(translator._llm_cache_settings(replace(cfg, max_concurrency=2)), baseline)
        self.assertEqual(translator._llm_cache_settings(LLMConfig(stage_overrides={
            "batch_group_rewrite": StageLLMParams(max_concurrency=1),
        })), translator._llm_cache_settings(LLMConfig()))

    def test_invalid_values_rejected_before_request(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), patch.object(translator, "_call_llm_api") as call:
                with self.assertRaises(ConfigError):
                    translator.batch_rewrite_groups_tier2(
                        groups(1), glossary={}, tier2_config=LLMConfig(max_concurrency=value),
                    )
                call.assert_not_called()
