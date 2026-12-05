"""Injected transport regressions for isolated, bounded semantic review."""

import json
from copy import deepcopy

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.translation.semantic import review_cues


def six_groups():
    return [{"id": i, "sentence_id": i, "text_en": f"Open file {i}.",
             "en_clean": f"Open file {i}.", "zh_initial": f"打开文件{i}。",
             "start_ms": (i - 1) * 2000, "end_ms": i * 2000} for i in range(1, 7)]


def passing(prompt):
    return {"groups": [{"group_id": g["group_id"], "draft_hash": g["draft_hash"],
                        "status": "pass", "reason": "Synthetic bound review.", "corrections": []}
                       for g in json.loads(prompt)["groups"]]}


def run(source, client, **kwargs):
    return review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
                       llm_client=client, **kwargs)


def test_one_stale_group_does_not_poison_five_healthy_groups():
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        obj = passing(prompt)
        obj["groups"][-1]["draft_hash"] = "stale"
        return json.dumps(obj)

    result = run(six_groups(), client)
    assert [o.status for o in result.outcomes] == ["pass"] * 5 + ["request_failure"]
    assert [c["id"] for c in result.cues if c.get("needs_review")] == [6]
    assert len(calls) == 1


def test_one_candidate_change_reuses_healthy_group_cache(tmp_path):
    calls = []

    def client(prompt, **kwargs):
        calls.append([g["group_id"] for g in json.loads(prompt)["groups"]])
        return json.dumps(passing(prompt))

    cache_path = tmp_path / "cache.json"
    source = six_groups()
    assert run(source, client, cache_path=cache_path).accepted
    candidate = deepcopy(source)
    candidate[2]["zh_initial"] = "请打开文件3。"
    assert run(candidate, client, cache_path=cache_path).accepted
    assert calls == [["1", "2", "3", "4", "5", "6"], ["2", "3", "4"]]
    assert run(source, client, cache_path=cache_path).accepted
    assert len(calls) == 2
