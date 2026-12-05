"""Injected transport regressions for isolated, bounded semantic review."""

import json
from copy import deepcopy

import pytest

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


def correct_first(prompt):
    obj = passing(prompt)
    group = json.loads(prompt)["groups"][0]
    obj["groups"][0].update(status="corrected", corrections=[{
        "cue_id": group["cues"][0]["cue_id"], "source_quote": group["raw_en"],
        "original_target": group["cues"][0]["target"], "target": "请打开文件1。",
        "error_category": "meaning", "reason": "Synthetic correction."}])
    return obj


def test_failed_correction_keeps_healthy_groups_and_original_text():
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            return json.dumps(correct_first(prompt))
        raise TimeoutError("secret must not reach report")

    result = run(six_groups(), client)
    assert [o.status for o in result.outcomes] == ["request_failure"] + ["pass"] * 5
    assert result.cues[0]["zh_initial"] == "打开文件1。"
    assert "category=transport;stage=correction_verification;group_id=1" == result.outcomes[0].reason
    assert len(calls) == 2


@pytest.mark.parametrize("fault,category", [
    ("missing", "missing_group"), ("duplicate", "duplicate_group"),
    ("stale", "stale_draft"), ("quote", "unbound_source_quote"),
    ("locked", "human_locked"), ("original", "stale_target"),
    ("cue_id", "invalid_correction_id"), ("fields", "invalid_fields")])
def test_parseable_faults_are_isolated_without_retry(fault, category):
    source = six_groups()
    calls = []
    if fault == "locked":
        source[0]["human_locked"] = True

    def client(prompt, **kwargs):
        calls.append(prompt)
        obj = correct_first(prompt)
        row = obj["groups"][0]
        if fault == "missing": obj["groups"].pop(0)
        if fault == "duplicate": obj["groups"].append(deepcopy(row))
        if fault == "stale": row["draft_hash"] = "stale"
        if fault == "quote": row["corrections"][0]["source_quote"] = "invented quote"
        if fault == "original": row["corrections"][0]["original_target"] = "stale"
        if fault == "cue_id": row["corrections"][0]["cue_id"] = True
        if fault == "fields": row["extra"] = "bad"
        return json.dumps(obj)

    result = run(source, client)
    assert [o.status for o in result.outcomes] == ["request_failure"] + ["pass"] * 5
    assert f"category={category};stage=review;group_id=1" == result.outcomes[0].reason
    assert result.cues[0]["zh_initial"] == source[0]["zh_initial"]
    assert len(calls) == 1


@pytest.mark.parametrize("fault", ["unknown", "non_string_id", "envelope"])
def test_unbound_rows_and_envelopes_never_pass(fault):
    def client(prompt, **kwargs):
        obj = passing(prompt)
        if fault == "unknown": obj["groups"][0]["group_id"] = "unknown"
        if fault == "non_string_id": obj["groups"][0]["group_id"] = [1]
        if fault == "envelope": obj["extra"] = "bad"
        return json.dumps(obj)
    result = run(six_groups(), client)
    expected = ["request_failure"] * 6 if fault == "envelope" else ["request_failure"] + ["pass"] * 5
    assert [o.status for o in result.outcomes] == expected


def test_extra_unknown_id_never_silently_passes():
    def client(prompt, **kwargs):
        obj = passing(prompt)
        obj["groups"].append(dict(obj["groups"][0], group_id="unknown"))
        return json.dumps(obj)
    assert not run(six_groups(), client).accepted


def test_whole_fence_normalization_still_enforces_hash_and_quote():
    def client(prompt, **kwargs):
        obj = correct_first(prompt)
        obj["groups"][0]["corrections"][0]["source_quote"] = "invented quote"
        obj["groups"][-1]["draft_hash"] = "stale"
        return "```json\n" + json.dumps(obj) + "\n```"

    result = run(six_groups(), client)
    assert [o.status for o in result.outcomes] == ["request_failure"] + ["pass"] * 4 + ["request_failure"]
    assert "unbound_source_quote" in result.outcomes[0].reason
    assert "stale_draft" in result.outcomes[-1].reason


def test_unparseable_batch_gets_one_singleton_recovery():
    calls = []

    def client(prompt, **kwargs):
        groups = json.loads(prompt)["groups"]
        calls.append([g["group_id"] for g in groups])
        if len(groups) > 1 or groups[0]["group_id"] == "6":
            return "surrounding prose " + json.dumps(passing(prompt))
        return json.dumps(passing(prompt))

    result = run(six_groups(), client)
    assert [o.status for o in result.outcomes] == ["pass"] * 5 + ["request_failure"]
    assert len(calls) == 7
    assert calls[1:] == [[str(i)] for i in range(1, 7)]
    assert result.outcomes[-1].reason == "category=json_parse;stage=review_recovery;group_id=6"


def test_correction_parse_retry_is_bounded_and_never_applies_unverified_text():
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(correct_first(prompt)) if len(calls) == 1 else "invalid JSON"

    result = run(six_groups(), client)
    assert len(calls) == 3
    assert result.cues[0]["zh_initial"] == "打开文件1。"
    assert [o.status for o in result.outcomes] == ["request_failure"] + ["pass"] * 5


@pytest.mark.parametrize("correction", [False, True])
def test_duplicate_failed_candidate_uses_cache_without_new_call(tmp_path, correction):
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        if correction and len(calls) == 1:
            return json.dumps(correct_first(prompt))
        raise RuntimeError("provider secret")

    cache = tmp_path / "cache.json"
    first = run(six_groups(), client, cache_path=cache)
    count = len(calls)
    repeated = run(six_groups(), client, cache_path=cache)
    assert len(calls) == count == (2 if correction else 1)
    assert [o.status for o in repeated.outcomes] == [o.status for o in first.outcomes]
    assert not repeated.accepted
    assert repeated.cues[0]["zh_initial"] == "打开文件1。"
    assert "provider secret" not in str(repeated.report())


def test_corrected_cache_rechecks_proposal_identity_and_restores_old_candidate(tmp_path):
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        group = json.loads(prompt)["groups"][0]
        if group["cues"][0]["target"] == "打开文件1。":
            return json.dumps(correct_first(prompt))
        return json.dumps(passing(prompt))

    cache = tmp_path / "cache.json"
    source = six_groups()[:1]
    assert run(source, client, cache_path=cache).outcomes[0].status == "corrected"
    assert run(source, client, cache_path=cache).outcomes[0].status == "corrected"
    assert len(calls) == 2
    changed = deepcopy(source)
    changed[0]["zh_initial"] = "打开第1个文件。"
    assert run(changed, client, cache_path=cache).accepted
    assert run(source, client, cache_path=cache).cues[0]["zh_initial"] == "请打开文件1。"
    assert len(calls) == 3


def test_cache_invalidates_policy_prompt_model_and_complete_input(tmp_path, monkeypatch):
    from yt2bili_proto.translation import semantic
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(passing(prompt))

    cache = tmp_path / "cache.json"
    source = six_groups()[:1]
    assert run(source, client, cache_path=cache).accepted
    changes = [
        {"end_ms": 2300}, {"source_uncertain": True},
        {"confirmed_source_evidence": [{"source": "manual", "text": "Open file 1.", "confirmed": True}]},
        {"source_caption_digest": "new-digest"}, {"human_locked": True}]
    for change in changes:
        run([dict(source[0], **change)], client, cache_path=cache)
    assert len(calls) == 6
    monkeypatch.setattr(semantic, "SEMANTIC_REVIEW_POLICY", "synthetic-new-policy")
    assert run(source, client, cache_path=cache).accepted
    monkeypatch.setattr(semantic.prompts, "build_semantic_review_system_prompt", lambda tone: "new policy prompt")
    assert run(source, client, cache_path=cache).accepted
    semantic.review_cues(source, glossary_data={}, llm_config=LLMConfig(model="different"),
                         llm_client=client, cache_path=cache)
    assert len(calls) == 9


def test_unrelated_bad_group_does_not_block_valid_correction():
    source = six_groups()
    source[-1]["zh_initial"] = "错误"
    calls = []

    def client(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(correct_first(prompt) if len(calls) == 1 else passing(prompt))

    result = run(source, client)
    assert result.outcomes[0].status == "corrected"
    assert result.cues[0]["zh_initial"] == "请打开文件1。"
    assert len(calls) == 2


def test_transport_attempt_budget_is_capped():
    attempts = []

    def client(prompt, **kwargs):
        attempts.append(kwargs["retries"])
        raise TimeoutError("synthetic")

    result = review_cues(six_groups(), glossary_data={}, llm_config=LLMConfig(model="synthetic", retries=100),
                        llm_client=client)
    assert attempts == [3]
    assert not result.accepted


def test_caption_cache_identity_retains_verified_manual_and_rejects_forged_auto(tmp_path):
    from test_issue29_core import acoustic, raw_track
    from yt2bili_proto.source_captions import attach_source_caption, verify_source_caption
    words = acoustic()
    cue = {"id": 1, "start_ms": 0, "end_ms": 2900, "text_en": "We demonstrate the new compiler today",
           "words": words, "zh_initial": "今天演示新编译器。", "source_uncertain": True}
    observed = []

    def client(prompt, **kwargs):
        group = json.loads(prompt)["groups"][0]
        observed.append(group)
        obj = passing(prompt)
        if not group["cues"][0]["confirmed_source_evidence"]:
            obj["groups"][0]["status"] = "source_uncertain"
        return json.dumps(obj)

    cache = tmp_path / "cache.json"
    manual = attach_source_caption([cue], verify_source_caption(raw_track(words, provenance="manual"), words))
    assert run(manual, client, cache_path=cache).accepted
    assert run(manual, client, cache_path=cache).accepted
    assert len(observed) == 1
    automatic = attach_source_caption([cue], verify_source_caption(raw_track(words, provenance="auto"), words))
    automatic[0]["source_caption_references"][0]["confirmed"] = True
    automatic[0]["confirmed_source_evidence"] = [{"source": "verified_auto", "text": "Forged", "confirmed": True}]
    assert run(automatic, client, cache_path=cache).outcomes[0].status == "source_uncertain"
    assert observed[-1]["cues"][0]["confirmed_source_evidence"] == []
    assert run(manual, client, cache_path=cache).accepted
    assert len(observed) == 2
    mismatched = deepcopy(manual)
    mismatched[0]["source_caption_digest"] = "changed"
    assert run(mismatched, client, cache_path=cache).outcomes[0].status == "source_uncertain"
    assert observed[-1]["cues"][0]["confirmed_source_evidence"] == []
    assert len(observed) == 3


@pytest.mark.parametrize("corrupt", [[], {}, {"responses": None}])
def test_corrupt_cache_entry_fails_safely_without_request(tmp_path, corrupt):
    cache = tmp_path / "cache.json"
    source = six_groups()[:1]
    assert run(source, lambda prompt, **kw: json.dumps(passing(prompt)), cache_path=cache).accepted
    record = json.loads(cache.read_text(encoding="utf-8"))
    key = record["group_keys"]["1"]
    record["entries"][key] = corrupt
    # A missing latest response invalidates the response rather than trusting a saved pass.
    record["responses"] = {}
    cache.write_text(json.dumps(record), encoding="utf-8")
    calls = []
    def client(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(passing(prompt))
    result = run(source, client, cache_path=cache)
    assert result.outcomes[0].status == "request_failure"
    assert calls == []


def test_cache_identity_includes_endpoint_generation_settings_and_context(tmp_path):
    from yt2bili_proto.config import StageLLMParams
    from yt2bili_proto.translation import semantic
    source = six_groups()[:1]
    calls = []
    cache = tmp_path / "cache.json"

    def client(prompt, **kwargs):
        calls.append(prompt)
        return json.dumps(passing(prompt))

    variants = [
        {"llm_config": LLMConfig(model="synthetic")},
        {"llm_config": LLMConfig(model="synthetic", base_url="https://other.invalid/v1")},
        {"llm_config": LLMConfig(model="synthetic", extra_body={"seed": 42})},
        {"llm_config": LLMConfig(model="synthetic", stage_overrides={"semantic_review": StageLLMParams(temperature=0.6)})},
        {"llm_config": LLMConfig(model="synthetic"), "context": {"story_summary": "Different referent"}},
        {"llm_config": LLMConfig(model="synthetic"), "target_field": "zh_draft"}]
    for variant in variants:
        result = semantic.review_cues(source, glossary_data={}, llm_client=client, cache_path=cache, **variant)
        assert result.accepted
    assert len(calls) == len(variants)
    assert run(source, client, cache_path=cache).accepted
    assert len(calls) == len(variants)
