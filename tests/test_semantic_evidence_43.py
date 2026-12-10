"""Synthetic transport checks of Cue attribution through real semantic review."""

import json
import socket
from copy import deepcopy

import pytest

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.translation.semantic import review_cues


@pytest.fixture(autouse=True)
def forbid_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Synthetic semantic review attempted network access")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)


def two_cues():
    return [
        dict(id=1, sentence_id=1, text_en="Open file one.", en_clean="Open file one.",
             zh_initial="打开文件一。", start_ms=0, end_ms=2000),
        dict(id=2, sentence_id=1, text_en="Close file two.", en_clean="Close file two.",
             zh_initial="关闭文件二。", start_ms=2000, end_ms=4000),
    ]


def run_correction(source, quote, *, mutate=None, cache_path=None, verification="pass"):
    calls = []

    def client(prompt, **kwargs):
        group = json.loads(prompt)["groups"][0]
        calls.append(group)
        row = dict(group_id=group["group_id"], draft_hash=group["draft_hash"],
                   status=verification, reason="Synthetic verification.", corrections=[])
        if len(calls) == 1:
            row.update(status="corrected", corrections=[dict(
                cue_id=1, source_quote=quote, original_target=group["cues"][0]["target"],
                target="请打开文件一。", error_category="meaning",
                reason="Synthetic attribution probe.")])
            if mutate:
                mutate(row, group)
        return json.dumps({"groups": [row]})

    result = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
                         llm_client=client, cache_path=cache_path)
    return result, calls


@pytest.mark.parametrize("quote,accepted", [
    ("Open file one.", True),
    ("Close file two.", False),
    ("Imaginary file three.", False),
])
def test_correction_quote_must_belong_to_named_cue(quote, accepted):
    source = two_cues()
    result, calls = run_correction(source, quote)
    assert result.accepted is accepted
    assert result.cues[0]["zh_initial"] == ("请打开文件一。" if accepted else source[0]["zh_initial"])
    assert result.cues[1]["zh_initial"] == source[1]["zh_initial"]
    assert [c["text_en"] for c in result.cues] == [c["text_en"] for c in source]
    assert len(calls) == (2 if accepted else 1)
    if not accepted:
        assert result.outcomes[0].reason == "category=unbound_source_quote;stage=review;group_id=1:2"


@pytest.mark.parametrize("field", ["text_en", "en_clean"])
@pytest.mark.parametrize("owner", [0, 1])
def test_raw_and_clean_quotes_are_cue_local(field, owner):
    source = two_cues()
    source[owner][field] += " Use the editor."
    result, calls = run_correction(source, "Use the editor.")
    assert result.accepted is (owner == 0)
    assert len(calls) == (2 if owner == 0 else 1)


@pytest.mark.parametrize("owner", [0, 1])
def test_confirmed_evidence_is_cue_local(owner):
    source = two_cues()
    source[owner]["confirmed_source_evidence"] = [
        dict(text="Use the editor.", source="manual", confirmed=True)]
    result, calls = run_correction(source, "Use the editor.")
    assert result.accepted is (owner == 0)
    assert calls[0]["cues"][owner]["confirmed_source_evidence"]
    assert len(calls) == (2 if owner == 0 else 1)


@pytest.mark.parametrize("evidence", [
    dict(text="Use the editor.", source="manual", confirmed=False),
    dict(text="Use the editor.", source="manual", confirmed="true"),
    dict(text="Use the editor.", source="platform_auto", confirmed=True),
    dict(text="Use the editor.", source="verified_manual", provenance="manual", confirmed=True),
])
@pytest.mark.parametrize("scope", ["cue", "group_redistribution"])
def test_unaccepted_evidence_cannot_authorize_corrections(evidence, scope):
    source = two_cues()
    source[0]["confirmed_source_evidence"] = [evidence]

    def mutate(row, group):
        row["correction_scope"] = scope
        if scope == "group_redistribution":
            row["corrections"].append(dict(row["corrections"][0], cue_id=2,
                original_target=group["cues"][1]["target"], target="请关闭文件二。"))

    result, calls = run_correction(source, "Use the editor.", mutate=mutate)
    assert not result.accepted
    assert "unbound_source_quote" in result.outcomes[0].reason
    assert calls[0]["cues"][0]["confirmed_source_evidence"] == []
    assert len(calls) == 1


def redistribute(row, group):
    row["correction_scope"] = "group_redistribution"
    row["corrections"] = [dict(
        cue_id=c["cue_id"], source_quote=group["raw_en"], original_target=c["target"],
        target=target, error_category="meaning", reason="Redistribute the complete sentence.")
        for c, target in zip(group["cues"], ("我们打开", "文件一并关闭文件二。"))]


def split_sentence():
    source = two_cues()
    source[0].update(text_en="We open", en_clean="We open", zh_initial="我们打开文件一。")
    source[1].update(text_en="file one and close file two.",
                     en_clean="file one and close file two.", zh_initial="并关闭文件二。")
    return source


def test_explicit_group_redistribution_preserves_sentence_and_rechecks_all_targets(tmp_path):
    source = split_sentence()
    before = deepcopy(source)
    cache = tmp_path / "review.json"
    result, calls = run_correction(source, "We open", mutate=redistribute, cache_path=cache)
    assert result.accepted
    assert result.outcomes[0].status == "corrected"
    assert result.outcomes[0].correction_scope == "group_redistribution"
    assert result.report()["groups"][0]["correction_scope"] == "group_redistribution"
    assert all(c["semantic_review"]["correction_scope"] == "group_redistribution" for c in result.cues)
    assert result.outcomes[0].corrections[0]["source_quote"] == "We open file one and close file two."
    assert "".join(c["zh_initial"] for c in result.cues) == "我们打开文件一并关闭文件二。"
    assert [c["cue_id"] for c in calls[1]["cues"]] == [1, 2]
    assert [c["target"] for c in calls[1]["cues"]] == ["我们打开", "文件一并关闭文件二。"]
    assert calls[1]["draft_hash"] != calls[0]["draft_hash"]
    assert source == before
    for original, changed in zip(source, result.cues):
        assert {k: changed[k] for k in original if k != "zh_initial"} == {
            k: v for k, v in original.items() if k != "zh_initial"}

    def forbidden(*args, **kwargs):
        pytest.fail("Bound redistribution cache replay attempted transport")

    replay = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
                         llm_client=forbidden, cache_path=cache)
    assert replay.accepted
    assert replay.outcomes[0].correction_scope == "group_redistribution"
    assert [c["zh_initial"] for c in replay.cues] == [c["zh_initial"] for c in result.cues]


def test_implicit_group_quote_is_rejected():
    def mutate(row, group):
        redistribute(row, group)
        row.pop("correction_scope")

    source = split_sentence()
    result, calls = run_correction(source, "We open", mutate=mutate)
    assert not result.accepted
    assert "unbound_source_quote" in result.outcomes[0].reason
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
    assert len(calls) == 1


def test_group_redistribution_can_explicitly_preserve_an_unchanged_target():
    def mutate(row, group):
        redistribute(row, group)
        row["corrections"][0]["target"] = group["cues"][0]["target"]
        row["corrections"][1]["target"] = "请关闭文件二。"

    result, calls = run_correction(two_cues(), "Open file one.", mutate=mutate)
    assert result.accepted
    assert [c["zh_initial"] for c in result.cues] == ["打开文件一。", "请关闭文件二。"]
    assert len(calls) == 2


@pytest.mark.parametrize("fault,category", [
    ("partial", "incomplete_group_redistribution"),
    ("unchanged", "unchanged_group_redistribution"),
    ("duplicate", "invalid_correction_id"),
    ("unknown", "invalid_correction_id"),
    ("boolean", "invalid_correction_id"),
    ("float", "invalid_correction_id"),
    ("stale_hash", "stale_draft"),
    ("stale_target", "stale_target"),
    ("missing_quote", "empty_evidence"),
    ("invented_quote", "unbound_source_quote"),
    ("scope", "invalid_correction_scope"),
])
def test_group_redistribution_is_complete_and_bound(fault, category):
    def mutate(row, group):
        redistribute(row, group)
        if fault == "partial": row["corrections"].pop()
        if fault == "unchanged":
            for correction, cue in zip(row["corrections"], group["cues"]):
                correction["target"] = cue["target"]
        if fault == "duplicate": row["corrections"][1]["cue_id"] = 1
        if fault == "unknown": row["corrections"][1]["cue_id"] = 999
        if fault == "boolean": row["corrections"][1]["cue_id"] = True
        if fault == "float": row["corrections"][1]["cue_id"] = 2.0
        if fault == "stale_hash": row["draft_hash"] = "stale"
        if fault == "stale_target": row["corrections"][1]["original_target"] = "stale"
        if fault == "missing_quote": row["corrections"][1]["source_quote"] = ""
        if fault == "invented_quote": row["corrections"][1]["source_quote"] = "Imaginary file three."
        if fault == "scope": row["correction_scope"] = "anything"

    source = split_sentence()
    result, calls = run_correction(source, "We open", mutate=mutate)
    assert not result.accepted
    assert result.outcomes[0].reason == f"category={category};stage=review;group_id=1:2"
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
    assert len(calls) == 1


@pytest.mark.parametrize("lock", ["human_locked", "locked", "manual_override"])
@pytest.mark.parametrize("unchanged", [False, True])
def test_group_redistribution_cannot_bypass_any_human_lock(lock, unchanged):
    source = split_sentence()
    source[1][lock] = True

    def mutate(row, group):
        redistribute(row, group)
        if unchanged:
            row["corrections"][1]["target"] = group["cues"][1]["target"]

    result, calls = run_correction(source, "We open", mutate=mutate)
    assert not result.accepted
    assert "human_locked" in result.outcomes[0].reason
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
    assert result.cues[1][lock] is True
    assert len(calls) == 1


def test_group_redistribution_cannot_hide_uncertain_source_with_another_cues_evidence():
    source = split_sentence()
    source[1]["source_uncertain"] = True
    source[0]["confirmed_source_evidence"] = [dict(text="We open", source="manual", confirmed=True)]
    result, calls = run_correction(source, "We open", mutate=redistribute)
    assert not result.accepted
    assert "unresolved_source_uncertainty" in result.outcomes[0].reason
    assert len(calls) == 1


def test_unverified_redistribution_keeps_all_original_targets():
    source = split_sentence()
    result, calls = run_correction(source, "We open", mutate=redistribute, verification="source_uncertain")
    assert not result.accepted
    assert result.outcomes[0].status == "source_uncertain"
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
    assert len(calls) == 2


def test_redistribution_still_rejects_dropped_group_number():
    source = split_sentence()
    source[1]["text_en"] = source[1]["en_clean"] = "file 17 and close file 29."

    def mutate(row, group):
        redistribute(row, group)
        row["corrections"][1]["target"] = "文件并关闭文件。"

    result, calls = run_correction(source, "We open", mutate=mutate)
    assert not result.accepted
    assert "deterministic_gate" in result.outcomes[0].reason
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
    assert len(calls) == 2


def test_explicit_redistribution_can_use_other_cues_accepted_confirmed_evidence():
    source = two_cues()
    source[1]["confirmed_source_evidence"] = [dict(
        text="Use the editor.", source="manual", confirmed=True)]

    def mutate(row, group):
        redistribute(row, group)
        for correction, target in zip(row["corrections"], ("请打开文件一。", "请关闭文件二。")):
            correction["source_quote"] = "Use the editor."
            correction["target"] = target

    result, calls = run_correction(source, "Open file one.", mutate=mutate)
    assert result.accepted
    assert len(calls) == 2
    assert [c["zh_initial"] for c in result.cues] == ["请打开文件一。", "请关闭文件二。"]


@pytest.mark.parametrize("stage", [0, 1])
def test_cached_responses_rebind_quotes_at_review_and_verification(tmp_path, stage):
    source = two_cues()
    cache = tmp_path / "review.json"
    assert run_correction(source, "Open file one.", cache_path=cache)[0].accepted
    record = json.loads(cache.read_text(encoding="utf-8"))
    response = json.loads(record["responses"]["1:2"][stage])
    row = response["groups"][0]
    row.update(status="corrected", corrections=[dict(
        cue_id=1, source_quote="Close file two.",
        original_target="打开文件一。" if stage == 0 else "请打开文件一。",
        target="请打开文件一吧。", error_category="meaning", reason="Wrong-Cue cached quote.")])
    record["responses"]["1:2"][stage] = json.dumps(response)
    cache.write_text(json.dumps(record), encoding="utf-8")

    def forbidden(*args, **kwargs):
        pytest.fail("Cached attribution failure attempted transport")

    result = review_cues(source, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
                         llm_client=forbidden, cache_path=cache)
    assert not result.accepted
    assert "unbound_source_quote" in result.outcomes[0].reason
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]


def test_old_group_authority_policy_cache_requires_fresh_review(tmp_path):
    source = two_cues()
    cache = tmp_path / "review.json"
    assert run_correction(source, "Open file one.", cache_path=cache)[0].accepted
    record = json.loads(cache.read_text(encoding="utf-8"))
    record["policy"] = "evidence-bound-groups-v3-local-captions"
    response = json.loads(record["responses"]["1:2"][0])
    response["groups"][0]["corrections"][0]["source_quote"] = "Close file two."
    record["responses"]["1:2"][0] = json.dumps(response)
    cache.write_text(json.dumps(record), encoding="utf-8")
    result, calls = run_correction(source, "Close file two.", cache_path=cache)
    assert not result.accepted
    assert "unbound_source_quote" in result.outcomes[0].reason
    assert len(calls) == 1
    assert [c["zh_initial"] for c in result.cues] == [c["zh_initial"] for c in source]
