"""Synthetic transport checks of Cue attribution through real semantic review."""

import json
import socket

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
