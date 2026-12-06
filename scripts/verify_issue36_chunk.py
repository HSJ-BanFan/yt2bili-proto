"""Recheck a copied affected chunk with an injected stale response and no network."""

import json
import hashlib
from pathlib import Path
import shutil
import socket
import sys


def main():
    def blocked(*args, **kwargs):
        raise RuntimeError("Issue36 chunk verification forbids socket connections")
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked
    from yt2bili_proto.config import LLMConfig
    from yt2bili_proto.translation.semantic import review_cues
    source, scratch = map(Path, sys.argv[1:])
    scratch.mkdir(parents=True, exist_ok=True)
    copied = scratch / "polished_cues.json"
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    shutil.copyfile(source, copied)
    cues = json.loads(copied.read_text(encoding="utf-8"))["cues"]
    calls = []
    bad_gid = None

    def client(prompt, **kwargs):
        nonlocal bad_gid
        batch = json.loads(prompt)["groups"]
        calls.append([g["group_id"] for g in batch])
        if bad_gid is None:
            bad_gid = batch[-1]["group_id"]
        return json.dumps({"groups": [{"group_id": g["group_id"],
            "draft_hash": "stale" if g["group_id"] == bad_gid else g["draft_hash"],
            "status": "pass", "reason": "Injected chunk regression, not semantic quality.",
            "corrections": []} for g in batch]})

    result = review_cues(cues, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
        llm_client=client, cache_path=scratch / "cache.json")
    failures = [o.group_id for o in result.outcomes if o.status == "request_failure"]
    assert failures == [bad_gid], failures
    assert all(o.accepted for o in result.outcomes if o.group_id != bad_gid)
    count = len(calls)
    repeated = review_cues(cues, glossary_data={}, llm_config=LLMConfig(model="synthetic"),
        llm_client=client, cache_path=scratch / "cache.json")
    assert len(calls) == count
    assert [o.status for o in result.outcomes] == [o.status for o in repeated.outcomes]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    report = {"source": str(source), "source_sha256": source_hash,
        "cues": len(cues), "groups": len(result.outcomes),
        "failed_group_ids": failures, "calls": calls, "repeat_added_calls": 0,
        "judgment": "Injected responses only; original live parse cause remains unverified."}
    (scratch / "proof.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
