"""Synthetic passing judge for tests of unrelated sync behavior, not model quality."""

import json

from yt2bili_proto.translation.semantic import review_cues


def passing_semantic_review(*args, **kwargs):
    def client(prompt, **unused):
        return json.dumps({"groups": [{"group_id": g["group_id"], "draft_hash": g["draft_hash"],
            "status": "pass", "reason": "Synthetic judge fixture for sync regression.", "corrections": []}
            for g in json.loads(prompt)["groups"]]})
    return review_cues(*args, **kwargs, llm_client=client)
