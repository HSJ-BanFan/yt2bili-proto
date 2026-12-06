"""Replay a few existing speech WAVs with fixed Chinese text and injected services.

Run each implementation in a separate process with a startup socket guard. This
measures local replay, not live TTS latency or model quality. Source files are read-only.
"""

import argparse
from collections import Counter
import importlib.util
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import wave

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.dubbing import TTSAdapter, TTSResult
from yt2bili_proto.translation.semantic import review_cues


class ReplayTTS(TTSAdapter):
    provider_name = "existing-wav-replay"

    def __init__(self, artifacts):
        self.artifacts, self.calls = artifacts, []

    def synthesize(self, text, cache_dir):
        self.calls.append(text)
        path = self.artifacts[text]
        with wave.open(str(path), "rb") as stream:
            duration = round(stream.getnframes() * 1000 / stream.getframerate())
        return TTSResult(path, duration, 0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-chunk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sync-source", type=Path)
    args = parser.parse_args()
    if args.sync_source:
        spec = importlib.util.spec_from_file_location("yt2bili_proto.dubbing.replay_sync37", args.sync_source)
        module = importlib.util.module_from_spec(spec)
        import sys
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        from yt2bili_proto.dubbing import sync as module
    args.output.mkdir(parents=True, exist_ok=False)
    sources = json.loads((args.source_chunk / "synced_cues.json").read_text(encoding="utf-8"))
    selected = [next(c for c in sources if c["id"] == cid) for cid in (22, 29, 31)]
    artifacts, cues, input_record = {}, [], []
    cursor = 0
    for item in selected:
        text = item["final_zh"]
        source = Path(item["final_wav"])
        copied = args.output / f"input_{item['id']}.wav"
        shutil.copyfile(source, copied)
        artifacts[text] = copied
        window = item["orig_end_ms"] - item["orig_start_ms"]
        cues.append(dict(id=item["id"], sentence_id=item["id"], start_ms=cursor,
                         end_ms=cursor + window, text_en=item["text_en"], zh_initial=text))
        input_record.append(dict(id=item["id"], text=text, source=str(source), window_ms=window,
                                 sha256=hashlib.sha256(copied.read_bytes()).hexdigest()))
        cursor += window + 1500
    counts = Counter()

    def rewrite(*a, **kw):
        counts["timing_rewrite"] += 1
        return {} if a else kw["zh_initial"]

    def review(*a, **kw):
        def judge(prompt, **unused):
            counts["semantic_transport"] += 1
            return json.dumps({"groups": [dict(group_id=g["group_id"], draft_hash=g["draft_hash"],
                status="pass", reason="Synthetic replay acceptance, not semantic or source truth", corrections=[])
                for g in json.loads(prompt)["groups"]]})
        return review_cues(*a, **kw, llm_client=judge)

    hooks = module.SyncRewriteHooks(rewrite_groups=rewrite, rewrite_single=rewrite, review_cues=review,
        check_group_coherence=lambda *a, **k: (True, []),
        check_adjacent_cue_coherence=lambda *a, **k: (True, []),
        check_semantic_integrity=lambda *a, **k: (True, []), audit_group_terminology=lambda *a, **k: {})
    adapter = ReplayTTS(artifacts)
    started = time.perf_counter()
    result, master = module.sync_cues_and_assemble(cues, chunk_dir=args.output,
        chunk_duration_ms=cursor, glossary={}, tts_adapter=adapter, rewrite_hooks=hooks,
        tier2_config=LLMConfig(model="synthetic-replay"), max_slide_ms=0)
    elapsed = time.perf_counter() - started
    decode_errors = 0
    for output in [master, *(Path(c["final_wav"]) for c in result)]:
        with wave.open(str(output), "rb") as stream:
            if len(stream.readframes(stream.getnframes())) != stream.getnframes() * stream.getnchannels() * 2:
                decode_errors += 1
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"],
                                 capture_output=True)
        decode_errors += int(decoded.returncode != 0 or bool(decoded.stderr))
    report = dict(elapsed_seconds=elapsed, counts=dict(counts), tts_calls=len(adapter.calls),
        inputs=input_record, decode_errors=decode_errors,
        text_mismatches=sum(c["final_zh"] != original["zh_initial"] for c, original in zip(result, cues)),
        cues=[{k: c.get(k) for k in ("id", "final_tts_ms", "applied_tempo", "needs_review",
            "infeasible_reason", "actual_start_ms", "actual_end_ms", "overlap_ms", "truncated_tail_ms",
            "timing_adaptation")} for c in result],
        limitation="Already synthesized historical WAVs; synthetic semantic/rewrite/TTS transports; no live speed or listening claim")
    (args.output / "replay.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
