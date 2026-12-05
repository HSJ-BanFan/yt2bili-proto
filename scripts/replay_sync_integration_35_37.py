"""Replay single historical cues within their original window, with injected services."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import wave

from yt2bili_proto.config import LLMConfig
from yt2bili_proto.dubbing import SyncRewriteHooks, TTSAdapter, TTSResult, sync_cues_and_assemble
from yt2bili_proto.translation.semantic import review_cues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-chunk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    original = json.loads((args.source_chunk / "synced_cues.json").read_text(encoding="utf-8"))
    report = []
    for cid in (22, 29, 31):
        item = next(c for c in original if c["id"] == cid)
        source = args.source_chunk / "tts_synced" / f"cue_{cid:04d}.wav"
        before = hashlib.sha256(source.read_bytes()).hexdigest()
        work = args.output / str(cid)
        work.mkdir()
        copied = work / "input.wav"
        shutil.copyfile(source, copied)
        counts = Counter()

        class ReplayTTS(TTSAdapter):
            provider_name = "copied-historical-wav"

            def synthesize(self, text, cache_dir):
                counts["tts"] += 1
                assert text == item["final_zh"]
                target = cache_dir / "recorded.wav"
                shutil.copyfile(copied, target)
                with wave.open(str(target), "rb") as stream:
                    duration = round(stream.getnframes() * 1000 / stream.getframerate())
                return TTSResult(target, duration, 0, [])

        def forbidden(*a, **kw):
            counts["rewrite"] += 1
            raise AssertionError("Fixed text must not request timing rewrite")

        def review(*a, **kw):
            def transport(prompt, **unused):
                counts["semantic_transport"] += 1
                return json.dumps({"groups": [dict(group_id=g["group_id"], draft_hash=g["draft_hash"],
                    status="pass", reason="Injected response binding only; not semantic truth", corrections=[])
                    for g in json.loads(prompt)["groups"]]})
            return review_cues(*a, **kw, llm_client=transport)

        hooks = SyncRewriteHooks(rewrite_groups=forbidden, rewrite_single=forbidden,
            review_cues=review, check_group_coherence=lambda *a, **k: (True, []),
            check_adjacent_cue_coherence=lambda *a, **k: (True, []),
            check_semantic_integrity=lambda *a, **k: (True, []), audit_group_terminology=lambda *a, **k: {})
        window = item["orig_end_ms"] - item["orig_start_ms"]
        inputs = [dict(id=cid, sentence_id=cid, start_ms=0, end_ms=window,
            text_en=item["text_en"], zh_initial=item["final_zh"])]
        failed = False
        try:
            result, master = sync_cues_and_assemble(inputs, chunk_dir=work, chunk_duration_ms=window,
                glossary={}, tts_adapter=ReplayTTS(), rewrite_hooks=hooks,
                tier2_config=LLMConfig(model="synthetic-replay"), max_slide_ms=0)
        except RuntimeError as exc:
            assert "placement" in str(exc)
            failed = True
            result = json.loads((work / "synced_cues.json").read_text(encoding="utf-8"))
            master = work / "dub_master.wav"
        assert failed == (cid == 31), f"Unexpected single-cue placement for {cid}"
        assert master.exists() == (not failed)
        assert counts == Counter(tts=1, semantic_transport=1)
        output = result[0]
        assert output["final_zh"] == item["final_zh"] and output["truncated_tail_ms"] == 0
        assert output["placement_status"] == ("failed" if failed else "placed")
        files = [Path(output["final_wav"])] + ([master] if master.exists() else [])
        for path in files:
            decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"], capture_output=True)
            if decoded.returncode or decoded.stderr:
                raise RuntimeError("FFmpeg decoding failed: " + str(path))
        assert hashlib.sha256(source.read_bytes()).hexdigest() == before
        report.append(dict(id=cid, source=str(source), sha256=before, window_ms=window,
            counts=dict(counts), failed=failed, master_exists=master.exists(),
            cue={k: output.get(k) for k in ("final_tts_ms", "applied_tempo", "actual_start_sample", "actual_end_sample",
                "needs_review", "infeasible_reason", "timing_underflow", "timing_adaptation", "tail_overflow_ms")},
            decoded_files=[str(p) for p in files]))
    payload = dict(cues=report, limitation="Single cues use their original window with local time origin; not original multi-cue geometry, live synthesis, semantic truth, or listening acceptance")
    (args.output / "replay.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
