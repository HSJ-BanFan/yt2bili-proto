"""Replay baseline with deterministic WAV pulses; compare emitted audio to full cue PCM."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue35-baseline-"))
sys.path.insert(0, str(root / "tests"))
from test_sync_collision_35 import PulseTTS, cue, hooks

source = subprocess.check_output(["git", "show", "910f97ab14b9a7fca0ef9132f91baaf11898e86f:src/yt2bili_proto/dubbing/sync.py"])
baseline_path = scratch / "baseline_sync.py"
baseline_path.write_bytes(source)
name = "yt2bili_proto.dubbing._issue35_baseline"
spec = importlib.util.spec_from_file_location(name, baseline_path)
baseline = importlib.util.module_from_spec(spec)
sys.modules[name] = baseline
spec.loader.exec_module(baseline)
evidence = {}
for label, cues, durations, chunk_ms in [
    ("collision", [cue(4, 0, 1000), cue(5, 1000, 2000)], {"speech4": 1971, "speech5": 1000}, 2400),
    ("tail", [cue(31, 0, 1000, human_locked=True)], {"speech31": 1694}, 1000),
]:
    out = scratch / ("baseline-" + label)
    out.mkdir(exist_ok=True)
    result, master = baseline.sync_cues_and_assemble(cues, chunk_dir=out, chunk_duration_ms=chunk_ms,
        glossary={}, rewrite_hooks=hooks(), tts_adapter=PulseTTS(durations), max_rewrites=0,
        max_tempo=1.0, max_slide_ms=0)
    with wave.open(str(master), "rb") as wf:
        master_frames = wf.getnframes()
        pcm = np.frombuffer(wf.readframes(master_frames), dtype=np.int16).reshape(-1, 2)[:, 0]
    evidence[label] = {"cues": [{k: c[k] for k in ("id", "actual_start_ms", "actual_end_ms", "overlap_ms",
        "truncated_tail_ms", "needs_review", "infeasible_reason")} for c in result], "master_frames": master_frames}
    if label == "collision":
        a, b = result
        begin, end = b["actual_start_ms"] * 48, a["actual_end_ms"] * 48
        evidence[label]["actual_intersection_samples"] = end - begin
        evidence[label]["nonzero_master_samples_in_collision"] = int(np.count_nonzero(pcm[begin:end]))
        assert end > begin and not b["needs_review"]
    else:
        with wave.open(result[0]["final_wav"], "rb") as wf:
            full_frames = wf.getnframes()
            tail = np.frombuffer(wf.readframes(full_frames), dtype=np.int16)[master_frames:]
        evidence[label]["lost_frames"] = full_frames - master_frames
        evidence[label]["lost_nonzero_samples"] = int(np.count_nonzero(tail))
        assert len(tail) == 694 * 48 and np.count_nonzero(tail) > 0
(scratch / "baseline-proof.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
print(json.dumps(evidence, indent=2))
print(f"evidence={scratch}")
