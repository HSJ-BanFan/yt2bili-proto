"""Compare public behaviors against baseline files exported into external scratch."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

BASELINE = "0b3d46887f100bac3f0bd0726d6987ef25fa84e8"

PROBE = '''
import json, tempfile
from pathlib import Path
from yt2bili_proto.translation.memory import load_story_context
from yt2bili_proto.profiles import SubtitleProfileConfig
state = Path(tempfile.mkdtemp(prefix="issue29-predicate-")) / "state.json"
state.write_text(json.dumps({"premise":"Source premise","recent_summary":"stale"}), encoding="utf-8")
result = {"chunk_zero_premise": load_story_context(state, 0) == ("Source premise", "", [])}
try:
    SubtitleProfileConfig(reading_cps=5, max_hold_ms=800)
    result["reading_profile_contract"] = True
except TypeError:
    result["reading_profile_contract"] = False
print(json.dumps(result))
'''


def main():
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue29-comparison-"))
    baseline_src = scratch / "baseline"
    for module in ("__init__.py", "utils.py", "config.py", "profiles.py", "translation/memory.py"):
        rel = "src/yt2bili_proto/" + module
        data = subprocess.run(["git", "show", BASELINE + ":" + rel], cwd=root, check=True, capture_output=True).stdout
        path = baseline_src / "yt2bili_proto" / module
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (baseline_src / "yt2bili_proto/translation/__init__.py").write_text("", encoding="utf-8")
    results = {}
    for name, source in (("before", baseline_src), ("after", root / "src")):
        env = dict(os.environ, PYTHONPATH=str(source), PYTHONIOENCODING="utf-8")
        proc = subprocess.run([sys.executable, "-c", PROBE], cwd=scratch, env=env, text=True, capture_output=True, check=True)
        results[name] = json.loads(proc.stdout)
    (scratch / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(scratch)
    print(json.dumps(results, indent=2))
    assert results["before"] == {"chunk_zero_premise": False, "reading_profile_contract": False}
    assert results["after"] == {"chunk_zero_premise": True, "reading_profile_contract": True}


if __name__ == "__main__":
    main()
