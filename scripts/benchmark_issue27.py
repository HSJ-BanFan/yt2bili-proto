"""Compare run-all scheduling against a fixed Git baseline with controlled offline work."""

import argparse
import cProfile
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
import zipfile


def sample(root, scratch, source, delay, profile_path=None):
    sys.path[:0] = [str(source), str(root / "tests")]
    from test_cache_revalidation_and_parallel_dl import parallel_job
    from yt2bili_proto.config import AudioMixConfig
    from yt2bili_proto.pipeline import runner

    assert Path(runner.__file__).resolve().is_relative_to(source.resolve())
    with tempfile.TemporaryDirectory(prefix="sample-", dir=scratch) as directory:
        args, job, events, deps = parallel_job(Path(directory), delay=delay)
        profile = cProfile.Profile() if profile_path else None
        if profile:
            profile.enable()
        start = time.perf_counter()
        out = runner.cmd_run_all(
            args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps
        )
        elapsed = time.perf_counter() - start
        if profile:
            profile.disable()
            profile.dump_stats(str(profile_path))
        digest = hashlib.sha256((job / "full_source.mp4").read_bytes()).hexdigest()
        assert out["ok"] and out["executed"] == 2
        assert digest == hashlib.sha256(b"video" * 30000).hexdigest()
        assert len(events) == 4
        times = dict(events)
        return {
            "elapsed_s": elapsed,
            "events": events,
            "errors": 0,
            "media_sha256": digest,
            "executed_chunks": out["executed"],
            "overlap_s": max(
                0,
                min(times["download_end"], times["pass0_end"])
                - max(times["download_start"], times["pass0_start"]),
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline", default="0b3d46887f100bac3f0bd0726d6987ef25fa84e8"
    )
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--delay", type=float, default=0.2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--profile", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.sample:
        print(
            json.dumps(sample(root, args.output, args.source, args.delay, args.profile))
        )
        return 0
    if args.repetitions < 5 or args.delay <= 0:
        parser.error("Use at least five alternating pairs and a positive delay")
    scratch = args.output or Path(tempfile.mkdtemp(prefix="yt2bili-issue27-benchmark-"))
    scratch.mkdir(parents=True, exist_ok=True)
    archive = scratch / "baseline.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", "--output", str(archive), args.baseline],
        cwd=root,
        check=True,
    )
    baseline_dir = Path(tempfile.mkdtemp(prefix="baseline-", dir=scratch))
    with zipfile.ZipFile(archive) as zipped:
        zipped.extractall(baseline_dir)
    # This guard is inherited by the sample interpreters, including imported adapters.
    (scratch / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n    raise RuntimeError('Offline benchmark forbids sockets')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    results = {"baseline": [], "after": []}
    for iteration in range(args.repetitions):
        for side, source in (
            ("baseline", baseline_dir / "src"),
            ("after", root / "src"),
        ):
            env = dict(
                os.environ, PYTHONPATH=os.pathsep.join([str(scratch), str(source)])
            )
            command = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--sample",
                "--source",
                str(source),
                "--output",
                str(scratch),
                "--delay",
                str(args.delay),
            ]
            run = subprocess.run(
                command, env=env, cwd=root, capture_output=True, text=True
            )
            if run.returncode:
                raise RuntimeError(run.stdout + run.stderr)
            results[side].append(json.loads(run.stdout))
    summaries = {}
    for side, values in results.items():
        durations = [v["elapsed_s"] for v in values]
        summaries[side] = {
            "median_s": statistics.median(durations),
            "range_s": [min(durations), max(durations)],
        }
    report = {
        "baseline_revision": args.baseline,
        "repetitions": args.repetitions,
        "controlled_delay_s": args.delay,
        "logical_cpus": os.cpu_count(),
        "measurement": "run-all with injected download, Pass-0 and chunk work; excludes interpreter startup",
        "summaries": summaries,
        "runs": results,
    }
    (scratch / "benchmark.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(scratch), "summaries": summaries, "errors": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
