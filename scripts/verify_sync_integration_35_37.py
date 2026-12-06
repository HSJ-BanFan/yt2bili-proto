"""Run socket-blocked integration checks using external scratch and existing WAVs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import wave


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--suite", choices=["targeted", "full", "replay"], required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--historical-chunks", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    scratch = args.scratch.resolve()
    if scratch == root or root in scratch.parents:
        raise ValueError("Scratch must be outside the worktree")
    scratch.mkdir(parents=True, exist_ok=False)
    guard = scratch / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n    raise RuntimeError('Integration forbids sockets')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n",
        encoding="utf-8")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(guard), str(root / "src")]),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONIOENCODING="utf-8")
    probe = subprocess.run([sys.executable, "-c", "import socket; socket.create_connection(('127.0.0.1', 9))"],
                           env=env, capture_output=True, text=True)
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    if probe.returncode == 0 or "Integration forbids sockets" not in probe.stderr:
        raise RuntimeError("Socket guard probe failed")
    snapshot = json.loads((args.snapshot / "snapshot.json").read_text(encoding="utf-8"))
    hashes = []
    for entry in snapshot["files"]:
        observed = digest(args.snapshot / entry["relative_path"])
        if observed != entry["sha256"]:
            raise RuntimeError("Instruction snapshot hash mismatch: " + entry["relative_path"])
        hashes.append(dict(path=entry["relative_path"], sha256=observed))
    help_result = subprocess.run([sys.executable, "-m", "yt2bili_proto.cli", "--help"],
                                 cwd=root, env=env, capture_output=True, text=True)
    (scratch / "cli-help.txt").write_text(help_result.stdout + help_result.stderr, encoding="utf-8")
    if help_result.returncode:
        raise RuntimeError("CLI help failed")
    ffmpeg = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    (scratch / "ffmpeg-filters.txt").write_text(ffmpeg.stdout + ffmpeg.stderr, encoding="utf-8")
    if ffmpeg.returncode or "rubberband" not in ffmpeg.stdout:
        raise RuntimeError("Real FFmpeg rubberband is required")
    if args.suite == "replay":
        command = [sys.executable, str(root / "scripts/replay_sync_integration_35_37.py"),
                   "--source-chunk", str(args.historical_chunks / "chunk_007"),
                   "--output", str(scratch / "replay")]
        input_hashes = []
    else:
        replay_root = scratch / "historical"
        replay_root.mkdir()
        input_hashes = []
        for chunk in ("chunk_000", "chunk_007", "chunk_009"):
            source = args.historical_chunks / chunk
            target = replay_root / chunk
            target.mkdir()
            metadata = source / "synced_cues.json"
            cues = json.loads(metadata.read_text(encoding="utf-8"))
            candidates = [metadata, *(source / "tts_synced" / f"cue_{c['id']:04d}.wav" for c in cues)]
            for src in candidates:
                before = digest(src)
                dst = target / src.name
                shutil.copyfile(src, dst)
                if digest(dst) != before:
                    raise RuntimeError("Copied historical artifact mismatch")
                input_hashes.append(dict(path=str(src), sha256=before))
            with wave.open(str(source / "dub_master.wav"), "rb") as stream:
                duration_ms = round(stream.getnframes() * 1000 / stream.getframerate())
            (target / "clock.json").write_text(json.dumps(dict(duration_ms=duration_ms)), encoding="utf-8")
        env["YT2BILI_ISSUE35_REPLAY_ROOT"] = str(replay_root)
        targets = ["tests/"] if args.suite == "full" else ["tests/test_sync_collision_35.py",
            "tests/test_semantic_recovery_36.py", "tests/test_fixed_text_timing_37.py",
            "tests/test_sync_integration_35_37.py", "tests/test_sync_boundary_fixes.py", "tests/test_quality_repair.py"]
        command = [sys.executable, "-m", "pytest", *targets, "-q", "--tb=short",
                   "--basetemp=" + str(scratch / "fixtures")]
    with (scratch / "run.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    for entry in input_hashes:
        if digest(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError("Original historical input changed")
    report = dict(suite=args.suite, command=command, exit_code=result.returncode,
        snapshots=hashes, inputs=input_hashes, python=sys.executable,
        quality_cli_available=all(c in help_result.stdout for c in ("quality-prepare", "quality-import", "quality-validate")),
        production_quality_acceptance="not executed", log=str(scratch / "run.txt"))
    (scratch / "result.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "inputs"}, ensure_ascii=False))
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
