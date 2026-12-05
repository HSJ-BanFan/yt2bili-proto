"""Run final-placement acceptance and the suite with inherited socket blocking."""

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-root", type=Path, help="External scratch containing copied historical WAV fixtures")
    parser.add_argument("--targeted", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue35-offline-"))
    (scratch / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n    raise RuntimeError('Issue35 verification forbids socket connections')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(scratch), str(root / "src")]))
    if args.replay_root:
        env["YT2BILI_ISSUE35_REPLAY_ROOT"] = str(args.replay_root.resolve())
    probe = subprocess.run([sys.executable, "-c",
        "import socket; assert socket.socket.connect.__module__ == 'sitecustomize'; socket.socket().connect(('127.0.0.1', 9))"],
        env=env, cwd=root, capture_output=True, text=True)
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    if probe.returncode == 0 or "Issue35 verification forbids socket connections" not in probe.stderr:
        raise RuntimeError("Socket guard probe failed")
    target = "tests/test_sync_collision_35.py" if args.targeted else "tests/"
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", target, "-q",
            "--basetemp=" + str(scratch / "fixtures")], cwd=root, env=env,
            stdout=log, stderr=subprocess.STDOUT)
    print((scratch / "pytest.txt").read_text(encoding="utf-8"), end="")
    print(f"pytest_exit_code={result.returncode}; evidence={scratch}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
