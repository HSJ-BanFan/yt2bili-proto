"""Run the real suite in the selected private environment, with sockets blocked."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("tests", nargs="*", default=["tests/"])
    args = parser.parse_args()
    scratch = args.scratch or Path(tempfile.mkdtemp(prefix="yt2bili-issue37-offline-"))
    scratch.mkdir(parents=True, exist_ok=True)
    guard = scratch / "guard"
    guard.mkdir(exist_ok=True)
    (guard / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n    raise RuntimeError('Issue37 verification forbids sockets')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n", encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(guard), str(root / "src")]),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONIOENCODING="utf-8")
    probe = subprocess.run([sys.executable, "-c", "import socket; socket.create_connection(('127.0.0.1', 9))"],
                           env=env, capture_output=True, text=True)
    if probe.returncode == 0 or "Issue37 verification forbids sockets" not in probe.stderr:
        raise RuntimeError("Socket guard did not run")
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", *args.tests, "-q",
            "--basetemp=" + str(scratch / "fixtures")], env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT)
    print((scratch / "pytest.txt").read_text(encoding="utf-8"))
    print(f"exit_code={result.returncode}; evidence={scratch}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
