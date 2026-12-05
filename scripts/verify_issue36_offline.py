"""Run semantic regressions or the full suite with connections blocked at startup."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue36-offline-"))
    (scratch / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n"
        "    raise RuntimeError('Issue36 verification forbids socket connections')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join([str(scratch), str(root / "src")]),
               PYTEST_ADDOPTS="--basetemp=" + (scratch / "fixtures").as_posix())
    probe = subprocess.run([sys.executable, "-c", "import socket; "
        "assert socket.socket.connect.__module__ == 'sitecustomize'; "
        "socket.socket().connect(('127.0.0.1', 9))"], env=env, capture_output=True, text=True)
    if probe.returncode == 0 or "Issue36 verification forbids socket connections" not in probe.stderr:
        raise RuntimeError("Socket guard probe failed")
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run([sys.executable, "-m", "pytest", *(sys.argv[1:] or ["tests/", "-q"])],
                                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    print((scratch / "pytest.txt").read_text(encoding="utf-8"), end="")
    print(f"pytest_exit_code={result.returncode}; evidence={scratch}")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
