"""Run the real pytest suite with socket connections blocked at Python startup."""

import os
from pathlib import Path
import subprocess
import tempfile


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue26-"))
    (scratch / "sitecustomize.py").write_text(
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    raise RuntimeError('Issue26 verification forbids socket connections')\n"
        "socket.socket.connect = blocked\n"
        "socket.socket.connect_ex = blocked\n"
        "socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(scratch), str(root / "src")])
    env["PYTEST_ADDOPTS"] = "--basetemp=" + (scratch / "pytest").as_posix()
    probe = subprocess.run(
        ["uv", "run", "--with", "pytest", "python", "-c",
         "import socket; assert socket.socket.connect.__module__ == 'sitecustomize'; "
         "socket.socket().connect(('127.0.0.1', 9))"],
        cwd=root, env=env, capture_output=True, text=True,
    )
    if probe.returncode == 0 or "Issue26 verification forbids socket connections" not in probe.stderr:
        raise RuntimeError("Socket guard probe failed")
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    print("Socket guard confirmed. Test logs in", scratch, flush=True)
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        run = subprocess.run(["uv", "run", "--with", "pytest", "pytest", "tests/", "-q"],
                             cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    print((scratch / "pytest.txt").read_text(encoding="utf-8"), end="")
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
