"""Run the full real pytest suite with Python socket connections disabled."""

import os
from pathlib import Path
import subprocess
import tempfile


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue27-verification-"))
    (scratch / "sitecustomize.py").write_text(
        "import socket\ndef blocked(*a, **k):\n    raise RuntimeError('Issue27 verification forbids socket connections')\n"
        "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = blocked\n",
        encoding="utf-8",
    )
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join([str(scratch), str(root / "src")]),
        PYTEST_ADDOPTS="--basetemp=" + (scratch / "fixtures").as_posix(),
    )
    probe = subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "pytest",
            "python",
            "-c",
            "import socket; assert socket.socket.connect.__module__ == 'sitecustomize'; "
            "socket.socket().connect(('127.0.0.1', 9))",
        ],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    if (
        probe.returncode == 0
        or "Issue27 verification forbids socket connections" not in probe.stderr
    ):
        raise RuntimeError("Socket guard probe failed")
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        run = subprocess.run(
            ["uv", "run", "--with", "pytest", "pytest", "tests/", "-q"],
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    print((scratch / "pytest.txt").read_text(encoding="utf-8"), end="")
    print(f"pytest_exit_code={run.returncode}; evidence={scratch}")
    return run.returncode


if __name__ == "__main__":
    raise SystemExit(main())
