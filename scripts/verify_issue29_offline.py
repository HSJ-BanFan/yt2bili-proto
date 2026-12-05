"""Reproduce the offline suite in unique external scratch with a proven socket guard."""

import os
from pathlib import Path
import subprocess
import tempfile


def main():
    root = Path(__file__).resolve().parents[1]
    scratch = Path(tempfile.mkdtemp(prefix="yt2bili-issue29-offline-"))
    (scratch / "sitecustomize.py").write_text(
        "import socket\n"
        "def blocked(*args, **kwargs):\n"
        "    raise RuntimeError('Issue29 offline socket guard')\n"
        "socket.socket.connect = blocked\n"
        "socket.socket.connect_ex = blocked\n"
        "socket.create_connection = blocked\n"
        "import subprocess\n"
        "original_popen = subprocess.Popen\n"
        "class OfflinePopen(original_popen):\n"
        "    def __init__(self, args, *pos, **kw):\n"
        "        argv = args if isinstance(args, (list, tuple)) else [args]\n"
        "        if any(str(a).lower().startswith(('http://', 'https://')) for a in argv):\n"
        "            raise RuntimeError('Issue29 offline remote subprocess guard')\n"
        "        super().__init__(args, *pos, **kw)\n"
        "subprocess.Popen = OfflinePopen\n", encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(scratch), str(root / "src")])
    env["PYTEST_ADDOPTS"] = "--basetemp=" + (scratch / "pytest").as_posix()
    env["PYTHONIOENCODING"] = "utf-8"
    python = ["uv", "run", "--offline", "--with", "pytest", "python"]
    probe = subprocess.run(python + ["-c", "import socket; socket.create_connection(('127.0.0.1', 9))"],
                           cwd=root, env=env, text=True, capture_output=True)
    (scratch / "socket-probe.txt").write_text(probe.stderr, encoding="utf-8")
    if probe.returncode == 0 or "Issue29 offline socket guard" not in probe.stderr:
        raise RuntimeError("Socket guard did not bind")
    external = subprocess.run(python + ["-c", "import subprocess; subprocess.run(['curl.exe', 'https://example.invalid'])"],
        cwd=root, env=env, text=True, capture_output=True)
    (scratch / "subprocess-probe.txt").write_text(external.stderr, encoding="utf-8")
    if external.returncode == 0 or "Issue29 offline remote subprocess guard" not in external.stderr:
        raise RuntimeError("Remote subprocess guard did not bind")
    print("Proven socket guard. Evidence:", scratch, flush=True)
    with (scratch / "pytest.txt").open("w", encoding="utf-8") as log:
        result = subprocess.run(python + ["-m", "pytest", "tests/", "-q"], cwd=root, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
    print((scratch / "pytest.txt").read_text(encoding="utf-8"), end="")
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
