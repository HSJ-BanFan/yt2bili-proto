"""Public Agent CLI file contracts, including JSON-only failure envelopes."""
import json
import sys


from test_agent_repair_interface import repair_job, response
from yt2bili_proto import cli
from yt2bili_proto.utils import write_json


def invoke(monkeypatch, capsys, root, *args):
    monkeypatch.setattr(sys, "argv", ["yt2bili-proto", "--jobs-dir", str(root), *args])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
    output = capsys.readouterr()
    return code, json.loads(output.out)


def test_agent_cli_exports_packet_imports_verdict_and_checks_quality(tmp_path, monkeypatch, capsys):
    repair_job(tmp_path / "demo")
    packet_file = tmp_path / "packet.json"
    code, result = invoke(monkeypatch, capsys, tmp_path, "quality-prepare", "--job", "demo", "--chunk", "0", "--output", str(packet_file), "--json")
    assert code == 0 and result["status"] == "prepared"
    assert json.loads(packet_file.read_text(encoding="utf-8")) == result["packet"]
    answer = tmp_path / "response.json"
    write_json(answer, response(result["packet"]))
    code, result = invoke(monkeypatch, capsys, tmp_path, "quality-import", "--job", "demo", "--input", str(answer), "--json")
    assert code == 0 and result["pending_corrections"] == 0
    code, result = invoke(monkeypatch, capsys, tmp_path, "quality-validate", "--job", "demo", "--json")
    assert code == 2 and result["status"] == "blocked"
    assert result["violations"]


def test_packet_output_cannot_overwrite_job_artifacts(tmp_path, monkeypatch, capsys):
    job = tmp_path / "demo"
    repair_job(job)
    protected = job / "meta.json"
    original = protected.read_bytes()
    code, result = invoke(monkeypatch, capsys, tmp_path, "quality-prepare", "--job", "demo", "--output", str(protected))
    assert code == 2 and result["ok"] is False
    assert protected.read_bytes() == original


def test_agent_cli_invalid_input_is_json_failure(tmp_path, monkeypatch, capsys):
    code, result = invoke(monkeypatch, capsys, tmp_path, "quality-prepare", "--job", "missing", "--json")
    assert code == 2 and result["ok"] is False
    assert result["command"] == "quality-prepare"
