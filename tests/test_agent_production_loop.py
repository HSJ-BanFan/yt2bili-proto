"""Public CLI repair→regenerate→review→stitch loop with real media and offline TTS."""
from functools import partial
import subprocess

import pytest

from test_agent_repair_interface import repair_job, response
from test_dubbing_subpackage import InMemoryTTSAdapter
from test_perf_top3_pipeline import _make_synthetic_mp4
from test_quality_cli import invoke
from yt2bili_proto import cli
from yt2bili_proto.dubbing import sync_cues_and_assemble
from yt2bili_proto.pipeline.deps import PipelineDependencies
from yt2bili_proto.media import extract_audio_16k
from yt2bili_proto.utils import read_json, write_json


def test_agent_correction_requires_current_review_and_real_regeneration(tmp_path, monkeypatch, capsys):
    job = tmp_path / "demo"
    chunk = repair_job(job)
    _make_synthetic_mp4(chunk / "source.mp4", duration_s=2, fps=30, width=320, height=180)
    extract_audio_16k(chunk / "source.mp4", chunk / "audio_16k.wav")
    write_json(chunk / "bgm_profile.json", {"recommended_mode": "none"})
    adapter = InMemoryTTSAdapter({"删除这个文件。": 950, "不要删除这个文件。": 950, "留在这里。": 950})
    deps = PipelineDependencies(sync_cues_and_assemble=partial(sync_cues_and_assemble, tts_adapter=adapter, max_rewrites=0),
        resolve_cli_llm_configs=lambda args: (None, None, None))
    monkeypatch.setattr(cli, "_build_cli_deps", lambda: deps)

    def command(*args):
        code, result = invoke(monkeypatch, capsys, tmp_path, *args)
        assert code == 0, result
        return result

    def regenerate():
        command("re-render", "--job", "demo", "--chunk", "0", "--bgm-mode", "none", "--video-encoder", "x264")
        command("stitch", "--job", "demo")

    regenerate()
    code, before = invoke(monkeypatch, capsys, tmp_path, "quality-validate", "--job", "demo")
    assert code == 2 and not before["ok"]
    packet = command("quality-prepare", "--job", "demo")["packet"]
    answer = response(packet, "corrected")
    answer["groups"][0]["corrections"] = [{"cue_id": 1, "source_quote": "Do not delete",
        "original_target": "删除这个文件。", "target": "不要删除这个文件。", "error_category": "negation", "reason": "Restore negation."}]
    answer_file = tmp_path / "answer.json"
    write_json(answer_file, answer)
    assert command("quality-import", "--job", "demo", "--input", str(answer_file))["pending_corrections"] == 1
    regenerate()
    final = read_json(chunk / "synced_cues.json")
    assert final[0]["final_zh"] == "不要删除这个文件。"
    assert final[0]["agent_repaired"] and not final[0]["human_locked"]
    code, pending = invoke(monkeypatch, capsys, tmp_path, "quality-validate", "--job", "demo")
    assert code == 2 and not pending["ok"]

    packet = command("quality-prepare", "--job", "demo")["packet"]
    assert packet["groups"][0]["cues"][0]["target"] == "不要删除这个文件。"
    approved = response(packet)
    approved["boundaries"] = [{"after_cue_id": 1, "delta_ms": 100, "reason": "Adjust the internal split."}]
    write_json(answer_file, approved)
    command("quality-import", "--job", "demo", "--input", str(answer_file))
    regenerate()
    timing = [(c["start_ms"], c["end_ms"]) for c in read_json(chunk / "synced_cues.json")]
    regenerate()
    assert [(c["start_ms"], c["end_ms"]) for c in read_json(chunk / "synced_cues.json")] == timing == [(0, 1100), (1100, 2000)]
    accepted = command("quality-validate", "--job", "demo")
    assert accepted["status"] == "passed"
    assert adapter.calls[-2:] == ["不要删除这个文件。", "留在这里。"]
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(job / "stitched_dub_sub.mp4"), "-f", "null", "-"], check=True, capture_output=True)
    media = job / "stitched_dub_sub.mp4"
    with media.open("ab") as stream:
        stream.write(b"changed media")
    code, stale = invoke(monkeypatch, capsys, tmp_path, "quality-validate", "--job", "demo")
    assert code == 2 and not stale["ok"]
    # Caption changes require upstream analysis, not a repair-only regeneration.
    write_json(job / "source_caption_track.json", {"status": "missing", "identity": "disabled"})
    from yt2bili_proto.quality.repair import prepare_repair
    with pytest.raises(ValueError, match="[Cc]aption.*changed"):
        prepare_repair(job, "chunk_000")
    with pytest.raises(ValueError, match="[Cc]aption.*changed"):
        invoke(monkeypatch, capsys, tmp_path, "re-render", "--job", "demo", "--bgm-mode", "none")
    (job / "source_caption_track.json").unlink()
    # Re-render is not permission to reuse stale source analysis after source replacement.
    with (chunk / "source.mp4").open("ab") as stream:
        stream.write(b"changed source bytes")
    from yt2bili_proto.quality.repair import prepare_repair
    with pytest.raises(ValueError, match="[Ss]ource.*changed"):
        prepare_repair(job, "chunk_000")
    with pytest.raises(ValueError, match="[Ss]ource.*changed"):
        invoke(monkeypatch, capsys, tmp_path, "re-render", "--job", "demo", "--bgm-mode", "none")
