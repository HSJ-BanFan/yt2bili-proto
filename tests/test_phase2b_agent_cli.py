"""Offline acceptance: real file/image gates, synthetic credentials and upload."""

from __future__ import annotations

import copy
import json
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock
from urllib import request

import pytest
from PIL import Image

from production_fixtures import complete_localized_production, synthetic_media_probe
from yt2bili_proto import cli
from yt2bili_proto.quality import gate as production_gate
from yt2bili_proto.bilibili.publisher import BiliupCliPublisher, PublishAttemptResult
from yt2bili_proto.bilibili.web_client import HumanVerificationRequiredError
from yt2bili_proto.config import AppConfig, resolve_runtime_config
from yt2bili_proto.cover import (
    CoverBackendUnavailableError, CoverBuildResult, CoverBuilderRegistry, CoverManifest, FrameCandidate,
    HtmlPlaywrightCoverBuilder,
    KeyframeSampler, PillowTemplateCoverBuilder,
)
from yt2bili_proto.pipeline import publish_flow as flow
from yt2bili_proto.pipeline.timeline import synthesize_timeline_map_from_job
from yt2bili_proto.profiles import ChannelConfig


def write(job, name, value):
    path = job / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True), encoding="utf-8")


def read(job, name):
    return json.loads((job / name).read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def no_live_services(monkeypatch):
    for name in tuple(__import__("os").environ):
        if name.startswith("YT2BILI_"):
            monkeypatch.delenv(name)
    forbidden = Mock(side_effect=AssertionError("No live network or subprocess permitted"))
    monkeypatch.setattr(subprocess, "run", forbidden)
    monkeypatch.setattr(request, "urlopen", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    yield forbidden


@pytest.fixture
def legacy_job(tmp_path):
    job = tmp_path / "long_video"
    job.mkdir()
    chunks = [{"chunk_id": f"chunk_{i:03d}", "source_start_ms": i * 168000,
               "source_end_ms": (i + 1) * 168000} for i in range(25)]
    write(job, "chunks.json", chunks)
    write(job, "meta.json", {
        "title": "Software tutorial", "webpage_url": "https://www.youtube.com/watch?v=synthetic",
        "description": "技术解说 " * 20000,
        "chapters": [{"title": f"Topic {i}", "start_time": i * 84,
                      "end_time": (i + 1) * 84} for i in range(50)],
    })
    write(job, "story_state.json", {"premise": "长期视频主题 " * 10000,
                                   "recent_summary": "当前讲解 " * 10000,
                                   "chunk_snapshots": [{"raw_cues": ["RAW_TRANSCRIPT_SECRET"] * 10000}] * 25,
                                   "prev_tail_cues": ["RAW_TRANSCRIPT_SECRET"] * 10000})
    write(job, "glossary.json", {f"Term {i}": f"术语 {i}" for i in range(500)})
    write(job, "bili_catalog.json", {"schema_version": 1, "saved_at": 0,
                                    "catalog": {"human_type2": [{"id": 1011, "name": "Software"}]}})
    for chunk in chunks:
        write(job, f"chunks/{chunk['chunk_id']}/sync_report.json", {"media": {"sub_duration_ms": 168000}})
        (job / "chunks" / chunk["chunk_id"] / "output_dub_sub.mp4").write_bytes(b"synthetic video")
    (job / "stitched_dub_sub.mp4").write_bytes(b"synthetic stitched video")
    write(job, "stitch_report.json", {"output": "stitched_dub_sub.mp4", "subtitle_variant": "zh_single",
                                      "stitched_chunks": [c["chunk_id"] for c in chunks]})
    return job


class SyntheticSampler:
    def __init__(self):
        self.calls = []

    def sample(self, video_path, work_dir, **kwargs):
        self.calls.append((video_path, work_dir, kwargs))
        work_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for i in range(4):
            path = work_dir / f"cover_frame_{i + 1:02d}.jpg"
            Image.new("RGB", (1920, 1080), (i * 40, 30, 80)).save(path)
            frames.append(FrameCandidate(i + 1, path, i * 100000))
        return frames

    build_contact_sheet = staticmethod(KeyframeSampler.build_contact_sheet)


@pytest.fixture
def prepare_adapters(monkeypatch):
    probe = Mock(return_value={"video_duration_ms": 4200000, "audio_duration_ms": 4200000})
    synthesize = Mock(side_effect=lambda job, **kw: synthesize_timeline_map_from_job(job, ffprobe_fn=probe))
    monkeypatch.setattr(flow, "synthesize_timeline_map_from_job", synthesize)
    sampler = SyntheticSampler()
    monkeypatch.setattr(flow, "KeyframeSampler", lambda: sampler)
    return probe, synthesize, sampler


def invoke(monkeypatch, capsys, job, command, *flags):
    monkeypatch.setattr(sys, "argv", ["yt2bili-proto", command, "--job", job.name,
                                     "--jobs-root", str(job.parent), "--json", *flags])
    try:
        cli.main()
        code = 0
    except SystemExit as error:
        code = error.code
    output = capsys.readouterr()
    data = json.loads(output.out)
    assert isinstance(data, dict)
    assert output.out.count("\n") == 1
    return code, data, output.err


@pytest.fixture
def prepared_job(legacy_job, prepare_adapters, monkeypatch):
    flow.publish_prepare(legacy_job, resolve_runtime_config(AppConfig()), skip_keyframes=True)
    complete_localized_production(legacy_job)
    monkeypatch.setattr(production_gate, "ffprobe_media", synthetic_media_probe)
    return legacy_job


@pytest.fixture
def channel_config(tmp_path):
    # The referenced file deliberately does not exist. No test reads credentials.
    path = tmp_path / "test-config.toml"
    path.write_text('default_channel = "synthetic"\n[channels.synthetic]\n'
                    'cookie_file = "never-read-private.json"\nallowed_tids = [231]\n', encoding="utf-8")
    return path


def test_70_minute_legacy_prepare_json_bounded_pack_edits_and_force(
    legacy_job, prepare_adapters, monkeypatch, capsys, no_live_services,
):
    probe, synthesize, sampler = prepare_adapters
    code, data, _ = invoke(monkeypatch, capsys, legacy_job, "publish-prepare")
    assert code == 0 and data["ok"]
    assert len(data["written"]) == 4
    probe.assert_called_once()
    synthesize.assert_called_once_with(legacy_job.resolve())
    no_live_services.assert_not_called()
    timeline = read(legacy_job, "timeline_map.json")
    assert len(timeline["chunks"]) == 25 and timeline["total_stitched_video_ms"] == 4200000
    pack = read(legacy_job, "agent_context_pack.json")
    assert pack["estimated_tokens"] < 8000
    assert (legacy_job / "agent_context_pack.json").stat().st_size < 8000
    assert "RAW_TRANSCRIPT_SECRET" not in json.dumps(pack)
    assert set(pack) == {"schema_version", "job", "style_profile", "channel", "source_meta",
                         "timeline_summary", "chapters_mapped", "story_summary", "glossary_highlights",
                         "catalog_snapshot", "cover_candidates", "plan_files", "estimated_tokens"}
    assert pack["glossary_highlights"]
    assert all({"term", "target", "translation", "policy", "strictness"} <= set(item)
               for item in pack["glossary_highlights"])
    assert sampler.calls[0][2]["duration_ms"] == 4200000
    assert (legacy_job / "cover_grid.jpg").is_file()
    assert len(read(legacy_job, "cover_manifest.json")["candidates"]) == 4
    assert read(legacy_job, "cover_spec.json")["source_frame"] == "cover_frames/cover_frame_01.jpg"
    assert len(read(legacy_job, "chapters_plan.json")["full_chapters"]) == 50
    assert len(read(legacy_job, "chapters_plan.json")["native_chapters"]) <= 10
    saved = {}
    for name in flow.PLAN_FILES:
        document = read(legacy_job, name)
        document["human_edit"] = "preserve exact bytes"
        write(legacy_job, name, document)
        saved[name] = (legacy_job / name).read_bytes()
    code, data, _ = invoke(monkeypatch, capsys, legacy_job, "publish-prepare", "--skip-keyframes")
    assert code == 0 and set(data["preserved"]) == set(flow.PLAN_FILES)
    for name in flow.PLAN_FILES:
        assert (legacy_job / name).read_bytes() == saved[name]
    code, data, _ = invoke(monkeypatch, capsys, legacy_job, "publish-prepare", "--skip-keyframes", "--force")
    assert code == 0 and len(data["written"]) == 4
    for name in flow.PLAN_FILES:
        assert "human_edit" not in read(legacy_job, name)
    assert read(legacy_job, "job_manifest.json")["stages"]["publish_prepare"]["status"] == "succeeded"
    assert synthesize.call_count == 1


def test_context_pack_omitted_and_optional_channel_redacted(
    legacy_job, prepare_adapters, channel_config, monkeypatch, capsys,
):
    code, data, _ = invoke(monkeypatch, capsys, legacy_job, "publish-prepare", "--skip-keyframes",
                           "--no-emit-context-pack", "--config", str(channel_config))
    assert code == 0 and data["context_pack"] is None
    assert not (legacy_job / "agent_context_pack.json").exists()
    code, _, _ = invoke(monkeypatch, capsys, legacy_job, "publish-prepare", "--skip-keyframes",
                        "--config", str(channel_config))
    assert code == 0
    pack = read(legacy_job, "agent_context_pack.json")
    assert pack["channel"]["name"] == "synthetic"
    assert "never-read-private.json" not in json.dumps(pack)


@pytest.mark.parametrize("command", ["publish-prepare", "publish-validate", "publish"])
def test_json_stdout_captures_dependency_logs(monkeypatch, capsys, prepared_job, command):
    def noisy(args):
        print("dependency progress")
        print("diagnostic", file=sys.stderr)
        return {"ok": True, "command": command, "job": args.job}
    monkeypatch.setattr(cli, "cmd_" + command.replace("-", "_"), noisy)
    code, data, logs = invoke(monkeypatch, capsys, prepared_job, command)
    assert code == 0 and data["ok"]
    assert "dependency progress" in logs and "diagnostic" in logs


def test_json_errors_and_diagnostics_are_redacted(monkeypatch, capsys, prepared_job):
    def failing(args):
        print("SESSDATA=synthetic_cookie sk-synthetic-secret C:\\secret\\cookies.json")
        raise RuntimeError("Bearer synthetic_token /tmp/private/cookie.txt")
    monkeypatch.setattr(cli, "cmd_publish", failing)
    code, data, logs = invoke(monkeypatch, capsys, prepared_job, "publish")
    assert code == 2 and not data["ok"]
    assert "synthetic_cookie" not in logs and "synthetic_token" not in json.dumps(data)
    assert "[REDACTED]" in logs


def test_validation_valid_fixture(prepared_job, monkeypatch, capsys):
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish-validate")
    assert code == 0 and data["ok"]
    assert set(data) == {"ok", "command", "job", "violations", "warnings", "checks", "next_action"}
    assert all(data["checks"][k] for k in ("publish_plan", "native_chapters", "seek_directory",
                                            "cover_spec", "terminology_consistency"))


@pytest.mark.parametrize("case,expected", [
    ("declaration", "reprint_declaration"), ("path", "sensitive_data"),
    ("token", "sensitive_data"), ("cookie", "sensitive_data"),
    ("too_many_chapters", "chapter_count"), ("emoji", "chapter_surrogate"),
    ("placeholder", "unresolved_placeholder"), ("cover_sensitive", "sensitive_data"),
    ("seek_coverage", "seek_coverage"), ("timeline_coverage", "timeline_coverage"),
    ("taxonomy", "human_type2_unknown"), ("schema", "schema_version"),
    ("posix_path", "sensitive_data"), ("nested_token", "sensitive_data"),
])
def test_validation_structured_violations(prepared_job, monkeypatch, capsys, case, expected):
    plan = read(prepared_job, "publish_plan.json")
    chapters = read(prepared_job, "chapters_plan.json")
    spec = read(prepared_job, "cover_spec.json")
    comment = read(prepared_job, "comment_plan.json")
    if case == "declaration":
        plan["desc"] = "Source credited"
    elif case in {"path", "token", "cookie"}:
        plan["dynamic"] = {"path": r"C:\private\data.txt", "token": "Bearer synthetic-token",
                           "cookie": "SESSDATA=synthetic-cookie"}[case]
    elif case == "too_many_chapters":
        chapters["native_chapters"] += [copy.deepcopy(chapters["native_chapters"][-1])]
    elif case == "emoji":
        chapters["native_chapters"][0]["content"] = "Intro 😀"
    elif case == "placeholder":
        spec["headline"] = "{{title}} TODO"
    elif case == "cover_sensitive":
        spec["headline"] = "token=synthetic-secret"
    elif case == "seek_coverage":
        comment["seek_directory"] = "00:00 Introduction"
    elif case == "timeline_coverage":
        chapters["full_chapters"].pop()
    elif case == "taxonomy":
        plan["human_type2"] = 9999
    elif case == "schema":
        spec["schema_version"] = True
    elif case == "posix_path":
        plan["dynamic"] = "See /tmp/private/input.txt"
    elif case == "nested_token":
        plan["extra"] = {"access_token": "synthetic-secret"}
    for name, document in (("publish_plan.json", plan), ("chapters_plan.json", chapters),
                            ("comment_plan.json", comment), ("cover_spec.json", spec)):
        write(prepared_job, name, document)
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish-validate")
    assert code == 2 and not data["ok"]
    assert expected in {item["code"] for item in data["violations"]}
    assert all(set(v) == {"code", "field", "message"} for v in data["violations"])
    assert "synthetic-secret" not in json.dumps(data)


@pytest.mark.parametrize("size,oversize,expected", [
    ((1920, 1920), False, "aspect_ratio_not_16_9"),
    ((640, 360), False, "dimensions_below_minimum"),
    ((1920, 1080), True, "file_size_limit"),
])
def test_validation_cover_post_gate(prepared_job, monkeypatch, capsys, size, oversize, expected):
    spec = read(prepared_job, "cover_spec.json")
    spec["safe_center_4_3"] = False
    write(prepared_job, "cover_spec.json", spec)
    cover = prepared_job / "cover.jpg"
    Image.new("RGB", size).save(cover)
    if oversize:
        with cover.open("ab") as stream:
            stream.write(b"padding" * 800000)
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish-validate")
    assert code == 2 and expected in {v["code"] for v in data["violations"]}


def guard_credential_reads(monkeypatch):
    original_open = Path.open
    original_read = Path.read_text
    def guarded_open(path, *args, **kwargs):
        assert "never-read-private" not in str(path)
        return original_open(path, *args, **kwargs)
    def guarded_read(path, *args, **kwargs):
        assert "never-read-private" not in str(path)
        return original_read(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", guarded_read)


@pytest.mark.parametrize("mode", [[], ["--dry-run"]])
def test_dry_run_zero_cookies_subprocess_or_job_mutation(
    prepared_job, channel_config, monkeypatch, capsys, no_live_services, mode,
):
    guard_credential_reads(monkeypatch)
    forbidden = Mock(side_effect=AssertionError("Dry-run must not invoke publisher or builder"))
    monkeypatch.setattr(flow, "BiliupCliPublisher", forbidden)
    monkeypatch.setattr(flow.CoverBuilderRegistry, "default", forbidden)
    before = {p.relative_to(prepared_job): p.read_bytes() for p in prepared_job.rglob("*") if p.is_file()}
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", *mode, "--config", str(channel_config))
    assert code == 0 and data["status"] == "dry_run" and data["is_only_self"] == 1
    after = {p.relative_to(prepared_job): p.read_bytes() for p in prepared_job.rglob("*") if p.is_file()}
    assert before == after
    forbidden.assert_not_called()
    no_live_services.assert_not_called()


def test_mutually_exclusive_modes(monkeypatch, capsys, prepared_job):
    monkeypatch.setattr(sys, "argv", ["yt2bili-proto", "publish", "--job", prepared_job.name,
                                     "--dry-run", "--exec", "--json"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    output = capsys.readouterr()
    assert output.out == "" and "not allowed" in output.err


@pytest.fixture
def exec_adapters(monkeypatch):
    publisher = Mock()
    publisher.upload.return_value = PublishAttemptResult("succeeded", aid=7, bvid="BVsynthetic")
    publisher.reconcile_uncertain_upload.return_value = PublishAttemptResult("succeeded", aid=7, bvid="BVsynthetic")
    monkeypatch.setattr(flow, "BiliupCliPublisher", lambda: publisher)
    registry = CoverBuilderRegistry()
    registry.register(PillowTemplateCoverBuilder())
    monkeypatch.setattr(flow.CoverBuilderRegistry, "default", lambda **kw: registry)
    guard_credential_reads(monkeypatch)
    return publisher, registry


def pillow_spec(job):
    spec = read(job, "cover_spec.json")
    spec["backend"] = "pillow_template"
    write(job, "cover_spec.json", spec)


def test_exec_validation_blocks_before_upload(prepared_job, exec_adapters, channel_config, monkeypatch, capsys):
    publisher, registry = exec_adapters
    plan = read(prepared_job, "publish_plan.json")
    plan["desc"] = "Invalid reprint"
    write(prepared_job, "publish_plan.json", plan)
    registry.build = Mock(side_effect=AssertionError("Validation must precede cover build"))
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert code == 2 and data["status"] == "blocked"
    publisher.upload.assert_not_called()
    registry.build.assert_not_called()


@pytest.mark.parametrize("public", [False, True])
def test_exec_private_and_public_forward_extra_fields_and_gate_cover(
    prepared_job, exec_adapters, channel_config, monkeypatch, capsys, public,
):
    publisher, _ = exec_adapters
    pillow_spec(prepared_job)
    plan = read(prepared_job, "publish_plan.json")
    plan["is_only_self"] = 0  # An editable file is never public authorization.
    write(prepared_job, "publish_plan.json", plan)
    flags = ["--exec", "--config", str(channel_config)] + (["--confirm-public"] if public else [])
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", *flags)
    assert code == 0 and data["status"] == "succeeded"
    args, kwargs = publisher.upload.call_args
    assert kwargs["is_only_self"] == (0 if public else 1)
    assert kwargs["extra_fields"] == {"human_type2": 1011}
    assert kwargs["dry_run"] is False
    assert Path(args[0]["video_path"]).is_absolute()
    assert Path(args[0]["cover"]).is_file()
    command = BiliupCliPublisher().build_upload_command(args[0], cookie_file="synthetic-only.json",
                                                      extra_fields=kwargs["extra_fields"],
                                                      is_only_self=kwargs["is_only_self"])
    extra = json.loads(command[command.index("--extra-fields") + 1])
    assert extra == {"human_type2": 1011, "is_only_self": 0 if public else 1}
    receipt = read(prepared_job, "publish_receipt.json")
    assert receipt["status"] == "succeeded" and receipt["is_only_self"] == (0 if public else 1)
    assert "never-read-private.json" not in json.dumps(receipt)
    assert str(prepared_job) not in json.dumps(receipt)
    assert read(prepared_job, "cover_manifest.json")["gate"]["ok"]
    assert CoverManifest.read(prepared_job / "cover_manifest.json").gate["ok"]
    assert read(prepared_job, "job_manifest.json")["stages"]["publish"]["status"] == "succeeded"
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", *flags)
    assert code == 0 and publisher.upload.call_count == 1


def test_timeout_receipt_and_edited_plan_reconcile_without_duplicate(
    prepared_job, exec_adapters, channel_config, monkeypatch, capsys,
):
    publisher, _ = exec_adapters
    pillow_spec(prepared_job)
    original = read(prepared_job, "publish_plan.json")
    def timeout(*args, **kwargs):
        assert read(prepared_job, "publish_receipt.json")["status"] == "uncertain"
        raise subprocess.TimeoutExpired(["biliup", "SESSDATA=synthetic-secret"], 1)
    publisher.upload.side_effect = timeout
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert code == 2 and data["status"] == "uncertain"
    receipt = read(prepared_job, "publish_receipt.json")
    assert receipt["status"] == "uncertain"
    assert read(prepared_job, "job_manifest.json")["stages"]["publish"]["status"] == "uncertain"
    plan = copy.deepcopy(original)
    plan["title"] = "Human edited title after timeout"
    write(prepared_job, "publish_plan.json", plan)
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert code == 0 and data["status"] == "succeeded"
    publisher.reconcile_uncertain_upload.assert_called_once_with(
        original["title"], cookie_file="never-read-private.json", source_url=original["source"],
        since_unix=receipt["attempt_started_unix"])
    assert publisher.upload.call_count == 1


@pytest.mark.parametrize("recovered,retry", [("uncertain", False), ("not_found", False), ("not_found", True)])
def test_reconciliation_fence_requires_proven_not_found(
    prepared_job, exec_adapters, channel_config, monkeypatch, capsys, recovered, retry,
):
    publisher, _ = exec_adapters
    pillow_spec(prepared_job)
    publisher.upload.return_value = PublishAttemptResult("uncertain")
    invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    publisher.reconcile_uncertain_upload.return_value = PublishAttemptResult(recovered, retry_permitted=retry)
    publisher.upload.return_value = PublishAttemptResult("succeeded", aid=7, bvid="BVsynthetic")
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert publisher.upload.call_count == (2 if retry else 1)
    assert data["status"] == ("succeeded" if retry else "uncertain")
    assert code == (0 if retry else 2)


def test_human_verification_persists_pause_and_reconciles(
    prepared_job, exec_adapters, channel_config, monkeypatch, capsys,
):
    publisher, _ = exec_adapters
    pillow_spec(prepared_job)
    publisher.upload.side_effect = HumanVerificationRequiredError(-352)
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert code == 2 and data["status"] == "awaiting_human"
    assert read(prepared_job, "job_manifest.json")["stages"]["publish"]["status"] == "awaiting_human"
    invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    publisher.reconcile_uncertain_upload.assert_called_once()
    assert publisher.upload.call_count == 1


def test_exec_cover_build_gate_failure_blocks_upload(
    prepared_job, exec_adapters, channel_config, monkeypatch, capsys,
):
    publisher, registry = exec_adapters
    pillow_spec(prepared_job)
    def bad_build(spec, job):
        output = job / spec.output_path
        Image.new("RGB", (1920, 1920)).save(output)
        return CoverBuildResult(output, "pillow_template", spec.template, width=1920, height=1920)
    registry.build = Mock(side_effect=bad_build)
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config))
    assert code == 2 and data["status"] == "blocked"
    assert "aspect_ratio_not_16_9" in {v["code"] for v in data["violations"]}
    publisher.upload.assert_not_called()
    assert not (prepared_job / "publish_receipt.json").exists()


def test_cover_staleness_rebuilds_after_spec_edit(prepared_job):
    pillow_spec(prepared_job)
    runtime = resolve_runtime_config(AppConfig(channels={"test": ChannelConfig("test", cookie_file="synthetic.json")}), channel="test")
    registry = CoverBuilderRegistry()
    registry.register(PillowTemplateCoverBuilder())
    registry.build = Mock(wraps=registry.build)
    publisher = Mock()
    publisher.upload.return_value = PublishAttemptResult("uncertain")
    publisher.reconcile_uncertain_upload.return_value = PublishAttemptResult("not_found", retry_permitted=True)
    flow.publish(prepared_job, runtime, exec=True, publisher=publisher, cover_registry=registry)
    spec = read(prepared_job, "cover_spec.json")
    spec["headline"] = "Revised cover title"
    write(prepared_job, "cover_spec.json", spec)
    flow.publish(prepared_job, runtime, exec=True, publisher=publisher, cover_registry=registry)
    assert registry.build.call_count == 2


def test_assets_cannot_point_at_external_credentials(prepared_job, tmp_path):
    plan = read(prepared_job, "publish_plan.json")
    plan["video_path"] = str(tmp_path / "never-read-private.json")
    write(prepared_job, "publish_plan.json", plan)
    result = flow.publish_validate(prepared_job, resolve_runtime_config())
    assert not result["ok"] and "video_asset_invalid" in {v["code"] for v in result["violations"]}


def test_cover_backend_override(prepared_job, exec_adapters, channel_config, monkeypatch, capsys):
    publisher, _ = exec_adapters
    assert read(prepared_job, "cover_spec.json")["backend"] == "html_playwright"
    code, data, _ = invoke(monkeypatch, capsys, prepared_job, "publish", "--exec", "--config", str(channel_config),
                           "--cover-backend", "pillow_template")
    assert code == 0 and data["status"] == "succeeded"
    publisher.upload.assert_called_once()
    assert read(prepared_job, "cover_spec.json")["backend"] == "html_playwright"
    assert read(prepared_job, "cover_manifest.json")["result"]["backend"] == "pillow_template"


def test_flow_html_renderer_unavailable_falls_back_to_pillow(prepared_job, monkeypatch):
    runtime = resolve_runtime_config(AppConfig(channels={"test": ChannelConfig("test", cookie_file="synthetic.json")}), channel="test")
    def unavailable(*args):
        raise CoverBackendUnavailableError("Synthetic browser unavailability")
    monkeypatch.setattr(HtmlPlaywrightCoverBuilder, "_screenshot", staticmethod(unavailable))
    publisher = Mock()
    publisher.upload.return_value = PublishAttemptResult("succeeded", aid=7, bvid="BVsynthetic")
    result = flow.publish(prepared_job, runtime, exec=True, publisher=publisher)
    assert result["ok"]
    assert read(prepared_job, "cover_manifest.json")["result"]["backend"] == "pillow_template"


def test_external_gen_gate_does_not_modify_job_during_validation(prepared_job):
    source = prepared_job / "generated.png"
    Image.new("RGB", (1920, 1080), "navy").save(source)
    spec = read(prepared_job, "cover_spec.json")
    spec.update(backend="external_gen", external_image_path="generated.png", headline="")
    write(prepared_job, "cover_spec.json", spec)
    Image.new("RGB", (1920, 1080), "navy").save(prepared_job / "cover.jpg")
    before = {p.name: p.read_bytes() for p in prepared_job.iterdir() if p.is_file()}
    result = flow.publish_validate(prepared_job, resolve_runtime_config())
    assert result["ok"]
    after = {p.name: p.read_bytes() for p in prepared_job.iterdir() if p.is_file()}
    assert before == after


def test_plan_edits_during_build_block_before_upload(prepared_job):
    pillow_spec(prepared_job)
    runtime = resolve_runtime_config(AppConfig(channels={"test": ChannelConfig("test", cookie_file="synthetic.json")}), channel="test")
    def editing_build(spec, job):
        plan = read(job, "publish_plan.json")
        plan["title"] = "Edited while cover builds"
        write(job, "publish_plan.json", plan)
        return PillowTemplateCoverBuilder().build(spec, job)
    registry = Mock()
    registry.build.side_effect = editing_build
    publisher = Mock()
    result = flow.publish(prepared_job, runtime, exec=True, publisher=publisher, cover_registry=registry)
    assert result["status"] == "blocked" and "changed" in result["next_action"]
    publisher.upload.assert_not_called()


@pytest.mark.parametrize("profile", ["tech_walkthrough", "science_explainer", "podcast_interview", "vlog_lifestyle", "fast_entertainment"])
def test_built_in_style_profile_cover_defaults_are_usable(prepared_job, profile):
    runtime = resolve_runtime_config(profile=profile)
    flow.publish_prepare(prepared_job, runtime, skip_keyframes=True, force=True)
    spec = read(prepared_job, "cover_spec.json")
    assert spec["badge_text"] == runtime.style_profile.cover.badge_text
    result = flow.publish_validate(prepared_job, runtime)
    assert result["ok"], result["violations"]


def test_portable_docs_references():
    root = Path(__file__).resolve().parents[1]
    skill = (root / "skills/yt2bili-publish/SKILL.md").read_text(encoding="utf-8")
    agents = (root / "AGENTS.md").read_text(encoding="utf-8")
    for phrase in ("Claude Code", "Codex", "Agy", "Pi", "publish-prepare", "publish-validate",
                   "--json", "--dry-run", "--exec", "--confirm-public", "uncertain", "awaiting_human",
                   "Never read or print cookie files", "Never bypass captcha"):
        assert phrase in skill
    for phrase in ("Issue tracker", "Triage labels", "Domain docs", "skills/yt2bili-publish/SKILL.md",
                   "0001-orthogonal", "0002-cli", "0003-bilibili", "Visibility Gate", "--json", "--dry-run"):
        assert phrase in agents
