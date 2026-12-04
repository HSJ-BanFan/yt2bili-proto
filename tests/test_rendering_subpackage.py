"""Direct unit tests for ``yt2bili_proto.rendering`` submodules, template resource, and ``render`` facade."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from yt2bili_proto import render, rendering, translator
from yt2bili_proto.config import AudioMixConfig
from yt2bili_proto.rendering import (
    ass_writer,
    audio_mix,
    encoder,
    review_report,
    subtitle_cards,
)


def test_rendering_package_exports_and_lazy_import_boundary() -> None:
    expected = {
        "REVIEW_TEMPLATE_PATH",
        "VIDEO_ENCODER_PRESETS",
        "build_audio_mix_filtergraph",
        "build_subtitle_cards",
        "build_term_annotations",
        "clear_encoder_caches",
        "generate_subtitles",
        "load_editable_overrides",
        "load_review_template",
        "mix_audio",
        "render_chunk_outputs",
        "render_review_html",
        "resolve_video_encoder",
        "split_cue_to_single_line_cards",
        "verify_and_build_review_html",
        "wrap_zh_subtitle",
        "write_editable_cues",
    }
    assert expected.issubset(set(rendering.__all__))
    for sym in expected:
        assert hasattr(rendering, sym)

    # Importing rendering or render must not eagerly import translator at module load time
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import yt2bili_proto.rendering; import yt2bili_proto.render; "
                "assert 'yt2bili_proto.translator' not in sys.modules"
            ),
        ],
        text=True,
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # Template HTML/CSS must live in templates/review.html.tpl, not inline in review_report.py
    assert review_report.REVIEW_TEMPLATE_PATH.is_file()
    assert review_report.REVIEW_TEMPLATE_PATH.name == "review.html.tpl"
    py_source = Path(review_report.__file__).read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" not in py_source


def test_audio_mix_filtergraph_and_explicit_cmd_injection(tmp_path: Path) -> None:
    cfg = AudioMixConfig(bgm_mode="duck-original", dub_weight=1.1, orig_weight=0.18, target_lufs=-16.0)
    graph = audio_mix.build_audio_mix_filtergraph("duck-original", cfg)
    assert "sidechaincompress=" in graph
    assert "volume=1.1," in graph
    assert "equalizer=f=1800" in graph

    with pytest.raises(ValueError, match="Unsupported bgm_mode"):
        audio_mix.build_audio_mix_filtergraph("invalid-mode", cfg)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> None:
        calls.append(list(cmd))

    src = tmp_path / "full_source.mp4"
    dub = tmp_path / "dub_master.wav"
    out = tmp_path / "out" / "mix.wav"
    src.write_bytes(b"mp4")
    dub.write_bytes(b"wav")

    res = audio_mix.mix_audio(
        source_video=src,
        dub_master_wav=dub,
        out_wav=out,
        bgm_mode="auto",
        bgm_profile={"recommended_mode": "duck-original"},
        audio_config=cfg,
        source_start_ms=1500,
        source_duration_ms=2500,
        run_cmd_fn=fake_run,
    )
    assert res == out
    assert len(calls) == 1
    cmd = calls[0]
    assert cmd[cmd.index("-ss") + 1] == "1.500"
    assert cmd[cmd.index("-t") + 1] == "2.500"
    assert "-vn" in cmd
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "atrim=0:2.500000,asetpts=PTS-STARTPTS" in fc

    with pytest.raises(RuntimeError, match="pre-separated"):
        audio_mix.mix_audio(
            source_video=src,
            dub_master_wav=dub,
            out_wav=out,
            bgm_mode="separate-cpu",
            run_cmd_fn=fake_run,
        )


def test_subtitle_cards_pos_segmentation_and_word_boundary_timing() -> None:
    pseg = subtitle_cards._get_jieba_posseg()
    assert pseg is subtitle_cards._get_jieba_posseg()

    wrapped = subtitle_cards.wrap_zh_subtitle("在这个项目里我们使用 SceneTree 来管理所有活跃节点", max_width=14.0)
    assert "\\N" in wrapped
    assert "SceneTree" in wrapped

    zh_text = "今天我们来看看 Godot 引擎里的 SceneTree 到底是怎么管理节点的"
    segs = subtitle_cards._split_zh_segments(zh_text, max_zh_width=15.0)
    assert len(segs) >= 2
    for _, _, disp in segs:
        assert subtitle_cards._text_width(disp) <= 15.0
        assert "\n" not in disp

    # Word-boundary driven timing vs proportional fallback
    cue_wb = {
        "id": 1,
        "sentence_id": 10,
        "group_index": 0,
        "group_size": 2,
        "start_ms": 0,
        "end_ms": 3600,
        "actual_start_ms": 100,
        "actual_end_ms": 3100,
        "en_clean": "Today we inspect how SceneTree manages active nodes in Godot",
        "final_zh": "今天我们来看看 SceneTree 是怎么管理活跃节点的……",
        "words": [
            {"word": "Today", "start_ms": 100, "end_ms": 400},
            {"word": "we", "start_ms": 420, "end_ms": 580},
            {"word": "inspect", "start_ms": 600, "end_ms": 1000},
            {"word": "how", "start_ms": 1050, "end_ms": 1250},
            {"word": "SceneTree", "start_ms": 1300, "end_ms": 1850},
            {"word": "manages", "start_ms": 1900, "end_ms": 2350},
            {"word": "active", "start_ms": 2400, "end_ms": 2700},
            {"word": "nodes", "start_ms": 2720, "end_ms": 3000},
            {"word": "in", "start_ms": 3010, "end_ms": 3120},
            {"word": "Godot", "start_ms": 3140, "end_ms": 3500},
        ],
        "word_boundaries": [
            {"text": "今天", "start_ms": 100, "end_ms": 450},
            {"text": "我们", "start_ms": 460, "end_ms": 780},
            {"text": "来看看", "start_ms": 800, "end_ms": 1250},
            {"text": "SceneTree", "start_ms": 1350, "end_ms": 1950},
            {"text": "是怎么", "start_ms": 2050, "end_ms": 2450},
            {"text": "管理", "start_ms": 2470, "end_ms": 2780},
            {"text": "活跃节点的", "start_ms": 2800, "end_ms": 3100},
        ],
    }
    cue_next = {
        "id": 2,
        "sentence_id": 10,
        "group_index": 1,
        "group_size": 2,
        "start_ms": 3600,
        "end_ms": 5000,
        "actual_start_ms": 3550,
        "actual_end_ms": 4800,
        "en_clean": "during every single frame.",
        "final_zh": "在每一帧画面里运行",
    }
    cards = subtitle_cards.build_subtitle_cards([cue_wb, cue_next], max_zh_width=14.0, bilingual=True)
    assert len(cards) >= 3
    # Non-final cue in sentence_id group must have unwarranted trailing ellipsis stripped
    cue1_cards = [c for c in cards if c["cue_id"] == 1]
    assert cue1_cards[0]["timing_source"] == "word_boundaries"
    assert not cue1_cards[-1]["zh"].endswith("……")
    assert all(bool(c["en"]) for c in cue1_cards)
    # Global monotonic non-overlap (>= 30ms gap where room exists)
    for left, right in zip(cards, cards[1:]):
        assert left["start_ms"] < left["end_ms"]
        assert left["end_ms"] <= right["start_ms"] - 30


def test_ass_writer_term_annotations_and_files(tmp_path: Path) -> None:
    assert ass_writer._escape_ass("line1\\Nline2 {override}") == "line1 line2 （override）"

    glossary_data = translator.ensure_glossary_schema(
        {
            "glossary": {"SceneTree": "SceneTree", "GDScript": "GDScript"},
            "term_entries": {
                "scenetree": {
                    "source": "SceneTree",
                    "target": "SceneTree",
                    "policy": "keep_with_note",
                    "strictness": "hard",
                    "status": "confirmed",
                    "note": "Godot 管理所有活动节点的场景树",
                },
                "gdscript": {
                    "source": "GDScript",
                    "target": "GDScript",
                    "policy": "keep_with_note",
                    "strictness": "hard",
                    "status": "confirmed",
                    "note": "Godot 内置脚本语言",
                },
            },
        }
    )
    cues = [
        {
            "id": 1,
            "start_ms": 200,
            "end_ms": 2400,
            "actual_start_ms": 200,
            "actual_end_ms": 2300,
            "en_clean": "SceneTree works closely with GDScript.",
            "final_zh": "SceneTree 和 GDScript 紧密配合。",
        },
        {
            "id": 2,
            "start_ms": 2600,
            "end_ms": 4800,
            "actual_start_ms": 2600,
            "actual_end_ms": 4700,
            "en_clean": "SceneTree updates every frame.",
            "final_zh": "SceneTree 每一帧都会更新。",
        },
    ]
    srt_path, ass_path, cards = ass_writer.generate_subtitles(
        cues,
        chunk_dir=tmp_path,
        bilingual=True,
        glossary_data=glossary_data,
        chunk_duration_ms=6000,
    )
    assert len(cards) >= 2
    srt_txt = srt_path.read_text(encoding="utf-8")
    ass_txt = ass_path.read_text(encoding="utf-8")
    notes_json = json.loads((tmp_path / "subtitles_notes.json").read_text(encoding="utf-8"))

    # Two concurrent first-occurrence notes allocated to distinct slots (0 and 1); second cue deduped
    assert len(notes_json) == 2
    assert {n["slot"] for n in notes_json} == {0, 1}
    assert "管理所有活动节点" not in srt_txt
    assert "Dialogue: 2," in ass_txt
    assert "WrapStyle: 2" in ass_txt


def test_encoder_probe_cache_resolution_and_auto_fallback(tmp_path: Path) -> None:
    snap_probe = dict(encoder._ENCODER_PROBE_CACHE)
    snap_resolve = dict(encoder._ENCODER_RESOLVE_CACHE)
    try:
        encoder.clear_encoder_caches()
        probe_calls = 0

        def fake_probe_cmd(cmd: list[str], **kwargs: object) -> SimpleNamespace:
            nonlocal probe_calls
            probe_calls += 1
            return SimpleNamespace(returncode=1, stderr="Cannot load nvcuda.dll\nConversion failed!\n")

        ok1, reason1 = encoder._probe_hw_encoder("nvenc", run_cmd_fn=fake_probe_cmd)
        ok2, reason2 = encoder._probe_hw_encoder("nvenc", run_cmd_fn=fake_probe_cmd)
        assert (ok1, reason1) == (ok2, reason2)
        assert ok1 is False
        assert reason1 is not None and "nvcuda.dll" in reason1
        assert probe_calls == 1

        # Explicit probe_fn injection into resolve_video_encoder
        auto_nvenc = encoder.resolve_video_encoder("auto", probe_fn=lambda name: (True, None))
        assert auto_nvenc["name"] == "nvenc"
        assert auto_nvenc["codec"] == "h264_nvenc"
        auto_nvenc["args"].append("-mutated")
        assert "-mutated" not in encoder.VIDEO_ENCODER_PRESETS["nvenc"]["args"]

        auto_fallback = encoder.resolve_video_encoder("auto", probe_fn=lambda name: (False, "no hw"))
        assert auto_fallback["name"] == "x264"
        assert auto_fallback["fallback_reason"] == "no hw"

        with pytest.raises(ValueError, match="Unsupported video_encoder"):
            encoder.resolve_video_encoder("av1-unknown")

        with pytest.raises(ValueError, match="clean-only render cannot skip"):
            encoder.render_chunk_outputs(
                source_video=tmp_path / "src.mp4",
                mix_wav=tmp_path / "mix.wav",
                ass_path=None,
                chunk_dir=tmp_path,
                skip_clean=True,
            )

        # Runtime fallback from nvenc -> x264 during render_chunk_outputs when video_encoder="auto"
        ass_file = tmp_path / "subtitles.ass"
        ass_file.write_text("[Script Info]\n", encoding="utf-8")
        executed_cmds: list[list[str]] = []

        def flaky_nvenc_runner(cmd: list[str], **kwargs: object) -> None:
            executed_cmds.append(list(cmd))
            if "h264_nvenc" in cmd:
                raise RuntimeError("nvenc runtime init failed")

        def fake_resolver(req: str) -> dict[str, object]:
            if req == "auto":
                return {"name": "nvenc", "codec": "h264_nvenc", "args": ["-c:v", "h264_nvenc"]}
            return {"name": "x264", "codec": "libx264", "args": ["-c:v", "libx264"]}

        _, sub_mp4 = encoder.render_chunk_outputs(
            source_video=tmp_path / "full_source.mp4",
            mix_wav=tmp_path / "mix.wav",
            ass_path=ass_file,
            chunk_dir=tmp_path,
            skip_clean=True,
            video_encoder="auto",
            source_start_ms=2000,
            source_duration_ms=4000,
            max_height=1080,
            run_cmd_fn=flaky_nvenc_runner,
            resolve_encoder_fn=fake_resolver,
        )
        assert sub_mp4 == tmp_path / "output_dub_sub.mp4"
        assert len(executed_cmds) == 2
        assert "h264_nvenc" in executed_cmds[0]
        assert "libx264" in executed_cmds[1]
        vf_arg = executed_cmds[1][executed_cmds[1].index("-vf") + 1]
        assert "scale=" in vf_arg and "setpts=PTS-STARTPTS" in vf_arg
    finally:
        encoder._ENCODER_PROBE_CACHE.clear()
        encoder._ENCODER_PROBE_CACHE.update(snap_probe)
        encoder._ENCODER_RESOLVE_CACHE.clear()
        encoder._ENCODER_RESOLVE_CACHE.update(snap_resolve)


def test_review_template_rendering_and_special_characters(tmp_path: Path) -> None:
    tpl = review_report.load_review_template()
    assert "${rows_html}" in tpl
    assert "${human_warnings_html}" in tpl

    job_dir = tmp_path / "job_demo"
    chunk_dir = job_dir / "chunks" / "chunk_001"
    chunk_dir.mkdir(parents=True)
    full_source = job_dir / "full_source.mp4"
    full_source.write_bytes(b"mp4")
    sub_mp4 = chunk_dir / "output_dub_sub.mp4"
    bi_mp4 = chunk_dir / "output_dub_bilingual.mp4"
    sub_mp4.write_bytes(b"mp4")
    bi_mp4.write_bytes(b"mp4")

    fake_media = {
        "duration_ms": 2000,
        "video_duration_ms": 2000,
        "audio_duration_ms": 1980,
        "width": 1920,
        "height": 1080,
        "fps": 60.0,
    }
    cues = [
        {
            "id": 1,
            "sentence_id": 5,
            "group_index": 0,
            "group_size": 2,
            "start_ms": 0,
            "end_ms": 2000,
            "actual_start_ms": 50,
            "actual_end_ms": 1850,
            "base_window_ms": 2000,
            "allowed_window_ms": 2100,
            "final_tts_ms": 1800,
            "applied_tempo": 1.04,
            "boundary_slid_ms": -65,
            "text_en": "Build a $100 {SaaS} <script>alert(1)</script>!",
            "en_clean": "Build a $100 ${not_a_tpl_var} {SaaS} <script>alert(1)</script>!",
            "zh_draft": "花 $100 搭建初稿",
            "zh_initial": "花 $100 搭建润色稿",
            "final_zh": "花 $100 搭建 ${literal} {大括号} 终稿",
            "sync_status": "needs_review",
            "needs_review": True,
            "infeasible_reason": "rate_cap_exceeded",
        }
    ]
    report, review_path = review_report.verify_and_build_review_html(
        meta={"title": "Price $100 & {Curly} <Title>"},
        chunk={"chunk_id": "chunk_001", "title": "Part $1", "source_start_ms": 2000, "source_end_ms": 4000},
        glossary_data={
            "scope": "global_pass0",
            "frozen": True,
            "style": "专业技术",
            "glossary": {"SaaS": "SaaS"},
            "term_entries": {"SaaS": {"source": "SaaS", "target": "SaaS", "note": "软件即服务"}},
            "term_conflicts": [{"source": "SaaS", "canonical_target": "SaaS", "conflicting_target": "云服务"}],
        },
        synced_cues=cues,
        source_video=full_source,
        clean_mp4=chunk_dir / "output_dub_clean.mp4",
        sub_mp4=sub_mp4,
        bilingual_mp4=bi_mp4,
        chunk_dir=chunk_dir,
        bgm_mode="duck-original",
        voice="tech",
        asr_model="parakeet",
        bilingual=True,
        llm_usage={"total_calls": 4, "total_latency_s": 3.2, "by_tier": {"tier1": 3, "tier2": 1}},
        video_encoder={"name": "nvenc", "codec": "h264_nvenc"},
        audio_config={
            "preset": "subtle",
            "dub_weight": 1.0,
            "orig_weight": 0.14,
            "bgm_weight": 0.28,
            "duck_release_ms": 650,
            "orig_vocal_cut_db": -7.0,
            "target_lufs": -16.0,
        },
        ffprobe_fn=lambda _: dict(fake_media),
    )
    assert report["sync_metrics"]["needs_review_cues"] == 1
    assert report["sync_metrics"]["boundary_slid_cues"] == 1
    html_text = review_path.read_text(encoding="utf-8")
    assert "Price $100 &amp; {Curly} &lt;Title&gt;" in html_text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_text
    assert "<script>alert(1)</script>" not in html_text
    assert "${literal}" in html_text
    assert "../../full_source.mp4#t=2.000,4.000" in html_text
    assert "switchDubTrack('output_dub_bilingual.mp4','btnBilingual')" in html_text
    assert "待人工复核 (needs_review)" in html_text
    assert "滑界 -65ms" in html_text

    # Editable overrides loader handles dict wrapper & malformed items
    editable_file = chunk_dir / "cues_editable.json"
    editable_file.write_text(
        json.dumps(
            {
                "cues": [
                    {"id": "7", "zh": "  锁定人工稿  ", "human_locked": True},
                    {"id": "bad", "zh": "ignored"},
                    "not-a-dict",
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    overrides = review_report.load_editable_overrides(editable_file)
    assert list(overrides.keys()) == [7]
    assert overrides[7]["zh"] == "锁定人工稿"
    assert overrides[7]["locked"] is True


def test_render_compatibility_facade_honors_monkeypatches(tmp_path: Path) -> None:
    # 1. Patching render._probe_hw_encoder overrides resolve_video_encoder even if cache is warm
    with patch.object(render, "_probe_hw_encoder", return_value=(False, "patched no-gpu")) as mock_probe:
        resolved = render.resolve_video_encoder("auto")
    assert mock_probe.call_count == 1
    assert resolved["name"] == "x264"
    assert resolved["fallback_reason"] == "patched no-gpu"

    # 2. Patching render.run_cmd intercepts render.mix_audio and render.render_chunk_outputs
    with patch.object(render, "run_cmd") as mock_cmd:
        out_wav = render.mix_audio(
            source_video=tmp_path / "src.mp4",
            dub_master_wav=tmp_path / "dub.wav",
            out_wav=tmp_path / "mix.wav",
            bgm_mode="none",
        )
        assert out_wav == tmp_path / "mix.wav"
        assert mock_cmd.call_count == 1

    # 3. Patching render.ffprobe_media intercepts render.verify_and_build_review_html
    sub_mp4 = tmp_path / "output_dub_sub.mp4"
    sub_mp4.write_bytes(b"mp4")
    fake_info = {
        "duration_ms": 1200,
        "video_duration_ms": 1200,
        "audio_duration_ms": 1200,
        "width": 1280,
        "height": 720,
        "fps": 30.0,
    }
    with patch.object(render, "ffprobe_media", return_value=fake_info) as mock_probe_media:
        rep, rev_path = render.verify_and_build_review_html(
            meta={"title": "Facade Test"},
            chunk={"chunk_id": "chunk_000", "title": "Facade", "source_start_ms": 0, "source_end_ms": 1200},
            glossary_data={},
            synced_cues=[],
            source_video=sub_mp4,
            clean_mp4=sub_mp4,
            sub_mp4=sub_mp4,
            chunk_dir=tmp_path,
            bgm_mode="none",
            voice="tech",
            asr_model="parakeet",
        )
    assert mock_probe_media.call_count >= 2
    assert rep["media"]["resolution"] == "1280x720"
    assert rev_path.is_file()
