"""Public Job acceptance with real prep/translation/sync/rendering and fake external I/O."""

from collections import Counter
from functools import partial
from pathlib import Path
import json
import wave

import pytest

from yt2bili_proto.config import AudioMixConfig, LLMConfig
from yt2bili_proto.pipeline import PipelineDependencies, runner
from yt2bili_proto.dubbing import sync_cues_and_assemble, SyncRewriteHooks
from yt2bili_proto.rendering.review_report import verify_and_build_review_html
from yt2bili_proto.translation.semantic import review_cues
from yt2bili_proto.source_captions import RawSourceCaption
from yt2bili_proto.utils import read_json, write_json
from test_pipeline_deps_and_cli import _make_job, _run_all_args
from test_dubbing_subpackage import InMemoryTTSAdapter


TEXT = "We demonstrate the new compiler today"
ZH = "今天演示新的编译器。"
CFG = LLMConfig(base_url="https://synthetic.invalid/v1", model="synthetic", api_key="")


class Transport:
    def __init__(self): self.calls = []
    def complete(self, prompt, **kw):
        self.calls.append((prompt, kw))
        if kw["stage"] == "semantic_review":
            return json.dumps({"groups": [{"group_id": g["group_id"], "draft_hash": g["draft_hash"],
                "status": "pass", "reason": "Synthetic source-bound judge", "corrections": []}
                for g in json.loads(prompt)["groups"]]})
        if kw["stage"] == "glossary_pass0_global":
            candidates = json.loads(prompt.split("全片候选词：\n", 1)[1])
            return json.dumps({"video_premise": "The source demonstrates a compiler workflow.", "decisions": [
                {"candidate_id": c["candidate_id"], "source": c["term"], "action": "ignore", "target": "",
                 "aliases": [], "note": "", "status": "confirmed"} for c in candidates]})
        if kw["stage"] == "translate_budgeted":
            cues = json.loads(prompt.split("输入：\n", 1)[1])
            return json.dumps({"new_terms": {}, "summary": "A compiler is demonstrated.", "cues": [
                {"id": c["id"], "en": c["en"], "zh": ZH} for c in cues]})
        raise AssertionError("Unexpected external model stage " + kw["stage"])


class Fetcher:
    def __init__(self, count, mode="manual"):
        self.count, self.mode, self.calls = count, mode, []
        self.text = "We demonstrate the new transpiler today."
    def fetch(self, source, **kw):
        self.calls.append((source, kw))
        if self.mode == "failed": raise TimeoutError("signed secret URL must not leak")
        if self.mode == "missing": return None
        if self.mode == "malformed": return RawSourceCaption("{broken", "en", "manual", "json3")
        text = "An entirely different song plays during this film." if self.mode == "rejected" else self.text
        return RawSourceCaption(json.dumps({"events": [{"tStartMs": i * 5000 + (600 if self.mode == "shift" else 0),
            "dDurationMs": 600 if self.mode == "sparse" else 2900, "segs": [{"utf8": text}]} for i in range(self.count)]}),
            "zh" if self.mode == "language" else "en", "auto" if self.mode == "auto" else "manual", "json3", "platform")


def job_fixture(tmp_path, count=1, mode="manual", url=False):
    jobs, job, meta, chunks = _make_job(tmp_path, num_chunks=count)
    source = Path(meta["source"])
    source.write_bytes(b"synthetic-video" * 20000)
    if url:
        meta.update(source_type="url", source="https://example.invalid/video")
        (job / "full_source.mp4").write_bytes(source.read_bytes())
    write_json(job / "meta.json", meta)
    write_json(job / "glossary.json", {"glossary": {}, "frozen": True})
    calls = Counter()
    transport, fetcher = Transport(), Fetcher(count, mode)
    adapter = InMemoryTTSAdapter({ZH: 2700})

    def probe(path):
        # Media adapter only; none of these bytes represent real platform media.
        duration = count * 5000 if Path(path).name in (source.name, "full_source.mp4") else 5000
        return dict(duration_ms=duration, video_duration_ms=duration, audio_duration_ms=duration,
                    width=1280, height=720, fps=30, has_video=True, has_audio=True)
    def extract(source, out, **kw):
        calls["extract"] += 1
        with wave.open(str(out), "wb") as f:
            f.setnchannels(1); f.setsampwidth(2); f.setframerate(16000); f.writeframes(b"\0\0" * 80000)
        return out
    def asr(wav, out, **kw):
        calls["asr"] += 1
        data = {"provider": "synthetic", "words": [{"word": w, "start_ms": i * 500,
            "end_ms": i * 500 + 400, "prob": 1.0} for i, w in enumerate(TEXT.split())]}
        write_json(out, data)
        return data
    def sync(cues, **kw):
        calls["sync"] += 1
        kw.pop("timing_rewriter", None)
        return sync_cues_and_assemble(cues, **kw, tts_adapter=adapter, max_rewrites=0,
            rewrite_hooks=SyncRewriteHooks(review_cues=partial(review_cues, llm_client=transport)))
    def mix(**kw):
        calls["mix"] += 1
        kw["out_wav"].write_bytes(kw["dub_master_wav"].read_bytes()); return kw["out_wav"]
    def render(**kw):
        calls["encode"] += 1
        path = kw["chunk_dir"] / kw.get("sub_filename", "output_dub_sub.mp4")
        path.write_bytes(b"encoded" * 20000)
        return kw["chunk_dir"] / "output_dub_clean.mp4", path
    deps = PipelineDependencies(log=lambda msg: None, source_caption_fetcher=fetcher, llm_transport=transport,
        resolve_cli_llm_configs=lambda args: (CFG, CFG, CFG), ffprobe_media=probe,
        extract_audio_16k=extract, extract_chunk_audio_from_full=lambda source, chunk, out: extract(source, out), transcribe_chunk_auto=asr,
        detect_bgm_profile=lambda *a, **k: {"recommended_mode": "none"}, sync_cues_and_assemble=sync,
        mix_audio=mix, render_chunk_outputs=render, resolve_video_encoder=lambda name: {"name": "x264", "codec": "libx264"},
        verify_and_build_review_html=lambda **kw: verify_and_build_review_html(**kw, ffprobe_fn=probe))
    args = _run_all_args(jobs, job.name, force_rerun=False, no_prefetch=True,
                         no_global_glossary_pass=True, bgm_mode="none")
    return args, job, calls, transport, fetcher, adapter, deps


def run(args, deps):
    return runner.cmd_run_all(args, audio_config=AudioMixConfig(bgm_mode="none"), deps=deps)


@pytest.mark.parametrize("mode", ["manual", "auto", "missing", "failed", "rejected", "malformed", "language", "shift", "sparse"])
@pytest.mark.parametrize("url", [False, True])
def test_public_jobs_caption_status_trust_and_first_premise(tmp_path, mode, url):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path, mode=mode, url=url)
    result = run(args, deps)
    assert result["ok"]
    status = read_json(job / "chunks/chunk_000/source_caption_audit.json")["status"]
    assert status == {"manual": "verified_manual", "auto": "verified_auto", "missing": "missing",
                      "failed": "fetch_failed", "rejected": "rejected_low_alignment", "malformed": "rejected_malformed",
                      "language": "rejected_language", "shift": "rejected_low_alignment", "sparse": "rejected_low_coverage"}[mode]
    assert read_json(job / "source_caption_audit.json")["status"] == status
    cues = read_json(job / "chunks/chunk_000/cues.json")
    target = next(json.loads(p.split("输入：\n", 1)[1])[0] for p, k in transport.calls if k["stage"] == "translate_budgeted")
    assert ("ref_en" in target) == (mode == "manual")
    assert bool(cues[0]["confirmed_source_evidence"]) == (mode == "manual")
    assert "Demo Title" in next(p for p, k in transport.calls if k["stage"] == "translate_budgeted")
    assert len(fetcher.calls) == 1
    assert adapter.calls
    assert "signed secret" not in (job / "source_caption_track.json").read_text()
    assert [w["word"] for c in cues for w in c["words"]] == TEXT.split()


def test_public_resume_caption_changes_invalidate_cues_without_rerunning_asr(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    before = dict(calls); model_calls = len(transport.calls)
    run(args, deps)
    assert calls["asr"] == before["asr"]
    assert calls["sync"] == before["sync"]
    assert len(transport.calls) == model_calls
    old = read_json(job / "chunks/chunk_000/cues.json")[0]["source_caption_digest"]
    fetcher.mode = "auto"
    run(args, deps)
    assert calls["asr"] == before["asr"]
    assert calls["sync"] > before["sync"]
    assert read_json(job / "chunks/chunk_000/cues.json")[0]["confirmed_source_evidence"] == []
    fetcher.text = "We demonstrate another useful compiler today."
    run(args, deps)
    assert read_json(job / "chunks/chunk_000/cues.json")[0]["source_caption_digest"] != old


def test_public_caption_resume_retires_stale_agent_repair_without_reusing_acceptance(tmp_path):
    from yt2bili_proto.quality.repair import prepare_repair, import_repair
    from test_agent_repair_interface import response
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    chunk = job / "chunks/chunk_000"
    import_repair(job, "chunk_000", response(prepare_repair(job, "chunk_000")))
    fetcher.mode = "auto"
    assert run(args, deps)["ok"]
    assert prepare_repair(job, "chunk_000")["groups"]
    assert not (chunk / "agent_repair.json").exists()
    assert len(list(chunk.glob("agent_repair.superseded.*.json"))) == 1
    assert all((c.get("semantic_review") or {}).get("judgment_basis")
        != "agent_attestation_with_validated_response_binding" for c in read_json(chunk / "synced_cues.json"))


def test_public_layout_only_keeps_translation_tts_audio(tmp_path, monkeypatch):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    before = dict(calls); tts_calls = len(adapter.calls); llm_calls = len(transport.calls)
    audio = (job / "chunks/chunk_000/dub_master.wav").read_bytes()
    monkeypatch.setenv("YT2BILI_SUBTITLE_READING_CPS", "5")
    args._runtime_config = None
    run(args, deps)
    assert calls["sync"] == before["sync"]
    assert calls["mix"] == before["mix"]
    assert calls["encode"] > before["encode"]
    assert len(adapter.calls) == tts_calls and len(transport.calls) == llm_calls
    assert (job / "chunks/chunk_000/dub_master.wav").read_bytes() == audio


def test_pass0_seeds_before_first_chunk_and_reads_chunk_local_captions(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path, count=2)
    args.no_global_glossary_pass = False
    run(args, deps)
    stages = [k["stage"] for p, k in transport.calls]
    assert stages.count("glossary_pass0_global") >= 1
    first = next(p for p, k in transport.calls if k["stage"] == "translate_budgeted")
    assert "The source demonstrates a compiler workflow." in first
    assert len(fetcher.calls) == 1
    second = read_json(job / "chunks/chunk_001/cues.json")[0]
    assert second["source_caption_references"][0]["start_ms"] == 0
    assert second["source_caption_references"][0]["confirmed"] is True
    asr_calls = calls["asr"]
    llm_count = sum(k["stage"] == "translate_budgeted" for p, k in transport.calls)
    run(args, deps)
    assert calls["asr"] == asr_calls
    assert sum(k["stage"] == "translate_budgeted" for p, k in transport.calls) == llm_count


def test_explicit_local_sidecar_config_default_auto_and_plan_flags(tmp_path):
    from yt2bili_proto import cli
    from yt2bili_proto.config import load_app_config
    from yt2bili_proto.source_captions import DefaultSourceCaptionFetcher
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    sidecar = tmp_path / "source.srt"
    sidecar.write_text("1\n00:00:00,000 --> 00:00:02,900\nWe demonstrate the new compiler today.\n", encoding="utf-8")
    config = tmp_path / "test.toml"
    config.write_text('[source_caption]\nsidecar = "source.srt"\n', encoding="utf-8")
    assert load_app_config(config).source_caption.provenance == "auto"
    args.config = str(config)
    deps.source_caption_fetcher = DefaultSourceCaptionFetcher(lambda *a, **k: pytest.fail("local caption must not launch a command"))
    run(args, deps)
    assert read_json(job / "chunks/chunk_000/source_caption_audit.json")["status"] == "verified_auto"
    parsed = cli._build_parser().parse_args(["plan", "local.mp4", "--job", "demo", "--source-caption", str(sidecar)])
    assert parsed.caption_provenance is None
    parsed = cli._build_parser().parse_args(["run-chunk", "--job", "demo", "--source-caption", str(sidecar), "--caption-provenance", "manual"])
    assert parsed.caption_provenance == "manual"


def test_missing_caption_artifact_and_source_word_artifact_recover(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    before = calls["asr"]
    (job / "source_caption_track.json").unlink()
    run(args, deps)
    assert (job / "source_caption_track.json").exists()
    assert calls["asr"] == before
    (job / "chunks/chunk_000/asr_words.json").unlink()
    run(args, deps)
    assert calls["asr"] > before
    assert read_json(job / "chunks/chunk_000/cues.json")[0]["confirmed_source_evidence"]


def test_audit_policy_only_revalidation_retains_media(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    before = dict(calls); tts = len(adapter.calls)
    policy = deps.audit_policy_version()
    deps.audit_policy_version = lambda: policy + "/audit-test-bump"
    run(args, deps)
    assert calls == before
    assert len(adapter.calls) == tts
    identities = read_json(job / "job_manifest.json")["chunk_identities"]["chunk_000"]
    assert identities["audit_policy_version"].endswith("audit-test-bump")


def test_caption_policy_change_invalidates_cue_stage_and_human_lock_survives(tmp_path, monkeypatch):
    from yt2bili_proto.pipeline import captions
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    cd = job / "chunks/chunk_000"
    editable = read_json(cd / "cues_editable.json")
    editable[0].update(zh="这是人工确认的配音。", human_locked=True)
    write_json(cd / "cues_editable.json", editable)
    before_asr = calls["asr"]
    monkeypatch.setattr(captions, "CAPTION_POLICY", captions.CAPTION_POLICY + "-test-bump")
    run(args, deps)
    assert calls["asr"] == before_asr
    assert read_json(cd / "synced_cues.json")[0]["final_zh"] == "这是人工确认的配音。"
    config = read_json(job / "job_manifest.json")["stages"]["chunk_000:S5"]["metadata"]["config"]
    assert config["source_caption_identity"] == read_json(job / "source_caption_track.json")["identity"]


def test_premise_change_invalidates_translation_without_retranscribing(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    state = read_json(job / "story_state.json")
    state.update(opening_premise="Changed source-grounded context", premise="Changed source-grounded context")
    write_json(job / "story_state.json", state)
    previous = sum(k["stage"] == "translate_budgeted" for p, k in transport.calls)
    asr_count = calls["asr"]
    run(args, deps)
    assert calls["asr"] == asr_count
    assert sum(k["stage"] == "translate_budgeted" for p, k in transport.calls) > previous


def test_public_caption_audit_missing_and_malformed_snapshot_recover(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path)
    run(args, deps)
    (job / "chunks/chunk_000/source_caption_audit.json").unlink()
    (job / "source_caption_track.json").write_text("{broken", encoding="utf-8")
    before = calls["asr"]
    run(args, deps)
    assert read_json(job / "chunks/chunk_000/source_caption_audit.json")["status"] == "verified_manual"
    assert calls["asr"] == before


def test_public_url_native_track_selection_excludes_tlang(tmp_path):
    from types import SimpleNamespace
    from yt2bili_proto.source_captions import DefaultSourceCaptionFetcher
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path, url=True)
    external = []
    def command(argv, **kw):
        external.append(argv)
        if argv[0] == "yt-dlp":
            return SimpleNamespace(stdout=json.dumps({"subtitles": {"zh": [{"ext": "json3", "url": "https://invalid/chinese"}]},
                "automatic_captions": {"en": [{"ext": "json3", "url": "https://invalid/translated?lang=fr&tlang=en"},
                                             {"ext": "json3", "url": "https://invalid/native?lang=en&token=secret"}]}}))
        path = Path(argv[argv.index("--output") + 1])
        path.write_text(RawSourceCaption(
            json.dumps({"events": [{"tStartMs": 0, "dDurationMs": 2900, "segs": [{"utf8": TEXT + "."}]}]}),
            "en", "auto", "json3").content, encoding="utf-8")
        return SimpleNamespace(stdout="")
    deps.source_caption_fetcher = DefaultSourceCaptionFetcher(command)
    run(args, deps)
    assert external[-1][-1].startswith("https://invalid/native")
    assert read_json(job / "chunks/chunk_000/source_caption_audit.json")["status"] == "verified_auto"
    assert "token" not in (job / "source_caption_track.json").read_text()


def test_public_group_safe_lookahead_last_empty(tmp_path):
    args, job, calls, transport, fetcher, adapter, deps = job_fixture(tmp_path, mode="missing")
    def multiple_asr(wav, out, **kw):
        words = []
        for base in (0, 1700, 3400):
            words.extend({"word": w, "start_ms": base + i * 100, "end_ms": base + i * 100 + 90, "prob": 1.0}
                         for i, w in enumerate((TEXT + ".").split()))
        data = {"provider": "synthetic", "words": words}
        write_json(out, data); return data
    deps.transcribe_chunk_auto = multiple_asr
    adapter.durations_ms[ZH] = 580
    from yt2bili_proto.translation.tier1 import translate_cues_in_blocks
    deps.translate_cues_in_blocks = partial(translate_cues_in_blocks, block_size=1)
    run(args, deps)
    prompts = [p for p, k in transport.calls if k["stage"] == "translate_budgeted"]
    contexts = [json.loads(p.split("只读后文 context_only，不输出或翻译：\n", 1)[1].split("\n\n输入：", 1)[0]) for p in prompts]
    assert len(prompts) == 3
    assert [c["id"] for c in contexts[0]] == [2, 3]
    assert contexts[-1] == []
    assert [c["id"] for c in read_json(job / "chunks/chunk_000/translated_cues.json")["cues"]] == [1, 2, 3]
