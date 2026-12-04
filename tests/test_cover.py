"""Cover file contracts, real image production, and deterministic local gates."""

from __future__ import annotations

import builtins
import importlib.util
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from yt2bili_proto.cover import (
    CoverBackendUnavailableError, CoverBuilderRegistry, CoverBuildResult, CoverManifest,
    CoverPostGate, CoverSpec, CoverValidationError, ExternalGenCoverAdapter, FrameCandidate,
    HtmlPlaywrightCoverBuilder, KeyframeSampler, PillowTemplateCoverBuilder, format_timestamp,
    pick_timestamps, read_cover_manifest, read_cover_spec, render_html,
    write_cover_manifest, write_cover_spec,
)
from yt2bili_proto.cover.builders import require_pillow
from yt2bili_proto.cover.gate import MAX_COVER_BYTES
from yt2bili_proto.cover.spec import TEMPLATES, read_json, write_json_atomic


PILLOW_INSTALLED = importlib.util.find_spec("PIL") is not None


@pytest.fixture
def pil():
    if not PILLOW_INSTALLED:
        pytest.skip("Image tests require Pillow; install Pillow in the verification environment")
    return require_pillow()


@pytest.fixture
def image_factory(tmp_path, pil):
    Image, _, _, _ = pil

    def create(name="cover.jpg", size=(1920, 1080), mode="RGB", image_format=None):
        path = tmp_path / name
        Image.new(mode, size).save(path, format=image_format)
        return path

    return create


@pytest.fixture
def spec():
    return CoverSpec(headline="中文与 Latin API：清晰封面", subheadline="生产与发布", badge_text="技术")


def build_result(path, *, width=1920, height=1080, backend="pillow_template", **kwargs):
    bounds = {
        "headline": (width / 8, 200, width * 7 / 8, 400),
        "subheadline": (width / 8, 440, width * 7 / 8, 500),
        "badge_text": (width / 8, 100, width / 8 + 100, 160),
    }
    return CoverBuildResult(path, backend, width=width, height=height, text_bounds_px=bounds, **kwargs)


def test_contract_roundtrip_and_manifest(tmp_path, spec):
    spec = replace(spec, source_frame=Path("frames/候选.jpg"))
    spec_path = write_cover_spec(tmp_path / "cover_spec.json", spec)
    loaded = read_cover_spec(spec_path)
    assert loaded.to_dict() == spec.to_dict()
    result = build_result(tmp_path / "cover.jpg")
    assert CoverBuildResult.from_dict(result.to_dict()) == result
    result.write(tmp_path / "cover_result.json")
    assert CoverBuildResult.read(tmp_path / "cover_result.json") == result
    manifest = CoverManifest(loaded, result, gate={"ok": True, "violations": []})
    path = write_cover_manifest(tmp_path / "cover_manifest.json", manifest)
    assert read_cover_manifest(path) == manifest
    assert "中文" in spec_path.read_text(encoding="utf-8")
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("values", [
    {"schema_version": True}, {"schema_version": 2}, {"schema_version": "1"},
    {"backend": "Invalid-Backend"}, {"backend": None}, {"template": "unknown"},
    {"template": []}, {"headline": None}, {"headline": ""}, {"headline": "x" * 241},
    {"subheadline": "x" * 401}, {"badge_text": "x" * 81}, {"subheadline": "bad\0text"},
    {"accent_color": "red"}, {"accent_color": "#fff"}, {"accent_color": None},
    {"safe_center_4_3": "true"}, {"safe_center_4_3": 1}, {"overlay_text_on_external": "false"},
    {"source_frame": 4}, {"external_image_path": ""}, {"output_path": ""},
    {"output_path": "cover.webp"}, {"output_path": "bad\0.jpg"},
    {"backend": "external_gen", "external_image_path": None},
])
def test_spec_rejects_invalid_fields(spec, values):
    with pytest.raises(CoverValidationError):
        replace(spec, **values)


def test_external_text_free_spec_and_required_overlay_headline():
    assert CoverSpec(backend="external_gen", external_image_path="art.png").headline == ""
    with pytest.raises(CoverValidationError, match="headline"):
        CoverSpec(backend="external_gen", external_image_path="art.png", overlay_text_on_external=True)


def test_json_rejects_unknown_missing_duplicate_and_nonfinite(tmp_path, spec):
    with pytest.raises(CoverValidationError, match="Unknown"):
        CoverSpec.from_dict({**spec.to_dict(), "typo": True})
    with pytest.raises(CoverValidationError, match="schema_version"):
        CoverSpec.from_dict({"headline": "text"})
    with pytest.raises(CoverValidationError):
        CoverSpec.from_dict([])
    for document in ('{"schema_version":1,"schema_version":2}', '{"value":NaN}', '{broken'):
        path = tmp_path / "bad.json"
        path.write_text(document, encoding="utf-8")
        with pytest.raises(CoverValidationError):
            read_json(path)
    with pytest.raises(CoverValidationError):
        write_json_atomic(tmp_path / "bad.json", {"value": float("inf")})
    with pytest.raises(CoverValidationError):
        write_json_atomic(tmp_path / "bad.json", {"value": Path("not_json")})


def test_atomic_failure_preserves_previous_contract(tmp_path, monkeypatch):
    path = write_json_atomic(tmp_path / "cover_spec.json", {"old": True})
    monkeypatch.setattr("yt2bili_proto.cover.spec.os.replace", lambda *args: (_ for _ in ()).throw(OSError("busy")))
    with pytest.raises(OSError):
        write_json_atomic(path, {"new": True})
    assert read_json(path) == {"old": True}
    assert not list(tmp_path.glob("*.tmp"))


def test_atomic_concurrent_writes_produce_one_complete_document(tmp_path):
    path = tmp_path / "cover_manifest.json"
    documents = [{"writer": index, "text": "封面" * 100} for index in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda value: write_json_atomic(path, value), documents))
    assert read_json(path) in documents
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("values", [
    {"width": True}, {"height": 0}, {"backend": "BAD"}, {"template": "bad"},
    {"output_path": None}, {"text_bounds_px": []}, {"text_bounds_px": {"other": [0, 0, 1, 1]}},
    {"text_bounds_px": {"headline": [0, 0, 1]}},
    {"text_bounds_px": {"headline": [0, 0, float("nan"), 1]}},
    {"text_bounds_px": {"headline": [2, 0, 1, 1]}}, {"warnings": "warning"},
    {"warnings": [None]}, {"metadata": {"bad": float("inf")}},
])
def test_result_validation(values):
    with pytest.raises(CoverValidationError):
        CoverBuildResult(**{"output_path": "cover.jpg", "backend": "pillow_template", **values})


def test_manifest_validation(spec):
    result = build_result(Path("cover.jpg"))
    for kwargs in ({"schema_version": True}, {"spec": {}}, {"gate": []}, {"result": replace(result, backend="external_gen")}):
        with pytest.raises(CoverValidationError):
            CoverManifest(**{"spec": spec, "result": result, **kwargs})
    with pytest.raises(CoverValidationError):
        CoverManifest.from_dict({"schema_version": 1})
    with pytest.raises(CoverValidationError):
        CoverBuildResult.from_dict({"backend": "pillow_template"})
    assert CoverManifest(replace(spec, backend="html_playwright"), result).result == result


def test_uniform_selection_is_deterministic_and_uses_interval_midpoints():
    assert pick_timestamps(120_000) == [15_000, 45_000, 75_000, 105_000]
    assert KeyframeSampler.pick_timestamps(120_000) == pick_timestamps(120_000)
    assert pick_timestamps(3, count=4) == [0, 1, 2]
    assert pick_timestamps(1, count=4) == [0]


def test_chapter_priority_deduplication_and_uniform_fill():
    assert pick_timestamps(120_000, strategy="chapter_peaks", chapter_peaks=[95_000, 10_000, 10_000]) == [10_000, 15_000, 45_000, 95_000]
    assert pick_timestamps(120_000, strategy="chapter_peaks") == pick_timestamps(120_000)


def test_scene_contrast_ranking_ties_and_missing_score_fill():
    scenes = [(90_000, 2.0), (30_000, 2.0), (10_000, 0.2), (10_000, 4.0)]
    assert pick_timestamps(120_000, count=2, strategy="scene_high_contrast", scene_scores=scenes) == [10_000, 30_000]
    assert pick_timestamps(120_000, strategy="scene_high_contrast", scene_scores=[(95_000, 1.0)]) == [15_000, 45_000, 75_000, 95_000]


@pytest.mark.parametrize("kwargs", [
    {"duration_ms": 0}, {"duration_ms": True}, {"duration_ms": 3.5},
    {"count": 0}, {"count": True}, {"count": 1001}, {"strategy": "random"},
    {"strategy": "chapter_peaks", "chapter_peaks": [-1]},
    {"strategy": "chapter_peaks", "chapter_peaks": [120_000]},
    {"strategy": "scene_high_contrast", "scene_scores": [(1, float("nan"))]},
    {"strategy": "scene_high_contrast", "scene_scores": [(1, -1)]},
    {"strategy": "scene_high_contrast", "scene_scores": [(True, 1)]},
])
def test_invalid_timestamp_choices(kwargs):
    with pytest.raises(CoverValidationError):
        pick_timestamps(**{"duration_ms": 120_000, **kwargs})


def test_timestamp_and_candidate_labels():
    assert format_timestamp(95_999) == "01:35"
    assert format_timestamp(3_600_000) == "60:00"
    assert FrameCandidate(1, Path("frame.jpg"), 95_000).label == "#1  01:35"
    assert "YouTube original" in FrameCandidate(2, Path("thumb.jpg"), None).label
    with pytest.raises(CoverValidationError):
        format_timestamp(-1)
    with pytest.raises(CoverValidationError):
        FrameCandidate(0, Path("frame.jpg"), 0)


def test_ffmpeg_invocation_and_thumbnail_copy(tmp_path, image_factory, monkeypatch):
    video = tmp_path / "video.mp4"
    video.touch()
    thumb = image_factory("original.jpg", size=(320, 180))
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        shutil.copy2(thumb, argv[-1])
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("yt2bili_proto.cover.sampler.subprocess.run", run)
    work = tmp_path / "job"
    sampler = KeyframeSampler(ffmpeg="test-ffmpeg")
    candidates = sampler.sample(video, work, duration_ms=10_000, count=2, original_thumbnail=thumb)
    assert [candidate.candidate_id for candidate in candidates] == [1, 2, 3]
    assert [candidate.timestamp_ms for candidate in candidates] == [None, 2500, 7500]
    assert candidates[0].path.read_bytes() == thumb.read_bytes()
    argv, options = calls[0]
    assert argv[0] == "test-ffmpeg" and argv[argv.index("-ss") + 1] == "2.500"
    assert argv[argv.index("-frames:v") + 1] == "1"
    assert argv[argv.index("-q:v") + 1] == "2"
    assert options["timeout"] == 60
    assert not list(work.glob("*.extracting.jpg"))
    sampler.sample(video, work, duration_ms=10_000, count=1, original_thumbnail=candidates[0].path)


@pytest.mark.parametrize("failure", ["missing_tool", "nonzero", "empty", "timeout"])
def test_ffmpeg_failures_do_not_replace_old_candidate(tmp_path, monkeypatch, failure):
    video = tmp_path / "source.mp4"
    video.touch()
    output = tmp_path / "candidate.jpg"
    output.write_bytes(b"previous candidate")

    def run(argv, **kwargs):
        if failure == "missing_tool":
            raise FileNotFoundError("ffmpeg")
        if failure == "timeout":
            raise subprocess.TimeoutExpired(argv, 60)
        if failure == "nonzero":
            Path(argv[-1]).write_bytes(b"partial")
            return SimpleNamespace(returncode=1, stderr="cannot decode")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr("yt2bili_proto.cover.sampler.subprocess.run", run)
    error = CoverBackendUnavailableError if failure == "missing_tool" else subprocess.TimeoutExpired if failure == "timeout" else RuntimeError
    with pytest.raises(error):
        KeyframeSampler().extract_frame(video, 0, output)
    assert output.read_bytes() == b"previous candidate"
    assert not list(tmp_path.glob("*.extracting.jpg"))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_real_ffmpeg_frame_extraction(tmp_path, pil):
    video = tmp_path / "synthetic.mp4"
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i",
        "color=c=red:s=320x180:d=1", "-c:v", "mpeg4", str(video),
    ], check=True, capture_output=True, timeout=30)
    frame = KeyframeSampler().extract_frame(video, 500, tmp_path / "frame.jpg")
    with pil[0].open(frame) as image:
        assert image.format == "JPEG" and image.size == (320, 180)
        assert image.getpixel((160, 90))[0] > 200


@pytest.mark.parametrize("columns,count", [(2, 4), (3, 5)])
def test_labeled_contact_sheet_layout(tmp_path, image_factory, pil, columns, count, monkeypatch):
    candidates = [FrameCandidate(i + 1, image_factory(f"frame{i}.jpg", (320, 180)), 95_000 + i * 1000) for i in range(count)]
    labels = []
    font_sizes = []
    original = pil[1].ImageDraw.text

    def text(self, position, value, **kwargs):
        labels.append((position, value))
        font_sizes.append(kwargs["font"].size)
        return original(self, position, value, **kwargs)

    monkeypatch.setattr(pil[1].ImageDraw, "text", text)
    path = KeyframeSampler.build_contact_sheet(candidates, tmp_path / "cover_grid.jpg", columns=columns)
    with pil[0].open(path) as image:
        assert image.size == (columns * 640, 2 * 408) and image.format == "JPEG"
    assert [value for _, value in labels] == [candidate.label for candidate in candidates]
    assert labels[0][1] == "#1  01:35"
    assert labels[-1][0][1] == 778
    assert min(font_sizes) >= 24


def test_contact_sheet_invalid_inputs(tmp_path, image_factory):
    candidate = FrameCandidate(1, image_factory(), 0)
    for values in ({"candidates": []}, {"columns": 0}, {"tile_size": (20, 20)}, {"candidates": [candidate, candidate]}):
        with pytest.raises(CoverValidationError):
            KeyframeSampler.build_contact_sheet(**{"candidates": [candidate], "output_path": tmp_path / "grid.jpg", **values})


@pytest.mark.parametrize("template", sorted(TEMPLATES))
@pytest.mark.parametrize("extension", ["jpg", "png"])
def test_pillow_real_cover_passes_gate(tmp_path, image_factory, spec, pil, template, extension):
    background = image_factory("source.png", (800, 1200))
    spec = replace(spec, source_frame=background.name, template=template, output_path=f"result.{extension}")
    result = PillowTemplateCoverBuilder().build(spec, tmp_path)
    with pil[0].open(result.output_path) as image:
        assert image.size == (1920, 1080) and image.mode == "RGB"
        assert len(image.getcolors(maxcolors=1_000_000)) > 1
    assert set(result.text_bounds_px) == {"headline", "subheadline", "badge_text"}
    for x, y, x2, y2 in result.text_bounds_px.values():
        assert 240 <= x < x2 <= 1680 and 0 <= y < y2 <= 1080
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert gate.ok and gate.violations == ()
    assert "cjk_font_unavailable_install_noto_sans_cjk" not in gate.warnings or sys.platform != "win32"
    manifest = CoverManifest(spec, result, gate=gate.to_dict())
    manifest.write(tmp_path / "cover_manifest.json")
    assert CoverManifest.read(tmp_path / "cover_manifest.json").gate["ok"]


def test_long_mixed_text_wraps_within_measured_bounds(tmp_path, spec, pil):
    spec = replace(spec, template="quote_portrait_split", headline="长标题 中文 API Python " * 12, subheadline="Supercalifragilistic" * 15, badge_text="跨语言技术研究")
    result = PillowTemplateCoverBuilder().build(spec, tmp_path)
    assert CoverPostGate().check(spec, result, work_dir=tmp_path).ok
    assert result.text_bounds_px["headline"][3] - result.text_bounds_px["headline"][1] > 94


def test_pillow_rejects_text_that_cannot_fit_and_reports_missing_cjk_font(tmp_path, spec, pil, monkeypatch):
    import yt2bili_proto.cover.builders as builders

    with pytest.raises(CoverValidationError, match="shorten the text"):
        PillowTemplateCoverBuilder().build(replace(spec, headline="A\n" * 120), tmp_path)
    original = builders._font
    monkeypatch.setattr(builders, "_font", lambda size, bold: (original(size, bold=bold)[0], False))
    result = PillowTemplateCoverBuilder().build(spec, tmp_path)
    assert "cjk_font_unavailable_install_noto_sans_cjk" in result.warnings
    assert CoverPostGate().check(spec, result, work_dir=tmp_path).ok


@pytest.mark.parametrize("template", sorted(TEMPLATES))
def test_html_is_pure_deterministic_escaped_and_safe(spec, template):
    spec = replace(spec, backend="html_playwright", template=template, headline='<script>alert("x")</script> & 中文', source_frame="frame & space.jpg")
    document = render_html(spec)
    assert document == HtmlPlaywrightCoverBuilder.render_html(spec)
    assert "width:1920px;height:1080px" in document
    assert "left:240px;right:240px" in document
    assert all(font in document for font in ("Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "sans-serif"))
    assert template in document and "&lt;script&gt;" in document
    assert '<script>alert("x")' not in document
    assert "frame%20%26%20space.jpg" in document


def install_mock_playwright(monkeypatch, pil, *, failure=None):
    events = []

    class BrowserError(Exception):
        pass

    class Page:
        def goto(self, url, **options):
            events.append(("goto", url, options))

        def evaluate(self, script):
            if failure == "evaluate":
                raise BrowserError("image failed")
            if "Object.fromEntries" in script:
                return {"headline": [304, 560, 1500, 750], "subheadline": [304, 850, 1000, 920], "badge_text": [332, 450, 430, 490]}
            assert "document.fonts.ready" in script and "image.decode()" in script

        def screenshot(self, **options):
            events.append(("screenshot", options))
            pil[0].new("RGB", (1920, 1080)).save(options["path"])

    class Browser:
        def new_page(self, **options):
            events.append(("new_page", options))
            return Page()

        def close(self):
            events.append(("close",))

    class Chromium:
        def launch(self, **options):
            events.append(("launch", options))
            if failure == "launch":
                raise BrowserError("browser executable missing")
            return Browser()

    class PlaywrightContext:
        def __enter__(self):
            return SimpleNamespace(chromium=Chromium())

        def __exit__(self, *args):
            return False

    package = ModuleType("playwright")
    package.__path__ = []
    api = ModuleType("playwright.sync_api")
    api.Error = BrowserError
    api.sync_playwright = PlaywrightContext
    monkeypatch.setitem(sys.modules, "playwright", package)
    monkeypatch.setitem(sys.modules, "playwright.sync_api", api)
    return events


def test_html_mocked_playwright_screenshot_and_dom_bounds(tmp_path, spec, pil, monkeypatch):
    events = install_mock_playwright(monkeypatch, pil)
    spec = replace(spec, backend="html_playwright")
    result = HtmlPlaywrightCoverBuilder().build(spec, tmp_path)
    assert result.backend == "html_playwright" and result.metadata["text_bounds_source"] == "browser_dom_ranges"
    assert result.text_bounds_px["headline"] == (304, 560, 1500, 750)
    assert ("new_page", {"viewport": {"width": 1920, "height": 1080}, "device_scale_factor": 1}) in events
    assert events[-1] == ("close",)
    assert events[2][1].startswith("file://")
    assert CoverPostGate().check(spec, result, work_dir=tmp_path).ok


@pytest.mark.parametrize("failure", ["launch", "evaluate"])
def test_html_chromium_unavailable_and_explicit_pillow_fallback(tmp_path, spec, pil, monkeypatch, failure):
    events = install_mock_playwright(monkeypatch, pil, failure=failure)
    spec = replace(spec, backend="html_playwright")
    with pytest.raises(CoverBackendUnavailableError, match="install chromium"):
        HtmlPlaywrightCoverBuilder().build(spec, tmp_path)
    if failure == "evaluate":
        assert events[-1] == ("close",)
    result = HtmlPlaywrightCoverBuilder(fallback_to_pillow=True).build(spec, tmp_path)
    assert result.backend == "pillow_template"
    assert result.metadata["requested_backend"] == "html_playwright"
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert gate.ok and "html_playwright_unavailable_fell_back_to_pillow" in gate.warnings


def test_missing_playwright_import_is_actionable(tmp_path, spec, monkeypatch):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name.startswith("playwright"):
            raise ImportError("missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(CoverBackendUnavailableError, match="pip install playwright"):
        HtmlPlaywrightCoverBuilder().build(replace(spec, backend="html_playwright"), tmp_path)


def test_html_screenshot_hook(tmp_path, spec, pil):
    def screenshot(document, output):
        assert "中文" in document
        pil[0].new("RGB", (1920, 1080)).save(output)
        return build_result(output).text_bounds_px

    spec = replace(spec, backend="html_playwright", output_path="hook.png")
    result = HtmlPlaywrightCoverBuilder(screenshot_hook=screenshot).build(spec, tmp_path)
    assert CoverPostGate().check(spec, result, work_dir=tmp_path).ok


def test_missing_pillow_is_actionable_and_html_remains_pure(spec, monkeypatch):
    original = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "PIL":
            raise ImportError("missing")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", importing)
    assert "safe-zone" in render_html(spec)
    with pytest.raises(CoverBackendUnavailableError, match="pip install Pillow"):
        require_pillow()


def test_registry_default_duplicates_and_custom_backend(tmp_path, spec):
    registry = CoverBuilderRegistry.default()
    assert registry.names == ("external_gen", "html_playwright", "pillow_template")
    with pytest.raises(CoverValidationError, match="already registered"):
        registry.register(PillowTemplateCoverBuilder())
    registry.register(PillowTemplateCoverBuilder(), replace_existing=True)
    with pytest.raises(CoverValidationError, match="not registered"):
        registry.get("missing")
    with pytest.raises(CoverValidationError):
        registry.register(object())

    class CustomBuilder:
        name = "custom_local"

        def build(self, spec, work_dir):
            return CoverBuildResult(work_dir / spec.output_path, self.name)

    registry.register(CustomBuilder())
    assert registry.build(replace(spec, backend="custom_local"), tmp_path).backend == "custom_local"


@pytest.mark.parametrize("size", [(900, 1600), (3200, 1000)])
def test_external_cover_crop_preserves_center_and_creates_preview(tmp_path, pil, size):
    Image, ImageDraw, _, _ = pil
    source = Image.new("RGB", size, "red")
    draw = ImageDraw.Draw(source)
    radius = min(size) // 6
    draw.rectangle((size[0] // 2 - radius, size[1] // 2 - radius, size[0] // 2 + radius, size[1] // 2 + radius), fill="green")
    source.save(tmp_path / "generated.png")
    spec = CoverSpec(backend="external_gen", external_image_path="generated.png", output_path="external.png")
    result = ExternalGenCoverAdapter().build(spec, tmp_path)
    with Image.open(result.output_path) as cover:
        assert cover.size == (1920, 1080) and cover.getpixel((960, 540)) == (0, 128, 0)
        box = cover.getchannel("G").point(lambda value: 255 if value > 64 else 0).getbbox()
        assert abs((box[2] - box[0]) - (box[3] - box[1])) <= 2
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert gate.ok and gate.preview_4_3_path == tmp_path / "cover_preview_4_3.jpg"
    assert gate.warnings == ("review_required_4_3_preview",)
    assert gate.metadata["review_items"][0]["code"] == "review_required_4_3_preview"
    with Image.open(gate.preview_4_3_path) as preview:
        assert preview.size == (1440, 1080)
        assert preview.getpixel((720, 540))[1] > 100


def test_external_overlay_and_no_ocr_bounds_block(tmp_path, image_factory, spec, pil):
    path = image_factory("generated.png")
    spec = replace(spec, backend="external_gen", external_image_path=path, overlay_text_on_external=True)
    result = ExternalGenCoverAdapter().build(spec, tmp_path)
    assert result.backend == "external_gen" and result.metadata["overlay_text"]
    assert set(result.text_bounds_px) == {"headline", "subheadline", "badge_text"}
    result.text_bounds_px["headline"] = (0, 0, 1920, 1080)
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert gate.ok and "review_required_4_3_preview" in gate.warnings


@pytest.mark.parametrize("field", ["headline", "subheadline", "badge_text"])
@pytest.mark.parametrize("text,code", [
    ("{{ unresolved }}", "unresolved_placeholder"), ("{{\nvalue\n}}", "unresolved_placeholder"),
    ("TODO", "unresolved_placeholder"), ("tbd", "unresolved_placeholder"),
    ("TODO待补充", "unresolved_placeholder"), (r"D:\private\file", "sensitive_text"),
    (r"C:\Users\someone", "sensitive_text"), ("c:/Users/private", "sensitive_text"),
    ("127.0.0.1", "sensitive_text"), ("SESSDATA=secret", "sensitive_text"),
    ("bili_jct=secret", "sensitive_text"), ("sk-secret", "sensitive_text"),
])
def test_gate_text_leaks_in_every_field(tmp_path, image_factory, spec, field, text, code):
    result = build_result(image_factory())
    gate = CoverPostGate().check(replace(spec, **{field: text}), result, work_dir=tmp_path)
    assert not gate.ok and f"{code}:{field}" in gate.violations
    assert text not in json.dumps(gate.metadata, ensure_ascii=False)


def test_gate_missing_corrupt_and_truncated_images(tmp_path, image_factory, spec):
    gate = CoverPostGate()
    assert "file_missing" in gate.check(spec, work_dir=tmp_path).violations
    path = tmp_path / "cover.jpg"
    path.write_bytes(b"not an image")
    assert "image_decode_failed" in gate.check(spec, build_result(path), work_dir=tmp_path).violations
    image_factory()
    path.write_bytes(path.read_bytes()[:64])
    assert "image_decode_failed" in gate.check(spec, build_result(path), work_dir=tmp_path).violations


@pytest.mark.parametrize("mode,fmt,code", [("L", "PNG", "unsupported_image_mode"), ("P", "PNG", "unsupported_image_mode"), ("RGB", "BMP", "unsupported_image_format")])
def test_gate_image_mode_and_format(tmp_path, image_factory, spec, mode, fmt, code):
    path = image_factory(mode=mode, image_format=fmt)
    gate = CoverPostGate().check(spec, build_result(path), work_dir=tmp_path)
    assert not gate.ok and code in gate.violations


def test_gate_rgba_png_is_supported(tmp_path, image_factory, spec):
    spec = replace(spec, output_path="cover.png")
    path = image_factory("cover.png", mode="RGBA")
    assert CoverPostGate().check(spec, build_result(path), work_dir=tmp_path).ok


@pytest.mark.parametrize("size,violations", [
    ((1920, 1080), set()), ((1280, 720), set()), ((1274, 717), set()),
    ((1948, 1080), set()), ((1949, 1080), {"aspect_ratio_not_16_9"}),
    ((1146, 717), {"aspect_ratio_not_16_9"}), ((1280, 716), {"dimensions_below_minimum"}),
    ((640, 360), {"dimensions_below_minimum"}), ((1080, 1920), {"aspect_ratio_not_16_9", "dimensions_below_minimum"}),
])
def test_gate_dimensions_and_ratio_tolerance(tmp_path, image_factory, spec, size, violations):
    path = image_factory(size=size)
    spec = replace(spec, safe_center_4_3=False)
    result = build_result(path, width=size[0], height=size[1])
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert set(gate.violations) == violations
    assert gate.ok == (not violations)
    if not violations and size != (1920, 1080):
        assert "preferred_dimensions_1920x1080" in gate.warnings


@pytest.mark.parametrize("size,passes", [(MAX_COVER_BYTES - 1, True), (MAX_COVER_BYTES, False), (MAX_COVER_BYTES + 1, False)])
def test_gate_exact_file_size_limit(tmp_path, image_factory, spec, size, passes):
    path = image_factory()
    data = path.read_bytes()
    path.write_bytes(data + b"\0" * (size - len(data)))
    gate = CoverPostGate().check(spec, build_result(path), work_dir=tmp_path)
    assert gate.ok == passes
    assert ("file_size_limit" in gate.violations) == (not passes)


@pytest.mark.parametrize("backend", ["pillow_template", "html_playwright"])
@pytest.mark.parametrize("box", [(239, 100, 500, 200), (240, 100, 1681, 200), (240, -1, 500, 200), (240, 100, 500, 1081)])
def test_gate_builtin_safe_zone_overflow(tmp_path, image_factory, spec, backend, box):
    spec = replace(spec, backend=backend)
    result = build_result(image_factory(), backend=backend)
    result.text_bounds_px["headline"] = box
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert not gate.ok and "text_outside_safe_zone:headline" in gate.violations


def test_gate_scaled_safe_margins_and_exact_edges(tmp_path, image_factory, spec):
    path = image_factory(size=(1280, 720))
    result = build_result(path, width=1280, height=720)
    result.text_bounds_px["headline"] = (160, 0, 1120, 720)
    gate = CoverPostGate().check(spec, result, work_dir=tmp_path)
    assert gate.ok and gate.metadata["safe_zone_px"] == [160, 0, 1120, 720]
    result.text_bounds_px["headline"] = (159.9, 0, 1120, 720)
    assert "text_outside_safe_zone:headline" in CoverPostGate().check(spec, result, work_dir=tmp_path).violations


def test_gate_missing_invalid_and_extra_bounds(tmp_path, image_factory, spec):
    path = image_factory()
    gate = CoverPostGate()
    assert "text_bounds_missing:headline" in gate.check(spec, work_dir=tmp_path).violations
    result = build_result(path)
    del result.text_bounds_px["badge_text"]
    assert "text_bounds_missing:badge_text" in gate.check(spec, result, work_dir=tmp_path).violations
    for box in ((0, 0, float("nan"), 1), (0, 0, 1), (500, 0, 400, 1), (240, 0, 240, 1)):
        result.text_bounds_px["headline"] = box
        assert "text_bounds_invalid:headline" in gate.check(spec, result, work_dir=tmp_path).violations
    spec = replace(spec, badge_text="")
    result = build_result(path)
    result.text_bounds_px["badge_text"] = (0, 0, 100, 20)
    assert "text_outside_safe_zone:badge_text" in gate.check(spec, result, work_dir=tmp_path).violations
    assert gate.check(replace(spec, safe_center_4_3=False), work_dir=tmp_path).ok


def test_gate_result_contract_mismatches(tmp_path, image_factory, spec):
    path = image_factory()
    gate = CoverPostGate()
    for result, code in (
        (build_result(path, width=1280), "reported_dimensions_mismatch"),
        (build_result(path, backend="external_gen"), "result_backend_mismatch"),
        (build_result(path, template="minimal_editorial"), "result_template_mismatch"),
    ):
        assert code in gate.check(spec, result, work_dir=tmp_path).violations
    other = image_factory("other.jpg")
    assert "result_output_path_mismatch" in gate.check(spec, build_result(other), work_dir=tmp_path).violations


def test_external_preview_even_with_safe_flag_disabled(tmp_path, image_factory, pil):
    path = image_factory()
    spec = CoverSpec(backend="external_gen", external_image_path="generated.jpg", safe_center_4_3=False)
    gate = CoverPostGate().check(spec, build_result(path, backend="external_gen"), work_dir=tmp_path)
    assert gate.ok and gate.preview_4_3_path.is_file()


def test_preview_failure_and_output_collision(tmp_path, image_factory, pil, monkeypatch):
    path = image_factory()
    spec = CoverSpec(backend="external_gen", external_image_path="generated.jpg")
    monkeypatch.setattr(pil[0].Image, "save", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("read only")))
    gate = CoverPostGate().check(spec, build_result(path, backend="external_gen"), work_dir=tmp_path)
    assert not gate.ok and "preview_generation_failed" in gate.violations
    monkeypatch.undo()
    path = image_factory("cover_preview_4_3.jpg")
    before = path.read_bytes()
    spec = replace(spec, output_path=path.name)
    gate = CoverPostGate().check(spec, build_result(path, backend="external_gen"), work_dir=tmp_path)
    assert "preview_path_conflicts_with_cover" in gate.violations
    assert path.read_bytes() == before
