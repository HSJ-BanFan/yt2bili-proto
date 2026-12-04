"""Pluggable local renderers; optional dependencies load only when needed."""

from __future__ import annotations

import html
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable
from urllib.parse import quote

from .spec import (
    CANVAS_SIZE, TEXT_FIELDS, CoverBackendUnavailableError, CoverBuildResult,
    CoverSpec, CoverValidationError, TextBounds, resolve_job_path,
)


def require_pillow():
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageOps
    except ImportError as exc:
        raise CoverBackendUnavailableError(
            "Cover image operations require Pillow. Install it in your Python environment: python -m pip install Pillow"
        ) from exc
    return Image, ImageDraw, ImageFont, ImageOps


@runtime_checkable
class CoverBuilder(Protocol):
    name: str

    def build(self, spec: CoverSpec, work_dir: Path) -> CoverBuildResult: ...


class CoverBuilderRegistry:
    def __init__(self) -> None:
        self._builders: dict[str, CoverBuilder] = {}

    def register(self, builder: CoverBuilder, *, replace_existing: bool = False) -> None:
        if (
            not isinstance(builder, CoverBuilder) or not isinstance(builder.name, str)
            or not re.fullmatch(r"[a-z][a-z0-9_]*", builder.name) or not callable(builder.build)
        ):
            raise CoverValidationError("A builder must expose a nonempty name and build(spec, work_dir)")
        if builder.name in self._builders and not replace_existing:
            raise CoverValidationError(f"Cover backend already registered: {builder.name}")
        self._builders[builder.name] = builder

    def get(self, name: str) -> CoverBuilder:
        try:
            return self._builders[name]
        except KeyError as exc:
            raise CoverValidationError(f"Cover backend {name!r} is not registered; available: {list(self.names)}") from exc

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._builders))

    def build(self, spec: CoverSpec, work_dir: Path) -> CoverBuildResult:
        return self.get(spec.backend).build(spec, work_dir)

    @classmethod
    def default(cls, *, fallback_to_pillow: bool = False) -> CoverBuilderRegistry:
        registry = cls()
        registry.register(HtmlPlaywrightCoverBuilder(fallback_to_pillow=fallback_to_pillow))
        registry.register(PillowTemplateCoverBuilder())
        registry.register(ExternalGenCoverAdapter())
        return registry


# Boxes are layout allocations. Pillow reports measured glyph bounds and the
# browser reports DOM text ranges; allocations alone are never gate evidence.
_LAYOUTS: dict[str, TextBounds] = {
    "keyframe_gradient_banner": {
        "badge_text": (304, 430, 1616, 510), "headline": (304, 548, 1616, 812),
        "subheadline": (304, 850, 1616, 998),
    },
    "split_code_card": {
        "badge_text": (304, 180, 1016, 260), "headline": (304, 304, 1016, 730),
        "subheadline": (304, 774, 1016, 984),
    },
    "quote_portrait_split": {
        "badge_text": (944, 194, 1616, 274), "headline": (944, 322, 1616, 756),
        "subheadline": (944, 800, 1616, 1000),
    },
    "minimal_editorial": {
        "badge_text": (304, 222, 1616, 302), "headline": (304, 378, 1616, 760),
        "subheadline": (304, 814, 1616, 984),
    },
}


def _layout(spec: CoverSpec) -> TextBounds:
    return {name: box for name, box in _LAYOUTS[spec.template].items() if getattr(spec, name).strip()}


def _image_url(path: str | Path | None) -> str:
    if path is None:
        return ""
    value = Path(path)
    return value.as_uri() if value.is_absolute() else quote(value.as_posix(), safe="/")


def render_html(spec: CoverSpec) -> str:
    """Pure HTML/CSS generation: no font, image, browser, or filesystem access."""
    background = _image_url(spec.source_frame)
    image = f'<img class="background" src="{html.escape(background, quote=True)}" alt="">' if background else ""
    items = []
    for name, (x, y, x2, y2) in _layout(spec).items():
        style = (
            f"left:{x - 240:g}px;top:{y:g}px;width:{x2 - x:g}px;"
            f"max-width:{x2 - x:g}px;max-height:{y2 - y:g}px"
        )
        value = html.escape(getattr(spec, name)).replace("\n", "<br>")
        items.append(f'<div data-text-field="{name}" class="text {name}" style="{style}">{value}</div>')
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;background:#101827}}
.cover{{position:relative;width:1920px;height:1080px;overflow:hidden;color:#f8fafc;
 font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif}}
.background{{position:absolute;width:100%;height:100%;object-fit:cover;object-position:center}}
.scrim{{position:absolute;inset:0;background:linear-gradient(180deg,rgba(8,15,28,.12),rgba(8,15,28,.94))}}
.safe-zone{{position:absolute;left:240px;right:240px;top:0;height:1080px}}
.text{{position:absolute;white-space:normal;overflow-wrap:anywhere;line-height:1.18}}
.headline{{font-size:94px;font-weight:800;letter-spacing:-1px}}
.subheadline{{font-size:42px;font-weight:500;color:#e2e8f0}}
.badge_text{{font-size:32px;font-weight:700;color:#101827;background:{spec.accent_color};
 border-radius:40px;padding:14px 28px;width:fit-content!important;max-width:calc(100% - 128px)}}
.split_code_card .scrim{{background:linear-gradient(90deg,rgba(8,15,28,.97) 0%,rgba(8,15,28,.90) 54%,rgba(8,15,28,.2))}}
.split_code_card::after{{content:'';position:absolute;left:1120px;top:176px;width:520px;height:720px;
 border:2px solid {spec.accent_color};border-radius:24px;opacity:.4;pointer-events:none}}
.quote_portrait_split .background{{width:49%;object-position:center}}
.quote_portrait_split .scrim{{background:linear-gradient(90deg,rgba(8,15,28,.12) 20%,#101827 49%)}}
.minimal_editorial .background{{opacity:.16}}
.minimal_editorial .scrim{{background:rgba(8,15,28,.66)}}
.minimal_editorial .safe-zone{{border-top:8px solid {spec.accent_color}}}
@media(max-width:1919px){{.cover{{transform:scale(calc(100vw / 1920px));transform-origin:top left}}}}
</style></head><body><main class="cover {spec.template}">{image}<div class="scrim"></div>
<section class="safe-zone">{''.join(items)}</section></main></body></html>"""


class HtmlPlaywrightCoverBuilder:
    name = "html_playwright"

    def __init__(
        self, *, fallback_to_pillow: bool = False,
        screenshot_hook: Callable[[str, Path], TextBounds] | None = None,
    ) -> None:
        self.fallback_to_pillow = fallback_to_pillow
        self.screenshot_hook = screenshot_hook

    render_html = staticmethod(render_html)

    @staticmethod
    def _screenshot(document: str, output: Path) -> TextBounds:
        try:
            from playwright.sync_api import Error, sync_playwright
        except ImportError as exc:
            raise CoverBackendUnavailableError(
                "Install Playwright and Chromium: python -m pip install playwright; python -m playwright install chromium; "
                "or enable fallback_to_pillow=True"
            ) from exc
        html_path = output.with_name(output.stem + ".html")
        html_path.write_text(document, encoding="utf-8")
        try:
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True)
                try:
                    page = browser.new_page(viewport={"width": 1920, "height": 1080}, device_scale_factor=1)
                    page.goto(html_path.as_uri(), wait_until="load")
                    page.evaluate("""async () => {
                        await document.fonts.ready;
                        await Promise.all(Array.from(document.images, image => image.decode()));
                        for (const element of document.querySelectorAll('[data-text-field]')) {
                            const limit = parseFloat(element.style.maxHeight);
                            let size = parseFloat(getComputedStyle(element).fontSize);
                            while (element.scrollHeight > limit && size > 16) {
                                element.style.fontSize = `${--size}px`;
                            }
                        }
                    }""")
                    bounds = page.evaluate("""() => Object.fromEntries(
                        Array.from(document.querySelectorAll('[data-text-field]'), element => {
                            const range = document.createRange(); range.selectNodeContents(element);
                            const rect = range.getBoundingClientRect();
                            return [element.dataset.textField, [rect.left, rect.top, rect.right, rect.bottom]];
                        })
                    )""")
                    options = {"path": str(output), "type": "png" if output.suffix.lower() == ".png" else "jpeg"}
                    if options["type"] == "jpeg":
                        options["quality"] = 95
                    page.screenshot(**options)
                    return bounds
                finally:
                    browser.close()
        except Error as exc:
            raise CoverBackendUnavailableError(
                "Playwright/Chromium could not render this cover. Run python -m playwright install chromium, "
                "check local images, or enable fallback_to_pillow=True"
            ) from exc

    def build(self, spec: CoverSpec, work_dir: Path) -> CoverBuildResult:
        output = resolve_job_path(spec.output_path, work_dir)
        output.parent.mkdir(parents=True, exist_ok=True)
        source = resolve_job_path(spec.source_frame, work_dir) if spec.source_frame is not None else None
        if source is not None and not source.is_file():
            raise FileNotFoundError(source)
        document = render_html(replace(spec, source_frame=source))
        try:
            bounds = (self.screenshot_hook or self._screenshot)(document, output)
        except CoverBackendUnavailableError:
            if not self.fallback_to_pillow:
                raise
            result = PillowTemplateCoverBuilder().build(spec, work_dir)
            return replace(
                result, warnings=result.warnings + ("html_playwright_unavailable_fell_back_to_pillow",),
                metadata={**result.metadata, "requested_backend": self.name},
            )
        return CoverBuildResult(
            output, self.name, spec.template, text_bounds_px=bounds,
            metadata={"text_bounds_source": "browser_dom_ranges"},
        )


def _font(size: int, *, bold: bool):
    _, _, ImageFont, _ = require_pillow()
    windows = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    paths = [
        windows / ("msyhbd.ttc" if bold else "msyh.ttc"),
        Path("/System/Library/Fonts/PingFang.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in paths:
        if path.is_file():
            try:
                return ImageFont.truetype(str(path), size), True
            except OSError:
                continue
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf", size), False
    except OSError:
        try:
            return ImageFont.load_default(size=size), False
        except TypeError:
            return ImageFont.load_default(), False


def _wrap(text: str, draw, font, max_width: int) -> str:
    lines: list[str] = []
    for paragraph in text.split("\n"):
        current = ""
        tokens = re.findall(r"[A-Za-z0-9_]+|[^\S\n]+|.", paragraph)
        for token in tokens:
            proposed = current + token
            box = draw.textbbox((0, 0), proposed, font=font)
            if box[2] - box[0] <= max_width:
                current = proposed
                continue
            if current.strip():
                lines.append(current.rstrip())
                current = ""
            for char in token.lstrip():
                box = draw.textbbox((0, 0), current + char, font=font)
                if box[2] - box[0] > max_width and current:
                    lines.append(current)
                    current = ""
                current += char
        lines.append(current.rstrip())
    return "\n".join(lines)


def _load_background(path: Path | None):
    Image, _, _, ImageOps = require_pillow()
    if path is None:
        return Image.new("RGB", CANVAS_SIZE, "#172033")
    with Image.open(path) as source:
        source = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", source.size, "#101827")
        background.alpha_composite(source)
        return ImageOps.fit(background.convert("RGB"), CANVAS_SIZE, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _save_image(image, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".png":
        image.save(path, format="PNG")
    else:
        image.convert("RGB").save(path, format="JPEG", quality=95, subsampling=0)


class PillowTemplateCoverBuilder:
    name = "pillow_template"

    def build(self, spec: CoverSpec, work_dir: Path) -> CoverBuildResult:
        Image, ImageDraw, _, _ = require_pillow()
        source = resolve_job_path(spec.source_frame, work_dir) if spec.source_frame is not None else None
        image = _load_background(source).convert("RGBA")
        scrim = Image.new("RGBA", CANVAS_SIZE)
        scrim_draw = ImageDraw.Draw(scrim)
        for y in range(1080):
            alpha = int(40 + 192 * (y / 1079))
            scrim_draw.line((0, y, 1919, y), fill=(8, 15, 28, alpha))
        image.alpha_composite(scrim)
        draw = ImageDraw.Draw(image)
        if spec.template == "split_code_card":
            draw.rounded_rectangle((1120, 176, 1640, 896), radius=24, outline=spec.accent_color, width=3)
        elif spec.template == "quote_portrait_split":
            draw.rectangle((880, 0, 1920, 1080), fill="#101827")
        elif spec.template == "minimal_editorial":
            draw.line((304, 142, 1616, 142), fill=spec.accent_color, width=8)
        bounds: TextBounds = {}
        warnings: list[str] = []
        for name, area in _layout(spec).items():
            x, y, x2, y2 = (int(value) for value in area)
            padding = 20 if name == "badge_text" else 0
            width, height = x2 - x - 2 * padding, y2 - y - 2 * padding
            start_size = {"headline": 94, "subheadline": 42, "badge_text": 32}[name]
            for size in range(start_size, 15, -2):
                font, cjk = _font(size, bold=name != "subheadline")
                wrapped = _wrap(getattr(spec, name), draw, font, width)
                spacing = max(4, size // 5)
                box = draw.multiline_textbbox((0, 0), wrapped, font=font, spacing=spacing)
                if box[2] - box[0] <= width and box[3] - box[1] <= height:
                    break
            else:
                raise CoverValidationError(f"{name} cannot fit the {spec.template} text area; shorten the text")
            if not cjk and re.search(r"[\u3000-\u9fff]", getattr(spec, name)):
                warnings.append("cjk_font_unavailable_install_noto_sans_cjk")
            position = (x + padding - box[0], y + padding - box[1])
            measured = draw.multiline_textbbox(position, wrapped, font=font, spacing=spacing)
            if name == "badge_text":
                draw.rounded_rectangle(
                    (x, y, measured[2] + padding, measured[3] + padding), radius=30, fill=spec.accent_color,
                )
            draw.multiline_text(
                position, wrapped, font=font, spacing=spacing,
                fill="#101827" if name == "badge_text" else "#F8FAFC",
            )
            bounds[name] = measured
        output = resolve_job_path(spec.output_path, work_dir)
        _save_image(image.convert("RGB"), output)
        return CoverBuildResult(
            output, self.name, spec.template, text_bounds_px=bounds,
            warnings=tuple(sorted(set(warnings))), metadata={"text_bounds_source": "pillow_measured"},
        )


class ExternalGenCoverAdapter:
    name = "external_gen"

    def build(self, spec: CoverSpec, work_dir: Path) -> CoverBuildResult:
        if spec.external_image_path is None:
            raise CoverValidationError("external_gen requires external_image_path")
        source = resolve_job_path(spec.external_image_path, work_dir)
        output = resolve_job_path(spec.output_path, work_dir)
        if spec.overlay_text_on_external:
            result = PillowTemplateCoverBuilder().build(replace(spec, source_frame=source), work_dir)
            return replace(result, backend=self.name, metadata={**result.metadata, "overlay_text": True})
        _save_image(_load_background(source), output)
        return CoverBuildResult(output, self.name, spec.template, metadata={"overlay_text": False})
