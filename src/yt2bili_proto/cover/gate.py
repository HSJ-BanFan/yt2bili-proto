"""Deterministic local cover checks and a central 4:3 review artifact."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .builders import require_pillow
from .spec import TEXT_FIELDS, CoverBuildResult, CoverSpec, resolve_job_path


MAX_COVER_BYTES = 5_000_000
_PLACEHOLDER = re.compile(r"\{\{.*?\}\}|(?<![A-Za-z])(?:TODO|TBD)(?![A-Za-z])", re.IGNORECASE | re.DOTALL)
_SENSITIVE = re.compile(r"[A-Z]:[\\/]|127\.0\.0\.1|SESSDATA|bili_jct|sk-", re.IGNORECASE)


@dataclass(frozen=True)
class CoverGateResult:
    ok: bool
    violations: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    preview_4_3_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "violations": list(self.violations), "warnings": list(self.warnings),
            "preview_4_3_path": str(self.preview_4_3_path) if self.preview_4_3_path else None,
            "metadata": self.metadata,
        }


class CoverPostGate:
    def check(
        self, spec: CoverSpec, result: CoverBuildResult | None = None, *, work_dir: Path | None = None,
    ) -> CoverGateResult:
        Image, _, _, ImageOps = require_pillow()
        work_dir = (work_dir or Path.cwd()).resolve()
        output = resolve_job_path(result.output_path if result else spec.output_path, work_dir)
        violations: list[str] = []
        warnings = list(result.warnings) if result else []
        metadata: dict[str, Any] = {"output_path": str(output), "backend": spec.backend, "text_checks": {}}
        preview: Path | None = None
        for name in TEXT_FIELDS:
            text = getattr(spec, name)
            checks = []
            if _PLACEHOLDER.search(text):
                violations.append(f"unresolved_placeholder:{name}")
                checks.append("unresolved_placeholder")
            if _SENSITIVE.search(text):
                violations.append(f"sensitive_text:{name}")
                checks.append("sensitive_text")
            if checks:
                metadata["text_checks"][name] = checks

        if result is not None:
            fallback = spec.backend == "html_playwright" and result.backend == "pillow_template"
            if spec.backend != result.backend and not fallback:
                violations.append("result_backend_mismatch")
            if spec.template != result.template:
                violations.append("result_template_mismatch")
            if output != resolve_job_path(spec.output_path, work_dir):
                violations.append("result_output_path_mismatch")

        def finished() -> CoverGateResult:
            return CoverGateResult(
                not violations, tuple(dict.fromkeys(violations)), tuple(dict.fromkeys(warnings)), preview, metadata,
            )

        if not output.is_file():
            violations.append("file_missing")
            return finished()
        try:
            size = output.stat().st_size
            metadata["file_size_bytes"] = size
            if size >= MAX_COVER_BYTES:
                violations.append("file_size_limit")
            with Image.open(output) as encoded:
                image_format = encoded.format
                encoded.verify()
            with Image.open(output) as decoded:
                decoded.load()
                mode = decoded.mode
                image = ImageOps.exif_transpose(decoded).copy()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            violations.append("image_decode_failed")
            return finished()

        width, height = image.size
        metadata.update({"width": width, "height": height, "format": image_format, "mode": mode})
        if image_format not in {"JPEG", "PNG"}:
            violations.append("unsupported_image_format")
        if mode not in {"RGB", "RGBA"}:
            violations.append("unsupported_image_mode")
        if abs((width / height) / (16 / 9) - 1) > 0.015:
            violations.append("aspect_ratio_not_16_9")
        if width < 1146 or height < 717:
            violations.append("dimensions_below_minimum")
        elif (width, height) != (1920, 1080):
            warnings.append("preferred_dimensions_1920x1080")
        if result is not None and (result.width, result.height) != (width, height):
            violations.append("reported_dimensions_mismatch")

        if spec.backend in {"html_playwright", "pillow_template"} and spec.safe_center_4_3:
            required = {name for name in TEXT_FIELDS if getattr(spec, name).strip()}
            boxes = result.text_bounds_px if result else {}
            left, right = width / 8, width * 7 / 8
            metadata["safe_zone_px"] = [left, 0, right, height]
            for name in sorted(required | set(boxes)):
                box = boxes.get(name)
                if box is None:
                    violations.append(f"text_bounds_missing:{name}")
                    continue
                if (
                    not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(type(value) not in (float, int) or not math.isfinite(value) for value in box)
                ):
                    violations.append(f"text_bounds_invalid:{name}")
                    continue
                x, y, x2, y2 = box
                if x2 <= x or y2 <= y:
                    violations.append(f"text_bounds_invalid:{name}")
                elif x < left or x2 > right or y < 0 or y2 > height:
                    violations.append(f"text_outside_safe_zone:{name}")

        if spec.backend == "external_gen" and image_format in {"JPEG", "PNG"} and mode in {"RGB", "RGBA"}:
            preview_output = work_dir / "cover_preview_4_3.jpg"
            if preview_output.resolve() == output:
                violations.append("preview_path_conflicts_with_cover")
            else:
                try:
                    preview_output.parent.mkdir(parents=True, exist_ok=True)
                    # The preview has its own aspect ratio; never distort the cover.
                    crop = ImageOps.fit(image.convert("RGB"), (1440, 1080), method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))
                    crop.save(preview_output, format="JPEG", quality=95, subsampling=0)
                    preview = preview_output
                    warnings.append("review_required_4_3_preview")
                    metadata["review_items"] = [{
                        "code": "review_required_4_3_preview", "path": str(preview),
                        "message": "Visually check all text and focal subjects in the central 4:3 preview.",
                    }]
                except OSError:
                    violations.append("preview_generation_failed")
        return finished()
