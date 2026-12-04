"""Versioned, locally validated cover file contracts for a Job workspace."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Mapping


BACKENDS = frozenset({"html_playwright", "pillow_template", "external_gen"})
TEMPLATES = frozenset({
    "keyframe_gradient_banner", "split_code_card", "quote_portrait_split", "minimal_editorial",
})
TEXT_FIELDS = ("headline", "subheadline", "badge_text")
CANVAS_SIZE = (1920, 1080)
TextBounds = dict[str, tuple[float, float, float, float]]
_JSON_REPLACE_LOCK = threading.Lock()


class CoverValidationError(ValueError):
    """A cover contract cannot be interpreted without guessing."""


class CoverBackendUnavailableError(RuntimeError):
    """An optional renderer or local tool is unavailable."""


def _string(value: Any, name: str, *, nonempty: bool = False) -> None:
    if not isinstance(value, str) or (nonempty and not value.strip()) or "\0" in value:
        raise CoverValidationError(f"{name} must be a {'nonempty ' if nonempty else ''}string without NUL")


def _path(value: Any, name: str, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if not isinstance(value, (str, Path)) or not str(value).strip() or "\0" in str(value):
        raise CoverValidationError(f"{name} must be a nonempty path")


def _positive_int(value: Any, name: str) -> None:
    if type(value) is not int or value < 1:
        raise CoverValidationError(f"{name} must be a positive integer")


def _backend_name(value: Any) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", value):
        raise CoverValidationError("backend must be a lowercase identifier such as pillow_template")


def _json_object(value: Any, name: str) -> None:
    def validate(item: Any) -> None:
        if item is None or type(item) in (str, bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if isinstance(item, list):
            for child in item:
                validate(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for child in item.values():
                validate(child)
            return
        raise CoverValidationError(f"{name} must contain only finite JSON values")

    if not isinstance(value, dict):
        raise CoverValidationError(f"{name} must be an object")
    validate(value)


def _contract_keys(cls: type, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CoverValidationError(f"{cls.__name__} must be a JSON object")
    unknown = set(value) - {item.name for item in fields(cls)}
    if unknown:
        raise CoverValidationError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return dict(value)


def read_json(path: str | Path) -> dict[str, Any]:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise CoverValidationError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise CoverValidationError(f"Invalid cover JSON: {exc}") from exc
    _json_object(value, "document")
    return value


def write_json_atomic(path: str | Path, value: dict[str, Any]) -> Path:
    """Replace a complete UTF-8 document; concurrent writers use distinct tmp files."""
    _json_object(value, "document")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=output.parent,
            prefix=output.name + ".", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        # Windows can reject overlapping replacements even with unique tmp files.
        with _JSON_REPLACE_LOCK:
            os.replace(temporary, output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


def resolve_job_path(path: str | Path, work_dir: Path) -> Path:
    """Relative contract paths are always relative to the supplied Job workspace."""
    value = Path(path)
    return (value if value.is_absolute() else work_dir / value).resolve()


@dataclass(frozen=True)
class CoverSpec:
    schema_version: int = 1
    backend: str = "pillow_template"
    template: str = "keyframe_gradient_banner"
    source_frame: str | Path | None = None
    external_image_path: str | Path | None = None
    headline: str = ""
    subheadline: str = ""
    badge_text: str = ""
    accent_color: str = "#67E8F9"
    safe_center_4_3: bool = True
    output_path: str | Path = "cover.jpg"
    overlay_text_on_external: bool = False

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise CoverValidationError("Unsupported cover_spec schema_version; expected integer 1")
        _backend_name(self.backend)
        if not isinstance(self.template, str) or self.template not in TEMPLATES:
            raise CoverValidationError(f"template must be one of {sorted(TEMPLATES)}")
        for name, limit in (("headline", 240), ("subheadline", 400), ("badge_text", 80)):
            value = getattr(self, name)
            _string(value, name)
            if len(value) > limit:
                raise CoverValidationError(f"{name} exceeds {limit} characters")
        if (self.backend != "external_gen" or self.overlay_text_on_external) and not self.headline.strip():
            raise CoverValidationError("headline is required when template text is rendered")
        if not isinstance(self.accent_color, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", self.accent_color):
            raise CoverValidationError("accent_color must be a six-digit hex color such as #67E8F9")
        for name in ("safe_center_4_3", "overlay_text_on_external"):
            if type(getattr(self, name)) is not bool:
                raise CoverValidationError(f"{name} must be a boolean")
        _path(self.source_frame, "source_frame", optional=True)
        _path(self.external_image_path, "external_image_path", optional=True)
        _path(self.output_path, "output_path")
        if self.backend == "external_gen" and self.external_image_path is None:
            raise CoverValidationError("external_gen requires external_image_path")
        if Path(self.output_path).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise CoverValidationError("output_path must end in .jpg, .jpeg, or .png")
        for name in ("source_frame", "external_image_path", "output_path"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, Path(value))

    def to_dict(self) -> dict[str, Any]:
        return {
            item.name: str(value) if isinstance(value, Path) else value
            for item in fields(self) for value in (getattr(self, item.name),)
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CoverSpec:
        data = _contract_keys(cls, value)
        if "schema_version" not in data:
            raise CoverValidationError("cover_spec requires schema_version")
        return cls(**data)

    @classmethod
    def read(cls, path: str | Path) -> CoverSpec:
        return cls.from_dict(read_json(path))

    def write(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())


@dataclass(frozen=True)
class CoverBuildResult:
    output_path: str | Path
    backend: str
    template: str = "keyframe_gradient_banner"
    width: int = 1920
    height: int = 1080
    text_bounds_px: TextBounds = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _path(self.output_path, "output_path")
        object.__setattr__(self, "output_path", Path(self.output_path))
        _backend_name(self.backend)
        if not isinstance(self.template, str) or self.template not in TEMPLATES:
            raise CoverValidationError("Unknown result template")
        _positive_int(self.width, "width")
        _positive_int(self.height, "height")
        if not isinstance(self.text_bounds_px, Mapping):
            raise CoverValidationError("text_bounds_px must map field names to [x, y, x2, y2]")
        bounds: TextBounds = {}
        for name, box in self.text_bounds_px.items():
            if name not in TEXT_FIELDS or not isinstance(box, (list, tuple)) or len(box) != 4:
                raise CoverValidationError("Invalid text_bounds_px field or box")
            if any(type(v) not in (int, float) or not math.isfinite(v) for v in box):
                raise CoverValidationError("Text bounds must be finite numbers")
            if box[2] < box[0] or box[3] < box[1]:
                raise CoverValidationError("Text bounds must have ordered corners")
            bounds[name] = tuple(float(v) for v in box)
        object.__setattr__(self, "text_bounds_px", bounds)
        if not isinstance(self.warnings, (list, tuple)):
            raise CoverValidationError("warnings must be an array of strings")
        for warning in self.warnings:
            _string(warning, "warning", nonempty=True)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        _json_object(self.metadata, "metadata")

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path), "backend": self.backend, "template": self.template,
            "width": self.width, "height": self.height,
            "text_bounds_px": {name: list(box) for name, box in self.text_bounds_px.items()},
            "warnings": list(self.warnings), "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CoverBuildResult:
        try:
            return cls(**_contract_keys(cls, value))
        except TypeError as exc:
            raise CoverValidationError(f"Invalid CoverBuildResult: {exc}") from exc

    @classmethod
    def read(cls, path: str | Path) -> CoverBuildResult:
        return cls.from_dict(read_json(path))

    def write(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())


@dataclass(frozen=True)
class CoverManifest:
    spec: CoverSpec
    result: CoverBuildResult
    schema_version: int = 1
    gate: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise CoverValidationError("Unsupported cover_manifest schema_version; expected integer 1")
        if not isinstance(self.spec, CoverSpec) or not isinstance(self.result, CoverBuildResult):
            raise CoverValidationError("CoverManifest requires validated spec and result objects")
        if self.spec.backend != self.result.backend:
            fallback = self.spec.backend == "html_playwright" and self.result.backend == "pillow_template"
            if not fallback:
                raise CoverValidationError("Manifest backend differs from requested backend")
        if self.spec.template != self.result.template:
            raise CoverValidationError("Manifest template differs from requested template")
        if self.gate is not None:
            _json_object(self.gate, "gate")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version, "spec": self.spec.to_dict(),
            "result": self.result.to_dict(), "gate": self.gate,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> CoverManifest:
        data = _contract_keys(cls, value)
        if "spec" not in data or "result" not in data or "schema_version" not in data:
            raise CoverValidationError("Manifest requires schema_version, spec, and result")
        data["spec"] = CoverSpec.from_dict(data["spec"])
        data["result"] = CoverBuildResult.from_dict(data["result"])
        return cls(**data)

    @classmethod
    def read(cls, path: str | Path) -> CoverManifest:
        return cls.from_dict(read_json(path))

    def write(self, path: str | Path) -> Path:
        return write_json_atomic(path, self.to_dict())


read_cover_spec = CoverSpec.read
read_cover_manifest = CoverManifest.read


def write_cover_spec(path: str | Path, spec: CoverSpec) -> Path:
    return spec.write(path)


def write_cover_manifest(path: str | Path, manifest: CoverManifest) -> Path:
    return manifest.write(path)
