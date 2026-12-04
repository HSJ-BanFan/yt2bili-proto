"""Local gates for a Publish Plan, Native Chapters, and a Seek Directory."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from urllib.parse import parse_qsl, urlsplit


@dataclass(frozen=True)
class ValidationItem:
    code: str
    field: str
    message: str


@dataclass
class ValidationResult:
    ok: bool = True
    violations: list[ValidationItem] = field(default_factory=list)
    warnings: list[ValidationItem] = field(default_factory=list)

    def add(self, code: str, field: str, message: str, *, warning: bool = False) -> None:
        (self.warnings if warning else self.violations).append(ValidationItem(code, field, message))
        self.ok = not self.violations

    def to_dict(self) -> dict:
        return asdict(self)


_SENSITIVE = re.compile(
    r"(?i)(?:(?<![a-z0-9])[a-z]:[\\/]|\\\\[^\s\\]+\\|/(?:Users|home)/|127\.0\.0\.1|"
    r"sk-|Bearer\s+|SESSDATA|bili_jct|DedeUserID|cookies\.json)"
)
SEEK_RE = re.compile(r"(\d+#)?(\d+[:：]){1,2}\d\d")
_TRACKING = {"si", "t", "feature", "fbclid", "gclid"}
_ASSET_FIELDS = {"video_path", "video_paths", "videos", "files", "cover", "cookie_file", "receipt_path"}


def contains_sensitive_data(value: str) -> bool:
    return bool(_SENSITIVE.search(value))


def redact_sensitive_data(value, secrets: Sequence[str] = ()):
    """Scrub diagnostic data; never echo untrusted subprocess error text."""
    if isinstance(value, Mapping):
        return {
            str(key): "[REDACTED]" if contains_sensitive_data(str(key))
            else redact_sensitive_data(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact_sensitive_data(item, secrets) for item in value]
    if isinstance(value, str):
        for secret in sorted((s for s in secrets if s), key=len, reverse=True):
            value = value.replace(secret, "[REDACTED]")
        return "[REDACTED]" if contains_sensitive_data(value) else value
    return value


def _scan(result: ValidationResult, value, field_name: str) -> None:
    if isinstance(value, str) and contains_sensitive_data(value):
        result.add("sensitive_data", field_name, "Public text contains a local path or credential marker.")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if str(key) not in _ASSET_FIELDS:
                _scan(result, item, f"{field_name}.{key}" if field_name else str(key))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _scan(result, item, f"{field_name}[{index}]")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _catalog_ids(value) -> set:
    if isinstance(value, Mapping):
        for key in ("list", "human_type2", "data"):
            if key in value:
                return _catalog_ids(value[key])
        return {str(key) for key in value}
    ids = set()
    for item in value or []:
        if isinstance(item, Mapping):
            for key in ("id", "value", "human_type2", "tid"):
                if key in item:
                    ids.add(str(item[key]))
                    break
            for key in ("children", "list"):
                if key in item:
                    ids.update(_catalog_ids(item[key]))
        else:
            ids.add(str(item))
    return ids


def validate_publish_plan(plan, *, catalog=None, allowed_tids=None) -> ValidationResult:
    result = ValidationResult()
    if not isinstance(plan, Mapping):
        result.add("plan_type", "plan", "Publish Plan must be an object.")
        return result
    _scan(result, plan, "")
    for name, limit in (("title", 80), ("desc", 2000), ("dynamic", 233)):
        value = plan.get(name, "")
        if not isinstance(value, str):
            result.add("text_type", name, "Must be text.")
        elif name == "title" and not value.strip():
            result.add("required", name, "Title is required.")
        elif len(value) > limit:
            result.add("text_length", name, f"Must contain at most {limit} characters.")
    title = plan.get("title", "")
    if isinstance(title, str) and len(title) > 38:
        result.add("mobile_truncation", "title", "Titles over 38 characters may truncate on mobile.", warning=True)
    tags = plan.get("tags", [])
    if not isinstance(tags, (list, tuple)) or not 1 <= len(tags) <= 10:
        result.add("tag_count", "tags", "Provide 1 to 10 tags as a list.")
    if isinstance(tags, (list, tuple)):
        for index, tag in enumerate(tags):
            if not isinstance(tag, str) or not tag.strip():
                result.add("tag_empty", f"tags[{index}]", "Tags must be non-empty text.")
            elif len(tag) > 20 or "," in tag or "，" in tag:
                result.add("tag_format", f"tags[{index}]", "Tags must be at most 20 characters and contain no commas.")
    copyright = plan.get("copyright", 1)
    if copyright not in (1, 2) or isinstance(copyright, bool):
        result.add("copyright", "copyright", "Copyright must be 1 (original) or 2 (reprint).")
    desc = plan.get("desc", "")
    if copyright == 2:
        source = plan.get("source", "")
        valid_source = False
        if isinstance(source, str) and source and source == source.strip() and not re.search(r"\s", source):
            try:
                parsed = urlsplit(source)
                valid_source = parsed.scheme in ("http", "https") and bool(parsed.hostname) and not parsed.username and not parsed.password
                if valid_source and any(key.lower() in _TRACKING or key.lower().startswith("utm_") for key, _ in parse_qsl(parsed.query)):
                    result.add("source_tracking", "source", "Remove avoidable tracking or playback parameters from the source URL.", warning=True)
            except ValueError:
                pass
        if not valid_source:
            result.add("source_url", "source", "Reprints require a clean HTTP(S) source URL without embedded credentials.")
        if not isinstance(desc, str) or "【转载声明】" not in desc:
            result.add("reprint_declaration", "desc", "Reprints require 【转载声明】 in the description.")
    if isinstance(desc, str) and (SEEK_RE.search(desc) or re.search(r"https?://", desc)):
        if not re.search(r"Seek Directory|置顶.*(?:目录|时间)|(?:目录|时间).*置顶", desc, re.I):
            result.add("seek_directory_hint", "desc", "Mention the pinned Seek Directory for clickable topic timestamps.", warning=True)
    if allowed_tids is not None and str(plan.get("tid")) not in _catalog_ids(allowed_tids):
        result.add("tid_not_allowed", "tid", "The taxonomy ID is outside the Channel allowlist.")
    if catalog is not None:
        data = catalog.load() if hasattr(catalog, "load") else catalog
        if isinstance(data, Mapping) and "human_type2" in data:
            if str(plan.get("human_type2")) not in _catalog_ids(data["human_type2"]):
                result.add("human_type2_unknown", "human_type2", "Select a human_type2 from the cached catalog; tid_v2 is a separate field.")
    return result


def validate_native_chapters(chapters, *, duration_sec, max_count=10, min_stay_sec=5, max_halfwidth=32) -> ValidationResult:
    result = ValidationResult()
    if not _number(duration_sec) or duration_sec <= 0:
        result.add("duration", "duration_sec", "Duration must be a positive finite number.")
    if not isinstance(chapters, (list, tuple)) or not 1 <= len(chapters) <= max_count:
        result.add("chapter_count", "chapters", f"Provide 1 to {max_count} Native Chapters.")
    if not isinstance(chapters, (list, tuple)):
        return result
    previous_to = None
    for index, chapter in enumerate(chapters):
        field_name = f"chapters[{index}]"
        if not isinstance(chapter, Mapping):
            result.add("chapter_type", field_name, "Each Native Chapter must be an object.")
            continue
        _scan(result, chapter, field_name)
        start, end = chapter.get("from"), chapter.get("to")
        if not _number(start) or not _number(end):
            result.add("chapter_time", field_name, "Chapter boundaries must be finite numbers.")
        else:
            if start < 0 or end <= start or (_number(duration_sec) and end > duration_sec):
                result.add("chapter_bounds", field_name, "Chapter boundaries must increase within the video duration.")
            if index == 0 and start != 0:
                result.add("chapter_start", field_name, "The first Native Chapter must start at zero.")
            if index and start != previous_to:
                result.add("chapter_contiguous", field_name, "Native Chapters must be contiguous and monotonic.")
            if end - start < min_stay_sec:
                result.add("chapter_stay", field_name, f"Each Native Chapter must last at least {min_stay_sec} seconds.")
        previous_to = end
        title = chapter.get("content", chapter.get("title", ""))
        if not isinstance(title, str) or not title.strip():
            result.add("chapter_title", field_name, "A Native Chapter title is required.")
        else:
            if any(ord(char) > 0xFFFF or 0xD800 <= ord(char) <= 0xDFFF for char in title):
                result.add("chapter_surrogate", field_name, "Supplementary-plane characters and surrogate code points are unsupported.")
            if sum(1 if ord(char) <= 127 else 2 for char in title) > max_halfwidth:
                result.add("chapter_title_width", field_name, f"Title must fit {max_halfwidth} half-width units.")
    return result


def parse_seek_timestamps(comment_text: str) -> list[tuple[int | None, int]]:
    timestamps = []
    for match in SEEK_RE.finditer(comment_text):
        text = match.group().replace("：", ":")
        part = None
        if "#" in text:
            prefix, text = text.split("#", 1)
            part = int(prefix)
        components = [int(item) for item in text.split(":")]
        if any(item >= 60 for item in components[1:]):
            raise ValueError("Seek Directory seconds and minutes must be below 60.")
        seconds = 0
        for component in components:
            seconds = seconds * 60 + component
        timestamps.append((part, seconds))
    return timestamps


def validate_seek_directory(comment_text, full_chapters, *, duration_sec) -> ValidationResult:
    result = ValidationResult()
    if not isinstance(comment_text, str) or not comment_text.strip():
        result.add("seek_text", "comment_text", "A non-empty Seek Directory is required.")
        return result
    _scan(result, comment_text, "comment_text")
    try:
        timestamps = parse_seek_timestamps(comment_text)
    except ValueError:
        result.add("seek_format", "comment_text", "Seek Directory contains an invalid timestamp.")
        return result
    if not timestamps:
        result.add("seek_missing", "comment_text", "No Bilibili seek timestamps were found.")
    if not _number(duration_sec) or duration_sec <= 0:
        result.add("duration", "duration_sec", "Duration must be a positive finite number.")
    previous = -1
    for part, seconds in timestamps:
        if seconds < previous:
            result.add("seek_monotonic", "comment_text", "Seek timestamps must be monotonic.")
        if (_number(duration_sec) and seconds > duration_sec) or (part is not None and part < 1):
            result.add("seek_bounds", "comment_text", "Seek timestamps must be within the video duration and use positive part numbers.")
        previous = seconds
    present = {seconds for _, seconds in timestamps}
    for index, chapter in enumerate(full_chapters or []):
        start = chapter.get("from", chapter.get("start_sec", chapter.get("start"))) if isinstance(chapter, Mapping) else None
        if not _number(start) or start < 0 or (_number(duration_sec) and start > duration_sec):
            result.add("seek_chapter_time", f"full_chapters[{index}]", "A full chapter requires a valid start time.")
        elif start not in present:
            result.add("seek_coverage", f"full_chapters[{index}]", "The Seek Directory must include every full chapter start.")
    return result
