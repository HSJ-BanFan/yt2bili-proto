"""Optional source captions. Local acoustic words remain the timing authority.

Policy v1 is deliberately conservative; see docs/issue29-core.md for thresholds.
No exception messages, source URLs, or transport metadata enter the audit record.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import unicodedata
from copy import deepcopy
from bisect import bisect_left
from dataclasses import asdict, dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Literal, Protocol
from urllib.parse import parse_qs, urlparse

from .utils import run_cmd, write_json

CAPTION_POLICY = "local-caption-v1"
MAX_CAPTION_BYTES = 2_000_000
MAX_SPANS = 20_000
Provenance = Literal["manual", "auto"]


@dataclass(frozen=True)
class RawSourceCaption:
    content: str
    language: str
    provenance: Provenance = "auto"
    format: str = "vtt"
    origin: str = "sidecar"


@dataclass(frozen=True)
class CaptionSpan:
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class VerifiedSourceCaption:
    status: str
    reason: str
    provenance: str = "auto"
    language: str = ""
    origin: str = ""
    raw_digest: str = ""
    spans: tuple[CaptionSpan, ...] = ()
    metrics: dict[str, float | int] = field(default_factory=dict)

    @property
    def accepted(self) -> bool:
        return self.status in ("verified_manual", "verified_auto")

    def audit(self) -> dict[str, Any]:
        return {"policy": CAPTION_POLICY, **asdict(self)}


class SourceCaptionFetcher(Protocol):
    def fetch(self, source: str, *, source_language: str, scratch_dir: Path,
              sidecar: Path | None = None, provenance: Provenance = "auto") -> RawSourceCaption | None: ...


def _language(lang: str) -> str:
    return lang.lower().replace("_", "-").split("-")[0]


def _bounded_read(path: Path) -> str:
    with path.open("rb") as handle:
        raw = handle.read(MAX_CAPTION_BYTES + 1)
    if len(raw) > MAX_CAPTION_BYTES:
        raise ValueError("caption exceeds byte budget")
    return raw.decode("utf-8-sig")


class DefaultSourceCaptionFetcher:
    """Use the existing command seam for yt-dlp; local sidecars need no process.

    Caller supplies a unique external scratch directory. Commands are bounded to
    a 45-second metadata probe and a 30-second bounded native-track download,
    without cookies, retry loops or translation requests.
    """

    def __init__(self, command: Callable[..., Any] = run_cmd):
        self.command = command

    def fetch(self, source: str, *, source_language: str, scratch_dir: Path,
              sidecar: Path | None = None, provenance: Provenance = "auto") -> RawSourceCaption | None:
        if provenance not in ("manual", "auto"):
            raise ValueError("invalid caption provenance")
        if sidecar is not None:
            return RawSourceCaption(_bounded_read(sidecar), source_language, provenance,
                                    sidecar.suffix.lstrip("."), "sidecar")
        if not source.startswith(("https://", "http://")):
            return None
        proc = self.command(["yt-dlp", "--skip-download", "--dump-single-json", "--no-warnings",
                             "--retries", "0", "--socket-timeout", "15", source], timeout=45)
        metadata = json.loads(proc.stdout)
        chosen = None
        for kind, table in (("manual", "subtitles"), ("auto", "automatic_captions")):
            for lang, formats in (metadata.get(table) or {}).items():
                if _language(lang) != _language(source_language):
                    continue
                for fmt in formats:
                    url = str(fmt.get("url", ""))
                    query = parse_qs(urlparse(url).query)
                    if "tlang" in query or (_language(query.get("lang", [lang])[0]) != _language(source_language)):
                        continue
                    if fmt.get("ext") in ("json3", "vtt", "srt") and url.startswith("https://"):
                        chosen = (kind, lang, fmt["ext"], url)
                        break
                if chosen:
                    break
            if chosen:
                break
        if chosen is None:
            return None
        kind, lang, ext, url = chosen
        scratch_dir.mkdir(parents=True, exist_ok=True)
        path = scratch_dir / ("source-caption." + ext)
        # Fetch exactly the screened native URL. Re-selecting by language via
        # yt-dlp could choose a platform-generated tlang variant instead.
        self.command(["curl.exe" if os.name == "nt" else "curl", "--fail", "--silent", "--show-error", "--max-time", "30",
                      "--max-filesize", str(MAX_CAPTION_BYTES), "--output", str(path), url], timeout=35)
        return RawSourceCaption(_bounded_read(path), lang, kind, ext, "platform")


def _tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:['’][^\W_]+)?", unicodedata.normalize("NFKC", text).casefold())


def _similarity(left: str, right: str) -> float:
    return SequenceMatcher(None, _tokens(left), _tokens(right), autojunk=False).ratio()


def _parse(raw: RawSourceCaption) -> tuple[CaptionSpan, ...]:
    if len(raw.content.encode("utf-8")) > MAX_CAPTION_BYTES:
        raise ValueError("caption exceeds byte budget")
    spans = []
    if raw.format == "json3":
        data = json.loads(raw.content)
        for event in data.get("events", []):
            if not event.get("segs"):
                continue
            text = "".join(s["utf8"] for s in event["segs"])
            if text.strip():
                start = int(event["tStartMs"])
                spans.append(CaptionSpan(start, start + int(event["dDurationMs"]), text.strip()))
    elif raw.format in ("srt", "vtt"):
        def time_ms(value):
            parts = value.replace(",", ".").split(":")
            if len(parts) not in (2, 3) or not re.fullmatch(r"\d{2}\.\d{3}", parts[-1]):
                raise ValueError("invalid caption clock")
            if float(parts[-1]) >= 60 or int(parts[-2]) >= 60:
                raise ValueError("invalid caption clock range")
            return int(round(sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts))) * 1000))
        for block in re.split(r"\n\s*\n", raw.content.replace("\r", "").strip()):
            lines = block.splitlines()
            idx = next((i for i, line in enumerate(lines) if "-->" in line), None)
            if idx is None:
                if not block.startswith(("WEBVTT", "NOTE", "STYLE", "REGION")):
                    raise ValueError("malformed caption block")
                continue
            match = re.fullmatch(r"\s*([\d:.,]+)\s+-->\s+([\d:.,]+)(?:\s+.*)?", lines[idx])
            if not match:
                raise ValueError("malformed caption time")
            text = html.unescape(re.sub(r"<[^>]*>", "", " ".join(lines[idx + 1:]))).strip()
            spans.append(CaptionSpan(time_ms(match[1]), time_ms(match[2]), text))
    else:
        raise ValueError("unsupported caption format")
    if not spans or len(spans) > MAX_SPANS:
        raise ValueError("empty or oversized caption spans")
    for span in spans:
        if span.start_ms < 0 or span.end_ms <= span.start_ms or span.end_ms - span.start_ms > 30_000 or len(span.text) > 2000 or not _tokens(span.text):
            raise ValueError("invalid caption span")
    if spans != sorted(spans, key=lambda s: (s.start_ms, s.end_ms)):
        raise ValueError("unordered caption spans")
    return tuple(spans)


def parse_source_caption(raw: RawSourceCaption) -> tuple[CaptionSpan, ...]:
    """Public bounded parser for Job-to-Chunk projection; does not establish trust."""
    return _parse(raw)


def _midpoints(words):
    return [(int(w["start_ms"]) + int(w["end_ms"])) / 2 for w in words]


def _associated_words(span: CaptionSpan, words: list[dict[str, Any]], midpoints=None) -> list[dict[str, Any]]:
    midpoints = _midpoints(words) if midpoints is None else midpoints
    return words[bisect_left(midpoints, span.start_ms):bisect_left(midpoints, span.end_ms)]


def _local_ok(span: CaptionSpan, words: list[dict[str, Any]]) -> bool:
    if not words:
        return False
    text = " ".join(str(w["word"]) for w in words)
    def facts(value):
        tokens = _tokens(value)
        negations = {t for t in tokens if t in {"not", "never", "no", "without", "cannot", "can't", "won't", "don't", "doesn't", "isn't", "wasn't"}}
        numbers = set(re.findall(r"\b\d+(?:\.\d+)?\b", value))
        identities = set(re.findall(r"\b[\w]+(?:[._/][\w]+)+\b", value))
        return negations, numbers, identities
    if facts(span.text) != facts(text):
        return False
    # Short spans cannot settle a competing lexical guess without exact agreement.
    if len(words) > 256:
        return False
    lex = _similarity(span.text, text)
    threshold = 1.0 if min(len(_tokens(span.text)), len(_tokens(text))) < 4 else 0.72
    return (lex >= threshold and abs(span.start_ms - int(words[0]["start_ms"])) <= 500
            and abs(span.end_ms - int(words[-1]["end_ms"])) <= 500)


def verify_source_caption(raw: RawSourceCaption | None, words: list[dict[str, Any]], *,
                          source_language: str = "en") -> VerifiedSourceCaption:
    if raw is None:
        return VerifiedSourceCaption("missing", "no eligible source track")
    info = dict(provenance=raw.provenance, language=raw.language, origin=raw.origin,
                raw_digest=hashlib.sha256(raw.content.encode("utf-8")).hexdigest())
    def reject(status, reason, metrics=None):
        return VerifiedSourceCaption(status, reason, **info, metrics=metrics or {})
    if raw.provenance not in ("manual", "auto") or raw.origin not in ("platform", "sidecar"):
        return reject("rejected_provenance", "unsupported provenance or origin")
    if _language(raw.language) != _language(source_language):
        return reject("rejected_language", "source language code mismatch")
    try:
        spans = _parse(raw)
    except (ValueError, TypeError, KeyError, OverflowError, AttributeError):
        return reject("rejected_malformed", "caption parsing failed")
    letters = [c for s in spans for c in s.text if c.isalpha()]
    if _language(source_language) == "en" and (not letters or sum(c.isascii() for c in letters) / len(letters) < 0.85):
        return reject("rejected_language", "source script incompatible with English")
    # Overlap/rolling windows are rejected, rather than counted repeatedly as coverage.
    overlap = sum(max(0, a.end_ms - b.start_ms) for a, b in zip(spans, spans[1:]))
    duration = sum(s.end_ms - s.start_ms for s in spans)
    duplicates = sum(a.text == b.text and b.start_ms - a.end_ms < 1000 for a, b in zip(spans, spans[1:]))
    if overlap > duration * 0.05 or duplicates >= max(1, len(spans) // 5):
        return reject("rejected_duplicates", "overlapping rolling or duplicate spans")
    speech_ms = sum(max(0, int(w["end_ms"]) - int(w["start_ms"])) for w in words)
    starts = [s.start_ms for s in spans]
    ends = []
    for span in spans:
        ends.append(max(ends[-1] if ends else 0, span.end_ms))
    covered_ms = 0
    for word in words:
        lo, hi = int(word["start_ms"]), int(word["end_ms"])
        # Parsed spans are ordered and essentially disjoint. Include tiny
        # tolerated overlaps once by merging intersections within this word.
        intersections = [(max(lo, s.start_ms), min(hi, s.end_ms))
                         for s in spans[max(0, bisect_left(ends, lo)):bisect_left(starts, hi)]]
        prior_end = lo
        for start, end in intersections:
            covered_ms += max(0, end - max(prior_end, start))
            prior_end = max(prior_end, end)
    coverage = min(1.0, covered_ms / speech_ms) if speech_ms else 0.0
    weighted_similarity = 0.0
    accepted_ms = 0
    endpoint_errors = []
    midpoints = _midpoints(words)
    for span in spans:
        local = _associated_words(span, words, midpoints)
        local_ms = sum(max(0, int(w["end_ms"]) - int(w["start_ms"])) for w in local)
        if local:
            endpoint_errors.append(max(abs(span.start_ms - int(local[0]["start_ms"])),
                                       abs(span.end_ms - int(local[-1]["end_ms"]))))
        if len(local) <= 256:
            weighted_similarity += local_ms * _similarity(span.text, " ".join(str(w["word"]) for w in local))
        if _local_ok(span, local):
            accepted_ms += local_ms
    alignment = min(1.0, weighted_similarity / speech_ms) if speech_ms else 0.0
    associated_coverage = min(1.0, accepted_ms / speech_ms) if speech_ms else 0.0
    metrics = {"speech_ms": speech_ms, "coverage": round(coverage, 4), "alignment": round(alignment, 4),
               "locally_accepted_coverage": round(associated_coverage, 4), "span_count": len(spans),
               "max_local_endpoint_error_ms": max(endpoint_errors, default=0)}
    if coverage < 0.75:
        return reject("rejected_low_coverage", "less than 75 percent acoustic speech coverage", metrics)
    if alignment < 0.68 or associated_coverage < 0.65:
        return reject("rejected_low_alignment", "lexical or temporal local association below policy", metrics)
    return VerifiedSourceCaption("verified_" + raw.provenance, "accepted reference, not proof of source truth",
                                 **info, spans=spans, metrics=metrics)


def acquire_source_caption(source: str, words: list[dict[str, Any]], *, scratch_dir: Path,
                           source_language: str = "en", sidecar: Path | None = None,
                           provenance: Provenance = "auto", fetcher: SourceCaptionFetcher | None = None,
                           audit_path: Path | None = None) -> VerifiedSourceCaption:
    try:
        raw = (fetcher or DefaultSourceCaptionFetcher()).fetch(source, source_language=source_language,
                scratch_dir=scratch_dir, sidecar=sidecar, provenance=provenance)
        result = verify_source_caption(raw, words, source_language=source_language)
    except Exception as exc:
        result = VerifiedSourceCaption("fetch_failed", "acquisition failed: " + type(exc).__name__)
    if audit_path is not None:
        write_json(audit_path, result.audit())
    return result


def caption_boundary_weights(track: VerifiedSourceCaption, words: list[dict[str, Any]]) -> dict[int, float]:
    """Return soft rewards at existing word cut indices; never change acoustic words."""
    if not track.accepted:
        return {}
    rewards = {}
    midpoints = _midpoints(words)
    for span in track.spans:
        local = _associated_words(span, words, midpoints)
        if not _local_ok(span, local):
            continue
        caption_tokens = re.findall(r"[^\W_]+(?:['’][^\W_]+)?[.,;:!?]?", span.text)
        # Require exact adjacent token anchors for punctuation inside a span.
        for j in range(max(1, bisect_left(midpoints, span.start_ms)), min(len(words), bisect_left(midpoints, span.end_ms) + 1)):
            if not span.start_ms <= int(words[j - 1]["end_ms"]) <= span.end_ms + 100:
                continue
            left, right = _tokens(str(words[j - 1]["word"])), _tokens(str(words[j]["word"]))
            if not left or not right:
                continue
            for k, token in enumerate(caption_tokens):
                if _tokens(token) != left or not re.search(r"[.,;:!?]$", token):
                    continue
                end = k == len(caption_tokens) - 1
                if (end and abs(span.end_ms - int(words[j - 1]["end_ms"])) <= 500) or (
                        not end and _tokens(caption_tokens[k + 1]) == right):
                    rewards[j] = max(rewards.get(j, 0), 300.0 if token[-1] in ".!?" else 160.0)
    return rewards


def attach_source_caption(cues: list[dict[str, Any]], track: VerifiedSourceCaption) -> list[dict[str, Any]]:
    """Attach only whole, locally matched spans. Partial or contradictory spans stay unconfirmed."""
    result = deepcopy(cues)
    span_starts = [s.start_ms for s in track.spans]
    for cue in result:
        cue["source_caption_status"] = track.status
        cue["source_caption_digest"] = track.raw_digest
        references = []
        nearby = track.spans[bisect_left(span_starts, int(cue["start_ms"]) - 250):bisect_left(span_starts, int(cue["end_ms"]) + 251)] if track.accepted else ()
        for span in nearby:
            # Do not copy a complete long caption into a smaller cue.
            if len(span.text) > 600 or span.start_ms < int(cue["start_ms"]) - 250 or span.end_ms > int(cue["end_ms"]) + 250:
                continue
            local = _associated_words(span, cue.get("words") or [])
            if not _local_ok(span, local):
                continue
            references.append({"text": span.text[:600], "source": track.status, "provenance": track.provenance,
                "confirmed": track.provenance == "manual", "locally_verified": True,
                "start_ms": span.start_ms, "end_ms": span.end_ms, "raw_digest": track.raw_digest})
        cue["source_caption_references"] = references
        existing = [e for e in cue.get("confirmed_source_evidence", []) if not _caption_evidence(e)]
        cue["confirmed_source_evidence"] = existing + accepted_manual_references(cue)
    return result


def _caption_evidence(entry: Any) -> bool:
    # Imported attestations have a separate, strict contract from local caption references.
    if (isinstance(entry, dict)
        and set(entry) == {"cue_id", "text", "source", "provenance", "confirmed", "reason"}
        and entry.get("provenance") in ("direct_audio_review", "verified_manual_caption")
        and type(entry.get("cue_id")) is int and type(entry.get("confirmed")) is bool
        and all(isinstance(entry.get(k), str) and entry[k].strip() for k in ("text", "source", "reason"))):
        return False
    return isinstance(entry, dict) and ("provenance" in entry or "caption" in str(entry.get("source", ""))
                                     or entry.get("source") in ("verified_auto", "verified_manual", "auto", "platform_auto", "platform_manual"))


def accepted_manual_references(cue: dict[str, Any]) -> list[dict[str, Any]]:
    """Recheck local association at the consumer boundary; a caller flag cannot promote auto."""
    accepted = []
    if cue.get("source_caption_status") != "verified_manual" or not cue.get("source_caption_digest"):
        return accepted
    for ref in cue.get("source_caption_references", []):
        if not isinstance(ref, dict) or ref.get("source") != "verified_manual" or ref.get("provenance") != "manual":
            continue
        if ref.get("locally_verified") is not True or not isinstance(ref.get("text"), str):
            continue
        if ref.get("raw_digest") != cue.get("source_caption_digest") or len(ref["text"]) > 600:
            continue
        try:
            span = CaptionSpan(int(ref["start_ms"]), int(ref["end_ms"]), ref["text"])
            if span.start_ms < int(cue["start_ms"]) - 250 or span.end_ms > int(cue["end_ms"]) + 250:
                continue
            if _local_ok(span, _associated_words(span, cue.get("words") or [])):
                accepted.append({**ref, "confirmed": True})
        except (KeyError, TypeError, ValueError):
            continue
    return accepted


def manual_lexical_reference(cue: dict[str, Any]) -> str:
    refs = accepted_manual_references(cue)
    text = " ".join(r["text"] for r in refs)[:600]
    acoustic = str(cue.get("text_en") or "")
    return text if text and _similarity(text, acoustic) < 0.98 else ""


def confirmed_evidence(cue: dict[str, Any]) -> list[dict[str, Any]]:
    ordinary = [deepcopy(e) for e in cue.get("confirmed_source_evidence", [])
                if isinstance(e, dict) and not _caption_evidence(e) and e.get("confirmed") is True
                and isinstance(e.get("text"), str) and e["text"].strip()
                and isinstance(e.get("source"), str) and e["source"].strip()]
    return ordinary + accepted_manual_references(cue)
