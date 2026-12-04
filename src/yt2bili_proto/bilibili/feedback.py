"""Public, credential-free GET feedback and read-only Job timeline references.

An injected transport accepts ``transport(urllib.request.Request, timeout=...)``
and returns a dict, bytes, text, or a response with ``read()`` / ``close()``.
Comment results include embedded sub-replies and bounded readback of larger
threads; neither comment pagination nor the legacy XML is a historical archive.
"""

from __future__ import annotations

import json
import math
import re
import xml.etree.ElementTree as ET
import zlib
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from urllib import request
from urllib.parse import urlencode

from .validators import redact_sensitive_data

API = "https://api.bilibili.com"
_TIMESTAMP = re.compile(
    r"(?<![0-9A-Za-z_./:：-])"
    r"(?:[0-9]{1,2}[:：][0-5][0-9][:：][0-5][0-9]|[0-9]{1,3}[:：][0-5][0-9])"
    r"(?![0-9A-Za-z_/:：-]|\.[0-9])"
)
_NON_PLAYBACK_PREFIX = re.compile(
    r"(?:\bversion|版本|\bv)\s*$|[0-9]{4}[-/][0-9]{1,2}[-/][0-9]{1,2}[ T]\s*$", re.I
)
_SECRET_KEY = re.compile(r"cookie|token|secret|password|authorization|api.?key|csrf|voucher", re.I)
_SECRET_TEXT = re.compile(
    r"(?:cookie|token|secret|password|authorization|api.?key|csrf|voucher)\s*[\"']?\s*[:=]"
    r"|https?://[^\s/]*@", re.I
)


class FeedbackError(RuntimeError):
    """A fixed diagnostic that never includes a remote payload or headers."""


def _sanitize(value):
    value = redact_sensitive_data(value)
    if isinstance(value, dict):
        return {str(k): "[REDACTED]" if _SECRET_KEY.search(str(k)) else _sanitize(v)
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(item) for item in value]
    if isinstance(value, str):
        return "[REDACTED]" if _SECRET_TEXT.search(value) else re.sub(r"[\ud800-\udfff]", "[invalid Unicode]", value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _positive_id(value, name):
    if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


def _get(url, *, params=None, transport=None):
    if params:
        url += "?" + urlencode(params)
    response = None
    try:
        response = (transport if transport is not None else request.urlopen)(
            request.Request(url, method="GET", headers={
                "User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/",
            }), timeout=30,
        )
        return response.read() if hasattr(response, "read") else response
    except Exception:
        raise FeedbackError("Public feedback request failed; retry later without credentials.") from None
    finally:
        if response is not None and hasattr(response, "close"):
            try:
                response.close()
            except Exception:
                pass


def _api_get(path, *, params, transport):
    value = _get(API + path, params=params, transport=transport)
    try:
        if isinstance(value, (bytes, str)):
            value = json.loads(value)
        if not isinstance(value, dict) or int(value.get("code", 0)) != 0:
            raise ValueError
        data = value.get("data")
        if not isinstance(data, dict):
            raise ValueError
        return data
    except (ValueError, TypeError, OverflowError):
        raise FeedbackError("Public feedback endpoint is unavailable or returned invalid data.") from None


def fetch_archive_view(bvid_or_aid, *, transport=None):
    """Normalize the public archive view; no Creator Center or login access."""
    identifier = str(bvid_or_aid)
    if identifier.startswith("BV"):
        if not re.fullmatch(r"BV[A-Za-z0-9]+", identifier):
            raise ValueError("Invalid bvid.")
        params = {"bvid": identifier}
    else:
        params = {"aid": _positive_id(identifier.removeprefix("av"), "aid")}
    data = _api_get("/x/web-interface/view", params=params, transport=transport)
    pages = data.get("pages") or []
    if not isinstance(pages, list):
        raise FeedbackError("Public archive pages are invalid.")
    pages = [p for p in pages if isinstance(p, dict)]
    cid = data.get("cid") or (pages[0].get("cid") if pages else None)
    return _sanitize({
        "aid": _positive_id(data.get("aid"), "aid"), "bvid": data.get("bvid"),
        "cid": _positive_id(cid, "cid") if cid is not None else None,
        "title": data.get("title", ""), "pubdate": data.get("pubdate"),
        "duration": data.get("duration"), "stat": data.get("stat") or {}, "pages": pages,
    })


def fetch_player_chapters(aid, cid, *, transport=None):
    """Best-effort public viewpoints; unsigned WBI fallback may be unavailable."""
    for path in ("/x/player/v2", "/x/player/wbi/v2"):
        try:
            data = _api_get(path, params={"aid": aid, "cid": cid}, transport=transport)
            chapters = data.get("view_points") or data.get("chapters") or []
            if isinstance(chapters, list) and chapters:
                return _sanitize([{"from": c.get("from"), "to": c.get("to"),
                                   "title": c.get("content", c.get("title", ""))}
                                  for c in chapters if isinstance(c, dict)])
        except (FeedbackError, ValueError, TypeError):
            continue
    return []


def extract_timestamps_sec(text: str) -> list[int]:
    """Extract distinct playback references in occurrence order, including ：."""
    result = []
    for match in _TIMESTAMP.finditer(text):
        if _NON_PLAYBACK_PREFIX.search(text[:match.start()]):
            continue
        parts = [int(p) for p in re.split("[:：]", match.group())]
        seconds = parts[-1] + parts[-2] * 60 + (parts[0] * 3600 if len(parts) == 3 else 0)
        if seconds not in result:
            result.append(seconds)
    return result


def fetch_comments(aid, *, max_pages=5, since_ts=None, transport=None):
    """Flatten roots, pinned replies and sub-replies, retaining thread identity.

    ``max_pages`` bounds main pages and pages per expanded thread. Embedded
    previews survive unavailable thread expansion; ``sub_replies_complete``
    distinguishes a fully read thread from a bounded or unavailable preview.
    ``main_pages_complete`` records whether the main cursor reached its end;
    later-page failures retain already collected entries with this flag false.
    """
    aid = _positive_id(aid, "aid")
    max_pages = _positive_id(max_pages, "max_pages")
    entries, expanded = {}, set()

    def collect(reply, *, root_id=None, is_top=False):
        if not isinstance(reply, dict) or not reply.get("rpid"):
            return
        rpid = str(reply["rpid"])
        root = root_id or reply.get("root") or reply["rpid"]
        content = reply.get("content") or {}
        message = str(content.get("message", "")) if isinstance(content, dict) else ""
        ctime = int(reply.get("ctime") or 0)
        member = reply.get("member") or {}
        if rpid not in entries:
            entries[rpid] = {
                "rpid": reply["rpid"], "root": root, "parent": reply.get("parent") or 0,
                "ctime": ctime, "message": message, "is_top": is_top,
                "mid": member.get("mid") if isinstance(member, dict) else None,
                "timestamps_sec": extract_timestamps_sec(message), "untrusted_external_text": True,
            }
        elif is_top:
            entries[rpid]["is_top"] = True
        children = reply.get("replies") or []
        children = children if isinstance(children, list) else []
        for child in children:
            collect(child, root_id=root)
        if root_id is not None or reply.get("root"):
            return
        count = int(reply.get("rcount") or 0)
        entries[rpid]["sub_replies_complete"] = count <= len(children)
        if count <= len(children) or rpid in expanded:
            return
        expanded.add(rpid)
        # Root timestamps must not suppress newer children during incremental reads.
        for page in range(1, max_pages + 1):
            try:
                data = _api_get("/x/v2/reply/reply", params={
                    "type": 1, "oid": aid, "root": reply["rpid"], "pn": page, "ps": 20,
                }, transport=transport)
                replies = data.get("replies") or []
                if not isinstance(replies, list):
                    break
                for child in replies:
                    collect(child, root_id=root)
                page_info = data.get("page") or {}
                total = int(page_info.get("count", count))
                size = int(page_info.get("size", 20))
                if page * size >= total:
                    entries[rpid]["sub_replies_complete"] = True
                    break
                if not replies:
                    break
            except (FeedbackError, ValueError, TypeError):
                break

    cursor, main_complete = 0, False
    for _ in range(max_pages):
        try:
            data = _api_get("/x/v2/reply/main", params={
                "type": 1, "oid": aid, "mode": 3, "next": cursor,
            }, transport=transport)
        except FeedbackError:
            if not entries:
                raise
            break
        top = data.get("top") or {}
        tops = list(top.values()) if isinstance(top, dict) else []
        for reply in [*tops, *(data.get("top_replies") or [])]:
            collect(reply, is_top=True)
        for reply in [*(data.get("hots") or []), *(data.get("replies") or [])]:
            collect(reply)
        page = data.get("cursor") or {}
        next_cursor = page.get("next")
        if page.get("is_end"):
            main_complete = True
            break
        if next_cursor is None or next_cursor == cursor:
            break
        cursor = next_cursor
    for entry in entries.values():
        entry["main_pages_complete"] = main_complete
    return _sanitize([entry for entry in entries.values()
                      if since_ts is None or entry["ctime"] >= since_ts])


def _xml_text(value):
    if isinstance(value, str):
        return value.lstrip("\ufeff")
    if not isinstance(value, bytes):
        raise FeedbackError("Danmaku response must be XML bytes or text.")
    for wbits in (-zlib.MAX_WBITS, zlib.MAX_WBITS, zlib.MAX_WBITS | 16):
        try:
            return zlib.decompress(value, wbits).decode("utf-8-sig")
        except (zlib.error, UnicodeError):
            continue
    try:
        return value.decode("utf-8-sig")
    except UnicodeError:
        raise FeedbackError("Danmaku response could not be decoded.") from None


def fetch_danmaku(cid, *, since_ts=None, transport=None):
    """Read the current legacy XML snapshot (not all historical danmaku)."""
    cid = _positive_id(cid, "cid")
    text = _xml_text(_get(f"https://comment.bilibili.com/{cid}.xml", transport=transport))
    # This endpoint needs no DTD/entities; reject expansion before parsing external XML.
    if re.search(r"<!\s*(?:DOCTYPE|ENTITY)\b", text, re.I):
        raise FeedbackError("Danmaku XML contains unsupported declarations.")
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        raise FeedbackError("Danmaku response is not valid XML.") from None
    results = []
    for element in root.iter("d"):
        parts = element.get("p", "").split(",")
        try:
            appear = float(parts[0])
            mode, fontsize, color, ctime = map(int, parts[1:5])
            if not math.isfinite(appear) or appear < 0:
                continue
        except (ValueError, IndexError):
            continue
        if since_ts is not None and ctime < since_ts:
            continue
        results.append({"appear_sec": appear, "mode": mode, "fontsize": fontsize,
                        "color": color, "ctime": ctime, "id": parts[7] if len(parts) > 7 else None,
                        "text": "".join(element.itertext()), "untrusted_external_text": True})
    return _sanitize(results)


def _read_job_json(job_dir, relative):
    """Read only fixed contracts inside this Job, without following symlinks."""
    root = Path(job_dir).resolve()
    path = root / relative
    try:
        if not path.resolve().is_relative_to(root):
            return None
        if any(p.is_symlink() for p in (path, *path.parents) if p != root and p.is_relative_to(root)):
            return None
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _chunk_cues(job_dir, chunk_id):
    if not isinstance(chunk_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", chunk_id):
        return []
    for directory in (Path("chunks") / chunk_id, Path(chunk_id)):
        for name in ("synced_cues.json", "cues_editable.json", "translated_cues.json"):
            raw = _read_job_json(job_dir, directory / name)
            if isinstance(raw, dict):
                raw = raw.get("cues")
            if not isinstance(raw, list):
                continue
            cues = []
            for item in raw:
                if not isinstance(item, dict):
                    continue
                try:
                    start = int(item.get("actual_start_ms", item.get("start_ms")))
                    end = int(item.get("actual_end_ms", item.get("end_ms")))
                    if start < 0 or end < start:
                        continue
                except (TypeError, ValueError, OverflowError):
                    continue
                cues.append({"id": item.get("id", item.get("cue_id")), "start_ms": start, "end_ms": end,
                             "text_en": item.get("text_en", item.get("en_clean", "")),
                             "zh": item.get("final_zh") or item.get("zh") or item.get("zh_initial") or item.get("zh_draft") or ""})
            if cues:
                return sorted(cues, key=lambda c: c["start_ms"])
    return []


def _align(stitched_sec, timeline_map, cue_window, load_cues):
    try:
        ms = round(stitched_sec * 1000)
    except (TypeError, ValueError, OverflowError):
        return None
    if not isinstance(timeline_map, dict) or type(cue_window) is not int or cue_window < 0:
        return None
    chunks = timeline_map.get("chunks") or []
    if not isinstance(chunks, list):
        return None
    for chunk in chunks:
        if not isinstance(chunk, dict):
            continue
        try:
            start, end = int(chunk["stitched_start_ms"]), int(chunk["stitched_end_ms"])
            if not start <= ms <= end:
                continue
            cues = load_cues(chunk.get("chunk_id"))
            if not cues:
                return None
            local_ms = ms - start
            index = min(range(len(cues)), key=lambda i: max(
                cues[i]["start_ms"] - local_ms, local_ms - cues[i]["end_ms"], 0,
            ))
            return _sanitize({"chunk_id": chunk["chunk_id"], "chunk_local_ms": local_ms,
                              "cue_id": cues[index]["id"],
                              "nearby_cues": cues[max(0, index - cue_window):index + cue_window + 1]})
        except (KeyError, ValueError, TypeError, OverflowError):
            continue
    return None


def align_timestamp_to_job(job_dir: Path, stitched_sec: float, *, timeline_map: dict | None = None,
                           cue_window: int = 1) -> dict | None:
    """Use existing contracts only; never synthesize a map or mutate a Job.

    Inclusive Chunk boundaries select the first matching Chunk at a seam.
    Synced ``actual_*`` times refer to dubbed playback; fallback files use
    ``start_ms`` / ``end_ms`` when actual times are absent.
    """
    if job_dir is None:
        return None
    if timeline_map is None:
        timeline_map = _read_job_json(job_dir, "timeline_map.json")
    return _align(stitched_sec, timeline_map, cue_window, lambda cid: _chunk_cues(job_dir, cid))


def _since_timestamp(since):
    if since is None:
        return None
    if isinstance(since, bool):
        raise ValueError("since must be ISO-8601 or Unix seconds.")
    try:
        value = float(since)
    except (ValueError, TypeError):
        date = datetime.fromisoformat(str(since).replace("Z", "+00:00"))
        value = date.replace(tzinfo=timezone.utc).timestamp() if date.tzinfo is None else date.timestamp()
    if not math.isfinite(value) or value < 0:
        raise ValueError("since must be a finite non-negative timestamp.")
    return value


def fetch_feedback(*, bvid=None, aid=None, cid=None, job_dir=None, since=None,
                   max_comment_pages=5, transport=None) -> dict:
    """Collect structured clues with explicit partial-data diagnostics."""
    timeline = _read_job_json(job_dir, "timeline_map.json") if job_dir is not None else None
    has_timeline = isinstance(timeline, dict) and isinstance(timeline.get("chunks"), list) and bool(timeline["chunks"])
    out = {"ok": True, "command": "feedback-fetch", "mode": "job_aligned" if has_timeline else "online_only",
           "status": "succeeded", "archive": None, "chapters": [], "comments": [], "danmaku": [],
           "untrusted_external_text": True, "warnings": [], "violations": [],
           "coverage": {"comments": "bounded_pages_and_thread_previews", "danmaku": "current_xml_snapshot"}}
    try:
        since_ts = _since_timestamp(since)
        max_comment_pages = _positive_id(max_comment_pages, "max_comment_pages")
        if bvid is None and aid is None and job_dir is not None:
            receipt = _read_job_json(job_dir, "publish_receipt.json") or {}
            if not isinstance(receipt, dict):
                raise ValueError("Invalid Publish Receipt.")
            bvid, aid = receipt.get("bvid"), receipt.get("aid")
            cid = cid if cid is not None else receipt.get("cid")
        if bvid is None and aid is None:
            raise ValueError("Provide bvid, aid, or a Job with a Publish Receipt.")
        if aid is not None:
            aid = _positive_id(aid, "aid")
        if cid is not None:
            cid = _positive_id(cid, "cid")
        archive = fetch_archive_view(bvid if bvid is not None else aid, transport=transport)
        if aid is not None and archive["aid"] != aid:
            raise ValueError("Archive identifiers disagree.")
        out["archive"] = archive
        aid = archive["aid"]
        cid = _positive_id(cid if cid is not None else archive["cid"], "cid")
        known_cids = {str(p.get("cid")) for p in archive["pages"]} or {str(archive["cid"])}
        if str(cid) not in known_cids:
            raise ValueError("cid does not belong to the public archive.")
        out.update(aid=aid, bvid=archive["bvid"], cid=cid, since_ts=since_ts)
    except (ValueError, TypeError, OverflowError, FeedbackError):
        return out | {"ok": False, "status": "blocked", "violations": [{
            "code": "archive_or_input_unavailable", "message": "Check public archive identifiers, since, page limit and the read-only Publish Receipt.",
        }]}
    out["chapters"] = fetch_player_chapters(aid, cid, transport=transport)
    for name, fetcher, identifier, kwargs in (
        ("comments", fetch_comments, aid, {"max_pages": max_comment_pages}),
        ("danmaku", fetch_danmaku, cid, {}),
    ):
        try:
            out[name] = fetcher(identifier, since_ts=since_ts, transport=transport, **kwargs)
            if name == "comments" and any(not c["main_pages_complete"] or not c.get("sub_replies_complete", True)
                                          for c in out[name]):
                out["warnings"].append({"code": "comments_incomplete", "message": "Comment page or thread readback is incomplete; collected replies are retained."})
        except Exception:
            out.update(ok=False, status="partial")
            out["violations"].append({"code": f"{name}_unavailable", "message": f"Public {name} could not be read; retry later without credentials."})
    if has_timeline:
        load_cues = lru_cache(maxsize=None)(lambda chunk_id: _chunk_cues(job_dir, chunk_id))
        for item in out["danmaku"]:
            item["timeline_alignment"] = _align(item["appear_sec"], timeline, 1, load_cues)
        for comment in out["comments"]:
            comment["timeline_alignment"] = [{"timestamp_sec": sec, "alignment": _align(sec, timeline, 1, load_cues)}
                                             for sec in comment["timestamps_sec"]]
    return _sanitize(out)


def cmd_feedback_fetch(args) -> dict:
    job_dir = None
    if args.job is not None:
        root = Path(args.jobs_root or args.jobs_dir).resolve()
        job_dir = (root / args.job).resolve()
        if not job_dir.is_relative_to(root) or not job_dir.is_dir():
            raise ValueError("Job must be an existing directory within jobs-root.")
    return fetch_feedback(bvid=args.bvid, aid=args.aid, job_dir=job_dir, since=args.since,
                          max_comment_pages=args.max_comment_pages)
