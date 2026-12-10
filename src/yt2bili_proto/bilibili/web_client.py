"""Small Creator Center client with pacing and an explicit human-pause boundary.

The injectable transport accepts ``transport(urllib.request.Request, timeout=...)``
and returns a JSON dict, JSON bytes, or a response with ``read()`` / ``close()``.
Cookies are read lazily, so planning never needs access to a credential file.
"""

from __future__ import annotations

import copy
import json
import random
import time
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .validators import contains_sensitive_data, redact_sensitive_data, validate_native_chapters


class BiliApiError(RuntimeError):
    def __init__(self, code, reason: str = "Bilibili rejected the request."):
        self.code = code
        self.reason = reason
        super().__init__(f"Bilibili error {code}: {reason}")


class BiliTransportError(BiliApiError):
    def __init__(self):
        super().__init__("transport", "Request outcome is unknown; read remote state before repeating a write.")


class HumanVerificationRequiredError(BiliApiError):
    def __init__(self, code, reason="Bilibili requires human verification.", next_action=None):
        self.next_action = redact_sensitive_data(next_action) if next_action else "Resolve login or captcha in a normal browser session, refresh the external cookies, then resume."
        # Reasons supplied by the platform may contain a voucher or credentials.
        super().__init__(code, redact_sensitive_data(reason))


def check_bili_response(response: dict) -> None:
    code = response.get("code", 0)
    try:
        code = int(code)
    except (TypeError, ValueError):
        raise BiliApiError("response", "Invalid response code.") from None

    def challenged(value) -> bool:
        if isinstance(value, dict):
            for key, item in value.items():
                if key in {"v_voucher", "voucher", "challenge", "captcha", "geetest", "need_verify", "verify_url"} and item:
                    return True
                if challenged(item):
                    return True
        elif isinstance(value, list):
            return any(challenged(item) for item in value)
        return False

    message = str(response.get("message", response.get("msg", ""))).lower()
    if code in {-352, -101, 21007} or challenged(response) or any(word in message for word in ("captcha", "challenge", "验证码", "验证登录", "风控")):
        raise HumanVerificationRequiredError(code)
    if code != 0:
        raise BiliApiError(code)


class BiliWebClient:
    MEMBER = "https://member.bilibili.com"
    API = "https://api.bilibili.com"

    def __init__(self, cookie_file: str | Path, *, transport=None, min_interval_sec=1.5,
                 max_retries=3, timeout_sec=30, sleeper=time.sleep, clock=time.monotonic,
                 jitter=None):
        if min_interval_sec < 0 or max_retries < 0:
            raise ValueError("Pacing and retry counts must be non-negative.")
        self._cookie_file = Path(cookie_file)
        self._cookies = None
        self.transport = transport or urlopen
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.timeout_sec = timeout_sec
        self.sleeper = sleeper
        self.clock = clock
        self.jitter = jitter or (lambda: random.uniform(0, 0.5))
        self._last_call = None

    def refresh_cookies(self) -> None:
        self._cookies = None

    def _load_cookies(self) -> dict:
        if self._cookies is None:
            try:
                value = json.loads(self._cookie_file.read_text(encoding="utf-8"))
                if "cookie_info" in value:
                    cookies = {item["name"]: str(item["value"]) for item in value["cookie_info"]["cookies"]}
                else:
                    cookies = {name: str(item) for name, item in value.items()}
                if not cookies.get("SESSDATA") or not cookies.get("bili_jct"):
                    raise ValueError
                if any("\r" in item or "\n" in item or ";" in item for item in cookies.values()):
                    raise ValueError
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                raise BiliApiError("credentials", "External cookie file is missing or invalid.") from None
            self._cookies = cookies
        return self._cookies

    def _request(self, method: str, url: str, *, params=None, payload=None, json_body=False, headers=None):
        cookies = self._load_cookies()
        request_headers = {
            "Cookie": "; ".join(f"{key}={value}" for key, value in cookies.items()),
            "User-Agent": "Mozilla/5.0",
            "Referer": self.MEMBER + "/",
        }
        request_headers.update(headers or {})
        if params:
            url += "?" + urlencode(params)
        body = None
        if payload is not None:
            payload = copy.deepcopy(payload)
            payload["csrf"] = cookies["bili_jct"]
            if json_body:
                body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
                request_headers["Content-Type"] = "application/json"
            else:
                body = urlencode(payload).encode("utf-8")
                request_headers["Content-Type"] = "application/x-www-form-urlencoded"
        for attempt in range(self.max_retries + 1):
            if self._last_call is not None:
                wait = self.min_interval_sec - (self.clock() - self._last_call)
                if wait > 0:
                    self.sleeper(wait)
            self._last_call = self.clock()
            response = None
            try:
                response = self.transport(Request(url, data=body, headers=request_headers, method=method), timeout=self.timeout_sec)
                value = response if isinstance(response, dict) else (response.read() if hasattr(response, "read") else response)
                if isinstance(value, bytes):
                    value = value.decode("utf-8")
                if isinstance(value, str):
                    try:
                        value = json.loads(value)
                    except ValueError:
                        if any(marker in value.lower() for marker in ("captcha", "geetest", "v_voucher", "login-challenge")):
                            raise HumanVerificationRequiredError("challenge_payload")
                        raise
                if not isinstance(value, dict):
                    raise ValueError
            except HumanVerificationRequiredError:
                raise
            except HTTPError as error:
                if error.code in (401, 403):
                    raise HumanVerificationRequiredError(error.code) from None
                raise BiliTransportError() from None
            except Exception:
                # Transport exceptions may contain request headers or cookie values.
                raise BiliTransportError() from None
            finally:
                if response is not None and hasattr(response, "close"):
                    try:
                        response.close()
                    except Exception:
                        pass
            try:
                check_bili_response(value)
            except BiliApiError as error:
                if error.code == -702 and attempt < self.max_retries:
                    self.sleeper(2 ** attempt + self.jitter())
                    continue
                raise
            return redact_sensitive_data(value.get("data", {}), tuple(cookies.values()))
        raise BiliApiError(-702)

    def fetch_human_type2_list(self):
        return self._request("GET", self.MEMBER + "/x/vupre/web/archive/human/type2/list")

    def fetch_viewpoint_rule(self):
        return self._request("GET", self.MEMBER + "/x/web/viewpoint/rule")

    def get_archive_status(self, bvid_or_aid):
        identifier = str(bvid_or_aid)
        params = {"bvid": identifier} if identifier.startswith("BV") else {"aid": identifier.removeprefix("av")}
        data = self._request("GET", self.MEMBER + "/x/vupre/web/archive/view", params=params)
        if not isinstance(data, dict) or not isinstance(data.get("archive"), dict):
            raise BiliApiError("response", "Archive status is missing the complete archive payload.")
        archive = copy.deepcopy(data["archive"])
        videos = data.get("videos", archive.get("videos", []))
        if videos and "videos" not in archive:
            archive["videos"] = copy.deepcopy(videos)
        chapter = data.get("chapter", archive.get("chapter", {})) or {}
        human_type2 = archive.get("human_type2")
        if isinstance(human_type2, dict):
            human_type2 = human_type2.get("id")
        return {
            "aid": archive.get("aid", data.get("aid")),
            "bvid": archive.get("bvid", data.get("bvid")),
            "cid": videos[0].get("cid") if videos else archive.get("cid", data.get("cid")),
            "state": archive.get("state"),
            "is_only_self": archive.get("is_only_self"),
            "xcode_state": archive.get("xcode_state", data.get("xcode_state")),
            "human_type2": human_type2,
            "chapter_can_edit": chapter.get("can_edit") is True or chapter.get("can_edit") == 1,
            "chapter_can_edit_reason": chapter.get("can_edit_msg"),
            "raw_archive": archive,
        }

    def edit_archive(self, archive_payload):
        payload = copy.deepcopy(archive_payload)
        if not payload.get("aid"):
            raise ValueError("Web edit requires the complete archive payload including aid.")
        payload.update(new_web_edit=1, topic_grey=1)
        return self._request("POST", self.MEMBER + "/x/vu/web/edit", payload=payload,
                             json_body=True, headers={"X-Event-TraceID": str(uuid.uuid4())})

    def submit_native_chapters(self, aid, cid, chapters):
        duration = chapters[-1].get("to") if isinstance(chapters, (list, tuple)) and chapters and isinstance(chapters[-1], dict) else None
        validation = validate_native_chapters(chapters, duration_sec=duration)
        if not validation.ok:
            raise ValueError("Native Chapters failed local validation.")
        cards = [{"from": item["from"], "to": item["to"], "content": item.get("content", item.get("title"))} for item in chapters]
        return self._request("POST", self.MEMBER + "/x/web/card/submit", payload={
            "aid": aid, "cid": cid, "type": 2, "permanent": "true", "cards": json.dumps(cards, ensure_ascii=True),
        })

    def get_native_chapters(self, aid, cid):
        """Normalize the type-2 catalog's state, never a per-card state, as live."""
        data = self._request("GET", self.MEMBER + "/x/web/allcards", params={"aid": aid, "cid": cid})
        if not isinstance(data, dict) or not isinstance(data.get("catalog"), list):
            raise BiliApiError("response", "Chapter catalog readback is missing its catalog list.")
        catalogs = [item for item in data["catalog"] if isinstance(item, dict) and item.get("type") == 2]
        if len(catalogs) > 1:
            raise BiliApiError("response", "Multiple chapter catalogs make live-state verification ambiguous.")
        chapter = catalogs[0] if catalogs else {}
        cards = chapter.get("cards", [])
        if not isinstance(cards, list):
            raise BiliApiError("response", "Chapter catalog cards must be a list.")
        return {**data, "catalog_state": chapter.get("state"), "cards": cards}

    def poll_chapters_live(self, aid, cid, *, timeout_sec=180, poll_interval_sec=10):
        if timeout_sec < 0 or poll_interval_sec <= 0:
            raise ValueError("Polling requires a non-negative timeout and positive interval.")
        deadline = self.clock() + timeout_sec
        while True:
            data = self.get_native_chapters(aid, cid)
            if isinstance(data, dict) and data.get("catalog_state") == 1:
                return data
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise TimeoutError("Native Chapters have not been verified live; reconcile before submitting again.")
            self.sleeper(min(poll_interval_sec, remaining))

    def post_comment(self, aid, message):
        if not isinstance(message, str) or contains_sensitive_data(message):
            raise ValueError("Comment text contains credential or local-path markers.")
        data = self._request("POST", self.API + "/x/v2/reply/add", payload={"type": 1, "oid": aid, "message": message})
        reply = data.get("reply", data) if isinstance(data, dict) else {}
        if not reply.get("rpid"):
            raise BiliTransportError()
        return reply

    def pin_comment(self, aid, rpid):
        return self._request("POST", self.API + "/x/v2/reply/top", payload={"type": 1, "oid": aid, "rpid": rpid, "action": 1})

    def list_top_comments(self, aid, *, max_pages=50):
        """Read pinned and existing replies; refuse an incomplete duplicate check."""
        results = {}
        cursor = 0
        for _ in range(max_pages):
            data = self._request("GET", self.API + "/x/v2/reply/main", params={"type": 1, "oid": aid, "mode": 3, "next": cursor})
            if not isinstance(data, dict):
                raise BiliApiError("response", "Comment readback is invalid.")
            top = data.get("top", {}) or {}
            tops = data.get("top_replies", []) or []
            tops += [item for item in top.values() if isinstance(item, dict) and item.get("rpid")]
            for is_top, replies in ((True, tops), (False, data.get("replies", []) or [])):
                for reply in replies:
                    rpid = reply.get("rpid")
                    if rpid and rpid not in results:
                        results[rpid] = {"rpid": rpid, "message": reply.get("content", {}).get("message", ""), "is_top": is_top,
                                         "mid": reply.get("member", {}).get("mid")}
            page = data.get("cursor", {})
            if page.get("is_end") is True:
                return list(results.values())
            next_cursor = page.get("next")
            if next_cursor is None or next_cursor == cursor:
                raise BiliApiError("response", "Comment readback did not prove that all existing replies were checked.")
            cursor = next_cursor
        raise BiliApiError("response", "Comment readback exceeded its page limit; duplicate prevention requires complete readback.")
