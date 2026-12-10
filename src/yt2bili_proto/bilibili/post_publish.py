"""Independently persisted, remote-first post-publish substeps.

Receipts use top-level ``aid``, ``bvid``, ``cid`` and ``substeps``. A Publish
Plan can be supplied separately or under ``publish_plan`` / ``plan``. Collection
targets use ``season_id``, ``section_id``, and optional ``episode_ids`` (also
accepted under ``collection``); chapters and directory use ``native_chapters``,
``full_chapters``, ``seek_directory``, and ``duration_sec``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

from .catalog import atomic_save_json
from .validators import redact_sensitive_data, validate_native_chapters, validate_seek_directory
from .web_client import BiliApiError, HumanVerificationRequiredError


SUBSTEPS = ("human_type2", "visibility_public", "collection_season", "native_chapters", "pinned_comment")


class _Stop(RuntimeError):
    def __init__(self, status, reason):
        self.status, self.reason = status, reason


def _cards(data):
    values = data.get("cards", data.get("chapters", [])) if isinstance(data, dict) else []
    if isinstance(values, dict):
        values = values.get("2", values.get("list", []))
    return [{"from": item.get("from"), "to": item.get("to"), "content": item.get("content", item.get("title"))}
            for item in values if isinstance(item, dict) and item.get("type", 2) == 2]


def _section_episodes(data, section_id):
    if isinstance(data, dict):
        if str(data.get("id", data.get("section_id", ""))) == str(section_id) and "episodes" in data:
            return data["episodes"]
        for item in data.values():
            found = _section_episodes(item, section_id)
            if found is not None:
                return found
    elif isinstance(data, list):
        for item in data:
            found = _section_episodes(item, section_id)
            if found is not None:
                return found
    return None


class _PostPublishRunner:
    def __init__(self, receipt, plan, *, web_client, publisher, cookie_file, path,
                 confirm_public, duration_sec, timeout_sec, poll_interval_sec,
                 sleeper, clock):
        self.receipt, self.plan = receipt, plan
        self.web, self.publisher, self.cookie_file = web_client, publisher, cookie_file
        self.path, self.confirm_public = path, confirm_public
        self.duration = duration_sec
        self.timeout, self.interval = timeout_sec, poll_interval_sec
        self.sleeper, self.clock = sleeper, clock
        self.step = None
        self.write_rejected = False

    def save(self):
        if self.path:
            atomic_save_json(self.path, redact_sensitive_data(self.receipt))

    def record(self, status, **fields):
        entry = self.receipt["substeps"].setdefault(self.step, {})
        entry.update(status=status, **redact_sensitive_data(fields))
        self.save()

    def write(self, action, *args):
        try:
            return action(*args)
        except HumanVerificationRequiredError:
            self.write_rejected = True
            raise

    def archive(self):
        identifier = self.receipt.get("bvid") or self.receipt.get("aid")
        if not identifier:
            raise _Stop("blocked", "A verified aid or bvid is required in the Publish Receipt.")
        status = self.web.get_archive_status(identifier)
        for key in ("aid", "bvid", "cid"):
            if status.get(key) is not None:
                self.receipt[key] = status[key]
        return status

    def poll_archive(self, predicate):
        deadline = self.clock() + self.timeout
        while True:
            status = self.archive()
            if predicate(status):
                return status
            remaining = deadline - self.clock()
            if remaining <= 0:
                raise _Stop("uncertain", "Archive change has not been verified by remote readback.")
            self.sleeper(min(self.interval, remaining))

    def public_archive(self):
        visibility = self.receipt["substeps"].get("visibility_public", {})
        if not self.confirm_public and not (visibility.get("status") == "succeeded" and visibility.get("authorized") is True):
            raise _Stop("blocked", "The Visibility Gate requires confirm_public before public post-publish actions.")
        status = self.archive()
        if status.get("is_only_self") != 0 or status.get("state") != 0:
            raise _Stop("blocked", "Public post-publish actions require is_only_self=0 and state=0.")
        return status

    def human_type2(self):
        desired = self.plan.get("human_type2")
        if desired is None:
            self.record("skipped", reason="No human_type2 correction requested.")
            return
        status = self.archive()
        if status.get("human_type2") != desired:
            payload = copy.deepcopy(status["raw_archive"])
            payload["human_type2"] = desired
            self.record("uncertain", phase="edit")
            self.web.edit_archive(payload)
            self.record("uncertain", phase="poll")
            self.poll_archive(lambda archive: archive.get("human_type2") == desired)
        self.record("succeeded", human_type2=desired)

    def visibility_public(self):
        if not self.confirm_public:
            raise _Stop("blocked", "The Visibility Gate requires confirm_public=True.")
        status = self.archive()
        if status.get("is_only_self") not in (0, 1):
            raise _Stop("blocked", "Remote archive visibility is unknown.")
        if status["is_only_self"] == 1:
            payload = copy.deepcopy(status["raw_archive"])
            payload["is_only_self"] = 0
            self.record("uncertain", phase="edit", authorized=True)
            self.web.edit_archive(payload)
        self.record("uncertain", phase="poll", authorized=True)
        self.poll_archive(lambda archive: archive.get("is_only_self") == 0 and archive.get("state") == 0)
        self.record("succeeded", is_only_self=0, authorized=True)

    def collection_season(self):
        target = {**self.plan, **(self.plan.get("collection") or {})}
        season, section = target.get("season_id"), target.get("section_id")
        if season is None and section is None:
            self.record("skipped", reason="No collection target requested.")
            return
        if season is None or section is None or not self.publisher or not self.cookie_file:
            raise _Stop("blocked", "Collection placement requires season_id, section_id, publisher, and an external cookie reference.")
        status = self.archive()

        def read():
            data = self.publisher.list_sections(season, cookie_file=self.cookie_file)
            episodes = _section_episodes(data, section)
            if episodes is None:
                raise _Stop("uncertain", "Target collection section could not be verified.")
            return episodes

        def attached(episodes):
            return any(str(item.get("aid", "")) == str(status.get("aid")) or (status.get("bvid") and item.get("bvid") == status["bvid"])
                       for item in episodes)

        episodes = read()
        if not attached(episodes):
            self.record("uncertain", phase="add")
            self.publisher.add_to_season(season, section, status.get("bvid") or status["aid"], cookie_file=self.cookie_file)
            self.record("uncertain", phase="readback")
            episodes = read()
            if not attached(episodes):
                raise _Stop("uncertain", "Collection add has not been verified remotely.")
        order = target.get("episode_ids", target.get("sort_episode_ids"))
        if order:
            desired = [str(item) for item in order]
            existing = [str(item.get("id", item.get("episode_id"))) for item in episodes]
            if existing[:len(desired)] != desired:
                self.record("uncertain", phase="sort")
                self.publisher.sort_season(season, section, order, cookie_file=self.cookie_file)
                self.record("uncertain", phase="readback")
                existing = [str(item.get("id", item.get("episode_id"))) for item in read()]
                if existing[:len(desired)] != desired:
                    raise _Stop("uncertain", "Collection sort has not been verified remotely.")
        self.record("succeeded", season_id=season, section_id=section)

    def native_chapters(self):
        chapters = self.plan.get("native_chapters")
        if not chapters:
            self.record("skipped", reason="No Native Chapters requested.")
            return
        status = self.public_archive()
        if status.get("chapter_can_edit") is not True:
            entry = self.receipt["substeps"][self.step]
            reason = status.get("chapter_can_edit_reason")
            if (reason == "仅支持时长超过1分钟的视频添加章节"
                    and isinstance(self.duration, (int, float)) and not isinstance(self.duration, bool)
                    and 0 < self.duration <= 60
                    and entry.get("status") not in {"uncertain", "awaiting_human"}):
                self.record("skipped", reason=reason)
                return
            raise _Stop("blocked", "Native Chapters require chapter.can_edit=True.")
        if not status.get("aid") or not status.get("cid"):
            raise _Stop("blocked", "Native Chapters require verified aid and cid.")
        desired = _cards({"cards": chapters})
        entry = self.receipt["substeps"][self.step]
        previous = entry.get("status")
        remote = self.web.get_native_chapters(status["aid"], status["cid"])
        matches = _cards(remote) == desired
        if matches and remote.get("catalog_state") == 1:
            self.record("succeeded", catalog_state=1)
            return
        rejected_for_verification = previous == "awaiting_human" and entry.get("retry_after_human") is True
        uncertain = previous in {"uncertain", "awaiting_human"} and entry.get("phase") in {"submit", "poll"} and not rejected_for_verification
        if not matches and not uncertain:
            self.record("uncertain", phase="submit")
            self.write(self.web.submit_native_chapters, status["aid"], status["cid"], chapters)
        self.record("uncertain", phase="poll")
        live = self.web.poll_chapters_live(status["aid"], status["cid"], timeout_sec=self.timeout, poll_interval_sec=self.interval)
        if _cards(live) != desired:
            raise _Stop("uncertain", "Live Native Chapters do not match the Publish Plan; automatic resubmission is prohibited.")
        self.record("succeeded", catalog_state=1)

    def pinned_comment(self):
        text = self.plan.get("seek_directory", self.plan.get("comment_text"))
        if not text:
            self.record("skipped", reason="No pinned Seek Directory requested.")
            return
        status = self.public_archive()
        aid = status.get("aid")
        if not aid:
            raise _Stop("blocked", "Pinned Seek Directory requires a verified aid.")
        entry = self.receipt["substeps"][self.step]
        fingerprint = hashlib.sha256(text.encode("utf-8")).hexdigest()
        replies = self.web.list_top_comments(aid)
        matches = [reply for reply in replies if reply.get("message", reply.get("content", {}).get("message")) == text]
        if entry.get("rpid"):
            matches.sort(key=lambda reply: str(reply.get("rpid")) != str(entry["rpid"]))
        if matches:
            reply = matches[0]
            rpid = reply["rpid"]
            if reply.get("is_top") is True:
                self.record("succeeded", rpid=rpid, directory_sha256=fingerprint)
                return
        else:
            rejected_for_verification = entry.get("status") == "awaiting_human" and entry.get("retry_after_human") is True
            if entry.get("status") in {"uncertain", "awaiting_human"} and entry.get("phase") in {"post", "pin", "readback"} and not rejected_for_verification:
                raise _Stop("uncertain", "Previously attempted comment is absent from readback; automatic duplicate posting is prohibited.")
            self.record("uncertain", phase="post", directory_sha256=fingerprint)
            reply = self.write(self.web.post_comment, aid, text)
            rpid = reply.get("rpid") if isinstance(reply, dict) else reply
            if not rpid:
                raise _Stop("uncertain", "Comment creation did not return a verified rpid.")
        self.record("uncertain", phase="pin", rpid=rpid, directory_sha256=fingerprint)
        self.web.pin_comment(aid, rpid)
        self.record("uncertain", phase="readback")
        replies = self.web.list_top_comments(aid)
        if not any(str(reply.get("rpid")) == str(rpid) and reply.get("is_top") is True for reply in replies):
            raise _Stop("uncertain", "Pinned Seek Directory has not been verified by remote readback.")
        self.record("succeeded", rpid=rpid, directory_sha256=fingerprint)


def run_post_publish(receipt, plan=None, *, web_client=None, publisher=None,
                     cookie_file=None, receipt_path=None, dry_run=True,
                     confirm_public=False, only_substeps: set[str] | None = None,
                     duration_sec=None, timeout_sec=180, poll_interval_sec=10,
                     sleeper=time.sleep, clock=time.monotonic):
    """Run selected post-publish actions; dry-run never reads cookies or HTTP.

    A dict receipt is updated in place on a live run. Passing a file, or a
    ``receipt_path`` with a dict, atomically persists every write intent and
    verified result. Succeeded substeps are always skipped, including with
    ``only_substeps``; selection limits which unfinished substeps can run.
    """
    selected = set(SUBSTEPS) if only_substeps is None else set(only_substeps)
    if selected - set(SUBSTEPS):
        raise ValueError("Unknown post-publish substeps: " + ", ".join(sorted(selected - set(SUBSTEPS))))
    if timeout_sec < 0 or poll_interval_sec <= 0:
        raise ValueError("Polling requires a non-negative timeout and positive interval.")
    path = Path(receipt_path) if receipt_path else None
    if isinstance(receipt, (str, Path)):
        path = Path(receipt)
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise ValueError("Publish Receipt file is missing or invalid.") from None
    if not isinstance(receipt, dict):
        raise ValueError("Publish Receipt must be an object or JSON file.")
    result = copy.deepcopy(receipt) if dry_run else receipt
    plan = plan if plan is not None else result.get("publish_plan", result.get("plan", {}))
    if not isinstance(plan, dict):
        raise ValueError("Publish Plan must be an object.")
    duration = duration_sec if duration_sec is not None else plan.get("duration_sec", result.get("duration_sec"))
    steps = result.setdefault("substeps", {})
    validations = []
    if "native_chapters" in selected and plan.get("native_chapters"):
        validations.append(validate_native_chapters(plan["native_chapters"], duration_sec=duration))
    text = plan.get("seek_directory", plan.get("comment_text"))
    if "pinned_comment" in selected and text:
        validations.append(validate_seek_directory(text, plan.get("full_chapters", []), duration_sec=duration))
    if any(not item.ok for item in validations):
        result.update(status="failed", validation=[item.to_dict() for item in validations if not item.ok])
        if path and not dry_run:
            atomic_save_json(path, redact_sensitive_data(result))
        return result
    if dry_run:
        for step in SUBSTEPS:
            if step in selected and steps.get(step, {}).get("status") != "succeeded":
                steps.setdefault(step, {}).update(status="planned")
        result["status"] = "dry_run"
        return redact_sensitive_data(result)
    if web_client is None:
        raise ValueError("A BiliWebClient is required for live post-publish execution.")
    if result.get("status") == "awaiting_human" and hasattr(web_client, "refresh_cookies"):
        web_client.refresh_cookies()
    result.pop("human_pause", None)
    result["status"] = "running"
    runner = _PostPublishRunner(result, plan, web_client=web_client, publisher=publisher,
                               cookie_file=cookie_file, path=path, confirm_public=confirm_public,
                               duration_sec=duration, timeout_sec=timeout_sec,
                               poll_interval_sec=poll_interval_sec, sleeper=sleeper, clock=clock)
    for step in SUBSTEPS:
        if step not in selected or steps.get(step, {}).get("status") == "succeeded":
            continue
        steps.setdefault(step, {"status": "pending"})
        runner.step = step
        runner.write_rejected = False
        try:
            getattr(runner, step)()
        except HumanVerificationRequiredError as error:
            runner.record("awaiting_human", reason=error.reason,
                          retry_after_human=runner.write_rejected)
            result.update(status="awaiting_human", human_pause={"code": error.code, "reason": error.reason, "next_action": error.next_action})
            break
        except _Stop as error:
            runner.record(error.status, reason=error.reason)
            result["status"] = error.status
            break
        except (TimeoutError, BiliApiError) as error:
            phase = steps[step].get("phase")
            unknown = isinstance(error, TimeoutError) or getattr(error, "code", None) == "transport" or phase in {"poll", "readback", "pin"}
            runner.record("uncertain" if unknown else "failed", reason="Remote action was not verified; resume from readback.")
            result["status"] = steps[step]["status"]
            break
        except Exception:
            runner.record("uncertain", reason="Post-publish outcome is unknown; resume from remote readback.")
            result["status"] = "uncertain"
            break
    else:
        result["status"] = "succeeded"
    runner.save()
    return redact_sensitive_data(result)
