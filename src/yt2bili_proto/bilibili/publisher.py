"""biliup-cli 1.3.6 commands with private defaults and uncertain-write recovery."""

from __future__ import annotations

import html
import json
import random
import re
import subprocess
import time
import unicodedata
from dataclasses import asdict, dataclass, field

from .validators import contains_sensitive_data, redact_sensitive_data, validate_publish_plan
from .web_client import BiliApiError, HumanVerificationRequiredError, check_bili_response


@dataclass
class PublishAttemptResult:
    status: str
    command: list[str] = field(default_factory=list)
    bvid: str | None = None
    aid: int | None = None
    reason: str | None = None
    retry_permitted: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


def _title(value) -> str:
    return " ".join(unicodedata.normalize("NFKC", html.unescape(str(value))).split())


def _identifiers(archive):
    aid, bvid = archive.get("aid"), archive.get("bvid")
    try:
        if isinstance(aid, bool) or int(aid) <= 0 or str(int(aid)) != str(aid):
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    if not isinstance(bvid, str) or not re.fullmatch(r"BV[A-Za-z0-9]+", bvid):
        return None
    return int(aid), bvid


def _complete_archive_list(data):
    """Accept a complete CLI list, never an arbitrary or truncated JSON page."""
    if isinstance(data, list):
        return data, True
    if not isinstance(data, dict):
        return [], False
    if "data" in data:
        return _complete_archive_list(data["data"])
    for key in ("archives", "arc_audits"):
        if isinstance(data.get(key), list):
            records = data[key]
            pagination = data.get("page", data.get("pagination", {}))
            if pagination:
                total = pagination.get("count", pagination.get("total"))
                if not isinstance(total, int) or total > len(records):
                    return records, False
            return records, not data.get("has_more", False)
    return [], False


def _output(result):
    def text(value):
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else str(value or "")
    return text(result.stdout), text(result.stderr)


def _records(value):
    if isinstance(value, dict):
        archive = value.get("Archive", value.get("archive"))
        if isinstance(archive, dict):
            yield {**value, **archive}
        elif "aid" in value or "bvid" in value:
            yield value
        for key, item in value.items():
            if key not in ("Archive", "archive"):
                yield from _records(item)
    elif isinstance(value, list):
        for item in value:
            yield from _records(item)


class BiliupCliPublisher:
    def __init__(self, executable="biliup", *, runner=None, timeout_sec=1800,
                 min_interval_sec=1.5, max_retries=3, sleeper=time.sleep,
                 clock=time.monotonic, jitter=None):
        self.executable = str(executable)
        if min_interval_sec < 0 or max_retries < 0:
            raise ValueError("Pacing and retry counts must be non-negative.")
        self.runner = runner or subprocess.run
        self.timeout_sec = timeout_sec
        self.min_interval_sec = min_interval_sec
        self.max_retries = max_retries
        self.sleeper = sleeper
        self.clock = clock
        self.jitter = jitter or (lambda: random.uniform(0, 0.5))
        self._last_call = None
        self._uncertain_titles = set()

    def _base(self, cookie_file):
        return [self.executable, "--user-cookie", str(cookie_file)]

    def _preview(self, command):
        result = []
        redact_next = False
        for item in command:
            if redact_next:
                result.append("[REDACTED]")
                redact_next = False
            elif item in {"--user-cookie", "-u", "--cover"}:
                result.append(item)
                redact_next = True
            else:
                result.append(redact_sensitive_data(item))
        return result

    def build_upload_command(self, plan, *, cookie_file, extra_fields=None, is_only_self=1):
        validation = validate_publish_plan(plan)
        if not validation.ok:
            raise ValueError("Publish Plan failed validation: " + ", ".join(item.code for item in validation.violations))
        if is_only_self not in (0, 1):
            raise ValueError("Visibility must be 0 or 1.")
        fields = dict(extra_fields or {})
        if any(re.search(r"cookie|token|password|authorization|api_key|csrf", str(key), re.I) for key in fields):
            raise ValueError("Extra fields must not contain credential fields.")
        if "human_type2" in plan:
            if "human_type2" in fields and fields["human_type2"] != plan["human_type2"]:
                raise ValueError("Extra fields cannot override the Publish Plan human_type2.")
            fields["human_type2"] = plan["human_type2"]
        if "is_only_self" in fields and fields["is_only_self"] != is_only_self:
            raise ValueError("Extra fields cannot override the Visibility Gate.")
        # Web submission serializes these fields; enforce the gate in both routes.
        fields["is_only_self"] = is_only_self
        if any(key in fields for key in ("title", "desc", "source", "tag", "copyright", "tid")):
            raise ValueError("Extra fields cannot override validated release metadata.")
        encoded = json.dumps(fields, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
        if contains_sensitive_data(encoded):
            raise ValueError("Extra fields contain credential or local-path markers.")
        command = self._base(cookie_file) + ["upload", "--submit", "web", "--is-only-self", str(is_only_self), "--extra-fields", encoded]
        values = {
            "copyright": plan.get("copyright", 1), "source": plan.get("source", ""),
            "tid": plan.get("tid", 171), "title": plan["title"], "desc": plan.get("desc", ""),
            "tag": ",".join(plan["tags"]), "dynamic": plan.get("dynamic", ""),
            "no-reprint": plan.get("no_reprint", 0),
        }
        for key in ("dtime", "cover", "tid_v2"):
            if plan.get(key) is not None:
                values[key.replace("_", "-")] = plan[key]
        for key, value in values.items():
            command += ["--" + key, str(value)]
        videos = plan.get("video_paths", plan.get("videos", plan.get("files", plan.get("video_path", []))))
        if isinstance(videos, str):
            videos = [videos]
        if not isinstance(videos, (list, tuple)) or not videos:
            raise ValueError("Upload requires at least one video path in the Publish Plan.")
        command += ["--"] + [str(path) for path in videos]
        return command

    def _run(self, command, *, timeout_sec=None):
        if self._last_call is not None:
            wait = self.min_interval_sec - (self.clock() - self._last_call)
            if wait > 0:
                self.sleeper(wait)
        self._last_call = self.clock()
        return self.runner(command, capture_output=True, text=True,
                           encoding="utf-8",
                           timeout=self.timeout_sec if timeout_sec is None else timeout_sec, check=False)

    def _decode(self, output):
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        if not isinstance(output, str):
            raise BiliApiError("response", "biliup did not return recognizable structured output.")
        output = re.sub(r"\x1b\[[0-9;]*m", "", output).strip()
        try:
            return json.loads(output)
        except ValueError:
            # Rust CLI logging can prefix the final JSON object with a timestamp.
            decoder = json.JSONDecoder()
            for match in re.finditer(r"[\[{]", output):
                try:
                    data, _ = decoder.raw_decode(output[match.start():])
                    if isinstance(data, (dict, list)):
                        return data
                except ValueError:
                    pass
        raise BiliApiError("response", "biliup output could not prove the remote state.")

    def _run_output(self, command):
        """Execute without exposing stdout, stderr, or sensitive error arguments."""
        for attempt in range(self.max_retries + 1):
            try:
                result = self._run(command)
            except Exception:
                raise BiliApiError("transport", "biliup outcome is unknown; reconcile before repeating a write.") from None
            stdout, stderr = _output(result)
            data = None
            if not any(re.match(r"^BV[A-Za-z0-9]+\t[^\t]*\t", line) for line in stdout.splitlines()):
                try:
                    data = self._decode(stdout or stderr)
                except BiliApiError:
                    pass
            try:
                if isinstance(data, dict):
                    check_bili_response(data)
                # A list row's title/status is user content, not an error message.
                diagnostics = stderr + "\n" + "\n".join(
                    line for line in stdout.splitlines()
                    if not re.match(r"^BV[A-Za-z0-9]+\t[^\t]*\t", line)
                ) if not isinstance(data, (dict, list)) else stderr
                if re.search(r"(?<!\d)(?:-352|-101|21007)(?!\d)|v_voucher|captcha|challenge", diagnostics, re.I):
                    raise HumanVerificationRequiredError("biliup_challenge")
                if re.search(r"(?<!\d)-702(?!\d)", diagnostics):
                    raise BiliApiError(-702)
            except BiliApiError as error:
                if error.code == -702 and attempt < self.max_retries:
                    self.sleeper(2 ** attempt + self.jitter())
                    continue
                raise
            if result.returncode:
                raise BiliApiError("process", "biliup returned a nonzero exit status.")
            return stdout
        raise BiliApiError(-702)

    def _run_json(self, command):
        return redact_sensitive_data(self._decode(self._run_output(command)))

    def _list_archives(self, *, cookie_file):
        output = self._run_output(self._base(cookie_file) + ["list", "--from-page", "1"])
        output = re.sub(r"\x1b\[[0-9;]*m", "", output).strip("\r\n")
        if not output:
            return [], True
        output = "\n".join(line for line in output.splitlines() if not re.fullmatch(
            r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\s+INFO biliup_cli::uploader: user: [^\t]*", line))
        if not output:
            return [], False
        try:
            data = json.loads(output)
        except ValueError:
            archives = []
            complete = True
            for line in output.splitlines():
                columns = line.split("\t", 2)
                if len(columns) != 3 or not re.fullmatch(r"BV[A-Za-z0-9]+", columns[0]):
                    complete = False
                    continue
                archives.append({"bvid": columns[0], "title": columns[1]})
            return archives, complete
        if isinstance(data, dict):
            check_bili_response(data)
        return _complete_archive_list(data)

    def _enrich_archive(self, archive, *, cookie_file):
        data = self.show(archive["bvid"], cookie_file=cookie_file)
        matches = [item for item in _records(data) if item.get("bvid") == archive["bvid"]]
        if len(matches) != 1:
            raise BiliApiError("response", "Archive show readback did not return one matching release.")
        enriched = {**archive, **matches[0]}
        if _title(enriched.get("title", "")) != _title(archive["title"]):
            raise BiliApiError("response", "Archive title changed between list and show readback.")
        return enriched

    def upload(self, plan, *, cookie_file, extra_fields=None, is_only_self=1,
               dry_run=True, timeout_sec=None, previous_attempt=None):
        command = self.build_upload_command(plan, cookie_file=cookie_file, extra_fields=extra_fields, is_only_self=is_only_self)
        preview = self._preview(command)
        if dry_run:
            return PublishAttemptResult("dry_run", command=preview)
        key = _title(plan["title"])
        previous_status = previous_attempt.get("status") if isinstance(previous_attempt, dict) else getattr(previous_attempt, "status", None)
        if key in self._uncertain_titles or previous_status == "uncertain":
            raise ValueError("An uncertain upload must be reconciled remotely before retry.")
        try:
            result = self._run(command, timeout_sec=timeout_sec)
        except (subprocess.TimeoutExpired, OSError, ConnectionError, TimeoutError):
            self._uncertain_titles.add(key)
            return PublishAttemptResult("uncertain", preview, reason="Upload may have landed remotely; reconcile before retry.")
        except Exception:
            self._uncertain_titles.add(key)
            return PublishAttemptResult("uncertain", preview, reason="Upload outcome is unknown; reconcile before retry.")
        stdout, stderr = _output(result)
        combined = stdout + "\n" + stderr
        if re.search(r"(?<!\d)(?:-352|-101|21007)(?!\d)|v_voucher|captcha|challenge", combined, re.I):
            self._uncertain_titles.add(key)
            raise HumanVerificationRequiredError("biliup_challenge")
        try:
            data = self._decode(stdout)
            if isinstance(data, dict):
                check_bili_response(data)
            matches = list(_records(data))
        except HumanVerificationRequiredError:
            self._uncertain_titles.add(key)
            raise
        except BiliApiError:
            matches = []
        identifiers = _identifiers(matches[0]) if len(matches) == 1 else None
        if result.returncode == 0 and identifiers:
            return PublishAttemptResult("succeeded", preview, bvid=identifiers[1], aid=identifiers[0])
        self._uncertain_titles.add(key)
        return PublishAttemptResult("uncertain", preview, reason="Upload identifiers were not verified; reconcile before retry.")

    def reconcile_uncertain_upload(self, expected_title, *, cookie_file, source_url=None, since_unix=None):
        key = _title(expected_title)
        try:
            archives, complete = self._list_archives(cookie_file=cookie_file)
        except HumanVerificationRequiredError:
            raise
        except BiliApiError:
            return PublishAttemptResult("uncertain", reason="Remote list readback failed; retry is still prohibited.")
        candidates = []
        incomplete = False
        for archive in _records(archives):
            if _title(archive.get("title", "")) != key:
                continue
            if not _identifiers(archive) or (source_url is not None and "source" not in archive) or (since_unix is not None and "ctime" not in archive and "pubdate" not in archive):
                try:
                    archive = self._enrich_archive(archive, cookie_file=cookie_file)
                except HumanVerificationRequiredError:
                    raise
                except (BiliApiError, KeyError):
                    incomplete = True
                    continue
            if source_url is not None:
                if "source" not in archive:
                    incomplete = True
                    continue
                if archive["source"] != source_url:
                    continue
            if since_unix is not None:
                created = archive.get("ctime", archive.get("pubdate"))
                if not isinstance(created, (int, float)):
                    incomplete = True
                    continue
                if created < since_unix:
                    continue
            if _identifiers(archive):
                candidates.append(archive)
            else:
                incomplete = True
        if len(candidates) == 1 and not incomplete and complete:
            found = candidates[0]
            # Retain the fence: a landed upload must never be retried.
            self._uncertain_titles.add(key)
            identifiers = _identifiers(found)
            return PublishAttemptResult("succeeded", bvid=identifiers[1], aid=identifiers[0], reason="Recovered by remote readback.")
        if not candidates and not incomplete and complete:
            self._uncertain_titles.discard(key)
            return PublishAttemptResult("not_found", reason="Complete remote list contained no matching release.", retry_permitted=True)
        return PublishAttemptResult("uncertain", reason="Remote matches are ambiguous or incomplete; retry is prohibited.")

    def list_seasons(self, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["season", "list", "--json"])

    def list_sections(self, season_id, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["season", "sections", "--json", str(season_id)])

    def add_to_season(self, season_id, section_id, bvid_or_aid, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["season", "add", "--json", str(section_id), "--vid", str(bvid_or_aid)])

    def sort_season(self, season_id, section_id, episode_ids, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["season", "sort", "--json", "--season-id", str(season_id), str(section_id)] + [str(item) for item in episode_ids])

    def show(self, bvid_or_aid, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["show", str(bvid_or_aid)])

    def remove_from_season(self, episode_id, *, cookie_file):
        return self._run_json(self._base(cookie_file) + ["season", "remove", "--json", str(episode_id)])
