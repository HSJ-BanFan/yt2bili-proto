"""Offline contracts for Bilibili publishing; all credentials are synthetic."""

from __future__ import annotations

import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from yt2bili_proto.bilibili import (
    BiliApiError, BiliCatalogCache, BiliTransportError, BiliWebClient,
    BiliupCliPublisher, HumanVerificationRequiredError, run_post_publish,
    validate_native_chapters, validate_publish_plan, validate_seek_directory,
)


def plan(**changes):
    return {"title": "A localized video", "desc": "【转载声明】 Source credited. Pinned Seek Directory.",
            "copyright": 2, "source": "https://www.youtube.com/watch?v=example", "tid": 17,
            "human_type2": 12, "tags": ["技术", "讲解"], "dynamic": "New video",
            "video_path": r"D:\synthetic\video.mp4", **changes}


def chapters():
    return [{"from": 0, "to": 10, "content": "Introduction"},
            {"from": 10, "to": 20, "content": "演示"}]


def allcards(state, values=None):
    return {"code": 0, "message": "OK", "ttl": 1, "data": {
        "aid": 7, "bvid": "BVsynthetic", "cid": 8,
        "catalog": [{"id": 3, "type": 2, "state": state, "ctime": "synthetic time", "mtime": "synthetic time",
                     "permanent": True, "cards": [
                         {**item, "pos_x": 0, "pos_y": 0, "state": 1, "img_url": "", "event": "", "extra": None}
                         for item in (values or [])]}],
    }}


class Clock:
    def __init__(self):
        self.now = 0
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class QueueTransport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request, *, timeout):
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("Unexpected HTTP request")
        result = self.responses.pop(0)
        if isinstance(result, Exception):
            raise result
        return result


class ValidatorTests(unittest.TestCase):
    def codes(self, result):
        return {item.code for item in result.violations}

    def test_valid_plan_structured_result(self):
        result = validate_publish_plan(plan(), allowed_tids={17}, catalog={"human_type2": [{"id": 12}]})
        self.assertTrue(result.ok)
        self.assertEqual(result.to_dict(), {"ok": True, "violations": [], "warnings": []})

    def test_text_boundaries_and_mobile_warning(self):
        self.assertTrue(validate_publish_plan(plan(title="a" * 80, desc="d" * 2000, copyright=1, dynamic="x" * 233)).ok)
        result = validate_publish_plan(plan(title="a" * 81, desc="d" * 2001, copyright=1, dynamic="x" * 234))
        self.assertEqual({item.field for item in result.violations}, {"title", "desc", "dynamic"})
        self.assertIn("mobile_truncation", {item.code for item in result.warnings})

    def test_title_required_and_text_types(self):
        for value in ("", " ", None, 10):
            with self.subTest(value=value):
                self.assertFalse(validate_publish_plan(plan(title=value)).ok)
        self.assertFalse(validate_publish_plan(plan(desc=[], dynamic=None)).ok)
        self.assertFalse(validate_publish_plan([]).ok)

    def test_mobile_boundary(self):
        self.assertFalse(validate_publish_plan(plan(title="a" * 38)).warnings)
        self.assertEqual(validate_publish_plan(plan(title="a" * 39)).warnings[0].code, "mobile_truncation")

    def test_tag_constraints(self):
        for tags in ([], ["x"] * 11, [""], [" "], ["x" * 21], ["x,y"], ["x，y"], "one,two", [None]):
            with self.subTest(tags=tags):
                self.assertFalse(validate_publish_plan(plan(tags=tags)).ok)
        self.assertTrue(validate_publish_plan(plan(tags=["x" * 20] * 10)).ok)

    def test_source_and_declaration_required_for_reprints(self):
        for source in ("", "not a url", " ftp://example.com", "https://user:pass@example.com", "https://example.com/a b", None):
            with self.subTest(source=source):
                self.assertIn("source_url", self.codes(validate_publish_plan(plan(source=source))))
        self.assertIn("reprint_declaration", self.codes(validate_publish_plan(plan(desc="No declaration"))))
        self.assertTrue(validate_publish_plan(plan(copyright=1, source="", desc="")).ok)
        self.assertFalse(validate_publish_plan(plan(copyright=3)).ok)

    def test_tracking_warns_without_mutating_source(self):
        value = plan(source="https://youtu.be/example?si=tracking&t=10&utm_source=web")
        self.assertTrue(validate_publish_plan(value).ok)
        self.assertIn("source_tracking", {item.code for item in validate_publish_plan(value).warnings})
        self.assertIn("si=tracking", value["source"])

    def test_description_directory_hint(self):
        for desc in ("00:00 Intro", "Read https://example.com"):
            self.assertIn("seek_directory_hint", {item.code for item in validate_publish_plan(plan(copyright=1, desc=desc)).warnings})
        self.assertFalse(validate_publish_plan(plan(copyright=1, desc="00:00 详见置顶时间目录")).warnings)

    def test_taxonomy_ids_are_distinct(self):
        catalog = {"human_type2": [{"id": 12, "name": "Technology"}]}
        self.assertTrue(validate_publish_plan(plan(tid_v2=99), catalog=catalog, allowed_tids=[17]).ok)
        result = validate_publish_plan(plan(human_type2=99, tid=99, tid_v2=12), catalog=catalog, allowed_tids=[17])
        self.assertEqual(self.codes(result), {"tid_not_allowed", "human_type2_unknown"})

    def test_sensitive_scanner_all_public_text_fields(self):
        sensitive = [r"C:\private", r"D:\private", "C:/private", "/Users/me/file", "/home/me/file", "127.0.0.1",
                     "sk-example-key", "Bearer secret", "SESSDATA=value", "bili_jct", "DedeUserID", "cookies.json"]
        for text in sensitive:
            for field in ("title", "desc", "dynamic", "source"):
                with self.subTest(text=text, field=field):
                    result = validate_publish_plan(plan(**{field: text}))
                    self.assertIn("sensitive_data", self.codes(result))
                    self.assertNotIn(text, json.dumps(result.to_dict()))
            self.assertIn("sensitive_data", self.codes(validate_publish_plan(plan(tags=[text]))))
        self.assertIn("sensitive_data", self.codes(validate_publish_plan(plan(editorial={"note": "Bearer secret"}))))

    def test_local_media_assets_are_allowed(self):
        self.assertTrue(validate_publish_plan(plan(cover=r"C:\synthetic\cover.png")).ok)

    def test_native_chapter_valid_boundaries(self):
        self.assertTrue(validate_native_chapters(chapters(), duration_sec=20).ok)
        self.assertTrue(validate_native_chapters([{"from": 0, "to": 5, "content": "a" * 32}], duration_sec=5).ok)
        self.assertTrue(validate_native_chapters([{"from": 0, "to": 5, "content": "汉" * 16}], duration_sec=5).ok)

    def test_native_count(self):
        self.assertFalse(validate_native_chapters([], duration_sec=20).ok)
        values = [{"from": i * 5, "to": (i + 1) * 5, "content": "Topic"} for i in range(11)]
        self.assertIn("chapter_count", self.codes(validate_native_chapters(values, duration_sec=55)))
        self.assertTrue(validate_native_chapters(values[:10], duration_sec=50).ok)
        self.assertFalse(validate_native_chapters(chapters(), duration_sec=20, max_count=1).ok)

    def test_native_timing_errors(self):
        mutations = [(0, "from", 1), (1, "from", 11), (1, "from", 9), (1, "to", 21),
                     (0, "to", 4), (0, "from", -1), (1, "to", 10), (0, "from", float("nan"))]
        for index, field, value in mutations:
            with self.subTest(index=index, field=field, value=value):
                changed = chapters()
                changed[index][field] = value
                self.assertFalse(validate_native_chapters(changed, duration_sec=20).ok)
        for duration in (0, -1, None, float("inf")):
            self.assertFalse(validate_native_chapters(chapters(), duration_sec=duration).ok)

    def test_native_halfwidth_and_surrogates(self):
        for title in ("a" * 33, "汉" * 17, "a" + "汉" * 16, "😀", "\ud83d\ude00", "\ud83d"):
            with self.subTest(title=repr(title)):
                self.assertFalse(validate_native_chapters([{"from": 0, "to": 5, "content": title}], duration_sec=5).ok)
        self.assertTrue(validate_native_chapters([{"from": 0, "to": 5, "content": "☀"}], duration_sec=5).ok)

    def test_native_title_required_and_sensitive(self):
        self.assertFalse(validate_native_chapters([{"from": 0, "to": 5}], duration_sec=5).ok)
        self.assertFalse(validate_native_chapters([{"from": 0, "to": 5, "content": "SESSDATA"}], duration_sec=5).ok)
        self.assertFalse(validate_native_chapters([None], duration_sec=5).ok)

    def test_seek_regex_ascii_fullwidth_and_part_prefix(self):
        self.assertTrue(validate_seek_directory("1#00:00 Intro\n1#00：10 Demo", chapters(), duration_sec=20).ok)
        self.assertTrue(validate_seek_directory("0:00:00 Intro\n0:00:10 Demo", chapters(), duration_sec=20).ok)
        self.assertTrue(validate_seek_directory("00:00 Intro\n00:10 Demo", chapters(), duration_sec=20).ok)

    def test_seek_missing_coverage_monotonic_and_bounds(self):
        for text in ("No times", "00:00 Intro", "00:10 Demo\n00:00 Intro", "00:00 Intro\n00:21 Demo", "00:60", "0#00:00"):
            with self.subTest(text=text):
                self.assertFalse(validate_seek_directory(text, chapters(), duration_sec=20).ok)
        self.assertFalse(validate_seek_directory("00:00 Intro\n00:10 Demo sk-secret", chapters(), duration_sec=20).ok)
        self.assertFalse(validate_seek_directory("00:00", [{"from": -1}], duration_sec=20).ok)


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "catalog.json"
        self.clock = Clock()
        self.cache = BiliCatalogCache(self.path, clock=self.clock)

    def test_default_path(self):
        self.assertEqual(BiliCatalogCache().path, Path("~/.cache/yt2bili/bili_catalog.json").expanduser())

    def test_ttl_and_round_trip(self):
        catalog = {"human_type2": [{"id": 12}], "tid": {"17": "Technology"},
                   "viewpoint_rule": {"chapters": {"limit": 10}, "stay": 5, "max_halfwidth": 32},
                   "seasons": [{"id": 1}], "sections": [{"id": 2}]}
        self.assertIsNone(self.cache.load())
        self.cache.save(catalog)
        self.assertTrue(self.cache.is_fresh())
        self.assertEqual(self.cache.load(), catalog)
        self.clock.now = 86399
        self.assertTrue(self.cache.is_fresh())
        self.clock.now = 86400
        self.assertFalse(self.cache.is_fresh())
        self.assertIsNone(self.cache.load())
        self.assertEqual(self.cache.load(allow_stale=True), catalog)

    def test_invalid_cache_and_clock_reversal(self):
        self.path.write_text("not JSON", encoding="utf-8")
        self.assertFalse(self.cache.is_fresh())
        self.assertIsNone(self.cache.load())
        self.clock.now = 10
        self.cache.save(human_type2=[])
        self.clock.now = 9
        self.assertFalse(self.cache.is_fresh())

    def test_atomic_replace_failure_preserves_old_data(self):
        self.cache.save(human_type2=[12])
        original = self.path.read_bytes()
        with patch("yt2bili_proto.bilibili.catalog.os.replace", side_effect=OSError("synthetic")):
            with self.assertRaises(OSError):
                self.cache.save(human_type2=[13])
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_no_credentials_in_catalog(self):
        with self.assertRaises(ValueError):
            self.cache.save(SESSDATA="synthetic")
        self.assertFalse(self.path.exists())


class WebClientTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cookie_file = Path(self.tmp.name) / "synthetic-credentials.json"
        self.secrets = {"SESSDATA": "synthetic-session-value", "bili_jct": "synthetic-csrf-value", "DedeUserID": "998877"}
        self.cookie_file.write_text(json.dumps(self.secrets), encoding="utf-8")
        self.clock = Clock()

    def client(self, responses, **options):
        self.transport = QueueTransport(responses)
        return BiliWebClient(self.cookie_file, transport=self.transport, min_interval_sec=options.pop("min_interval_sec", 0),
                             sleeper=self.clock.sleep, clock=self.clock, jitter=lambda: 0.25, **options)

    def test_lazy_cookies_and_biliup_format(self):
        self.cookie_file.write_text(json.dumps({"cookie_info": {"cookies": [{"name": key, "value": value} for key, value in self.secrets.items()]}}), encoding="utf-8")
        client = self.client([{"code": 0, "data": [12]}])
        self.assertIsNone(client._cookies)
        self.assertEqual(client.fetch_human_type2_list(), [12])
        request = self.transport.requests[0]
        self.assertEqual(urlsplit(request.full_url).path, "/x/vupre/web/archive/human/type2/list")
        self.assertIn(self.secrets["SESSDATA"], request.get_header("Cookie"))

    def test_missing_cookies_error_redacted(self):
        self.cookie_file.unlink()
        client = self.client([])
        with self.assertRaises(BiliApiError) as caught:
            client.fetch_viewpoint_rule()
        self.assertNotIn(str(self.cookie_file), str(caught.exception))
        self.assertFalse(self.transport.requests)

    def test_invalid_cookie_header_rejected(self):
        self.secrets["SESSDATA"] = "bad\r\nInjected: value"
        self.cookie_file.write_text(json.dumps(self.secrets), encoding="utf-8")
        with self.assertRaises(BiliApiError):
            self.client([]).fetch_viewpoint_rule()

    def test_rate_limit_backoff_three_retries(self):
        client = self.client([{"code": -702}] * 3 + [{"code": 0, "data": {"chapters": {"limit": 10}}}])
        self.assertEqual(client.fetch_viewpoint_rule(), {"chapters": {"limit": 10}})
        self.assertEqual(self.clock.waits, [1.25, 2.25, 4.25])
        self.assertEqual(len(self.transport.requests), 4)

    def test_rate_limit_exhaustion(self):
        client = self.client([{"code": -702}] * 4)
        with self.assertRaises(BiliApiError) as caught:
            client.fetch_viewpoint_rule()
        self.assertEqual(caught.exception.code, -702)
        self.assertEqual(len(self.transport.requests), 4)

    def test_minimum_pacing(self):
        client = self.client([{"code": 0}, {"code": 0}], min_interval_sec=1.5)
        client.fetch_viewpoint_rule()
        client.fetch_viewpoint_rule()
        self.assertEqual(self.clock.waits, [1.5])

    def test_challenge_codes_and_payloads_never_retry(self):
        for response in ({"code": -352}, {"code": -101}, {"code": 21007},
                         {"code": 0, "data": {"v_voucher": "secret-voucher"}},
                         {"code": 0, "data": {"challenge": {"token": "secret"}}}):
            with self.subTest(response=response):
                client = self.client([response])
                with self.assertRaises(HumanVerificationRequiredError) as caught:
                    client.fetch_viewpoint_rule()
                self.assertIn("normal browser", caught.exception.next_action)
                self.assertNotIn("secret", str(caught.exception))
                self.assertEqual(len(self.transport.requests), 1)

    def test_transport_and_platform_errors_never_leak_secrets(self):
        for response in (RuntimeError(str(self.secrets)), {"code": -400, "message": str(self.secrets)}):
            client = self.client([response])
            output = io.StringIO()
            with redirect_stdout(output), redirect_stderr(output):
                with self.assertRaises(BiliApiError) as caught:
                    client.fetch_viewpoint_rule()
            for value in self.secrets.values():
                self.assertNotIn(value, str(caught.exception) + output.getvalue())

    def test_response_redacts_echoed_cookie_values(self):
        client = self.client([{"code": 0, "data": {"note": self.secrets["SESSDATA"]}}])
        self.assertEqual(client.fetch_viewpoint_rule(), {"note": "[REDACTED]"})

    def test_archive_status_and_complete_edit_payload(self):
        archive = {"aid": 7, "bvid": "BVsynthetic", "human_type2": 12, "is_only_self": 1,
                   "state": 0, "xcode_state": 1, "cover": "https://cdn.example/a.jpg", "cover43": "https://cdn.example/b.jpg", "title": "Title"}
        client = self.client([{"code": 0, "data": {"archive": archive, "videos": [{"cid": 8}], "chapter": {"can_edit": True}}}, {"code": 0}])
        status = client.get_archive_status("BVsynthetic")
        self.assertEqual({key: status[key] for key in ("aid", "bvid", "cid", "state", "is_only_self", "xcode_state", "human_type2", "chapter_can_edit")},
                         {"aid": 7, "bvid": "BVsynthetic", "cid": 8, "state": 0, "is_only_self": 1, "xcode_state": 1, "human_type2": 12, "chapter_can_edit": True})
        payload = status["raw_archive"]
        original = copy.deepcopy(payload)
        client.edit_archive(payload)
        request = self.transport.requests[-1]
        sent = json.loads(request.data)
        for key, value in original.items():
            self.assertEqual(sent[key], value)
        self.assertEqual(payload, original)
        self.assertEqual(sent["csrf"], self.secrets["bili_jct"])
        self.assertEqual(sent["new_web_edit"], 1)
        self.assertEqual(sent["topic_grey"], 1)
        self.assertTrue(request.get_header("X-event-traceid"))
        self.assertEqual(urlsplit(request.full_url).path, "/x/vu/web/edit")

    def test_archive_aid_and_missing_chapter_edit_permission(self):
        client = self.client([{"code": 0, "data": {"archive": {"aid": 7, "cid": 8}}}])
        self.assertFalse(client.get_archive_status("av7")["chapter_can_edit"])
        self.assertEqual(parse_qs(urlsplit(self.transport.requests[0].full_url).query), {"aid": ["7"]})

    def test_archive_normalizes_live_taxonomy_and_preserves_chapter_denial(self):
        archive = {"aid": 7, "human_type2": {"id": 1011, "name": "人工智能"},
                   "chapter": {"can_edit": False, "can_edit_msg": "仅支持时长超过1分钟的视频添加章节"}}
        status = self.client([{"code": 0, "data": {"archive": archive}}]).get_archive_status("av7")
        self.assertEqual(status["human_type2"], 1011)
        self.assertEqual(status["chapter_can_edit_reason"], archive["chapter"]["can_edit_msg"])
        self.assertEqual(status["raw_archive"]["human_type2"], archive["human_type2"])

    def test_chapter_submit_is_not_live_until_poll_state_one(self):
        client = self.client([{"code": 0}, allcards(0, chapters()), allcards(1, chapters())])
        client.submit_native_chapters(7, 8, chapters())
        self.assertEqual(len(self.transport.requests), 1)
        fields = parse_qs(self.transport.requests[0].data.decode())
        self.assertEqual(fields["type"], ["2"])
        self.assertEqual(fields["permanent"], ["true"])
        self.assertEqual(json.loads(fields["cards"][0]), chapters())
        self.assertEqual(fields["csrf"], [self.secrets["bili_jct"]])
        self.assertEqual(client.poll_chapters_live(7, 8)["catalog_state"], 1)
        self.assertEqual(self.clock.waits, [10])
        self.assertEqual(urlsplit(self.transport.requests[-1].full_url).path, "/x/web/allcards")

    def test_chapter_poll_timeout(self):
        client = self.client([allcards(0, chapters())] * 3)
        with self.assertRaises(TimeoutError):
            client.poll_chapters_live(7, 8, timeout_sec=20, poll_interval_sec=10)
        self.assertEqual(self.clock.waits, [10, 10])

    def test_post_pin_and_complete_comment_readback(self):
        comment = {"rpid": 9, "content": {"message": "00:00 Topic"}}
        client = self.client([{"code": 0, "data": {"reply": comment}}, {"code": 0},
                              {"code": 0, "data": {"top": {"upper": comment}, "replies": [comment], "cursor": {"is_end": False, "next": 1}}},
                              {"code": 0, "data": {"replies": [{"rpid": 10, "content": {"message": "Other"}}], "cursor": {"is_end": True}}}])
        self.assertEqual(client.post_comment(7, "00:00 Topic")["rpid"], 9)
        client.pin_comment(7, 9)
        fields = parse_qs(self.transport.requests[1].data.decode())
        self.assertEqual(fields["action"], ["1"])
        self.assertEqual(fields["oid"], ["7"])
        self.assertEqual(client.list_top_comments(7), [{"rpid": 9, "message": "00:00 Topic", "is_top": True, "mid": None},
                                                      {"rpid": 10, "message": "Other", "is_top": False, "mid": None}])

    def test_incomplete_comment_readback_is_rejected(self):
        client = self.client([{"code": 0, "data": {"replies": []}}])
        with self.assertRaises(BiliApiError):
            client.list_top_comments(7)

    def test_http_auth_challenge_and_html_captcha_pause(self):
        for response in (HTTPError("https://synthetic.invalid", 403, "sk-secret", {}, None), b"<html>captcha secret-voucher</html>"):
            client = self.client([response])
            with self.assertRaises(HumanVerificationRequiredError) as caught:
                client.fetch_viewpoint_rule()
            self.assertNotIn("secret", str(caught.exception))
            self.assertEqual(len(self.transport.requests), 1)

    def test_response_close_failure_does_not_leak_credentials(self):
        response = Mock()
        response.read.return_value = b'{"code":0,"data":{}}'
        response.close.side_effect = RuntimeError(self.secrets["SESSDATA"])
        self.assertEqual(self.client([response]).fetch_viewpoint_rule(), {})

    def test_json_bytes_challenge_preserves_platform_code(self):
        client = self.client([b'{"code":-352,"data":{"v_voucher":"secret"}}'])
        with self.assertRaises(HumanVerificationRequiredError) as caught:
            client.fetch_viewpoint_rule()
        self.assertEqual(caught.exception.code, -352)

    def test_direct_chapter_and_comment_writes_are_validated(self):
        client = self.client([])
        for values in ([], [{"from": 0, "to": 5, "content": "😀"}]):
            with self.assertRaises(ValueError):
                client.submit_native_chapters(7, 8, values)
        with self.assertRaises(ValueError):
            client.post_comment(7, "Bearer secret")
        self.assertFalse(self.transport.requests)

    def test_allcards_filters_type_two_and_ignores_per_card_state(self):
        response = allcards(0, chapters())
        response["data"]["catalog"].insert(0, {"type": 1, "state": 1, "cards": []})
        result = self.client([response]).get_native_chapters(7, 8)
        self.assertEqual(result["catalog_state"], 0)
        self.assertTrue(all(item["state"] == 1 for item in result["cards"]))
        self.assertEqual(parse_qs(urlsplit(self.transport.requests[0].full_url).query), {"aid": ["7"], "cid": ["8"]})

    def test_allcards_absent_type_two_does_not_claim_live(self):
        result = self.client([{"code": 0, "data": {"catalog": [{"type": 1, "state": 1, "cards": []}]}}]).get_native_chapters(7, 8)
        self.assertIsNone(result["catalog_state"])
        self.assertEqual(result["cards"], [])

    def test_allcards_malformed_or_ambiguous_catalog_is_rejected(self):
        for data in ({"catalog_state": 1}, {"catalog": [{"type": 2, "state": 1, "cards": "invalid"}]},
                     {"catalog": [{"type": 2, "state": 1}, {"type": 2, "state": 0}]}):
            with self.subTest(data=data):
                with self.assertRaises(BiliApiError):
                    self.client([{"code": 0, "data": data}]).get_native_chapters(7, 8)


class PublisherTests(unittest.TestCase):
    def test_utf8_subprocess_readback_under_windows_default_encoding(self):
        def windows_runner(command, **options):
            options.setdefault("encoding", "cp936")
            return subprocess.run(command, **options)
        publisher = BiliupCliPublisher(runner=windows_runner)
        title = "大肥鱼 Live2D 后续优化"
        payload = json.dumps({"aid": 7, "bvid": "BVsynthetic", "title": title}, ensure_ascii=False).encode("utf-8")
        result = publisher._run([sys.executable, "-c", f"import sys; sys.stdout.buffer.write({payload!r})"])
        self.assertEqual(publisher._decode(result.stdout)["title"], title)

    def test_rust_info_prefix_allows_reconciliation_without_new_upload(self):
        title = "大肥鱼 Live2D 后续优化"
        prefix = "2026-12-10 19:54:42  INFO biliup_cli::uploader: user: synthetic-user\n"
        publisher = self.publisher([
            subprocess.CompletedProcess([], 0, prefix + f"BVsynthetic\t{title}\t开放浏览\n", ""),
            subprocess.CompletedProcess([], 0, prefix + json.dumps({"archive": {
                "aid": 7, "bvid": "BVsynthetic", "title": title, "source": "", "ctime": 100}}, ensure_ascii=False), ""),
        ])
        result = publisher.reconcile_uncertain_upload(title, cookie_file="synthetic.json", source_url="", since_unix=99)
        self.assertEqual((result.status, result.aid, result.bvid), ("succeeded", 7, "BVsynthetic"))
        self.assertEqual([call.args[0][3] for call in self.runner.call_args_list], ["list", "show"])

    def test_info_prefix_does_not_hide_truncated_or_log_only_list(self):
        prefix = "2026-12-10 19:54:42  INFO biliup_cli::uploader: user: synthetic-user\n"
        for output in (prefix, prefix + "BVother\tOther\tpublished\ntruncated row"):
            with self.subTest(output=output):
                result = self.publisher([subprocess.CompletedProcess([], 0, output, "")]).reconcile_uncertain_upload(
                    "Missing title", cookie_file="synthetic.json")
                self.assertEqual(result.status, "uncertain")
                self.assertFalse(result.retry_permitted)

    def publisher(self, responses):
        self.runner = Mock(side_effect=responses)
        self.clock = Clock()
        return BiliupCliPublisher(runner=self.runner, min_interval_sec=0,
                                 sleeper=self.clock.sleep, clock=self.clock, jitter=lambda: 0.25)

    def completed(self, data, code=0, stderr=""):
        return subprocess.CompletedProcess([], code, json.dumps(data), stderr)

    def test_exact_upload_arguments_and_separate_human_type2(self):
        publisher = self.publisher([])
        command = publisher.build_upload_command(plan(dtime=1900000000, cover="cover.png", tid_v2=99, no_reprint=1),
                                                  cookie_file=r"C:\synthetic\secret.json", extra_fields={"foo": "bar"}, is_only_self=1)
        self.assertEqual(command[:6], ["biliup", "--user-cookie", r"C:\synthetic\secret.json", "upload", "--submit", "web"])
        fields = json.loads(command[command.index("--extra-fields") + 1])
        self.assertEqual(fields, {"foo": "bar", "human_type2": 12, "is_only_self": 1})
        for flag, value in (("--no-reprint", "1"), ("--copyright", "2"), ("--source", plan()["source"]),
                            ("--tid", "17"), ("--tid-v2", "99"), ("--title", plan()["title"]), ("--desc", plan()["desc"]),
                            ("--tag", "技术,讲解"), ("--dtime", "1900000000"), ("--cover", "cover.png"), ("--dynamic", "New video")):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertEqual(command[-2:], ["--", plan()["video_path"]])

    def test_dry_run_never_invokes_subprocess_or_reads_cookies(self):
        publisher = self.publisher([])
        result = publisher.upload(plan(), cookie_file=r"C:\nonexistent\cookies.json")
        self.assertEqual(result.status, "dry_run")
        self.runner.assert_not_called()
        serialized = json.dumps(result.to_dict())
        self.assertNotIn("nonexistent", serialized)
        self.assertNotIn("synthetic", serialized)
        self.assertEqual(result.command[result.command.index("--user-cookie") + 1], "[REDACTED]")

    def test_live_upload_defaults_private_and_recovers_identifiers(self):
        publisher = self.publisher([self.completed({"code": 0, "data": {"aid": 7, "bvid": "BVsynthetic"}})])
        result = publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
        self.assertEqual((result.status, result.aid, result.bvid), ("succeeded", 7, "BVsynthetic"))
        command = self.runner.call_args.args[0]
        self.assertEqual(command[command.index("--is-only-self") + 1], "1")
        self.assertEqual(self.runner.call_args.kwargs["timeout"], 1800)

    def test_extra_fields_cannot_bypass_validators_or_visibility(self):
        publisher = self.publisher([])
        for fields in ({"is_only_self": 0}, {"human_type2": 99}, {"title": "bypass"}, {"SESSDATA": "secret"}, {"note": "Bearer secret"}):
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    publisher.upload(plan(), cookie_file="synthetic.json", extra_fields=fields)

    def test_timeout_uncertain_then_reconcile_before_any_retry(self):
        archive = {"aid": 7, "bvid": "BVsynthetic", "title": " A  localized video ", "source": plan()["source"], "ctime": 100}
        publisher = self.publisher([subprocess.TimeoutExpired(["cookie", "secret"], 1, output="sk-secret"), self.completed([archive])])
        result = publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False, timeout_sec=1)
        self.assertEqual(result.status, "uncertain")
        self.assertFalse(result.retry_permitted)
        self.assertNotIn("sk-secret", json.dumps(result.to_dict()))
        with self.assertRaises(ValueError):
            publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
        reconciled = publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json", source_url=plan()["source"], since_unix=99)
        self.assertEqual((reconciled.status, reconciled.aid, reconciled.bvid), ("succeeded", 7, "BVsynthetic"))
        with self.assertRaises(ValueError):
            publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
        self.assertEqual(self.runner.call_count, 2)

    def test_network_drop_and_malformed_success_are_uncertain(self):
        for response in (OSError("Bearer secret"), subprocess.CompletedProcess([], 0, "success, maybe", ""), self.completed({}, code=1)):
            publisher = self.publisher([response])
            result = publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
            self.assertEqual(result.status, "uncertain")
            self.assertNotIn("secret", json.dumps(result.to_dict()))

    def test_previous_receipt_uncertain_fences_new_publisher(self):
        publisher = self.publisher([])
        with self.assertRaises(ValueError):
            publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False, previous_attempt={"status": "uncertain"})
        self.runner.assert_not_called()

    def test_complete_absence_authorizes_retry(self):
        publisher = self.publisher([subprocess.TimeoutExpired([], 1), self.completed([]),
                                    self.completed({"aid": 7, "bvid": "BVsynthetic"})])
        publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
        result = publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
        self.assertEqual(result.status, "not_found")
        self.assertTrue(result.retry_permitted)
        self.assertEqual(publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False).status, "succeeded")

    def test_ambiguous_and_missing_source_readback_remains_uncertain(self):
        archive = {"title": plan()["title"], "aid": 7, "bvid": "BVsynthetic"}
        for data, options in (([archive, archive], {}), ([archive], {"source_url": plan()["source"]}),
                              ([archive], {"since_unix": 100}), ({"unexpected": []}, {})):
            with self.subTest(data=data, options=options):
                result = self.publisher([self.completed(data)]).reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json", **options)
                self.assertEqual(result.status, "uncertain")

    def test_list_rate_limit_backoff_and_pacing(self):
        publisher = self.publisher([self.completed({"code": -702})] * 3 + [self.completed([])])
        self.assertEqual(publisher.reconcile_uncertain_upload("Title", cookie_file="synthetic.json").status, "not_found")
        self.assertEqual(self.clock.waits, [1.25, 2.25, 4.25])

    def test_cli_challenge_pauses_without_leaking_output(self):
        publisher = self.publisher([self.completed({"code": -352, "message": "sk-secret"})])
        with self.assertRaises(HumanVerificationRequiredError) as caught:
            publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
        self.assertNotIn("sk-secret", str(caught.exception))
        self.assertEqual(self.runner.call_count, 1)

    def test_season_wrappers_match_installed_cli_help(self):
        publisher = self.publisher([self.completed({})] * 4)
        publisher.list_seasons(cookie_file="synthetic.json")
        publisher.list_sections(1, cookie_file="synthetic.json")
        publisher.add_to_season(1, 2, "BVsynthetic", cookie_file="synthetic.json")
        publisher.sort_season(1, 2, [3, 4], cookie_file="synthetic.json")
        self.assertEqual([call.args[0][3:] for call in self.runner.call_args_list],
                         [["season", "list", "--json"], ["season", "sections", "--json", "1"],
                          ["season", "add", "--json", "2", "--vid", "BVsynthetic"],
                          ["season", "sort", "--json", "--season-id", "1", "2", "3", "4"]])

    def test_invalid_identifiers_cannot_escape_as_secret_values(self):
        for archive in ({"aid": "sk-secret", "bvid": "BVsynthetic"}, {"aid": 7, "bvid": "Bearer secret"},
                        {"aid": -7, "bvid": "BVsynthetic"}, {"aid": True, "bvid": "BVsynthetic"}):
            publisher = self.publisher([self.completed(archive)])
            result = publisher.upload(plan(), cookie_file="synthetic.json", dry_run=False)
            self.assertEqual(result.status, "uncertain")
            self.assertNotIn("secret", json.dumps(result.to_dict()))

    def test_truncated_list_and_empty_unknown_envelope_never_authorize_retry(self):
        for data in ({"code": 0, "data": {}}, {"data": {"archives": [], "page": {"count": 100}}},
                     {"archives": [], "has_more": True}):
            result = self.publisher([self.completed(data)]).reconcile_uncertain_upload("Title", cookie_file="synthetic.json")
            self.assertEqual(result.status, "uncertain")
            self.assertFalse(result.retry_permitted)

    def test_complete_paginated_envelope_is_recognized(self):
        archive = {"aid": 7, "bvid": "BVsynthetic", "title": plan()["title"]}
        result = self.publisher([self.completed({"data": {"arc_audits": [{"Archive": archive}], "page": {"count": 1}}})]).reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
        self.assertEqual((result.status, result.aid), ("succeeded", 7))

    def test_season_remove_uses_episode_id(self):
        publisher = self.publisher([self.completed({})])
        publisher.remove_from_season(9, cookie_file="synthetic.json")
        self.assertEqual(self.runner.call_args.args[0][3:], ["season", "remove", "--json", "9"])

    def test_list_transport_failure_stays_uncertain(self):
        publisher = self.publisher([subprocess.TimeoutExpired([], 1, output="Bearer secret")])
        result = publisher.reconcile_uncertain_upload("Title", cookie_file="synthetic.json")
        self.assertEqual(result.status, "uncertain")
        self.assertNotIn("secret", json.dumps(result.to_dict()))

    def test_subprocess_pacing_applies_to_consecutive_season_reads(self):
        publisher = self.publisher([self.completed({}), self.completed({})])
        publisher.min_interval_sec = 1.5
        publisher.list_seasons(cookie_file="synthetic.json")
        publisher.list_sections(1, cookie_file="synthetic.json")
        self.assertEqual(self.clock.waits, [1.5])

    def test_verified_tab_list_show_recovers_identifiers_and_source_time(self):
        output = "BVother\tOther title\tprocessing\nBVsynthetic\t A  localized video \t\x1b[1;92mpublished\x1b[0m\n"
        detail = {"aid": 7, "bvid": "BVsynthetic", "cid": 8, "title": plan()["title"], "source": plan()["source"], "ctime": 100}
        publisher = self.publisher([subprocess.CompletedProcess([], 0, output, ""), self.completed({"code": 0, "data": detail})])
        result = publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json", source_url=plan()["source"], since_unix=99)
        self.assertEqual((result.status, result.aid, result.bvid), ("succeeded", 7, "BVsynthetic"))
        self.assertEqual(self.runner.call_args_list[0].args[0][3:], ["list", "--from-page", "1"])
        self.assertEqual(self.runner.call_args_list[1].args[0][3:], ["show", "BVsynthetic"])

    def test_tab_list_without_source_filter_still_uses_show_for_aid(self):
        publisher = self.publisher([subprocess.CompletedProcess([], 0, "BVsynthetic\tA localized video\t", ""),
                                    self.completed({"aid": 7, "bvid": "BVsynthetic", "title": plan()["title"]})])
        result = publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
        self.assertEqual((result.status, result.aid), ("succeeded", 7))

    def test_tab_list_titles_are_not_treated_as_cli_errors(self):
        title = 'captcha -702 {"code": -352}'
        publisher = self.publisher([subprocess.CompletedProcess([], 0, f"BVsynthetic\t{title}\tpublished\n", ""),
                                    self.completed({"aid": 7, "bvid": "BVsynthetic", "title": title})])
        self.assertEqual(publisher.reconcile_uncertain_upload(title, cookie_file="synthetic.json").status, "succeeded")
        self.assertFalse(self.clock.waits)

    def test_tab_list_complete_absence_and_empty_stdout_allow_retry(self):
        for output in ("BVother\tOther title\tpublished\n", ""):
            result = self.publisher([subprocess.CompletedProcess([], 0, output, "")]).reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
            self.assertEqual(result.status, "not_found")
            self.assertTrue(result.retry_permitted)

    def test_tab_list_malformed_output_never_proves_absence(self):
        for output in ("unrecognized output\n", "BVother\tOther title\tpublished\ntruncated row"):
            result = self.publisher([subprocess.CompletedProcess([], 0, output, "")]).reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
            self.assertEqual(result.status, "uncertain")
            self.assertFalse(result.retry_permitted)

    def test_show_failure_and_changed_title_keep_upload_uncertain(self):
        for detail in (subprocess.TimeoutExpired([], 1), self.completed({"aid": 7, "bvid": "BVsynthetic", "title": "Changed title"})):
            result = self.publisher([subprocess.CompletedProcess([], 0, "BVsynthetic\tA localized video\tpublished", ""), detail]).reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
            self.assertEqual(result.status, "uncertain")

    def test_show_challenge_immediately_requires_human(self):
        publisher = self.publisher([subprocess.CompletedProcess([], 0, "BVsynthetic\tA localized video\tpublished", ""), self.completed({"code": -101})])
        with self.assertRaises(HumanVerificationRequiredError):
            publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json")
        self.assertEqual(self.runner.call_count, 2)

    def test_tab_list_rate_limit_backoff_then_source_time_disambiguation(self):
        output = "BVolder\tA localized video\tpublished\nBVsynthetic\tA localized video\tpublished\n"
        details = [{"aid": 6, "bvid": "BVolder", "title": plan()["title"], "source": plan()["source"], "ctime": 90},
                   {"aid": 7, "bvid": "BVsynthetic", "title": plan()["title"], "source": plan()["source"], "ctime": 100}]
        publisher = self.publisher([subprocess.CompletedProcess([], 1, "", "Bilibili error -702"),
                                    subprocess.CompletedProcess([], 0, output, ""), *[self.completed(item) for item in details]])
        result = publisher.reconcile_uncertain_upload(plan()["title"], cookie_file="synthetic.json", source_url=plan()["source"], since_unix=99)
        self.assertEqual((result.status, result.aid), ("succeeded", 7))
        self.assertEqual(self.clock.waits, [1.25])


class FakeWeb:
    def __init__(self, *, private=True):
        self.status = {"aid": 7, "bvid": "BVsynthetic", "cid": 8, "state": 0, "is_only_self": int(private),
                       "human_type2": 1, "chapter_can_edit": True,
                       "raw_archive": {"aid": 7, "human_type2": 1, "is_only_self": int(private), "cover": "keep", "cover43": "keep43"}}
        self.calls = []
        self.cards = {"catalog_state": 0, "cards": []}
        self.comments = []
        self.fail_pin = None
        self.fail_post_after_creation = None
        self.fail_post = None
        self.fail_submit = None
        self.fail_comments_read = None
        self.fail_cards_read = None
        self.fail_poll = None
        self.fail_edit = None
        self.before_submit = None

    def get_archive_status(self, identifier):
        self.calls.append("archive")
        return copy.deepcopy(self.status)

    def edit_archive(self, payload):
        self.calls.append(("edit", copy.deepcopy(payload)))
        if self.fail_edit:
            error, self.fail_edit = self.fail_edit, None
            raise error
        self.status["raw_archive"] = copy.deepcopy(payload)
        self.status.update({key: payload[key] for key in ("human_type2", "is_only_self")})
        return {}

    def get_native_chapters(self, aid, cid):
        self.calls.append("cards_read")
        if self.fail_cards_read:
            error, self.fail_cards_read = self.fail_cards_read, None
            raise error
        return copy.deepcopy(self.cards)

    def submit_native_chapters(self, aid, cid, values):
        if self.before_submit:
            self.before_submit()
        self.calls.append("submit")
        if self.fail_submit:
            error, self.fail_submit = self.fail_submit, None
            raise error
        self.cards = {"catalog_state": 0, "cards": copy.deepcopy(values)}
        return {}

    def poll_chapters_live(self, aid, cid, **options):
        self.calls.append("poll_cards")
        if self.fail_poll:
            error, self.fail_poll = self.fail_poll, None
            raise error
        self.cards["catalog_state"] = 1
        return copy.deepcopy(self.cards)

    def list_top_comments(self, aid):
        self.calls.append("comments_read")
        if self.fail_comments_read:
            error, self.fail_comments_read = self.fail_comments_read, None
            raise error
        return copy.deepcopy(self.comments)

    def post_comment(self, aid, message):
        self.calls.append("post_comment")
        if self.fail_post:
            error, self.fail_post = self.fail_post, None
            raise error
        reply = {"rpid": 9, "message": message, "is_top": False}
        self.comments.append(reply)
        if self.fail_post_after_creation:
            error, self.fail_post_after_creation = self.fail_post_after_creation, None
            raise error
        return copy.deepcopy(reply)

    def pin_comment(self, aid, rpid):
        self.calls.append("pin_comment")
        if self.fail_pin:
            error, self.fail_pin = self.fail_pin, None
            raise error
        for reply in self.comments:
            reply["is_top"] = reply["rpid"] == rpid
        return {}

    def refresh_cookies(self):
        self.calls.append("refresh_cookies")


class FakePublisher:
    def __init__(self):
        self.episodes = []
        self.calls = []

    def list_sections(self, season_id, **options):
        self.calls.append("list")
        return {"sections": [{"id": 2, "episodes": copy.deepcopy(self.episodes)}]}

    def add_to_season(self, *args, **options):
        self.calls.append("add")
        self.episodes.append({"id": 3, "aid": 7, "bvid": "BVsynthetic"})

    def sort_season(self, season_id, section_id, order, **options):
        self.calls.append("sort")
        self.episodes.sort(key=lambda item: order.index(item["id"]) if item["id"] in order else len(order))


class PostPublishTests(unittest.TestCase):
    def setUp(self):
        self.web = FakeWeb()
        self.publisher = FakePublisher()
        self.receipt = {"aid": 7, "bvid": "BVsynthetic", "cid": 8}
        self.plan = plan(duration_sec=20, native_chapters=chapters(), full_chapters=chapters(), seek_directory="00:00 Introduction\n00:10 演示")
        self.clock = Clock()

    def run_steps(self, **options):
        defaults = {"web_client": self.web, "publisher": self.publisher, "cookie_file": "synthetic.json",
                    "dry_run": False, "confirm_public": True, "sleeper": self.clock.sleep, "clock": self.clock}
        defaults.update(options)
        return run_post_publish(self.receipt, self.plan, **defaults)

    def test_default_dry_run_no_mutation_or_external_calls(self):
        before = copy.deepcopy(self.receipt)
        result = run_post_publish(self.receipt, self.plan, web_client=self.web)
        self.assertEqual(result["status"], "dry_run")
        self.assertEqual(self.receipt, before)
        self.assertFalse(self.web.calls)
        self.assertFalse(self.publisher.calls)

    def test_visibility_confirmation_gate_preserves_earlier_progress(self):
        result = self.run_steps(confirm_public=False)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["substeps"]["human_type2"]["status"], "succeeded")
        self.assertEqual(self.web.status["is_only_self"], 1)
        self.assertNotIn("submit", self.web.calls)
        self.assertNotIn("post_comment", self.web.calls)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(sum(isinstance(item, tuple) and item[0] == "edit" for item in self.web.calls), 2)

    def test_full_run_and_second_run_are_idempotent(self):
        result = self.run_steps()
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["substeps"]["native_chapters"]["catalog_state"], 1)
        self.assertEqual(result["substeps"]["pinned_comment"]["rpid"], 9)
        count = len(self.web.calls)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(len(self.web.calls), count)
        self.assertEqual(self.web.calls.count("submit"), 1)
        self.assertEqual(self.web.calls.count("post_comment"), 1)

    def test_only_native_blocked_for_private_even_with_confirm(self):
        result = self.run_steps(only_substeps={"native_chapters"})
        self.assertEqual(result["status"], "blocked")
        self.assertNotIn("submit", self.web.calls)
        self.assertNotIn("cards_read", self.web.calls)

    def test_only_native_requires_explicit_public_authorization(self):
        self.web.status["is_only_self"] = 0
        result = self.run_steps(only_substeps={"native_chapters"}, confirm_public=False)
        self.assertEqual(result["status"], "blocked")
        self.assertFalse(self.web.calls)

    def test_chapter_edit_permission_and_archive_audit_gate(self):
        self.web.status["is_only_self"] = 0
        for key, value in (("chapter_can_edit", False), ("state", -4)):
            with self.subTest(key=key):
                original = self.web.status[key]
                self.web.status[key] = value
                self.assertEqual(self.run_steps(only_substeps={"native_chapters"})["status"], "blocked")
                self.web.status[key] = original
        self.assertNotIn("submit", self.web.calls)

    def test_short_video_chapter_denial_continues_to_pinned_directory(self):
        self.web.status.update(chapter_can_edit=False,
                               chapter_can_edit_reason="仅支持时长超过1分钟的视频添加章节")
        result = self.run_steps()
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(result["substeps"]["native_chapters"]["status"], "skipped")
        self.assertEqual(result["substeps"]["pinned_comment"]["status"], "succeeded")
        self.assertNotIn("submit", self.web.calls)
        self.assertNotIn("cards_read", self.web.calls)
        self.assertEqual(self.web.calls.count("post_comment"), 1)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(self.web.calls.count("post_comment"), 1)

    def test_short_video_denial_does_not_waive_long_video_or_uncertain_submission(self):
        self.web.status.update(is_only_self=0, chapter_can_edit=False,
                               chapter_can_edit_reason="仅支持时长超过1分钟的视频添加章节")
        self.plan["duration_sec"] = 61
        self.assertEqual(self.run_steps(only_substeps={"native_chapters"})["status"], "blocked")
        self.plan["duration_sec"] = 20
        self.receipt["substeps"]["native_chapters"] = {"status": "uncertain", "phase": "submit"}
        self.assertEqual(self.run_steps(only_substeps={"native_chapters"})["status"], "blocked")

    def test_chapter_poll_failure_resume_never_resubmits(self):
        self.web.fail_poll = BiliApiError(-702)
        first = self.run_steps()
        self.assertEqual(first["status"], "uncertain")
        self.assertEqual(first["substeps"]["native_chapters"]["phase"], "poll")
        self.assertNotIn("post_comment", self.web.calls)
        result = self.run_steps(confirm_public=False)
        self.assertEqual(result["status"], "succeeded")
        self.assertEqual(self.web.calls.count("submit"), 1)
        self.assertEqual(self.web.calls.count("poll_cards"), 2)

    def test_live_matching_chapters_are_reconciled_without_submission(self):
        self.web.status["is_only_self"] = 0
        self.web.cards = {"catalog_state": 1, "cards": chapters()}
        self.receipt["substeps"] = {"native_chapters": {"status": "uncertain", "phase": "submit"}}
        self.assertEqual(self.run_steps(only_substeps={"native_chapters"})["status"], "succeeded")
        self.assertNotIn("submit", self.web.calls)

    def test_uncertain_chapters_mismatch_never_resubmits(self):
        self.web.status["is_only_self"] = 0
        self.receipt["substeps"] = {"native_chapters": {"status": "uncertain", "phase": "submit"}}
        self.assertEqual(self.run_steps(only_substeps={"native_chapters"})["status"], "uncertain")
        self.assertNotIn("submit", self.web.calls)

    def test_pin_failure_resume_reuses_posted_comment(self):
        self.web.fail_pin = BiliApiError(-702)
        first = self.run_steps()
        self.assertEqual(first["status"], "uncertain")
        self.assertEqual(first["substeps"]["pinned_comment"]["rpid"], 9)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(self.web.calls.count("post_comment"), 1)
        self.assertEqual(self.web.calls.count("pin_comment"), 2)

    def test_comment_network_drop_after_creation_is_reconciled(self):
        self.web.fail_post_after_creation = BiliTransportError()
        self.assertEqual(self.run_steps()["status"], "uncertain")
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(self.web.calls.count("post_comment"), 1)

    def test_existing_pinned_directory_prevents_duplicate_after_lost_receipt(self):
        self.web.status["is_only_self"] = 0
        self.web.comments = [{"rpid": 44, "message": self.plan["seek_directory"], "is_top": True}]
        result = self.run_steps(only_substeps={"pinned_comment"})
        self.assertEqual(result["substeps"]["pinned_comment"]["rpid"], 44)
        self.assertNotIn("post_comment", self.web.calls)
        self.assertNotIn("pin_comment", self.web.calls)

    def test_uncertain_comment_absence_never_posts_duplicate(self):
        self.web.status["is_only_self"] = 0
        self.receipt["substeps"] = {"pinned_comment": {"status": "uncertain", "phase": "post"}}
        self.assertEqual(self.run_steps(only_substeps={"pinned_comment"})["status"], "uncertain")
        self.assertNotIn("post_comment", self.web.calls)

    def test_awaiting_human_pause_resume_preserves_chapters(self):
        self.web.fail_pin = HumanVerificationRequiredError(-352)
        first = self.run_steps()
        self.assertEqual(first["status"], "awaiting_human")
        self.assertEqual(first["substeps"]["native_chapters"]["status"], "succeeded")
        self.assertEqual(first["substeps"]["pinned_comment"]["status"], "awaiting_human")
        self.assertEqual(first["human_pause"]["code"], -352)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertIn("refresh_cookies", self.web.calls)
        self.assertEqual(self.web.calls.count("submit"), 1)
        self.assertEqual(self.web.calls.count("post_comment"), 1)
        self.assertNotIn("human_pause", self.receipt)

    def test_human_pause_before_archive_edit_can_resume(self):
        self.web.fail_edit = HumanVerificationRequiredError(-101)
        self.assertEqual(self.run_steps()["status"], "awaiting_human")
        self.assertEqual(self.run_steps()["status"], "succeeded")

    def test_human_rejected_comment_write_resumes_after_remote_readback(self):
        self.web.fail_post = HumanVerificationRequiredError(-101)
        first = self.run_steps()
        self.assertEqual(first["status"], "awaiting_human")
        self.assertEqual(first["substeps"]["pinned_comment"]["retry_after_human"], True)
        self.assertFalse(self.web.comments)
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(len(self.web.comments), 1)
        self.assertEqual(self.web.calls.count("post_comment"), 2)

    def test_human_rejected_chapter_submit_resumes_after_remote_readback(self):
        self.web.fail_submit = HumanVerificationRequiredError(-352)
        first = self.run_steps()
        self.assertEqual(first["status"], "awaiting_human")
        self.assertEqual(first["substeps"]["native_chapters"]["retry_after_human"], True)
        self.assertFalse(self.web.cards["cards"])
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(self.web.calls.count("submit"), 2)
        self.assertEqual(self.web.calls.count("poll_cards"), 1)

    def test_human_challenge_during_uncertain_readback_keeps_duplicate_fence(self):
        self.web.status["is_only_self"] = 0
        for step, phase, failing_read in (("native_chapters", "submit", "fail_cards_read"), ("pinned_comment", "post", "fail_comments_read")):
            with self.subTest(step=step):
                self.receipt["substeps"] = {step: {"status": "uncertain", "phase": phase}}
                setattr(self.web, failing_read, HumanVerificationRequiredError(-101))
                first = self.run_steps(only_substeps={step})
                self.assertEqual(first["status"], "awaiting_human")
                self.assertFalse(first["substeps"][step]["retry_after_human"])
                self.assertEqual(self.run_steps(only_substeps={step})["status"], "uncertain")
        self.assertNotIn("submit", self.web.calls)
        self.assertNotIn("post_comment", self.web.calls)

    def test_wire_allcards_state_zero_to_one_composes_with_state_machine(self):
        with tempfile.TemporaryDirectory() as tmp:
            cookie_file = Path(tmp) / "synthetic-credentials.json"
            cookie_file.write_text(json.dumps({"SESSDATA": "synthetic-session", "bili_jct": "synthetic-csrf"}), encoding="utf-8")
            archive = {"code": 0, "data": {"archive": {"aid": 7, "bvid": "BVsynthetic", "state": 0, "is_only_self": 0},
                                             "videos": [{"cid": 8}], "chapter": {"can_edit": True}}}
            transport = QueueTransport([archive, allcards(0), {"code": 0}, allcards(0, chapters()), allcards(1, chapters())])
            client = BiliWebClient(cookie_file, transport=transport, min_interval_sec=0, clock=self.clock, sleeper=self.clock.sleep)
            result = self.run_steps(web_client=client, only_substeps={"native_chapters"})
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["substeps"]["native_chapters"]["catalog_state"], 1)
            self.assertEqual([urlsplit(request.full_url).path for request in transport.requests],
                             ["/x/vupre/web/archive/view", "/x/web/allcards", "/x/web/card/submit", "/x/web/allcards", "/x/web/allcards"])
            self.assertEqual(self.clock.waits, [10])

    def test_wire_live_allcards_reconciles_uncertain_chapters_without_post(self):
        with tempfile.TemporaryDirectory() as tmp:
            cookie_file = Path(tmp) / "synthetic-credentials.json"
            cookie_file.write_text(json.dumps({"SESSDATA": "synthetic-session", "bili_jct": "synthetic-csrf"}), encoding="utf-8")
            archive = {"code": 0, "data": {"archive": {"aid": 7, "bvid": "BVsynthetic", "state": 0, "is_only_self": 0},
                                             "videos": [{"cid": 8}], "chapter": {"can_edit": True}}}
            transport = QueueTransport([archive, allcards(1, chapters())])
            client = BiliWebClient(cookie_file, transport=transport, min_interval_sec=0)
            self.receipt["substeps"] = {"native_chapters": {"status": "uncertain", "phase": "submit"}}
            self.assertEqual(self.run_steps(web_client=client, only_substeps={"native_chapters"})["status"], "succeeded")
            self.assertTrue(all(request.get_method() == "GET" for request in transport.requests))

    def test_only_selective_rerun_does_not_touch_other_steps(self):
        result = self.run_steps(only_substeps={"human_type2"})
        self.assertEqual(set(result["substeps"]), {"human_type2"})
        self.assertEqual(self.web.status["is_only_self"], 1)
        self.assertFalse(self.publisher.calls)
        calls = len(self.web.calls)
        self.run_steps(only_substeps={"human_type2"})
        self.assertEqual(len(self.web.calls), calls)
        self.assertEqual(self.run_steps(only_substeps=set())["status"], "succeeded")
        with self.assertRaises(ValueError):
            self.run_steps(only_substeps={"unknown"})

    def test_collection_add_sort_and_resume_skip_already_attached(self):
        self.plan.update(season_id=1, section_id=2, episode_ids=[3, 4])
        self.publisher.episodes = [{"id": 4, "aid": 70, "bvid": "BVother"}]
        self.assertEqual(self.run_steps()["status"], "succeeded")
        self.assertEqual(self.publisher.calls.count("add"), 1)
        self.assertEqual(self.publisher.calls.count("sort"), 1)
        self.receipt["substeps"]["collection_season"]["status"] = "uncertain"
        self.assertEqual(self.run_steps(only_substeps={"collection_season"})["status"], "succeeded")
        self.assertEqual(self.publisher.calls.count("add"), 1)
        self.assertEqual(self.publisher.calls.count("sort"), 1)

    def test_invalid_chapters_fail_before_any_external_call(self):
        self.plan["native_chapters"][0]["content"] = "😀"
        self.assertEqual(self.run_steps()["status"], "failed")
        self.assertFalse(self.web.calls)

    def test_only_step_does_not_validate_unselected_chapters(self):
        self.plan["native_chapters"] = []
        self.plan["seek_directory"] = "not valid"
        self.assertEqual(self.run_steps(only_substeps={"human_type2"})["status"], "succeeded")

    def test_archive_public_poll_timeout_is_uncertain(self):
        self.web.status["state"] = -4
        result = self.run_steps(only_substeps={"visibility_public"}, timeout_sec=20)
        self.assertEqual(result["status"], "uncertain")
        self.assertEqual(self.clock.waits, [10, 10])

    def test_receipt_file_persists_intent_before_write_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            self.web.fail_pin = BiliApiError(-702)
            def check_intent():
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["substeps"]["native_chapters"]["status"], "uncertain")
                self.assertEqual(saved["substeps"]["native_chapters"]["phase"], "submit")
            self.web.before_submit = check_intent
            self.assertEqual(self.run_steps(receipt_path=path)["status"], "uncertain")
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["substeps"]["human_type2"]["status"], "succeeded")
            self.assertEqual(saved["substeps"]["pinned_comment"]["rpid"], 9)
            result = run_post_publish(path, self.plan, web_client=self.web, publisher=self.publisher,
                                      cookie_file="synthetic.json", dry_run=False, confirm_public=True)
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(self.web.calls.count("post_comment"), 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["status"], "succeeded")

    def test_receipt_errors_and_embedded_plan(self):
        result = run_post_publish({"aid": 7, "plan": self.plan})
        self.assertEqual(result["status"], "dry_run")
        with self.assertRaises(ValueError):
            run_post_publish("missing-synthetic-receipt.json")
        with self.assertRaises(ValueError):
            run_post_publish(self.receipt, self.plan, dry_run=False)


if __name__ == "__main__":
    unittest.main()
