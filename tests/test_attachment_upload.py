from __future__ import annotations

import io
import json
import logging
import unittest
import urllib.error
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from glmstudio.glmcompat.logging_utils import redact_sensitive_text, serialize_for_debug
from glmstudio.glmcompat.services.glm_client import GLMWebClient, UpstreamAPIError
from glmstudio.glmcompat.services.translator import convert_messages, extract_text_content


def _make_client(guest_flags=(False,)):
    client = object.__new__(GLMWebClient)
    client.config = SimpleNamespace(
        glm_base_url="https://chatglm.cn/chatglm",
        glm_assistant_id="65a1c5c8e9c0f00000000000",
        debug_dump_all=False,
        request_timeout=30,
    )
    client.logger = logging.getLogger("test-attachment")
    client._file_ref_cache = {}
    auth = MagicMock()
    account_count = len(guest_flags)
    auth.get_account_count.return_value = account_count
    auth.get_current_account_index.return_value = 0
    auth.is_guest_account.side_effect = lambda idx: guest_flags[idx]
    auth.get_access_token_for_account.return_value = "tok-login"
    auth.get_browser_headers.return_value = {
        "Content-Type": "application/json",
        "X-App-Fr": "default",
    }
    auth.next_request_id_for_account.return_value = "req-1"
    auth.get_device_id_for_account.return_value = "dev-1"
    auth.read_json_response.side_effect = lambda resp: json.loads(resp.read().decode("utf-8"))
    client.auth = auth
    return client


def _fake_response(payload: dict):
    resp = MagicMock()
    resp.read.return_value = json.dumps(payload).encode("utf-8")
    resp.headers = {}
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class AttachmentRedactionTests(unittest.TestCase):
    def test_extract_text_content_does_not_include_base64(self):
        b64 = "iVBORw0KGgo" * 5000
        text = extract_text_content([
            {"type": "text", "text": "看看这张图"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "file", "file_url": {"url": "data:application/pdf;base64,AAAA", "file_name": "a.pdf"}},
        ])
        self.assertIn("看看这张图", text)
        self.assertNotIn(b64[:40], text)
        self.assertNotIn("base64", text)
        self.assertIn("a.pdf", text)

    def test_serialize_for_debug_redacts_base64_and_binary(self):
        b64 = "A" * 20000
        raw = serialize_for_debug({"image": f"data:image/png;base64,{b64}"})
        self.assertNotIn(b64, raw)
        self.assertIn("omitted", raw)
        self.assertIn("binary 120000 bytes", serialize_for_debug(b"\xff\xd8\xff" * 40000))
        self.assertEqual(redact_sensitive_text("hello"), "hello")


class AttachmentUploadTests(unittest.TestCase):
    def test_build_multipart_has_official_fields(self):
        client = _make_client()
        body, boundary = client._build_multipart("a.png", "image/png", b"\x89PNG\r\n", "asst-1", boundary="BOUND")
        text = body.decode("utf-8", errors="ignore")
        self.assertIn('name="from"\r\n\r\nclaw\r\n', text)
        self.assertIn('name="assistant_id"\r\n\r\nasst-1\r\n', text)
        self.assertIn('name="file"; filename="a.png"', text)
        self.assertTrue(text.endswith("--BOUND--\r\n"))

    def test_upload_caches_and_builds_official_blocks(self):
        client = _make_client(guest_flags=(True, False))
        data_url = "data:image/png;base64,aGVsbG8="
        payload_resp = {
            "status": 0,
            "result": {
                "file_id": "fid-123",
                "file_name": "pic.png",
                "file_size": 5,
                "file_type": "png",
                "file_url": "https://chatglm.cn/file/pic.png",
            },
        }
        with patch("urllib.request.urlopen", return_value=_fake_response(payload_resp)) as urlopen_mock:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "描述图片"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "image_url", "image_url": {"url": data_url}},
                    # A different data URL for the same bytes must not add a second web reference.
                    {"type": "image_url", "image_url": {"url": data_url.replace(";base64", ";name=shot.png;base64")}},
                ],
            }]
            blocks1 = client._upload_referenced_files(messages, assistant_id="asst-1")
            blocks2 = client._upload_referenced_files(messages, assistant_id="asst-1")

        self.assertEqual(urlopen_mock.call_count, 1)
        first_req = urlopen_mock.call_args[0][0]
        self.assertIn("/productivity-api/file/chat_upload", first_req.full_url)
        self.assertTrue(first_req.headers["Content-type"].startswith("multipart/form-data; boundary="))
        self.assertEqual(blocks1, blocks2)
        self.assertEqual(len(blocks1), 1)
        self.assertEqual(blocks1[0]["type"], "image")
        self.assertEqual(len(blocks1[0]["image"]), 1)
        img = blocks1[0]["image"][0]
        self.assertEqual(img["file_id"], "fid-123")
        self.assertEqual(img["file_url"], "https://chatglm.cn/file/pic.png")
        self.assertEqual(img["image_url"], "https://chatglm.cn/file/pic.png")

    def test_guest_only_accounts_raise_clear_error_without_uploading(self):
        client = _make_client(guest_flags=(True, True))
        with patch("urllib.request.urlopen") as urlopen_mock:
            with self.assertRaises(UpstreamAPIError) as ctx:
                client._upload_file_reference("data:image/png;base64,aGVsbG8=", is_image=True)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("已登录", str(ctx.exception))
        urlopen_mock.assert_not_called()

    def test_account_401_login_required_falls_back_to_next_login_account(self):
        client = _make_client(guest_flags=(False, False))
        err401 = urllib.error.HTTPError(
            "https://chatglm.cn/chatglm/productivity-api/file/chat_upload",
            401,
            "Unauthorized",
            {},
            io.BytesIO(b'{"status":40103,"message":"user needs login"}'),
        )
        ok = _fake_response({
            "status": 0,
            "result": {
                "file_id": "fid-9",
                "file_name": "x.png",
                "file_url": "https://chatglm.cn/file/x.png",
            },
        })
        client._fetch_file_payload = lambda url: ("x.png", "image/png", b"12345")
        with patch("urllib.request.urlopen", side_effect=[err401, ok]) as urlopen_mock:
            meta = client._upload_file_reference("https://example.com/x.png", is_image=True)
        self.assertEqual(urlopen_mock.call_count, 2)
        self.assertEqual(meta["file_id"], "fid-9")

    def test_convert_messages_with_images_is_compact(self):
        converted = convert_messages(
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "分析"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "Z" * 50000}},
                ],
            }],
            tools=None,
        )
        text = converted[0]["content"][0]["text"]
        self.assertIn("[图片]", text)
        self.assertNotIn("ZZZZZZZZZZZZ", text)

    def test_should_not_retry_10061_in_place(self):
        client = _make_client()
        self.assertFalse(client._should_retry_busy_error(429, {"status": 10061, "message": "too frequent"}))
        self.assertTrue(client._should_retry_busy_error(429, {"message": "请等待其他对话生成完毕"}))


if __name__ == "__main__":
    unittest.main()
